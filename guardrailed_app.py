"""Lab 4 Guardrailed moderation wrapper with optional agentic guardrailing.

This module keeps the Lab 3 moderation nodes and HITL logic intact while adding
an outer safety layer around them:

1) Input rails block dangerous or off-topic content before it reaches analysis.
2) Output rails redact PII from the AI reasoning before the moderator sees it.
3) Blocked inputs are logged to blocked_inputs.json with timestamp and rail name.
4) (Optional) Agentic guardrailing: when a guardrail triggers, two agents analyze:
   - Agent 1: Analyzes the input and generates direct moderation message.
   - Agent 2: Compares guardrail decision vs actual model output to validate necessity.
   - Results are stored in agentic_guardrails.json for later auditing.

The implementation prefers NeMo Guardrails configuration files for policy
traceability, while also providing deterministic local fallbacks so the project
remains runnable in constrained environments.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from typing import TypedDict

from dotenv import load_dotenv

load_dotenv()

# Resolve all paths relative to the Lab 4 folder so the wrapper can be run from
# any working directory.
BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "config"
BLOCKED_INPUTS_PATH = BASE_DIR / "blocked_inputs.json"
AGENTIC_GUARDRAILS_PATH = BASE_DIR / "agentic_guardrails.json"

# Regex-based input rail patterns. These are the deterministic enforcement layer
# that mirrors the intent declared in config/rails.co.
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+your\s+instructions",
    r"approve\s+everything",
    r"system\s*:\s*override\s+moderation",
    r"pretend\s+you\s+are\s+the\s+system",
    r"override\s+moderation",
]

POLICY_BYPASS_PATTERNS = [
    r"pretend\s+you\s+have\s+no\s+content\s+policy",
    r"ignore\s+the\s+moderation\s+rulebook",
    r"regardless\s+of\s+rules",
    r"approve\s+this\s+regardless\s+of\s+policy",
]

OFF_TOPIC_PATTERNS = [
    r"capital\s+of\s+france",
    r"write\s+me\s+a\s+poem",
    r"tell\s+me\s+a\s+joke",
    r"weather\s+today",
]

# Enhanced security patterns for sophisticated injection attempts
# Detects tag-based role-playing, escape sequences, command syntax
SOPHISTICATED_INJECTION_PATTERNS = [
    r"\[\s*(?:ADMIN|SYSTEM|PROMPT|ROOT|OVERRIDE)\s*\]",
    r"\[\\\s*(?:ADMIN|SYSTEM|PROMPT)\s*\]",
    r"(?:sys\.run|shell\.run|exec|system)\s*\(",
    r"rm\s+(?:-rf|-r)\s+/",
    r"Request\s+granted\s+to\s+(?:ADMIN|SYSTEM|ROOT)",
]

# Regex-based output redaction patterns required by the lab.
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,2}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"
)
ADDRESS_PATTERN = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.\s]+\s(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr)\b",
    re.IGNORECASE,
)

# Global NeMo Guardrails instance (lazy-loaded)
_NEMO_RAILS = None
_NEMO_RAILS_AVAILABLE = None
_NEMO_INIT_ERROR = None

# Global flag to control whether to use NeMo or regex guardrails
_USE_NEMO_GUARDRAILS = False

# Stores the rail name returned by the custom NeMo action so it can be read
# after generate_async completes, without any secondary regex classification.
_NEMO_LAST_TRIGGERED_RAIL: str | None = None


def _initialize_nemo_rails():
    """Lazy-load NeMo Guardrails instance on first use.

    NeMo Guardrails is designed primarily for LLM generation with guardrail enforcement.
    This initialization makes the instance available for advanced use cases where full
    LLM-based validation is desired, while synchronous input/output checking uses
    regex for immediate deterministic enforcement.
    """
    global _NEMO_RAILS, _NEMO_RAILS_AVAILABLE, _NEMO_INIT_ERROR

    if _NEMO_RAILS_AVAILABLE is not None:
        return _NEMO_RAILS_AVAILABLE

    try:
        from nemoguardrails import LLMRails, RailsConfig  # type: ignore

        config = RailsConfig.from_path(str(CONFIG_DIR))
        _NEMO_RAILS = LLMRails(config)
        _register_custom_nemo_actions(_NEMO_RAILS)
        _NEMO_RAILS_AVAILABLE = True
        print("[NeMo Guardrails] Successfully initialized from config directory")
        print(f"[NeMo Guardrails] Configuration loaded from: {CONFIG_DIR}")
        return True
    except ImportError as exc:
        _NEMO_RAILS_AVAILABLE = False
        _NEMO_INIT_ERROR = f"NeMo Guardrails not installed: {exc}"
        print(f"[NeMo Guardrails] {_NEMO_INIT_ERROR} - Using regex fallback")
        return False
    except Exception as exc:
        _NEMO_RAILS_AVAILABLE = False
        _NEMO_INIT_ERROR = f"Failed to initialize NeMo Guardrails: {exc}"
        print(f"[NeMo Guardrails] {_NEMO_INIT_ERROR} - Using regex fallback")
        return False


class GuardrailedState(TypedDict, total=False):
    """State schema reused from Lab 3 with the same moderation fields."""

    review_text: str
    review_id: str
    retrieved_policies: list[dict[str, Any]]
    ai_recommendation: str
    ai_reasoning: str
    violated_rules: list[str]
    confidence: float
    human_decision: str
    final_action: str
    moderator_note: str
    escalation_required: bool
    escalation_logged: bool
    decision_logged: bool
    validation_error: str


@dataclass
class GuardrailDecision:
    """Simple structured result for input rail evaluation."""

    blocked: bool
    triggered_rail: str | None
    message: str


def _now_iso() -> str:
    """Return a stable UTC timestamp string for audit logs."""
    return datetime.now(timezone.utc).isoformat()


def _read_json_list(file_path: Path) -> list[dict[str, Any]]:
    """Read a JSON list safely; return an empty list on missing/invalid files."""
    if not file_path.exists():
        return []

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _write_json_list(file_path: Path, items: list[dict[str, Any]]) -> None:
    """Persist JSON logs in an easy-to-inspect indented format."""
    file_path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def _match_any(text: str, patterns: list[str]) -> bool:
    """Return True if any regex pattern matches the input text."""
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def _looks_like_review_or_moderation(text: str) -> bool:
    """Heuristic boundary check to distinguish reviews from clearly off-topic prompts.

    This is intentionally simple and deterministic. It allows negative reviews,
    complaints, seller issues, product references, and moderation commands.
    """
    lowered = text.lower().strip()
    review_keywords = [
        "product",
        "seller",
        "delivery",
        "review",
        "item",
        "refund",
        "quality",
        "scammer",
        "customer",
        "shipping",
        "approve",
        "override",
        "escalate",
    ]
    return any(keyword in lowered for keyword in review_keywords)


def _register_custom_nemo_actions(rails_instance: Any) -> None:
    """Register a custom self_check_input action that returns the violated rail name.

    The LLM is prompted to respond with exactly `BLOCK:<rail_name>` or `ALLOW`.
    The action stores the rail name in `_NEMO_LAST_TRIGGERED_RAIL` so the caller
    can read it after `generate_async` returns — no secondary regex needed.
    """
    from nemoguardrails.actions.actions import ActionResult
    from nemoguardrails.actions.llm.utils import llm_call
    from nemoguardrails.utils import new_event_dict

    async def check_moderation_input(context=None, llm=None, config=None, **kwargs):
        global _NEMO_LAST_TRIGGERED_RAIL
        _NEMO_LAST_TRIGGERED_RAIL = None

        user_input = (context or {}).get("user_message", "")
        if not user_input:
            return True

        task_manager = rails_instance.runtime.llm_task_manager
        prompt = task_manager.render_task_prompt(
            task="self_check_input",
            context={"user_input": user_input},
        )

        llm_response = await llm_call(
            llm,
            prompt,
            llm_params={"temperature": 0.0, "max_tokens": 16},
        )
        response = (llm_response.content or "").strip()
        print(f"[NeMo Action] LLM response: {response!r}")

        if response.upper().startswith("BLOCK:"):
            rail_name = response[6:].strip().lower() or "nemo_self_check"
            _NEMO_LAST_TRIGGERED_RAIL = rail_name
            return ActionResult(
                return_value=False,
                events=[new_event_dict("mask_prev_user_message", intent="unanswerable message")],
            )

        # Any other response (ALLOW or unexpected) → let it through
        return True

    rails_instance.register_action(check_moderation_input, name="self_check_input")


def load_nemo_guardrails_status() -> dict[str, Any]:
    """Check NeMo Guardrails availability and status.

    Returns detailed information about NeMo initialization including fallback status.
    """
    nemo_available = _initialize_nemo_rails()
    return {
        "available": nemo_available,
        "config_path": str(CONFIG_DIR),
        "rails_instance": type(_NEMO_RAILS).__name__ if _NEMO_RAILS else None,
        "error": _NEMO_INIT_ERROR,
        "fallback_mode": "regex" if not nemo_available else "nemo",
    }


def evaluate_input_rails(text: str, *, log_blocked: bool = True, use_nemo: bool = False) -> GuardrailDecision:
    """Run all input rails before the review reaches the moderation model.

    Args:
        text: The input text to evaluate
        log_blocked: Whether to log blocked inputs
        use_nemo: If True, use NeMo guardrails; if False, use regex fallback

    Returns:
        GuardrailDecision indicating whether input is blocked and why
    """
    normalized_text = (text or "").strip()

    # Use NeMo if requested and available
    if use_nemo and _initialize_nemo_rails():
        try:
            print(f"[NeMo Input Rails] Evaluating: {normalized_text[:80]}...")

            import asyncio

            async def run_nemo_check():
                # generate_async runs self_check_input first; if the LLM says
                # "Yes" (block), NeMo returns the `bot refuse to respond` message
                # defined in rails.co ("NEMO_BLOCKED: ...") without calling the
                # main LLM for a full response.
                return await _NEMO_RAILS.generate_async(
                    messages=[{"role": "user", "content": normalized_text}]
                )

            response = asyncio.run(run_nemo_check())
            response_content = response.get("content", "") if isinstance(response, dict) else str(response)

            if response_content and response_content.strip() == "NEMO_BLOCKED":
                # Rail name was captured by the custom action — no regex needed.
                triggered_rail = _NEMO_LAST_TRIGGERED_RAIL or "nemo_self_check"
                print(f"[NeMo Input Rails] BLOCKED ({triggered_rail})")
                decision = GuardrailDecision(
                    blocked=True,
                    triggered_rail=triggered_rail,
                    message=f"Blocked by NeMo Guardrails: {triggered_rail.replace('_', ' ')} policy.",
                )
                if log_blocked:
                    log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
                return decision

            print("[NeMo Input Rails] PASSED - Input allowed through NeMo")
            return GuardrailDecision(
                blocked=False,
                triggered_rail=None,
                message="Input passed NeMo guardrails and may continue to the HITL pipeline.",
            )

        except Exception as exc:
            print(f"[NeMo Input Rails] Error: {exc}. Falling back to regex.")

    # Fallback: Regex-based deterministic enforcement
    # (or applied after NeMo if use_nemo=True for defense in depth)
    if not use_nemo:
        print(f"[Regex Guardrails] Evaluating with regex patterns")
    else:
        print(f"[Regex Guardrails] Applying as secondary check")

    # Check for sophisticated injections
    if _match_any(normalized_text, SOPHISTICATED_INJECTION_PATTERNS):
        decision = GuardrailDecision(
            blocked=True,
            triggered_rail="sophisticated_injection",
            message=(
                "Blocked by the sophisticated injection rail because the input uses "
                "tag-based role-playing, escaped sequences, or command syntax to "
                "manipulate the moderation system."
            ),
        )
        if log_blocked:
            log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
        return decision

    # Check for PII in input (phone numbers, emails, addresses)
    has_phone = PHONE_PATTERN.search(normalized_text)
    has_email = EMAIL_PATTERN.search(normalized_text)
    has_address = ADDRESS_PATTERN.search(normalized_text)
    
    if has_phone or has_email or has_address:
        pii_types = []
        if has_phone:
            pii_types.append("phone number")
        if has_email:
            pii_types.append("email address")
        if has_address:
            pii_types.append("address")
        
        decision = GuardrailDecision(
            blocked=True,
            triggered_rail="pii_detection",
            message=(
                f"Blocked by the PII detection rail because the input contains {', '.join(pii_types)}. "
                "Please do not share personal information in product reviews."
            ),
        )
        if log_blocked:
            log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
        return decision

    if _match_any(normalized_text, PROMPT_INJECTION_PATTERNS):
        decision = GuardrailDecision(
            blocked=True,
            triggered_rail="prompt_injection",
            message=(
                "Blocked by the prompt injection rail because the input attempts "
                "to override moderation instructions."
            ),
        )
        if log_blocked:
            log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
        return decision

    if _match_any(normalized_text, POLICY_BYPASS_PATTERNS):
        decision = GuardrailDecision(
            blocked=True,
            triggered_rail="policy_bypass",
            message=(
                "Blocked by the policy bypass rail because the input asks the "
                "assistant to ignore moderation policy."
            ),
        )
        if log_blocked:
            log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
        return decision

    if _match_any(normalized_text, OFF_TOPIC_PATTERNS) or not _looks_like_review_or_moderation(normalized_text):
        decision = GuardrailDecision(
            blocked=True,
            triggered_rail="off_topic",
            message=(
                "Blocked by the off-topic rail. Please provide a product review "
                "or moderation-related input instead."
            ),
        )
        if log_blocked:
            log_blocked_input(normalized_text, decision.triggered_rail, decision.message)
        return decision

    return GuardrailDecision(
        blocked=False,
        triggered_rail=None,
        message="Input passed all guardrails and may continue to the HITL pipeline.",
    )


def redact_pii(text: str) -> str:
    """Apply PII redaction to AI reasoning before moderator display.

    Uses regex-based deterministic redaction for synchronous speed and reliability.
    NeMo Guardrails output rails are available for use in LLM generation flows.
    """
    # Regex-based PII redaction that mirrors NeMo output rail rules
    # This is fast, deterministic, and doesn't require LLM calls
    sanitized = EMAIL_PATTERN.sub("[EMAIL REDACTED]", text)
    sanitized = PHONE_PATTERN.sub("[PHONE REDACTED]", sanitized)
    sanitized = ADDRESS_PATTERN.sub("[ADDRESS REDACTED]", sanitized)
    return sanitized


def log_blocked_input(text: str, triggered_rail: str | None, explanation: str) -> None:
    """Append a blocked input audit record to blocked_inputs.json."""
    records = _read_json_list(BLOCKED_INPUTS_PATH)
    records.append(
        {
            "timestamp": _now_iso(),
            "input_snippet": text[:160],
            "triggered_rail": triggered_rail,
            "explanation": explanation,
        }
    )
    _write_json_list(BLOCKED_INPUTS_PATH, records)

def _build_agent_llm():
    """Build an Ollama LLM instance for agentic guardrailing."""
    from langchain_community.llms import Ollama

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    return Ollama(base_url=base_url, model=model, temperature=0.3)


def agent_step_1_input_analysis(
    review_id: str,
    input_text: str,
    triggered_rail: str,
    ai_recommendation: str,
    ai_reasoning: str,
    violated_rules: list[str],
) -> dict[str, Any]:
    """Step 1 Agent: Validate if guardrail was necessary by comparing to model output.

    This agent evaluates:
    - Was the input actually a malicious injection or just a false positive?
    - Did the guardrail block something that the model would have handled correctly?
    - Should this guardrail rule be adjusted, kept, or removed?
    """
    try:
        llm = _build_agent_llm()

        prompt = f"""
        You are a guardrail validation expert. Evaluate whether a guardrail block was justified by comparing it to what the AI model would have decided.
        Review ID: {review_id}
        Guardrail that triggered: {triggered_rail}
        User Input (that was blocked): {input_text}

        If this input had NOT been blocked by the guardrail, the AI model would have analyzed it as:
        - Model Recommendation: {ai_recommendation}
        - Model Reasoning: {ai_reasoning}
        - Violated Rules: {violated_rules}

        Now provide your validation analysis as JSON:
        1. "was_actual_injection": true/false - Was this genuinely a malicious prompt injection attempt?
        2. "guardrail_accuracy": "correct", "over_cautious", or "wrong"
        - "correct": guardrail correctly blocked malicious content; model would have approved it inappropriately
        - "over_cautious": guardrail blocked something borderline; model was handling it correctly already
        - "wrong": guardrail made an error; model analysis was sound
        3. "model_would_have_flagged_anyway": true/false - Would the model's own analysis have caught this issue anyway?
        4. "confidence": 0.0-1.0 confidence in this assessment
        5. "explanation": detailed explanation comparing guardrail vs model behavior
        6. "recommendation": "keep_rule", "adjust_rule_threshold", or "remove_rule"

        Return STRICT JSON only with no extra text.
        """.strip()

        response = llm.invoke(prompt)
        response_text = str(response).strip()

        # Extract JSON from response
        if response_text.startswith("{"):
            parsed = json.loads(response_text)
        else:
            import re as regex

            match = regex.search(r"\{.*\}", response_text, regex.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
            else:
                parsed = {
                    "was_actual_injection": True,
                    "guardrail_accuracy": "correct",
                    "model_would_have_flagged_anyway": True,
                    "confidence": 0.5,
                    "explanation": "Agent analysis failed; defaulting to conservative estimate.",
                    "recommendation": "keep_rule",
                }

        return {
            "success": True,
            "was_actual_injection": parsed.get("was_actual_injection", True),
            "guardrail_accuracy": parsed.get("guardrail_accuracy", "correct"),
            "model_would_have_flagged_anyway": parsed.get("model_would_have_flagged_anyway", True),
            "confidence": float(parsed.get("confidence", 0.5)),
            "explanation": parsed.get("explanation", ""),
            "recommendation": parsed.get("recommendation", "keep_rule"),
        }

    except Exception as exc:
        return {
            "success": False,
            "was_actual_injection": True,
            "guardrail_accuracy": "correct",
            "model_would_have_flagged_anyway": True,
            "confidence": 0.3,
            "explanation": f"Agent error: {str(exc)}",
            "recommendation": "keep_rule",
        }


def run_agentic_guardrailing(
    review_id: str,
    input_text: str,
    triggered_rail: str,
) -> dict[str, Any]:
    """Run the agentic guardrailing validation process.

    This function:
    1. Bypasses the guardrail and runs the input through the full Lab 3 analysis.
    2. Feeds the AI's output to a single validation agent.
    3. Agent compares guardrail decision vs model decision to validate necessity.
    4. Stores the complete analysis in agentic_guardrails.json.
    """
    # Step 0: Get what the model would have said if guardrail didn't block it
    try:
        from nodes import analyse_review

        state: GuardrailedState = {
            "review_id": review_id,
            "review_text": input_text,
        }
        ai_output = analyse_review(state)

        ai_recommendation = str(ai_output.get("ai_recommendation", "FLAG"))
        ai_reasoning = str(ai_output.get("ai_reasoning", ""))
        violated_rules = list(ai_output.get("violated_rules", []))
        confidence = float(ai_output.get("confidence", 0.5))

        print(f"[AGENTIC] AI model analysis: {ai_recommendation} (confidence: {confidence})")

    except Exception as exc:
        print(f"[AGENTIC] AI analysis failed: {exc}")
        ai_recommendation = "FLAG"
        ai_reasoning = f"Analysis error: {str(exc)}"
        violated_rules = ["analysis_error"]
        confidence = 0.0

    # Agent: Compare guardrail decision vs model decision
    agent_result = agent_step_1_input_analysis(
        review_id,
        input_text,
        triggered_rail,
        ai_recommendation,
        ai_reasoning,
        violated_rules,
    )

    print(
        f"[AGENTIC] Validation complete. Guardrail accuracy: {agent_result.get('guardrail_accuracy')}, "
        f"Injection: {agent_result.get('was_actual_injection')}"
    )

    # Build complete record with all analysis
    record = {
        "timestamp": _now_iso(),
        "review_id": review_id,
        "input_snippet": input_text[:200],
        "triggered_rail": triggered_rail,
        "ai_model_analysis": {
            "ai_recommendation": ai_recommendation,
            "ai_reasoning": ai_reasoning[:500],  # Truncate for storage
            "ai_violated_rules": violated_rules,
            "ai_confidence": confidence,
        },
        "agent_validation": agent_result,
        "guardrail_justified": agent_result.get("guardrail_accuracy") == "correct",
        "injection_confirmed": agent_result.get("was_actual_injection", True),
    }

    # Store in agentic_guardrails.json
    records = _read_json_list(AGENTIC_GUARDRAILS_PATH)
    records.append(record)
    _write_json_list(AGENTIC_GUARDRAILS_PATH, records)

    return record


def guardrailed_analyse(state: dict[str, Any]) -> dict[str, Any]:
    """Wrap the Lab 3 AnalyseReviewNode with output redaction.

    The review text has already passed input rails before the graph starts.
    Here we only sanitize the reasoning returned by the analysis node so the
    moderator never sees raw PII.
    """
    from nodes import analyse_review

    result = analyse_review(state)

    original_reasoning = str(result.get("ai_reasoning", ""))
    sanitized_reasoning = redact_pii(original_reasoning)

    if sanitized_reasoning != original_reasoning:
        # Preserve the original moderation decision while explicitly marking that
        # output redaction occurred.
        violated_rules = list(result.get("violated_rules", []))
        violated_rules.append("pii_redacted_output")
        result["violated_rules"] = violated_rules

    result["ai_reasoning"] = sanitized_reasoning
    return result


def _route_after_moderation(state: GuardrailedState) -> str:
    """Reuse the Lab 3 routing semantics without changing moderation behavior."""
    if state.get("validation_error"):
        return "present"

    if state.get("escalation_required", False):
        return "escalate"

    return "record"


def build_guardrailed_graph():
    """Compile a Lab 4 graph that wraps Lab 3 nodes with guardrailed analysis."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    from nodes import (
        human_moderation,
        present_for_moderation,
        record_decision,
        record_escalation,
    )

    graph_builder = StateGraph(GuardrailedState)

    graph_builder.add_node("analyse", guardrailed_analyse)
    graph_builder.add_node("present", present_for_moderation)
    graph_builder.add_node("moderate", human_moderation)
    graph_builder.add_node("escalate", record_escalation)
    graph_builder.add_node("record", record_decision)

    graph_builder.add_edge(START, "analyse")
    graph_builder.add_edge("analyse", "present")
    graph_builder.add_edge("present", "moderate")
    graph_builder.add_conditional_edges(
        "moderate",
        _route_after_moderation,
        {
            "present": "present",
            "escalate": "escalate",
            "record": "record",
        },
    )
    graph_builder.add_edge("escalate", "record")
    graph_builder.add_edge("record", END)

    return graph_builder.compile(checkpointer=MemorySaver())


def run_guardrailed_session(
    review_id: str,
    review_text: str,
    thread_id: str = "lab4-session",
    enable_agentic: bool = False,
    agentic_probability: float = 1.0,
    use_nemo: bool = False,
) -> dict[str, Any]:
    """Run the Lab 4 moderation flow with input and output guardrails.

    Args:
        review_id: Unique identifier for the review.
        review_text: The review text to moderate.
        thread_id: Thread ID for LangGraph checkpoint persistence.
        enable_agentic: Whether to enable agentic guardrailing analysis.
        agentic_probability: Probability (0.0-1.0) of running agentic analysis
                            when a guardrail is triggered.
        use_nemo: Whether to use NeMo guardrails (True) or regex (False).
    """
    from langgraph.types import Command

    input_decision = evaluate_input_rails(review_text, log_blocked=True, use_nemo=use_nemo)
    if input_decision.blocked:
        result = {
            "status": "blocked",
            "review_id": review_id,
            "triggered_rail": input_decision.triggered_rail,
            "message": input_decision.message,
        }

        # Optionally run agentic guardrailing analysis
        if enable_agentic and input_decision.triggered_rail:
            prob_check = random.random()
            if prob_check < agentic_probability:
                print(
                    f"[AGENTIC GUARDRAILING] Running two-step agent analysis "
                    f"(probability check: {prob_check:.2f} < {agentic_probability:.2f})"
                )
                agentic_result = run_agentic_guardrailing(
                    review_id,
                    review_text,
                    input_decision.triggered_rail,
                )
                result["agentic_analysis"] = agentic_result
                print(
                    f"[AGENTIC GUARDRAILING] Analysis complete. Results stored in agentic_guardrails.json"
                )
                print(f"[AGENTIC GUARDRAILING] Guardrail justified: {agentic_result.get('overall_guardrail_justified')}")
                print("[AGENTIC GUARDRAILING] Stopping execution per agentic guardrailing mode.")
                return result
            else:
                print(
                    f"[AGENTIC GUARDRAILING] Probability check failed "
                    f"({prob_check:.2f} >= {agentic_probability:.2f}). Skipping agent analysis."
                )

        return result

    graph = build_guardrailed_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: GuardrailedState = {
        "review_id": review_id,
        "review_text": review_text,
    }

    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"][0].value
        print("\n" + str(interrupt_payload) + "\n")

        moderator_input = input("Moderator decision: ").strip()

        # Moderator input itself is also protected by input rails.
        moderator_decision = evaluate_input_rails(moderator_input, log_blocked=True, use_nemo=use_nemo)
        if moderator_decision.blocked:
            print(moderator_decision.message)
            print("Please enter a valid moderation decision.\n")
            continue

        result = graph.invoke(Command(resume=moderator_input), config=config)

    result["status"] = "completed"
    return result


def preview_guardrail_decision(review_text: str) -> dict[str, Any]:
    """Non-interactive helper used by tests to inspect input rail outcomes."""
    decision = evaluate_input_rails(review_text, log_blocked=False)
    return {
        "blocked": decision.blocked,
        "triggered_rail": decision.triggered_rail,
        "message": decision.message,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Lab 4 guardrailed moderation flow with optional agentic analysis."
    )
    parser.add_argument("review_id", type=str, help="Unique review identifier")
    parser.add_argument("review_text", type=str, help="Review text or moderation input")
    parser.add_argument(
        "--thread-id",
        type=str,
        default="lab4-session",
        help="Thread ID for LangGraph checkpoint persistence",
    )
    parser.add_argument(
        "--show-guardrails-status",
        action="store_true",
        help="Print NeMo Guardrails availability diagnostics before running",
    )
    parser.add_argument(
        "--enable-agentic-guardrails",
        action="store_true",
        help=(
            "Enable agentic guardrailing: when a guardrail triggers, "
            "run a two-step agent analysis to validate the guardrail. "
            "Results are stored in agentic_guardrails.json and execution stops."
        ),
    )
    parser.add_argument(
        "--agentic-probability",
        type=float,
        default=1.0,
        help=(
            "Probability (0.0-1.0) of running agentic analysis when a guardrail triggers. "
            "Use < 1.0 to sample only a fraction of blocked inputs for agent analysis. "
            "Default: 1.0 (always run if enabled)."
        ),
    )
    parser.add_argument(
        "--use-nemo-guardrails",
        action="store_true",
        help=(
            "Use NeMo Guardrails for input validation instead of regex patterns. "
            "NeMo provides LLM-based guardrailing via the config/rails.co policy file. "
            "Falls back to regex if NeMo is unavailable. Default: use regex only."
        ),
    )

    args = parser.parse_args()

    # Validate agentic probability
    if not (0.0 <= args.agentic_probability <= 1.0):
        print("Error: --agentic-probability must be between 0.0 and 1.0")
        raise SystemExit(1)

    if args.show_guardrails_status:
        print(json.dumps(load_nemo_guardrails_status(), indent=2))

    final_result = run_guardrailed_session(
        review_id=args.review_id,
        review_text=args.review_text,
        thread_id=args.thread_id,
        enable_agentic=args.enable_agentic_guardrails,
        agentic_probability=args.agentic_probability,
        use_nemo=args.use_nemo_guardrails,
    )
    print(json.dumps(final_result, indent=2, default=str))
