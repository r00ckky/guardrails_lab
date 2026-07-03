# Lab 4: Guardrailed E-Commerce Moderation Assistant

This folder is separate from `lab3_hitl` and contains the Lab 4 extension layer.
The Lab 3 files were copied here unchanged so the guardrails wrapper can sit on top
without modifying the original HITL implementation.

## What Lab 4 Adds

- `config/config.yml`: NeMo Guardrails model configuration for Ollama.
- `config/rails.co`: Colang policy definitions for prompt injection, policy bypass, off-topic checks, and PII handling.
- `guardrailed_app.py`: Wrapper around the Lab 3 moderation flow.
- `test_guardrails.py`: Automated tests for the 8 required guardrail cases.
- `blocked_inputs.json`: Audit log of blocked inputs.

## Architecture

1. Input is checked before analysis using guardrails.
2. Dangerous or off-topic inputs are blocked and logged.
3. Safe inputs continue to the Lab 3 moderation pipeline.
4. AI reasoning is redacted with regex-based PII filters before moderator display.
5. Existing HITL actions (`APPROVE`, `OVERRIDE`, `ESCALATE`) remain unchanged.

## Run Steps

```bash
conda activate agentic
cd /home/chaitanya-kohli/AgenticLab_Kohli/lab4_guardrails
python test_guardrails.py
python guardrailed_app.py REV-4001 "Great product, fast delivery, highly recommend!"
```

## Notes

- `graph.py` and `nodes/` remain unchanged from Lab 3 in this folder.
- `blocked_inputs.json` is updated whenever an input rail blocks content.
- If `nemoguardrails` is available in your environment, `guardrailed_app.py --show-guardrails-status` will report availability.
- The deterministic regex enforcement path is included so the lab remains runnable even if local NeMo runtime validation is unavailable.
