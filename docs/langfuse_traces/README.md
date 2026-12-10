# Langfuse trace proof

Put your screenshots (or exported trace JSON) in this folder.

Suggested set for the submission:

| File | What it shows |
|---|---|
| `01_trace_approved.png` | One trace tagged `approved`: graph steps, the `read_query` tool with the exact SQL, `verify_return_policy` input/output, `log_ticket_decision` |
| `02_trace_escalated.png` | One trace tagged `escalated` (for example ORD1002, window over) |
| `03_llm_generation.png` | The qwen3:4b classify call: prompt, JSON answer, tokens, latency |
| `04_sessions.png` | Sessions view: several requests grouped under one `session_id` |
| `05_dataset_run.png` | Datasets -> return-agent-eval -> the run with `correct_decision`, `db_state_ok` and `accuracy` scores |
| `06_prompt_management.png` | Prompts -> return-reason-classifier with its versions |

Tip: in the Langfuse Traces list, filter by tag `approved` or `escalated`.
