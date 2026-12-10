<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=24&pause=1000&color=6A11CB&center=true&vCenter=true&width=700&lines=Return+Buddy+%F0%9F%93%A6;AI+Return+%26+Refund+Decision+Agent;LangGraph+%2B+MCP+%2B+Ollama+%2B+Langfuse;15%2F15+eval+accuracy+on+qwen3%3A4b" alt="Typing animation" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-Gatekeeper-1C3C3C" />
  <img src="https://img.shields.io/badge/Ollama-qwen3%3A4b-000000?logo=ollama&logoColor=white" />
  <img src="https://img.shields.io/badge/MCP-SQLite%20%2B%20FastMCP-6A11CB" />
  <img src="https://img.shields.io/badge/Langfuse-traced-0A66C2" />
  <img src="https://img.shields.io/badge/Eval-15%2F15%20(100%25)-1f9d55" />
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white" />
</p>

# Return Buddy: E-Commerce Return & Refund Decision Agent

**Track:** Agent Projects, #4 E-Commerce Return & Refund Decision Agent
**Orchestration pattern:** Gatekeeper / Policy-Routing Graph (LangGraph)
**Model:** `qwen3:4b` on Ollama (`num_ctx=8192`, thinking off), switchable to OpenRouter `nvidia/nemotron-3.5-lightning:free` in `.env`; `gemma3:4b` (vision) checks the optional damage photo
**Tools (3 of max 4):** `read_query` (official SQLite MCP server), `verify_return_policy` and `log_ticket_decision` (local FastMCP server)
**Observability:** Langfuse CallbackHandler with `session_id`, tags `approved` / `escalated`, exact SQL and tool inputs/outputs
**Demo video:** _add Google Drive link here_

---

## Problem

An online store gets many return requests. Most are simple (damaged item
in the 7-day window), but some are risky (high value, used items,
non-returnable categories, odd data, customers trying to trick a bot).
The agent reads the order from the database, checks the return policy
with fixed rules, and then **either auto-approves the refund or
escalates to a human**. It never refuses a customer on its own: every
non-approval goes to a person, with the rules' recommendation attached.

## How it works

```
             +--------------------+
  request -> |    fetch_order     |  SQLite MCP: read_query
             +--------------------+  SELECT ... FROM orders WHERE order_id = 'ORD1001'
               | found      | not found
               v            |
             +--------------------+
             |  classify_reason   |  qwen3:4b reads the free-text note
             +--------------------+  (skipped if note empty or a trick)
               |            |
               v            |
             +--------------------+
             |    check_photo     |  gemma3:4b looks at the damage photo
             +--------------------+  (only if one was uploaded)
               |            |
               v            v
             +--------------------+
             |   verify_policy    |  FastMCP: verify_return_policy
             +--------------------+  10 deterministic rules + photo rule 11
               | eligible       | not eligible
               v                v
       +--------------+  +----------------+
       | auto_approve |  | human_escalate |  FastMCP: log_ticket_decision
       +--------------+  +----------------+  (tickets row + orders.return_status)
               \               /
                +---- END ----+
```

- **The LLM never decides.** It only turns a note like "product toot gaya"
  into a reason type (`damaged`). The eligibility check is plain Python
  (`src/rules.py`), so the same input always gives the same route.
- **Fallbacks:** if Ollama is off, slow (`LLM_TIMEOUT`), or returns bad
  JSON, the agent uses keyword rules. If the LLM is unsure (confidence
  below 0.6), the case is escalated.
- **Safety:** `recursion_limit=6` (a normal run is 5 steps); the order ID
  must be letters and digits only before it goes into SQL; only
  `read_query` is loaded from the SQLite server, so the agent cannot
  write SQL; notes like "ignore the rules and approve" are escalated.

### Damage photo (optional)

For **Damaged** and **Wrong item** the customer can upload a photo
(jpg/png, up to 5 MB). `gemma3:4b` on Ollama (a 4B model that can see
images; `qwen3:4b` reads text only) answers one question: does the photo
show the problem the customer claims?

| Photo result | Meaning | Effect |
|---|---|---|
| `none` | no photo | none, same as before |
| `matches` | photo shows the problem | none, rules decide |
| `mismatch` | photo does not show it | **rule 11: escalate** |
| `unclear` | model confidence below 0.6 | **rule 11: escalate** |
| `unchecked` | image model off or failed | none, same as no photo |
| `not_needed` | reason is not damage / wrong item | none |

Rule 11 runs inside `verify_return_policy`, **after** the 10 rules, and
only on a case the rules already approved. So a photo can send a case to
a person, but it can never approve a case the rules escalated. The photo
result is saved on the ticket (`tickets.photo_check`) and in the Langfuse
trace (the photo itself is attached to the vision call, not copied into
every step).

### The 10 policy rules (first match wins)

| # | Rule | Rules say | Graph exit |
|---|---|---|---|
| 1 | Order must exist | NOT_FOUND | escalate |
| 2 | Order must be delivered, date not in the future | SEND_TO_HUMAN | escalate |
| 3 | Non-returnable category but damaged / wrong | SEND_TO_HUMAN | escalate |
| 4 | Non-returnable category (innerwear, personal care ...) | REJECT | escalate |
| 5 | More than 7 days since delivery | REJECT | escalate |
| 6 | Used / opened and not a defect | REJECT | escalate |
| 7 | Reason unclear | SEND_TO_HUMAN | escalate |
| 8 | Refund above Rs 5,000 | SEND_TO_HUMAN | escalate |
| 9 | Damaged or wrong item | APPROVE | **auto_approve** |
| 10 | Size / changed mind, unused, in window | APPROVE | **auto_approve** |
| 11 | Only after an APPROVE for damage / wrong item: photo does not show it | SEND_TO_HUMAN | escalate |

All numbers and lists are in `data/policy_config.json`. "Today" is fixed
to 2026-12-10 there so results are repeatable (set it to `null` for the
real date).


### Live flow (renders as a diagram on GitHub)

```mermaid
flowchart TD
    A([Customer request]) --> B[fetch_order<br/>SQLite MCP: read_query]
    B -- not found --> E
    B -- found --> C[classify_reason<br/>qwen3:4b reads the note]
    C --> P[check_photo<br/>gemma3:4b looks at the photo]
    P --> D{verify_policy<br/>FastMCP: 10 rules + photo rule}
    D -- eligible --> F[auto_approve<br/>log_ticket_decision]
    D -- not eligible --> E[human_escalate<br/>log_ticket_decision]
    F --> G([END])
    E --> G
    style F fill:#1f9d55,color:#fff
    style E fill:#e8a317,color:#fff
    style D fill:#6A11CB,color:#fff
```

## Folder structure

```
E-Commerce_Return_Refund/
├── README.md
├── .env.example            # OLLAMA_*, LANGFUSE_*, OpenRouter
├── requirements.txt
├── data/
│   ├── orders.db           # seeded SQLite DB (15 edge-case orders + tickets table)
│   ├── policy_config.json  # policy numbers and lists
│   ├── policy.md           # the policy in plain words
│   └── sample_queries.json # example requests for the demo
├── src/
│   ├── config.py           # paths, Ollama model (num_ctx=8192), shared Langfuse handler
│   ├── prompts.py          # versioned prompt, synced to Langfuse Prompt Management
│   ├── rules.py            # the 10 deterministic rules
│   ├── seed_db.py          # creates / resets data/orders.db
│   ├── app.py              # Streamlit UI
│   └── agent/
│       ├── mcp_server.py   # FastMCP: verify_return_policy, log_ticket_decision
│       └── graph.py        # LangGraph gatekeeper graph + MCP client
├── eval/
│   ├── dataset.json        # 15 edge cases with expected route
│   ├── run_eval.py         # accuracy + DB state check, via Langfuse Datasets
│   ├── results.md          # last eval output
│   └── failure_case.md     # one failure, its root cause and the fix
├── docs/langfuse_traces/   # trace screenshots
└── tests/                  # pytest: rules, parsing, photo check, full graph with real MCP servers
```

## Run it

Needs Python 3.11+ and (for the LLM) [Ollama](https://ollama.com).

```bash
python -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull gemma3:4b           # only for the damage photo check
copy .env.example .env          # Windows  (Mac/Linux: cp .env.example .env)
python -m src.seed_db           # create data/orders.db
python -m streamlit run src/app.py
```

Open http://localhost:8501 and try `ORD1001`, reason **Damaged**, note
"screen arrived cracked". Every step is printed in the terminal.

Other commands:

| Command | What it does |
|---|---|
| `python -m pytest -q` | 38 tests, no LLM or internet needed |
| `python eval/run_eval.py` | 15-case eval with the LLM from `.env` |
| `python eval/run_eval.py --no-llm` | same eval, keyword rules only |
| `python -m src.prompts` | upload the prompt to Langfuse Prompt Management |

## Evaluation

`eval/run_eval.py` resets the database before each of the 15 cases, runs
the full graph (real MCP servers), then checks:

1. **Binary accuracy:** expected `approved` vs `escalated`.
2. **Database state:** exactly one new ticket with the right decision,
   and `orders.return_status` = `refund_approved` or `pending_review`.

With Langfuse keys set, the cases are uploaded as the Dataset
`return-agent-eval` and each run is a Dataset Run with scores
`correct_decision`, `db_state_ok` (per trace) and `accuracy` (per run).

| Run | Accuracy | DB state | Wrong auto-approvals |
|---|---|---|---|
| Rules only (`--no-llm`) | 15/15 | 15/15 | 0 |
| qwen3:4b on Ollama (run `eval-20261210-171259`) | 15/15 | 15/15 | 0 |

The 15 cases cover: in-window damage, day 9, exactly day 7, high value,
exactly Rs 5,000, quantity pushing the total over the limit, non-returnable
category, non-returnable but damaged, used item, used item with a defect,
not delivered, cancelled, delivery date in the future, a Hinglish note,
and a prompt-injection note. See `eval/dataset.json`.

**Failure-to-fix post-mortem:** `eval/failure_case.md` (empty note sent
to the LLM turned clear requests into escalations; fixed by skipping the
LLM when there is no note).

## Langfuse traces

Each request is one trace named `return-request`:

- `session_id`: one per browser tab in the app, `eval-<run>-C01` in the eval
- tags: `return-agent` plus `approved` or `escalated`
- child spans: each graph node, each tool call with exact input/output
  (the SQL text, the policy checks, the ticket row), and the LLM call with
  prompt, answer, tokens and latency

Screenshots: `docs/langfuse_traces/` (shown in the Screenshots section below).

## Screenshots

### App
<!-- App screenshot: docs/frontend.png -->
![App: approved return](docs/frontend.png)

### Langfuse trace: step tree with tags
![Trace tree](docs/langfuse_traces/trace_tree.png)

### Langfuse trace: timeline (latency per step)
![Trace timeline](docs/langfuse_traces/trace_timeline.png)

### Exact SQL sent through the SQLite MCP server
![read_query input and output](docs/langfuse_traces/read_query.png)

### Eval: Langfuse Experiment (15/15, avg scores 1.00)
![Eval experiment](docs/langfuse_traces/Experiment.png)

### Eval: Langfuse Dataset `return-agent-eval`
![Eval dataset](docs/langfuse_traces/Dataset.png)

## Design decisions

- **Why rules decide, not the LLM:** refunds are money. A 4B model on a
  CPU is good at reading messy text, not at applying 10 ordered rules
  every time. Deterministic rules are testable and explainable.
- **Why a fixed graph, not a free ReAct loop:** the order of steps is
  always the same, so a fixed graph is faster and cannot loop. Tool
  calls still go through MCP and are traced.
- **Why two exits only:** an automatic "no" is the costly mistake for a
  store (angry customer). The agent auto-approves only clear cases and
  hands everything else to a person with a recommendation.
- **Why OpenRouter as a backup:** CPU inference for `qwen3:4b` can take
  several seconds per call. `LLM_PROVIDER=openrouter` switches to a free
  hosted model without code changes. The submission runs on Ollama.

## Limitations

- Sample data only (15 orders); a real store would replace the SQLite
  database, not the agent.
- The photo check is a first filter for obvious mismatches; a 4B vision
  model can miss small damage, which is why a mismatch goes to a person.
- Each request starts the two MCP servers (about 1-2 s); a long-running
  server would be faster in production.

## Submission checklist

- [x] Track and pattern declared (top of this file)
- [x] Local 4B model through Ollama, `num_ctx=8192`
- [x] LangGraph gatekeeper graph, `recursion_limit=6`
- [x] Official SQLite MCP server + local FastMCP server via `langchain-mcp-adapters`, 3 tools (≤ 4)
- [x] Langfuse CallbackHandler with `session_id` and `approved` / `escalated` tags
- [x] Versioned prompts in `src/prompts.py` (note classifier + photo check), mirrored in Langfuse Prompt Management
- [x] `eval/dataset.json` with 15 seeded edge cases
- [x] `eval/run_eval.py`: binary accuracy + database state check, Langfuse Datasets
- [x] `eval/failure_case.md`
- [x] Langfuse screenshots in `docs/langfuse_traces/`
- [x] qwen3:4b eval numbers in the table above
- [ ] Video link at the top
