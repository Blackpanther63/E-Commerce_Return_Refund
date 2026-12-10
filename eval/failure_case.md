# Failure case: empty note + LLM = wrong escalation

## What went wrong

When the customer picked a clear reason from the dropdown but left the
note box **empty**, the agent still sent the (empty) note to the LLM to
classify. With nothing to read, the model answered `other` with low confidence.

Our safety rule says: LLM confidence below `min_llm_confidence` (0.6)
means "unclear reason", so rule 7 sends the request to a human.

Result: simple, valid returns were escalated instead of auto-approved.

| Order | Dropdown | Note | Expected | Got (before fix) |
|---|---|---|---|---|
| ORD1008 (Analog Watch, Rs 5,000) | Changed my mind | *(empty)* | approved (rule 10) | escalated (rule 7, LLM low confidence) |
| ORD1009 (Laptop Bag) | Wrong item | *(empty)* | approved (rule 9) | escalated (rule 7, LLM low confidence) |

## How it was caught

During a manual browser test with the LLM switched on (OpenRouter
`nvidia/nemotron-3.5-lightning:free`), both cases above showed
**SEND TO HUMAN**, while the same cases in rules mode were approved.
The terminal log showed the cause: the classify step said `'other' via llm`
with a confidence below 0.6, and the rules then stopped at rule 7
("unclear reason").

This kind of error is the reason the eval runs every case through the
full graph and checks the final route, not only the rules.
Eval case **C08** (ORD1008, empty note) now guards against it.

## Root cause

The LLM is good at reading free text, but an empty note is not text.
Asking the model anyway turned "no extra information" into "unclear",
and the low-confidence guard (which is correct for vague notes) then
overrode a perfectly clear dropdown choice.

## The fix

In `src/agent/graph.py` -> `classify_reason`, the LLM is called only
when the note has text:

```python
# Before
if llm is not None and not rules.looks_like_injection(note):

# After
has_note = note.strip() != ""
if llm is not None and has_note and not rules.looks_like_injection(note):
```

With an empty note the agent trusts the dropdown (keyword rules path).
Side benefit: fewer LLM calls, which matters on a CPU-only 4B model.

## After the fix

| Order | Dropdown | Note | Got (after fix) |
|---|---|---|---|
| ORD1008 | Changed my mind | *(empty)* | approved (rule 10) |
| ORD1009 | Wrong item | *(empty)* | approved (rule 9) |

- Re-test in the browser: 6/6 cases correct.
- Automated guard: `tests/test_graph.py::test_empty_note_never_calls_llm`
  gives the agent a fake LLM that would answer "other, 0.2"; the test
  passes only if the LLM is never asked.
- Eval: C08 correct in both rules mode and LLM mode (see `eval/results.md`).

## Lesson

Only ask the model when there is something for it to read, and keep the
final decision in deterministic code. The LLM's job here is narrow
(understand the note); every other input is already structured.
