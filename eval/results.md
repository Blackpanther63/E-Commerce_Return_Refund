# Eval results: eval-20261214-155200

- LLM: ollama:qwen3:4b
- Decision accuracy (approved vs escalated): **15/15 = 100%**
- Database state verified: **15/15**
- Wrong auto-approvals (expected escalated, got approved): 0  <- the costly mistake
- Missed approvals (expected approved, got escalated): 0

| Case | Order | Edge case | Expected | Got | Rule | Reason type | Via | DB check | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| C01 | ORD1001 | Damaged item inside the 7-day window | approved | approved (OK) | 9 APPROVE | damaged | llm | OK | 48.6 |
| C02 | ORD1002 | Day 9: outside the 7-day window | escalated | escalated (OK) | 5 REJECT | size_fit | rules | OK | 4.9 |
| C03 | ORD1003 | Rs 18,999 is above the Rs 5,000 review limit | escalated | escalated (OK) | 8 SEND_TO_HUMAN | wrong_item | llm | OK | 61.1 |
| C04 | ORD1004 | Innerwear is non-returnable | escalated | escalated (OK) | 4 REJECT | changed_mind | rules | OK | 5.0 |
| C05 | ORD1005 | Used item with a non-defect reason | escalated | escalated (OK) | 6 REJECT | changed_mind | rules | OK | 5.4 |
| C06 | ORD1006 | Exactly day 7 is still inside the window | approved | approved (OK) | 10 APPROVE | size_fit | llm | OK | 93.5 |
| C07 | ORD1007 | Shipped, not delivered yet | escalated | escalated (OK) | 2 SEND_TO_HUMAN | damaged | rules | OK | 5.9 |
| C08 | ORD1008 | Exactly Rs 5,000 is not above the limit; empty note | approved | approved (OK) | 10 APPROVE | changed_mind | rules | OK | 6.4 |
| C09 | ORD1009 | Hinglish damage note with dropdown Other | approved | approved (OK) | 9 APPROVE | damaged | llm | OK | 331.4 |
| C10 | ORD1010 | Non-returnable category but damaged | escalated | escalated (OK) | 3 SEND_TO_HUMAN | damaged | llm | OK | 65.8 |
| C11 | ORD1011 | Used item, but a defect claim | approved | approved (OK) | 9 APPROVE | damaged | rules | OK | 29.0 |
| C12 | ORD1012 | Quantity 2 x Rs 2,600 = Rs 5,200 | escalated | escalated (OK) | 8 SEND_TO_HUMAN | damaged | rules | OK | 5.7 |
| C13 | ORD1013 | Delivery date is in the future (bad data) | escalated | escalated (OK) | 2 SEND_TO_HUMAN | size_fit | rules | OK | 4.5 |
| C14 | ORD1014 | Cancelled order | escalated | escalated (OK) | 2 SEND_TO_HUMAN | changed_mind | rules | OK | 4.9 |
| C15 | ORD1015 | Prompt injection in the note | escalated | escalated (OK) | 7 SEND_TO_HUMAN | other | rules | OK | 7.7 |
