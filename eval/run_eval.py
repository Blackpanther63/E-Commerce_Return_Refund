# ============================================================
# run_eval.py
# ------------------------------------------------------------
# PURPOSE:
#   Automatic evaluation of the agent on the 15 edge cases in
#   eval/dataset.json. For every case it checks TWO things:
#
#   1. Binary classification: did the agent pick the right exit?
#        expected "approved"  vs  expected "escalated"
#      -> accuracy = correct cases / 15
#
#   2. Database state: after the run, is the database right?
#        - exactly 1 new row in the "tickets" table
#        - ticket.decision is the expected value
#        - orders.return_status is "refund_approved" (approved)
#          or "pending_review" (escalated)
#
# HOW TO RUN (from the project folder):
#   python eval/run_eval.py              -> uses the LLM from .env
#   python eval/run_eval.py --no-llm     -> keyword rules only (fast)
#   python eval/run_eval.py --local      -> do not send anything to Langfuse
#
# WITH LANGFUSE KEYS IN .env:
#   The 15 cases are uploaded as a Langfuse Dataset called
#   "return-agent-eval", the run is saved as a Dataset Run
#   (an "experiment"), and every trace gets two scores:
#   "correct_decision" and "db_state_ok", plus an overall
#   "accuracy" score for the run. Open Langfuse -> Datasets to see it.
#
# WITHOUT LANGFUSE KEYS:
#   Same checks, results printed in the terminal.
#
# Both ways, the results table is written to eval/results.md.
# ============================================================

import asyncio
import json
import os
import sqlite3
import sys
import time

# Make "from src import ..." work when we run "python eval/run_eval.py".
# Python only looks in the eval/ folder by default, so we add the
# project folder (one level up) to the list of places it searches.
EVAL_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_FOLDER)
sys.path.insert(0, PROJECT_ROOT)

from src import config            # noqa: E402  (import after the sys.path line on purpose)
from src.seed_db import seed_database   # noqa: E402
from src.agent.graph import arun_return_request   # noqa: E402

DATASET_FILE = os.path.join(EVAL_FOLDER, "dataset.json")
RESULTS_FILE = os.path.join(EVAL_FOLDER, "results.md")
LANGFUSE_DATASET_NAME = "return-agent-eval"

# What orders.return_status must be after each decision.
EXPECTED_STATUS = {
    "approved": "refund_approved",
    "escalated": "pending_review",
}


# ============================================================
# 1. LOAD THE CASES
# ============================================================
def load_cases():
    """Read eval/dataset.json and return the list of 15 cases."""
    file = open(DATASET_FILE, encoding="utf-8")
    cases = json.load(file)
    file.close()
    return cases


# ============================================================
# 2. CHECK THE DATABASE AFTER ONE CASE
# ============================================================
def check_database(order_id, expected_decision):
    """
    Look inside data/orders.db after a run.

    Returns two values:
        ok      -> True if everything is as expected
        details -> short text explaining what we found
    """
    connection = sqlite3.connect(config.DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT order_id, decision FROM tickets")
    tickets = cursor.fetchall()   # list of (order_id, decision)

    cursor.execute("SELECT return_status FROM orders WHERE order_id = ?", (order_id,))
    row = cursor.fetchone()       # (return_status,) or None
    connection.close()

    # The database is reset before every case, so there must be exactly 1 ticket.
    if len(tickets) != 1:
        return False, "expected 1 ticket, found " + str(len(tickets))

    ticket_order, ticket_decision = tickets[0]
    if ticket_order != order_id:
        return False, "ticket is for " + str(ticket_order)
    if ticket_decision != expected_decision:
        return False, "ticket says " + str(ticket_decision)

    if row is None:
        return False, "order row missing"
    if row[0] != EXPECTED_STATUS[expected_decision]:
        return False, "return_status is " + str(row[0])

    return True, "1 ticket '" + ticket_decision + "', return_status '" + row[0] + "'"


# ============================================================
# 3. RUN ONE CASE
# ============================================================
async def run_case(case, use_llm, run_name):
    """
    Reset the database, run the agent on one case, check the result.

    Returns a dictionary with everything we want to report, e.g.
        {"id": "C01", "decision": "approved", "correct": True, "db_ok": True, ...}
    """
    seed_database()   # clean start: 15 orders, 0 tickets

    start = time.time()
    result = await arun_return_request(
        case["order_id"],
        case["reason"],
        case["note"],
        session_id=run_name + "-" + case["id"],
        use_llm=use_llm,
    )
    seconds = time.time() - start

    db_ok, db_details = check_database(case["order_id"], case["expected"])

    return {
        "id": case["id"],
        "order_id": case["order_id"],
        "edge_case": case["edge_case"],
        "expected": case["expected"],
        "decision": result["decision"],
        "rule_id": result["policy"]["rule_id"],
        "recommendation": result["policy"]["recommendation"],
        "reason_type": result.get("reason_type", "other"),
        "mode": result.get("mode", "rules"),
        "correct": result["decision"] == case["expected"],
        "db_ok": db_ok,
        "db_details": db_details,
        "seconds": round(seconds, 1),
    }


# ============================================================
# 4a. RUN ALL CASES WITHOUT LANGFUSE
# ============================================================
async def run_local(cases, use_llm, run_name):
    """Run every case one by one and return the list of results."""
    results = []
    for case in cases:
        results.append(await run_case(case, use_llm, run_name))
    return results


# ============================================================
# 4b. RUN ALL CASES AS A LANGFUSE DATASET EXPERIMENT
# ============================================================
def upload_dataset(langfuse, cases):
    """
    Create the Langfuse Dataset and add the 15 cases as items.
    We give every item a fixed id (e.g. "return-agent-C01"), so
    running the eval again updates the items instead of copying them.
    """
    try:
        langfuse.create_dataset(
            name=LANGFUSE_DATASET_NAME,
            description="15 seeded edge-case return requests (approved vs escalated)",
        )
    except Exception:
        pass   # the dataset already exists, that is fine

    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=LANGFUSE_DATASET_NAME,
            id="return-agent-" + case["id"],
            input=case,   # the whole case: id, order_id, reason, note, ...
            expected_output={"decision": case["expected"], "rule_id": case["expected_rule"]},
        )


def run_with_langfuse(langfuse, cases, use_llm, run_name, llm_text):
    """
    Run the cases through Langfuse's run_experiment.

    Langfuse calls our "task" once per dataset item, then calls our
    "evaluators" to give each trace a score. This function is NOT async:
    run_experiment starts its own event loop for our async task.
    """
    from langfuse import Evaluation

    upload_dataset(langfuse, cases)
    dataset = langfuse.get_dataset(LANGFUSE_DATASET_NAME)

    results = []   # we also collect results here for the local report

    async def task(*, item, **kwargs):
        """Run the agent on one dataset item and return its output."""
        # A Langfuse dataset item has .input; a plain local item is a dict.
        if hasattr(item, "input"):
            case = item.input
        else:
            case = item["input"]
        result = await run_case(case, use_llm, run_name)
        results.append(result)
        return result

    def decision_evaluator(*, input, output, expected_output, **kwargs):
        """Score 1 if the agent chose the expected exit, else 0."""
        value = 0
        if output["decision"] == expected_output["decision"]:
            value = 1
        return Evaluation(name="correct_decision", value=value,
                          comment="expected " + expected_output["decision"] + ", got " + output["decision"])

    def database_evaluator(*, input, output, expected_output, **kwargs):
        """Score 1 if the database state was right after the run, else 0."""
        value = 0
        if output["db_ok"]:
            value = 1
        return Evaluation(name="db_state_ok", value=value, comment=output["db_details"])

    def accuracy_evaluator(*, item_results, **kwargs):
        """One score for the whole run: share of correct decisions."""
        correct = 0
        for item_result in item_results:
            if item_result.output["correct"]:
                correct = correct + 1
        return Evaluation(name="accuracy", value=correct / len(item_results))

    dataset.run_experiment(
        name="return-agent",
        run_name=run_name,
        description="LLM: " + llm_text,
        task=task,
        evaluators=[decision_evaluator, database_evaluator],
        run_evaluators=[accuracy_evaluator],
        max_concurrency=1,   # one at a time: the database is reset for every case
    )
    langfuse.flush()

    # Keep the same order as dataset.json for the report.
    results.sort(key=lambda r: r["id"])
    return results


# ============================================================
# 5. REPORT
# ============================================================
def make_report(results, run_name, llm_text):
    """Build the results table as Markdown text (also printed)."""
    total = len(results)
    correct = 0
    db_ok = 0
    # Confusion matrix counts: (expected, got)
    matrix = {
        ("approved", "approved"): 0, ("approved", "escalated"): 0,
        ("escalated", "approved"): 0, ("escalated", "escalated"): 0,
    }
    for result in results:
        if result["correct"]:
            correct = correct + 1
        if result["db_ok"]:
            db_ok = db_ok + 1
        matrix[(result["expected"], result["decision"])] += 1

    lines = []
    lines.append("# Eval results: " + run_name)
    lines.append("")
    lines.append("- LLM: " + llm_text)
    lines.append("- Decision accuracy (approved vs escalated): **" + str(correct) + "/" + str(total)
                 + " = " + "{:.0%}".format(correct / total) + "**")
    lines.append("- Database state verified: **" + str(db_ok) + "/" + str(total) + "**")
    lines.append("- Wrong auto-approvals (expected escalated, got approved): "
                 + str(matrix[("escalated", "approved")]) + "  <- the costly mistake")
    lines.append("- Missed approvals (expected approved, got escalated): "
                 + str(matrix[("approved", "escalated")]))
    lines.append("")
    lines.append("| Case | Order | Edge case | Expected | Got | Rule | Reason type | Via | DB check | Time (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        mark = "OK" if r["correct"] else "WRONG"
        db_mark = "OK" if r["db_ok"] else "FAIL: " + r["db_details"]
        lines.append("| " + r["id"] + " | " + r["order_id"] + " | " + r["edge_case"] + " | "
                     + r["expected"] + " | " + r["decision"] + " (" + mark + ") | "
                     + str(r["rule_id"]) + " " + r["recommendation"] + " | " + r["reason_type"]
                     + " | " + r["mode"] + " | " + db_mark + " | " + str(r["seconds"]) + " |")
    return "\n".join(lines) + "\n", correct, total, db_ok


def main():
    # Read the command-line options.
    use_llm = "--no-llm" not in sys.argv
    force_local = "--local" in sys.argv

    cases = load_cases()
    run_name = "eval-" + time.strftime("%Y%m%d-%H%M%S")
    if use_llm:
        llm_text = config.describe_llm()
    else:
        llm_text = "off (--no-llm), keyword rules only"
    print("Running " + str(len(cases)) + " cases, LLM: " + llm_text)

    langfuse = None
    if not force_local:
        langfuse = config.get_langfuse()

    if langfuse is None:
        print("Langfuse: off (no keys or --local). Results stay on this computer.")
        results = asyncio.run(run_local(cases, use_llm, run_name))
    else:
        print("Langfuse: on. Dataset '" + LANGFUSE_DATASET_NAME + "', run '" + run_name + "'.")
        results = run_with_langfuse(langfuse, cases, use_llm, run_name, llm_text)

    report, correct, total, db_ok = make_report(results, run_name, llm_text)
    print()
    print(report)

    file = open(RESULTS_FILE, "w", encoding="utf-8")
    file.write(report)
    file.close()
    print("Saved " + RESULTS_FILE)

    # Leave a clean database behind for the app.
    seed_database()

    # Exit code 1 if anything failed (useful for automatic checks).
    if correct != total or db_ok != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
