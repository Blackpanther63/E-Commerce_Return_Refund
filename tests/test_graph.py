# ============================================================
# test_graph.py
# ------------------------------------------------------------
# End-to-end tests of the LangGraph agent with the REAL MCP servers
# (SQLite MCP + our FastMCP server) and the real SQLite database.
# The LLM is either off (rules mode) or a FAKE model that returns
# fixed answers, so no Ollama and no internet are needed.
#
# Run:  python -m pytest -q
# Each graph run starts 2 small server programs, so this file takes
# about 30-60 seconds.
# ============================================================

import json
import os
import sqlite3

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import config
from src.agent import graph
from src.seed_db import seed_database

EVAL_FILE = os.path.join(config.PROJECT_ROOT, "eval", "dataset.json")
CASES = json.load(open(EVAL_FILE, encoding="utf-8"))


def count_tickets():
    """How many rows are in the tickets table right now."""
    connection = sqlite3.connect(config.DB_PATH)
    count = connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    connection.close()
    return count


@pytest.fixture(autouse=True)
def clean_database():
    """Before every test: fresh database. After the test: fresh again."""
    seed_database()
    yield
    seed_database()


# One test per eval case. "ids" gives each test a readable name (C01, C02 ...).
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_eval_case_in_rules_mode(case):
    result = graph.run_return_request(case["order_id"], case["reason"], case["note"], use_llm=False)
    assert result["decision"] == case["expected"]
    assert result["policy"]["rule_id"] == case["expected_rule"]
    assert count_tickets() == 1


def test_unknown_order_is_escalated():
    result = graph.run_return_request("ORD9999", "Damaged", "", use_llm=False)
    assert result["decision"] == "escalated"
    assert result["policy"]["recommendation"] == "NOT_FOUND"
    assert result["ticket"]["return_status"] == "no_order"


def test_sql_injection_order_id_is_not_sent_to_sqlite():
    result = graph.run_return_request("ORD1' OR '1'='1", "Damaged", "", use_llm=False)
    assert result["sql"] == ""                 # no SQL was sent
    assert result["decision"] == "escalated"


def use_fake_llm(answers):
    """Replace the real LLM with a fake one that returns these answers in order."""
    graph._llm = FakeListChatModel(responses=answers)
    graph._llm_ready = True


def reset_llm():
    graph._llm = None
    graph._llm_ready = False


def test_llm_understands_note_without_keywords():
    # "zipper came off" has no damage keyword; only the (fake) LLM knows it.
    use_fake_llm(['{"reason_type": "damaged", "confidence": 0.9}'])
    try:
        result = graph.run_return_request("ORD1009", "Other", "the zipper came off on day one")
    finally:
        reset_llm()
    assert result["mode"] == "llm"
    assert result["decision"] == "approved"


def test_low_llm_confidence_is_escalated():
    use_fake_llm(['{"reason_type": "damaged", "confidence": 0.3}'])
    try:
        result = graph.run_return_request("ORD1009", "Other", "hmm something with the zip")
    finally:
        reset_llm()
    assert result["reason_type"] == "other"
    assert result["decision"] == "escalated"


def test_broken_llm_answer_falls_back_to_rules():
    use_fake_llm(["sorry, I cannot answer in JSON"])
    try:
        result = graph.run_return_request("ORD1001", "Damaged", "screen cracked")
    finally:
        reset_llm()
    assert result["mode"] == "rules"
    assert result["decision"] == "approved"


def test_empty_note_never_calls_llm():
    # If the LLM were called, this fake answer would make it "other" -> escalated.
    use_fake_llm(['{"reason_type": "other", "confidence": 0.2}'])
    try:
        result = graph.run_return_request("ORD1008", "Changed my mind", "")
    finally:
        reset_llm()
    assert result["mode"] == "rules"
    assert result["decision"] == "approved"
