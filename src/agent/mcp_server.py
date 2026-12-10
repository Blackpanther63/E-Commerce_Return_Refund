# ============================================================
# mcp_server.py
# ------------------------------------------------------------
# PURPOSE:
#   Our OWN small MCP server, built with FastMCP. It gives the agent
#   exactly two tools:
#
#     verify_return_policy -> runs the 10 fixed policy rules (rules.py)
#                             on one order and says "eligible" or not,
#                             plus extra rule 11 for the damage photo
#     log_ticket_decision  -> saves the final decision as a ticket in
#                             the SQLite database and updates the order
#
# WHAT IS MCP? (simple version)
#   MCP = Model Context Protocol. It is a standard way for an AI app to
#   talk to "tool servers". A tool server is a separate small program.
#   The agent starts it, asks "which tools do you have?", and then
#   calls the tools by name with arguments, like calling a function
#   in another program.
#
#   In this project the agent uses TWO MCP servers:
#     1. The official SQLite MCP server (mcp-server-sqlite) -> we use
#        only its "read_query" tool, to read the order with SQL.
#     2. THIS server -> verify_return_policy and log_ticket_decision.
#   Total = 3 tools (the assignment allows at most 4).
#
# HOW IT IS STARTED:
#   You do NOT start it by hand. graph.py starts it automatically with
#       python -m src.agent.mcp_server
#   and talks to it through "stdio" (the program's normal input/output).
#
# WHY ARE THERE TYPE HINTS HERE (order_json: str ...)?
#   In the rest of the project we avoid type hints to keep it simple.
#   Here they are REQUIRED: FastMCP reads them to tell the agent the
#   exact type of each argument ("narrowly typed tools" in the
#   assignment). Wrong types are refused before our code even runs.
#
# IMPORTANT: never use print() in this file. stdout is the channel
#   MCP uses to talk, and a print would break the conversation.
# ============================================================

import json      # tools receive and return JSON text
import os        # to set a FastMCP setting before it is imported
import sqlite3   # to write tickets into data/orders.db
from datetime import date

# Show only warnings and errors from FastMCP, so the terminal stays
# readable (otherwise it prints "Starting MCP server" every request).
# This must be set BEFORE "from fastmcp import FastMCP".
os.environ["FASTMCP_LOG_LEVEL"] = "WARNING"

from fastmcp import FastMCP

from src import config, rules

# Create the server and give it a name (shown in logs and traces).
mcp = FastMCP("return-policy-server")

# The only two values the "decision" argument may have.
ALLOWED_DECISIONS = ["approved", "escalated"]


# ============================================================
# TOOL 1: verify_return_policy
# ============================================================
@mcp.tool
def verify_return_policy(order_json: str, reason_type: str, request_date: str,
                         photo_check: str = "none") -> dict:
    """
    Check one order against the return policy (10 fixed rules).

    Args:
        order_json:   the order row as JSON text (from the SQLite read_query
                      tool), or "null" if the order was not found
        reason_type:  one of damaged, wrong_item, size_fit, changed_mind, other
        request_date: the date treated as today, e.g. "2026-12-10"
        photo_check:  result of the damage photo check (graph.py, check_photo):
                      none, not_needed, unchecked, matches, mismatch or unclear

    Returns a dictionary, for example:
        {"eligible": true, "recommendation": "APPROVE", "rule_id": 9,
         "reason": "Damaged item reported within 7 days. Return approved.",
         "checks": [...]}

    eligible is True ONLY when the rules say APPROVE. Then the graph goes
    to auto_approve. Anything else goes to human_escalate.
    """
    # Turn the JSON text back into a Python dictionary (or None).
    order = json.loads(order_json)

    # A wrong reason type is treated as "other" (unclear -> human).
    if reason_type not in rules.REASON_TYPES:
        reason_type = "other"

    policy = config.load_policy()
    today = date.fromisoformat(request_date)

    # This is where the real decision is made. No AI involved.
    result = rules.check_rules(order, reason_type, policy, today)

    # ---------------- Extra rule 11: the damage photo ----------------
    # The photo can only make the agent MORE careful, never less:
    #   - It is checked only when the rules already said APPROVE for a
    #     damaged / wrong item claim.
    #   - If the image model says the photo does NOT show the problem
    #     ("mismatch") or cannot tell ("unclear"), a person checks it.
    #   - No photo, or a photo we could not check, changes nothing.
    is_defect = reason_type in policy["defect_reasons"]
    if result["decision"] == rules.APPROVE and is_defect:
        if photo_check == "mismatch" or photo_check == "unclear":
            result["checks"].append((11, "Damage photo", False, "Photo check says " + photo_check))
            result["decision"] = rules.HUMAN
            result["rule_id"] = 11
            result["reason"] = ("Your photo does not clearly show the problem, "
                                "so a support agent will check it.")
        elif photo_check == "matches":
            result["checks"].append((11, "Damage photo", True, "Photo shows the problem"))

    # Make the checks easy to read in Langfuse: a list of small dictionaries
    # instead of a list of tuples.
    readable_checks = []
    for rule_id, name, passed, details in result["checks"]:
        readable_checks.append({
            "rule": rule_id,
            "check": name,
            "passed": passed,
            "details": details,
        })

    return {
        "eligible": result["decision"] == rules.APPROVE,
        "recommendation": result["decision"],
        "rule_id": result["rule_id"],
        "reason": result["reason"],
        "checks": readable_checks,
    }


# ============================================================
# TOOL 2: log_ticket_decision
# ============================================================
@mcp.tool
def log_ticket_decision(
    order_id: str,
    decision: str,
    recommendation: str,
    rule_id: int,
    reason_type: str,
    reason: str,
    session_id: str,
    photo_check: str = "none",
) -> dict:
    """
    Save the agent's final decision as a ticket in the database.

    Args:
        order_id:       e.g. "ORD1001"
        decision:       "approved" or "escalated" (which graph exit was used)
        recommendation: the rules result, e.g. "REJECT" (helps the human)
        rule_id:        number of the rule that decided (1 to 10)
        reason_type:    e.g. "damaged"
        reason:         the reason text shown to the customer
        session_id:     the Langfuse session, so a ticket can be matched to its trace
        photo_check:    result of the damage photo check (saved for the human)

    It does two things in the database:
        1. INSERT a new row into the "tickets" table
        2. UPDATE orders.return_status:
             approved  -> "refund_approved"
             escalated -> "pending_review"

    Returns, for example:
        {"ticket_id": 7, "order_id": "ORD1001", "decision": "approved",
         "return_status": "refund_approved"}
    """
    # Refuse anything that is not one of our two decisions.
    if decision not in ALLOWED_DECISIONS:
        raise ValueError("decision must be 'approved' or 'escalated', got " + repr(decision))

    if decision == "approved":
        new_status = "refund_approved"
    else:
        new_status = "pending_review"

    connection = sqlite3.connect(config.DB_PATH)
    cursor = connection.cursor()

    # The ? marks are filled in safely by SQLite (no SQL injection).
    cursor.execute(
        "INSERT INTO tickets (order_id, decision, recommendation, rule_id, "
        "reason_type, reason, session_id, photo_check) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (order_id, decision, recommendation, rule_id, reason_type, reason, session_id, photo_check),
    )
    ticket_id = cursor.lastrowid   # the number SQLite gave the new ticket

    # Update the order (if it exists; for "order not found" nothing changes).
    cursor.execute(
        "UPDATE orders SET return_status = ? WHERE order_id = ?",
        (new_status, order_id),
    )
    # rowcount = how many orders were changed. 0 means the order does not
    # exist (e.g. a typo), so there is no order status to report.
    if cursor.rowcount == 0:
        new_status = "no_order"

    connection.commit()
    connection.close()

    return {
        "ticket_id": ticket_id,
        "order_id": order_id,
        "decision": decision,
        "return_status": new_status,
    }


# ------------------------------------------------------------
# START THE SERVER
# ------------------------------------------------------------
# Runs only when started as a program (graph.py does this).
# transport="stdio" = talk through standard input/output.
if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
