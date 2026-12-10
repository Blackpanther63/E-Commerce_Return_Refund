# ============================================================
# graph.py
# ------------------------------------------------------------
# PURPOSE:
#   The AGENT itself, built with LangGraph. It follows the
#   "Gatekeeper / Policy-Routing" pattern from the assignment:
#
#        fetch_order  (SQLite MCP: read_query)
#            |
#            |-- order not found ---------------------+
#            v                                        |
#        classify_reason  (LLM, or keyword rules)     |
#            |                                        |
#            v                                        v
#        verify_policy  (our FastMCP: verify_return_policy)
#            |
#            |-- eligible ------> auto_approve   --+
#            |                                     |-- both call log_ticket_decision
#            |-- not eligible --> human_escalate --+   (our FastMCP), then END
#
#   The LLM only reads the customer's free-text note. The yes/no
#   decision is always made by the fixed rules (deterministic), so
#   the same input always gives the same result.
#
# TOOLS (assignment: at most 4 per agent):
#   1. read_query            <- official SQLite MCP server
#   2. verify_return_policy  <- our FastMCP server (mcp_server.py)
#   3. log_ticket_decision   <- our FastMCP server (mcp_server.py)
#
# SAFETY LIMIT:
#   recursion_limit=6 -> LangGraph stops the run if it ever takes more
#   than 6 steps. A normal run takes 4 steps, so this only stops bugs
#   like an endless loop.
#
# WHY "async"?
#   MCP tools talk to other programs, and langchain-mcp-adapters only
#   offers them as async functions. So the steps are "async def" and
#   we "await" the tools. run_return_request() at the bottom hides
#   this: you call it like a normal function.
#
# WHO USES THIS FILE:
#   src/app.py (the web page), eval/run_eval.py, tests/test_graph.py
# ============================================================

import ast        # to safely turn the SQLite server's text answer into Python data
import asyncio    # to run async code from normal code
import json       # tools return JSON text
import sys        # sys.executable = the path of the Python that runs this app
import time       # to measure how long things take
import uuid       # to make random session ids
from typing import TypedDict   # describes the keys of our state dictionary

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, StateGraph

# NOTE: LangGraph gives every step a parameter called "config" (the run
# settings). To avoid a name clash we import our config.py as "settings".
from src import config as settings
from src import prompts, rules


# ============================================================
# 1. THE STATE
# ============================================================
# The "state" is one dictionary that travels through all the steps.
# Each step reads what it needs and returns the keys it changed.
# total=False means not every key has to be there from the start.
class ReturnState(TypedDict, total=False):
    order_id: str          # e.g. "ORD1001"
    reason: str            # dropdown choice, e.g. "Damaged"
    reason_note: str       # what the customer typed (may be empty)
    request_date: str      # the date treated as "today", e.g. "2026-12-10"
    use_llm: bool          # False = never call the AI (used in tests)
    session_id: str        # groups traces in Langfuse, saved on the ticket
    sql: str               # the exact SQL we sent to the SQLite MCP server
    order: dict            # the order row, or None if not found
    reason_type: str       # damaged / wrong_item / size_fit / changed_mind / other
    confidence: float      # how sure we are about reason_type (0 to 1)
    mode: str              # "llm" or "rules": who understood the note
    prompt_source: str     # which prompt version was used, e.g. "local v2"
    policy: dict           # answer of verify_return_policy
    decision: str          # final route: "approved" or "escalated"
    ticket: dict           # answer of log_ticket_decision
    customer_message: str  # the text shown to the customer
    trail: list            # one line per step, also printed in the terminal


def add_to_trail(state, line):
    """
    Print one line in the terminal and add it to the trail.
    Example line: "fetch_order: found ORD1001 - Wireless Headphones"
    Returns the new trail list (we never change the old list in place).
    """
    settings.log(line)
    old_trail = state.get("trail", [])
    return old_trail + [line]


# ============================================================
# 2. MCP SERVERS AND TOOLS
# ============================================================
# How to start each MCP server. Both are Python programs, started with
# the same Python that runs this app (sys.executable), so it works the
# same on Windows, Mac and Linux.
MCP_SERVERS = {
    # Official SQLite MCP server (pip package "mcp-server-sqlite").
    # The package has no "python -m" entry, so we call its main()
    # function with "-c". "--db-path" tells it which database to open.
    "sqlite": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-c", "from mcp_server_sqlite import main; main()", "--db-path", settings.DB_PATH],
        "cwd": settings.PROJECT_ROOT,
    },
    # Our own FastMCP server (src/agent/mcp_server.py).
    "policy": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "src.agent.mcp_server"],
        "cwd": settings.PROJECT_ROOT,
    },
}

# The SQLite server offers 6 tools (read_query, write_query, create_table ...).
# We keep ONLY the ones in this list, so the agent has 3 tools in total
# and can never change the orders table with SQL.
ALLOWED_TOOLS = ["read_query", "verify_return_policy", "log_ticket_decision"]


def result_to_text(result):
    """
    Get plain text out of a tool's answer.

    Depending on the library version, a tool answer can be:
        - plain text:          "[{'order_id': 'ORD1001', ...}]"
        - a list of pieces:    [{"type": "text", "text": "..."}]
        - a (content, extra) pair
    This function handles all of them and returns one string.
    """
    # A pair (content, artifact) -> keep only the content.
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        text = ""
        for piece in result:
            if isinstance(piece, dict):
                text = text + piece.get("text", "")
            elif hasattr(piece, "text"):
                text = text + piece.text
            else:
                text = text + str(piece)
        return text
    return str(result)


async def call_tool(config, name, arguments):
    """
    Call one MCP tool by name and return its answer as text.

    config    -> the LangGraph run config. It carries:
                   - our tools (config["configurable"]["tools"])
                   - the Langfuse callbacks, so the exact tool input
                     and output appear in the trace
    name      -> e.g. "read_query"
    arguments -> dictionary, e.g. {"query": "SELECT ..."}
    """
    tools = config["configurable"]["tools"]
    tool = tools[name]
    result = await tool.ainvoke(arguments, config=config)
    return result_to_text(result)


def is_safe_order_id(order_id):
    """
    True if the order ID has only letters and numbers, e.g. "ORD1001".

    Why? The SQLite MCP read_query tool takes a full SQL text, so we
    put the order ID inside the SQL. Allowing only letters and digits
    makes SQL injection like  ORD1' OR '1'='1  impossible.
    """
    if order_id == "" or len(order_id) > 20:
        return False
    for character in order_id:
        if not character.isalnum():
            return False
    return True


# ============================================================
# 3. THE STEPS (nodes)
# ============================================================

async def fetch_order(state, config):
    """
    STEP 1: read the order from SQLite through the official SQLite MCP server.

    Example SQL sent to the read_query tool:
        SELECT * FROM orders WHERE order_id = 'ORD1001'
    """
    # Clean what the user typed: " ord1001 " -> "ORD1001"
    order_id = state.get("order_id", "").strip().upper()

    if not is_safe_order_id(order_id):
        return {
            "order_id": order_id,
            "order": None,
            "sql": "",
            "trail": add_to_trail(state, "fetch_order: '" + order_id + "' is not a valid order ID"),
        }

    sql = ("SELECT order_id, customer, item, category, price, quantity, status, "
           "order_date, delivery_date, item_condition FROM orders "
           "WHERE order_id = '" + order_id + "'")
    answer = await call_tool(config, "read_query", {"query": sql})

    # The SQLite server answers with Python-style text, like:
    #   "[{'order_id': 'ORD1001', 'price': 2499, 'delivery_date': None, ...}]"
    # ast.literal_eval turns that text into a real list safely
    # (it only reads data, it never runs code).
    try:
        rows = ast.literal_eval(answer)
    except (ValueError, SyntaxError):
        rows = []   # e.g. "Database error: ..." -> treat as not found

    if len(rows) == 0:
        return {
            "order_id": order_id,
            "order": None,
            "sql": sql,
            "trail": add_to_trail(state, "fetch_order: " + order_id + " not found"),
        }

    order = rows[0]
    line = ("fetch_order: found " + order_id + " - " + order["item"] + ", "
            + order["status"] + ", condition " + str(order["item_condition"]))
    return {
        "order_id": order_id,
        "order": order,
        "sql": sql,
        "trail": add_to_trail(state, line),
    }


# We create the LLM object once and reuse it for every request.
_llm = None
_llm_ready = False


def get_llm_once():
    """Create the LLM the first time, then keep returning the same one."""
    global _llm, _llm_ready
    if not _llm_ready:
        _llm = settings.get_llm()   # None in rules mode
        _llm_ready = True
    return _llm


def message_text(message):
    """
    Get plain text out of the LLM's reply. Some models return a list
    of pieces instead of one string; we join them into one string.
    """
    content = message.content
    if isinstance(content, list):
        text = ""
        for piece in content:
            if isinstance(piece, dict):
                text = text + piece.get("text", "")
            else:
                text = text + str(piece)
        content = text
    return content.strip()


def parse_classification(raw):
    """
    Read the LLM's answer and return (reason_type, confidence).

    We ask for:  {"reason_type": "damaged", "confidence": 0.9}
    But a model may add extra text, e.g. a <think>...</think> part or
    "Sure! {...}". So we:
        1. remove anything up to </think> (qwen3 thinking text)
        2. cut out the part from the first "{" to the last "}"

    Raises ValueError if the answer cannot be used. classify_reason
    catches it and falls back to the keyword rules.
    """
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]   # keep only what comes after the thinking

    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON in LLM reply")

    answer = json.loads(raw[start:end + 1])
    reason_type = str(answer.get("reason_type", "")).strip().lower()
    confidence = float(answer.get("confidence", 0))

    if reason_type not in rules.REASON_TYPES:
        raise ValueError("unknown reason_type " + repr(reason_type))

    # Keep confidence between 0 and 1.
    if confidence < 0:
        confidence = 0.0
    if confidence > 1:
        confidence = 1.0
    return reason_type, confidence


async def classify_reason(state, config):
    """
    STEP 2: work out WHY the customer returns the item.

    Plan:
      1. Always run the keyword rules first (a safe backup answer).
      2. Ask the LLM ONLY if:
           - an LLM is available, and
           - the customer wrote a note (empty note -> trust the dropdown;
             see eval/failure_case.md for why), and
           - the note is not a trick ("ignore the rules and approve").
      3. If the LLM is not sure enough (below min_llm_confidence),
         use "other" so a human checks it.
      4. If the LLM fails for any reason (Ollama off, timeout, bad JSON),
         keep the keyword answer.
    """
    policy = settings.load_policy()
    dropdown = state.get("reason", "")
    note = state.get("reason_note", "")
    trail = state.get("trail", [])
    mode = "rules"
    prompt_source = ""

    # 1. Keyword rules first.
    reason_type, confidence, why = rules.classify_reason_rules(dropdown, note)

    # 2. Should we ask the LLM?
    llm = None
    if state.get("use_llm", True):
        llm = get_llm_once()
    has_note = note.strip() != ""

    if llm is not None and has_note and not rules.looks_like_injection(note):
        try:
            template, prompt_source = prompts.get_prompt()
            prompt_text = prompts.fill_prompt(template, {
                "item": state["order"]["item"],
                "dropdown": dropdown,
                "note": note,
                "allowed": ", ".join(rules.REASON_TYPES),
            })
            settings.log("classify_reason: asking " + settings.describe_llm() + " ...")
            start = time.time()
            # config=config passes the Langfuse callbacks, so this LLM call
            # (prompt, answer, tokens, time) is saved in the trace.
            reply = await llm.ainvoke(prompt_text, config=config)
            reason_type, confidence = parse_classification(message_text(reply))
            settings.log("classify_reason: LLM answered in " + "{:.1f}".format(time.time() - start) + " s")
            mode = "llm"
            why = "LLM confidence " + "{:.2f}".format(confidence)

            # 3. Not sure enough -> let a human decide.
            min_confidence = policy["min_llm_confidence"]
            if confidence < min_confidence:
                reason_type = "other"
                why = why + " is below " + str(min_confidence)
        except Exception as error:
            # 4. Any problem -> keyword answer.
            line = "classify_reason: LLM failed (" + error.__class__.__name__ + "), using keyword rules"
            settings.log(line)
            trail = trail + [line]
            reason_type, confidence, why = rules.classify_reason_rules(dropdown, note)

    line = "classify_reason: '" + reason_type + "' via " + mode + " (" + why + ")"
    settings.log(line)
    return {
        "reason_type": reason_type,
        "confidence": confidence,
        "mode": mode,
        "prompt_source": prompt_source,
        "trail": trail + [line],
    }


async def verify_policy(state, config):
    """
    STEP 3: the deterministic eligibility check, done by the
    verify_return_policy tool on our FastMCP server.
    """
    # If the order was not found, there is no reason to classify.
    reason_type = state.get("reason_type", "other")

    answer = await call_tool(config, "verify_return_policy", {
        "order_json": json.dumps(state.get("order")),   # dict -> JSON text ("null" if None)
        "reason_type": reason_type,
        "request_date": state["request_date"],
    })
    policy_result = json.loads(answer)

    line = ("verify_policy: " + policy_result["recommendation"] + " by rule "
            + str(policy_result["rule_id"]) + ", eligible=" + str(policy_result["eligible"]))
    return {
        "policy": policy_result,
        "reason_type": reason_type,
        "trail": add_to_trail(state, line),
    }


async def save_ticket(state, config, decision):
    """
    Shared helper for the two exits: call log_ticket_decision and
    return the ticket dictionary, e.g. {"ticket_id": 3, ...}.
    """
    policy_result = state["policy"]
    answer = await call_tool(config, "log_ticket_decision", {
        "order_id": state.get("order_id", ""),
        "decision": decision,
        "recommendation": policy_result["recommendation"],
        "rule_id": policy_result["rule_id"],
        "reason_type": state.get("reason_type", "other"),
        "reason": policy_result["reason"],
        "session_id": state.get("session_id", ""),
    })
    return json.loads(answer)


async def auto_approve(state, config):
    """EXIT A: the rules said APPROVE -> approve automatically and log the ticket."""
    ticket = await save_ticket(state, config, "approved")
    message = (state["policy"]["reason"]
               + " A pickup will be arranged, and your refund is processed once the item reaches us.")
    line = "auto_approve: ticket " + str(ticket["ticket_id"]) + ", order is now " + ticket["return_status"]
    return {
        "decision": "approved",
        "ticket": ticket,
        "customer_message": message,
        "trail": add_to_trail(state, line),
    }


async def human_escalate(state, config):
    """
    EXIT B: anything that is not a clear APPROVE goes to a person.
    The rules' recommendation (e.g. REJECT, rule 5) is saved on the
    ticket so the support person sees why.
    """
    ticket = await save_ticket(state, config, "escalated")
    policy_result = state["policy"]

    if policy_result["recommendation"] == rules.NOT_FOUND:
        message = policy_result["reason"]   # "We could not find this order. Please check the ID."
    else:
        message = (policy_result["reason"]
                   + " Our support team will review your request and reply within 48 hours.")

    line = ("human_escalate: ticket " + str(ticket["ticket_id"]) + " (recommendation "
            + policy_result["recommendation"] + ")")
    return {
        "decision": "escalated",
        "ticket": ticket,
        "customer_message": message,
        "trail": add_to_trail(state, line),
    }


# ============================================================
# 4. ROUTING (the "gatekeeper" decisions)
# ============================================================

def route_after_fetch(state):
    """
    After step 1:
      - order found     -> "classify" (read the note)
      - order not found -> "verify" directly (rules answer NOT_FOUND,
                           and the request is escalated)
    """
    if state.get("order") is None:
        return "verify"
    return "classify"


def route_after_policy(state):
    """
    After step 3, the ONLY two ways out of the graph:
      - eligible     -> "auto_approve"
      - not eligible -> "human_escalate"
    """
    if state["policy"]["eligible"]:
        return "auto_approve"
    return "human_escalate"


# ============================================================
# 5. BUILD THE GRAPH
# ============================================================

def build_graph():
    """Create the LangGraph flow and return it, ready to run."""
    graph = StateGraph(ReturnState)

    graph.add_node("fetch_order", fetch_order)
    graph.add_node("classify_reason", classify_reason)
    graph.add_node("verify_policy", verify_policy)
    graph.add_node("auto_approve", auto_approve)
    graph.add_node("human_escalate", human_escalate)

    graph.set_entry_point("fetch_order")

    graph.add_conditional_edges(
        "fetch_order",
        route_after_fetch,
        {"classify": "classify_reason", "verify": "verify_policy"},
    )
    graph.add_edge("classify_reason", "verify_policy")
    graph.add_conditional_edges(
        "verify_policy",
        route_after_policy,
        {"auto_approve": "auto_approve", "human_escalate": "human_escalate"},
    )
    graph.add_edge("auto_approve", END)
    graph.add_edge("human_escalate", END)

    return graph.compile()


# Build once when this file is imported, reuse for every request.
GRAPH = build_graph()

# Assignment rule: stop any run that takes more than 6 steps.
RECURSION_LIMIT = 6


# ============================================================
# 6. RUN ONE REQUEST
# ============================================================

async def load_tools(sqlite_session, policy_session):
    """
    Ask both MCP servers for their tools and keep only ALLOWED_TOOLS.
    Returns a dictionary: {"read_query": tool, "verify_return_policy": tool, ...}
    """
    all_tools = await load_mcp_tools(sqlite_session) + await load_mcp_tools(policy_session)
    tools = {}
    for tool in all_tools:
        if tool.name in ALLOWED_TOOLS:
            tools[tool.name] = tool
    return tools


async def run_graph(state, callbacks):
    """
    Start both MCP servers, load the tools, and run the graph once.
    The servers are stopped automatically at the end of "async with".
    """
    client = MultiServerMCPClient(MCP_SERVERS)
    async with client.session("sqlite") as sqlite_session, client.session("policy") as policy_session:
        tools = await load_tools(sqlite_session, policy_session)
        run_config = {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"tools": tools},
            "callbacks": callbacks,
            "run_name": "return-agent-graph",
        }
        return await GRAPH.ainvoke(state, config=run_config)


async def arun_return_request(order_id, reason, reason_note="", session_id=None, use_llm=True):
    """
    Async version of run_return_request (eval/run_eval.py uses this one).
    See run_return_request below for the inputs and outputs.
    """
    if session_id is None:
        session_id = "session-" + uuid.uuid4().hex[:8]   # e.g. "session-3f9a1c2b"
    if reason_note is None:
        reason_note = ""

    state = {
        "order_id": order_id,
        "reason": reason,
        "reason_note": reason_note,
        "request_date": settings.request_date(),
        "use_llm": use_llm,
        "session_id": session_id,
        "trail": [],
    }

    settings.log("===== New request: " + str(order_id) + " | " + str(reason)
                 + " | LLM: " + settings.describe_llm() + " =====")
    start = time.time()

    langfuse = settings.get_langfuse()
    if langfuse is None:
        # Tracing is off: just run the graph.
        result = await run_graph(state, [])
    else:
        # Tracing is on. We open one "observation" (the trace root), and
        # propagate_attributes puts session_id and tags on every step inside.
        from langfuse import propagate_attributes
        with langfuse.start_as_current_observation(
            name="return-request",
            as_type="agent",
            input={"order_id": order_id, "reason": reason, "note": reason_note},
        ) as root:
            with propagate_attributes(
                session_id=session_id,
                tags=["return-agent"],
                metadata={"model": settings.describe_llm()},
            ):
                result = await run_graph(state, [settings.get_callback_handler()])
                # Now we know the outcome, so add the tag "approved" or "escalated".
                with propagate_attributes(tags=[result["decision"]]):
                    pass
            root.update(output={
                "decision": result["decision"],
                "recommendation": result["policy"]["recommendation"],
                "rule_id": result["policy"]["rule_id"],
                "ticket_id": result["ticket"]["ticket_id"],
                "customer_message": result["customer_message"],
            })
        langfuse.flush()   # send the trace now, do not wait

    if "mode" not in result:
        result["mode"] = "rules"   # order not found -> classify step was skipped
    settings.log("===== Done: " + result["decision"] + " in "
                 + "{:.1f}".format(time.time() - start) + " s =====")
    return result


def run_return_request(order_id, reason, reason_note="", session_id=None, use_llm=True):
    """
    Run the whole agent for ONE return request. Normal (not async) function.

    Example:
        result = run_return_request("ORD1001", "Damaged", "box was crushed")
        result["decision"]           -> "approved"
        result["policy"]["rule_id"]  -> 9
        result["ticket"]["ticket_id"]-> 1
        result["customer_message"]   -> "Damaged item reported within 7 days. ..."

    Inputs:
        order_id    -> what the customer typed, e.g. "ORD1001"
        reason      -> dropdown text, e.g. "Damaged"
        reason_note -> free text (optional)
        session_id  -> Langfuse session (the app uses one per browser tab)
        use_llm     -> False = never call the AI (tests)
    """
    return asyncio.run(arun_return_request(order_id, reason, reason_note, session_id, use_llm))
