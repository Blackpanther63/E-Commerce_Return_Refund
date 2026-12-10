# ============================================================
# config.py
# ------------------------------------------------------------
# PURPOSE:
#   ONE place for all settings of the project:
#     1. File paths (database, policy file)
#     2. The LLM (Ollama qwen3:4b by default, OpenRouter as backup)
#     3. Langfuse tracing (the CallbackHandler shared by every run)
#     4. A small log() helper that prints each step in the terminal
#
# WHERE SETTINGS COME FROM:
#   The .env file in the project folder (copy .env.example to .env).
#   load_dotenv() below reads it, then os.getenv("NAME") gives the value.
#
# WHAT IF A SETTING IS MISSING?
#   - No Ollama running / no API key -> the agent still works, it uses
#     the keyword rules instead of the AI (we call this "rules mode").
#   - No Langfuse keys               -> tracing is simply OFF.
#   Nothing crashes. This is on purpose, so the project always runs.
#
# WHO USES THIS FILE:
#   src/agent/graph.py, src/agent/mcp_server.py, src/prompts.py,
#   src/app.py and eval/run_eval.py
# ============================================================

import json                      # to read data/policy_config.json
import os                        # to read settings and build file paths
from datetime import date, datetime

from dotenv import load_dotenv   # reads the .env file

# Read .env once, as soon as this file is imported.
load_dotenv()


# ============================================================
# 1. FILE PATHS
# ============================================================
# __file__ = .../src/config.py, so we go up one folder to the project.
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_FOLDER)
DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")

DB_PATH = os.path.join(DATA_FOLDER, "orders.db")                    # the SQLite orders database
POLICY_CONFIG_PATH = os.path.join(DATA_FOLDER, "policy_config.json")  # policy numbers and lists


def load_policy():
    """
    Read data/policy_config.json and return it as a dictionary.

    Example of what you get back:
        {"return_window_days": 7, "human_review_amount": 5000, ...}

    Used by: mcp_server.py (verify_return_policy) and graph.py.
    """
    file = open(POLICY_CONFIG_PATH, encoding="utf-8")
    policy = json.load(file)
    file.close()
    return policy


def request_date(policy=None):
    """
    Return the date we treat as "today", as text like "2026-12-10".

    Why not always the real date?
        The sample orders have fixed delivery dates. With the real date,
        next month every order would be "too old" and the eval would fail.
        So policy_config.json has "request_date": "2026-12-10".
        Set it to null to use the real date.
    """
    if policy is None:
        policy = load_policy()
    fixed = policy.get("request_date")
    if fixed:
        return fixed
    return date.today().isoformat()


# ============================================================
# 2. THE LLM
# ============================================================
# LLM_PROVIDER in .env chooses the "brain" that reads the customer's note:
#   ollama     -> local model on your PC (default, what the assignment asks)
#   openrouter -> free cloud model (backup if Ollama is too slow)
#   rules      -> no AI at all, keyword matching only
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Ollama settings (assignment: a 4B model with num_ctx=8192).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
NUM_CTX = 8192   # context window size in tokens (assignment rule)

# OpenRouter settings (only used when LLM_PROVIDER=openrouter).
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# How long to wait for the AI before giving up and using rules.
# A 4B model on a CPU can be slow, so the default is generous.
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))


def get_llm():
    """
    Create the chat model object, or return None for rules mode.

    Returns:
        ChatOllama or ChatOpenAI object -> AI is available
        None                            -> use keyword rules only

    Important settings for Ollama:
        num_ctx=8192     -> assignment rule
        temperature=0    -> same answer every time, no random creativity
        reasoning=False  -> turns OFF qwen3's "Thinking..." part. That part
                            is slow and would break our JSON answer.
        format="json"    -> Ollama forces the reply to be valid JSON.

    Note: creating the object does NOT contact Ollama yet. If Ollama is
    not running, the error comes later when we call it, and graph.py
    catches that error and falls back to rules.
    """
    if LLM_PROVIDER == "rules" or LLM_PROVIDER == "none" or LLM_PROVIDER == "off":
        return None

    if LLM_PROVIDER == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return None   # provider chosen but no key -> rules mode
        # We import here (not at the top) so people who never use
        # OpenRouter do not need this package to start the app.
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENROUTER_MODEL,
            temperature=0,
            timeout=LLM_TIMEOUT,
            max_retries=0,              # fail fast, then use rules
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
        )

    # Default: Ollama.
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_ctx=NUM_CTX,
        temperature=0,
        reasoning=False,
        format="json",
        client_kwargs={"timeout": LLM_TIMEOUT},
    )


def describe_llm():
    """
    Short text for logs and Langfuse metadata, e.g.
        "ollama:qwen3:4b"  or  "rules (no LLM)"
    """
    if LLM_PROVIDER == "openrouter":
        if os.getenv("OPENROUTER_API_KEY"):
            return "openrouter:" + OPENROUTER_MODEL
        return "rules (no OPENROUTER_API_KEY)"
    if LLM_PROVIDER in ("rules", "none", "off"):
        return "rules (no LLM)"
    return "ollama:" + OLLAMA_MODEL


# ============================================================
# 3. LANGFUSE (tracing)
# ============================================================
# Langfuse shows every run as a "trace": each graph step, each tool
# call with its exact input and output, and each LLM call.
#
# It needs 3 settings in .env (from cloud.langfuse.com -> Settings -> API keys):
#   LANGFUSE_PUBLIC_KEY=pk-lf-...
#   LANGFUSE_SECRET_KEY=sk-lf-...
#   LANGFUSE_HOST=https://cloud.langfuse.com
# The Langfuse library reads these by itself.


def langfuse_enabled():
    """True only if both Langfuse keys are set in .env."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
    return public_key != "" and secret_key != ""


# We create the Langfuse client only once and reuse it ("shared").
_langfuse_client = None


def get_langfuse():
    """
    Return the shared Langfuse client, or None if tracing is off.

    Example:
        lf = get_langfuse()
        if lf is not None:
            ... start a trace ...
    """
    global _langfuse_client
    if not langfuse_enabled():
        return None
    if _langfuse_client is None:
        from langfuse import get_client
        _langfuse_client = get_client()   # reads the keys from .env
    return _langfuse_client


def get_callback_handler():
    """
    Return a Langfuse CallbackHandler, or None if tracing is off.

    What is a CallbackHandler?
        LangChain and LangGraph call "callbacks" at every step
        (node started, tool called, LLM answered ...). The Langfuse
        handler listens to these and sends them to Langfuse.
        We pass it in the config of every run:
            graph.ainvoke(state, config={"callbacks": [handler]})

    session_id and tags are NOT set here. graph.py sets them around
    each run with langfuse.propagate_attributes(...), because the tag
    ("approved" or "escalated") is only known at the end of the run.
    """
    if get_langfuse() is None:
        return None
    from langfuse.langchain import CallbackHandler
    return CallbackHandler()


# ============================================================
# 4. TERMINAL LOG
# ============================================================
def log(message):
    """
    Print one line in the terminal with the time, e.g.
        [13:45:02] fetch_order: found ORD1001 - Wireless Headphones
    flush=True makes it appear immediately (not stuck in a buffer).
    """
    now = datetime.now().strftime("%H:%M:%S")
    print("[" + now + "] " + message, flush=True)
