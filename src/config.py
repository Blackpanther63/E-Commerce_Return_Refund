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
# Context window size in tokens. The assignment asks for 8192.
# If your laptop shows "requires more system memory", try 4096 in .env.
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# OpenRouter settings (only used when LLM_PROVIDER=openrouter).
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# How long to wait for the AI before giving up and using rules.
# A 4B model on a CPU can be slow, so the default is generous.
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))

# Two switches for the text model, so you can fix Ollama problems from .env
# without changing code. Run  python -m src.check_ollama  to see which
# combination works on your laptop.
#   OLLAMA_JSON_MODE=true  -> Ollama forces valid JSON (format="json").
#                             Default false: on some Windows setups this made
#                             qwen3 crash (llama-server error 0xc0000409).
#                             We read the JSON ourselves anyway (parse_classification).
#   OLLAMA_THINK=false     -> turn qwen3's "Thinking..." part off (faster). Default false.
OLLAMA_JSON_MODE = os.getenv("OLLAMA_JSON_MODE", "false").strip().lower() == "true"
OLLAMA_THINK = os.getenv("OLLAMA_THINK", "false").strip().lower() == "true"


def get_llm():
    """
    Create the chat model object, or return None for rules mode.

    Returns:
        ChatOllama or ChatOpenAI object -> AI is available
        None                            -> use keyword rules only

    Important settings for Ollama:
        num_ctx=8192     -> assignment rule
        temperature=0    -> same answer every time, no random creativity
        reasoning=False  -> turns OFF qwen3's "Thinking..." part (OLLAMA_THINK)
        format="json"    -> only if OLLAMA_JSON_MODE=true (see above)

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

    # format: "json" forces JSON; "" means normal text (we still ask for JSON in the prompt).
    if OLLAMA_JSON_MODE:
        output_format = "json"
    else:
        output_format = ""

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_ctx=NUM_CTX,
        temperature=0,
        reasoning=OLLAMA_THINK,     # False = no "Thinking..." part
        format=output_format,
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
# 2b. THE VISION MODEL (damage photo check)
# ============================================================
# qwen3:4b can only read TEXT. To look at a photo we need a model that
# can see images. gemma3:4b is also a 4B model (assignment rule) and it
# understands images. Install it once with:  ollama pull gemma3:4b
VISION_MODEL = os.getenv("VISION_MODEL", "gemma3:4b")

# Looking at a photo is much slower than reading a short note on a CPU,
# so the image model gets its own, longer timeout (seconds).
VISION_TIMEOUT = int(os.getenv("VISION_TIMEOUT", "240"))

# Context size for the image model. A photo needs about 300 tokens and our
# prompt about 200, so 4096 is plenty. A smaller context uses less RAM,
# which matters because two models (qwen3 + gemma3) share your laptop's memory.
VISION_NUM_CTX = int(os.getenv("VISION_NUM_CTX", "4096"))


def get_vision_llm():
    """
    Create the image-reading model, or return None if photos cannot be checked.

    Returns None (photo is simply not checked) when:
        - LLM_PROVIDER is rules / none / off
        - VISION_MODEL is set to an empty value in .env

    The vision model always runs on Ollama (also when LLM_PROVIDER is
    openrouter), because the free OpenRouter model reads text only.

    Settings:
        num_ctx=VISION_NUM_CTX (4096) -> less RAM than 8192, enough for one photo
        temperature=0, format="json"  -> same idea as get_llm()
        timeout=VISION_TIMEOUT (240 s) -> photos are slow on a CPU
    """
    if LLM_PROVIDER == "rules" or LLM_PROVIDER == "none" or LLM_PROVIDER == "off":
        return None
    if VISION_MODEL.strip() == "":
        return None
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=VISION_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_ctx=VISION_NUM_CTX,
        temperature=0,
        format="json",
        client_kwargs={"timeout": VISION_TIMEOUT},
    )


def free_ollama_memory(keep_model):
    """
    Unload every Ollama model EXCEPT keep_model, so the model we are about
    to use has the whole RAM to itself.

    Why?
        qwen3:4b (notes) and gemma3:4b (photos) are each a few GB. On a
        laptop, both in memory at once can make Ollama fail ("not enough
        memory") or become very slow (timeouts). Ollama normally keeps a
        model loaded for 5 minutes after use, so we unload the other one
        ourselves before switching.

    How?
        1. ask Ollama which models are loaded right now (like "ollama ps")
        2. for each other model, send an empty request with keep_alive=0,
           which tells Ollama "unload this now"

    Any error here is ignored: freeing memory is a "nice to have",
    the real LLM call still runs after it.

    Example:
        free_ollama_memory("gemma3:4b")   -> unloads qwen3:4b if it is loaded
    """
    if LLM_PROVIDER != "ollama":
        return
    try:
        import ollama   # the Ollama Python client (installed with langchain-ollama)
        client = ollama.Client(host=OLLAMA_BASE_URL, timeout=15)
        loaded = client.ps()   # same list as "ollama ps"
        for running_model in loaded.models:
            name = running_model.model           # e.g. "qwen3:4b"
            if name == keep_model or name == keep_model + ":latest":
                continue                         # this is the one we want, keep it
            client.generate(model=name, prompt="", keep_alive=0)   # unload it
            log("ollama: unloaded " + name + " to free memory for " + keep_model)
    except Exception as error:
        log("ollama: could not free memory (" + error.__class__.__name__ + "), continuing")


def error_text(error):
    """
    Short, readable text for an error, for the terminal log. Example:
        "ResponseError: model requires more system memory (5.6 GiB) than is available"
    We cut it at 200 characters so one error does not fill the screen.
    """
    text = str(error).strip().replace("\n", " ")
    if len(text) > 200:
        text = text[:200] + "..."
    if text == "":
        return error.__class__.__name__
    return error.__class__.__name__ + ": " + text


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
