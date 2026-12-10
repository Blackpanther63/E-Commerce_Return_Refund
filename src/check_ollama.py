# ============================================================
# check_ollama.py
# ------------------------------------------------------------
# PURPOSE:
#   A small test tool. It sends the SAME classify prompt to qwen3:4b
#   with different settings, one by one, and prints which ones work
#   and which ones crash Ollama. Use it when the app log says
#   "classify_reason: LLM failed (...)" but "ollama run qwen3:4b" works.
#
# HOW TO RUN (Ollama must be running):
#   python -m src.check_ollama
#
# Then put the settings of a line that says OK into .env:
#   OLLAMA_NUM_CTX=..., OLLAMA_JSON_MODE=..., OLLAMA_THINK=...
# Prefer OLLAMA_NUM_CTX=8192 (assignment rule) if that line is OK.
# ============================================================

import time

import ollama   # the Ollama Python client (installed with langchain-ollama)

from src import config, prompts, rules

# Each test: (num_ctx, json_mode, think)
# None for think = do not send the setting at all (same as "ollama run").
TESTS = [
    (None, False, None),    # like "ollama run": default context, no options
    (8192, False, None),    # only a bigger context
    (8192, False, False),   # bigger context + thinking off
    (8192, True, False),    # + forced JSON  (what the app used before)
    (4096, True, False),    # smaller context + forced JSON
    (4096, False, False),   # smaller context, no forced JSON
]


def run_one(client, prompt_text, num_ctx, json_mode, think):
    """Send one request. Returns (ok, seconds, short text)."""
    options = {"temperature": 0}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    output_format = ""
    if json_mode:
        output_format = "json"

    start = time.time()
    try:
        reply = client.generate(
            model=config.OLLAMA_MODEL,
            prompt=prompt_text,
            options=options,
            format=output_format,
            think=think,
        )
        seconds = time.time() - start
        answer = reply.response.strip().replace("\n", " ")
        return True, seconds, answer[:80]
    except Exception as error:
        seconds = time.time() - start
        return False, seconds, config.error_text(error)[:120]


def main():
    client = ollama.Client(host=config.OLLAMA_BASE_URL, timeout=180)
    template, source = prompts.get_prompt()
    prompt_text = prompts.fill_prompt(template, {
        "item": "Laptop Bag",
        "dropdown": "Damaged",
        "note": "the zip is broken",
        "allowed": ", ".join(rules.REASON_TYPES),
    })
    print("Testing " + config.OLLAMA_MODEL + " with " + str(len(TESTS)) + " settings ...")
    print()
    for num_ctx, json_mode, think in TESTS:
        ok, seconds, text = run_one(client, prompt_text, num_ctx, json_mode, think)
        label = ("num_ctx=" + str(num_ctx) + "  json_mode=" + str(json_mode)
                 + "  think=" + str(think))
        if ok:
            status = "OK   "
        else:
            status = "CRASH"
        print(status + " " + label + "  (" + "{:.1f}".format(seconds) + " s)  " + text)
        # Unload the model so every test starts from a clean state.
        try:
            client.generate(model=config.OLLAMA_MODEL, prompt="", keep_alive=0)
        except Exception:
            pass
    print()
    print("Copy the settings of an OK line into .env (OLLAMA_NUM_CTX, OLLAMA_JSON_MODE, OLLAMA_THINK).")


if __name__ == "__main__":
    main()
