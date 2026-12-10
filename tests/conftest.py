# ============================================================
# conftest.py
# ------------------------------------------------------------
# pytest runs this file BEFORE any test. We use it to:
#   1. let tests write "from src import ..." (add the project folder
#      to Python's search path)
#   2. switch OFF the LLM and Langfuse, so tests are fast, free and
#      give the same result on every computer
# ============================================================

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# These must be set before src/config.py is imported.
os.environ["LLM_PROVIDER"] = "rules"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
