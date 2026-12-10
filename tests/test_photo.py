# ============================================================
# test_photo.py
# ------------------------------------------------------------
# Tests for the damage photo check (check_photo step + rule 11).
# The image model is a FAKE that returns fixed answers, so no
# Ollama and no real photo are needed. The "photo" is a few bytes.
#
# The most important promise tested here:
#   a photo can send a case to a human, but it can NEVER turn
#   a "no" into a "yes".
#
# Run:  python -m pytest -q
# ============================================================

import sqlite3

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import config
from src.agent import graph
from src.seed_db import seed_database

FAKE_PHOTO = b"not-a-real-image"   # the fake model never looks at it


@pytest.fixture(autouse=True)
def clean_state():
    """Fresh database and no image model before and after every test."""
    seed_database()
    graph._vision_llm = None
    graph._vision_ready = False
    yield
    graph._vision_llm = None
    graph._vision_ready = False
    seed_database()


def use_fake_vision(answer):
    """Replace the image model with a fake one that always gives this answer."""
    graph._vision_llm = FakeListChatModel(responses=[answer])
    graph._vision_ready = True


def ticket_photo_check():
    """Read the photo_check value saved on the (only) ticket."""
    connection = sqlite3.connect(config.DB_PATH)
    value = connection.execute("SELECT photo_check FROM tickets").fetchone()[0]
    connection.close()
    return value


def test_no_photo_works_like_before():
    result = graph.run_return_request("ORD1001", "Damaged", "")
    assert result["photo_check"] == "none"
    assert result["decision"] == "approved"


def test_photo_that_shows_damage_is_approved():
    use_fake_vision('{"shows_problem": true, "confidence": 0.9, "what_i_see": "cracked ear cup"}')
    result = graph.run_return_request("ORD1001", "Damaged", "", photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "matches"
    assert result["decision"] == "approved"
    assert ticket_photo_check() == "matches"


def test_photo_without_damage_goes_to_human():
    use_fake_vision('{"shows_problem": false, "confidence": 0.9, "what_i_see": "headphones look new"}')
    result = graph.run_return_request("ORD1001", "Damaged", "", photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "mismatch"
    assert result["decision"] == "escalated"
    assert result["policy"]["rule_id"] == 11
    assert ticket_photo_check() == "mismatch"


def test_unclear_photo_goes_to_human():
    use_fake_vision('{"shows_problem": true, "confidence": 0.3, "what_i_see": "too blurry"}')
    result = graph.run_return_request("ORD1001", "Damaged", "", photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "unclear"
    assert result["decision"] == "escalated"


def test_broken_model_answer_ignores_the_photo():
    use_fake_vision("I cannot see anything")
    result = graph.run_return_request("ORD1001", "Damaged", "", photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "unchecked"
    assert result["decision"] == "approved"   # same as no photo


def test_photo_can_never_approve_a_case_the_rules_escalate():
    # ORD1002 is outside the 7-day window. A perfect damage photo must not change that.
    use_fake_vision('{"shows_problem": true, "confidence": 1.0, "what_i_see": "torn shirt"}')
    result = graph.run_return_request("ORD1002", "Damaged", "", photo_bytes=FAKE_PHOTO)
    assert result["decision"] == "escalated"
    assert result["policy"]["rule_id"] == 5


def test_photo_not_checked_for_changed_mind():
    use_fake_vision('{"shows_problem": false, "confidence": 1.0, "what_i_see": "x"}')
    result = graph.run_return_request("ORD1008", "Changed my mind", "", photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "not_needed"
    assert result["decision"] == "approved"


def test_rules_mode_does_not_check_photo():
    result = graph.run_return_request("ORD1001", "Damaged", "", use_llm=False, photo_bytes=FAKE_PHOTO)
    assert result["photo_check"] == "unchecked"
    assert result["decision"] == "approved"


def test_parse_photo_answer_accepts_text_true():
    shows, confidence, seen = graph.parse_photo_answer('{"shows_problem": "true", "confidence": 0.8}')
    assert shows is True
    assert confidence == 0.8


def test_big_photo_is_shrunk_to_jpeg():
    # Make a real 3000 x 2000 PNG in memory, then shrink it.
    from io import BytesIO
    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", (3000, 2000), "red").save(buffer, format="PNG")
    new_bytes, new_mime = graph.shrink_photo(buffer.getvalue(), "image/png")
    small = Image.open(BytesIO(new_bytes))
    assert new_mime == "image/jpeg"
    assert max(small.size) == graph.MAX_PHOTO_SIDE


def test_free_memory_never_crashes_without_ollama():
    # In tests LLM_PROVIDER is "rules", so this must simply do nothing.
    config.free_ollama_memory("gemma3:4b")


def test_error_text_shows_the_real_message():
    text = config.error_text(ValueError("model requires more system memory"))
    assert text == "ValueError: model requires more system memory"
