"""User-facing error messages: only the owner in a DM sees the error (1.24.98)."""

from syne.communication.errors import GENERIC_ERROR_MESSAGE, classify_error
from syne.llm.provider import LLMBadRequestError


def test_owner_sees_raw_error_with_model():
    e = LLMBadRequestError("OpenAI 400: {'error': 'bad param'}")
    msg = classify_error(e, model="gpt-6-luna", access_level="owner", is_dm=True)
    assert msg == "⚠️ [gpt-6-luna] LLMBadRequestError: OpenAI 400: {'error': 'bad param'}"


def test_owner_dm_raw_error_without_model():
    msg = classify_error(RuntimeError("boom"), access_level="owner", is_dm=True)
    assert msg == "⚠️ RuntimeError: boom"


def test_family_and_owner_group_see_nothing():
    assert classify_error(RuntimeError("boom"), access_level="family", is_dm=True) == ""
    assert classify_error(RuntimeError("boom"), access_level="owner", is_dm=False) == ""


def test_public_gets_nothing():
    for level in ("public", "", None, "blocked"):
        assert classify_error(RuntimeError("secret detail"), model="x", access_level=level, is_dm=True) == ""


def test_default_is_nothing():
    assert classify_error(ValueError("x")) == ""


def test_generic_text():
    assert GENERIC_ERROR_MESSAGE == (
        "⚠️ There is a problem with the model currently in use. Please try again later."
    )


def test_long_raw_error_is_truncated():
    msg = classify_error(RuntimeError("a" * 10000), access_level="owner", is_dm=True)
    assert len(msg) < 4096
    assert msg.endswith("… (truncated, full error in log)")
