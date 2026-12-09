"""1.24.06: text that does not fit a Telegram caption (too long or a table)
goes as a normal formatted message after the file, never as raw markdown."""
from unittest.mock import AsyncMock, MagicMock

import pytest

import syne.sent_ids as sent_ids
from syne.communication.formatting import telegram_caption_fits
from syne.communication.telegram import TelegramChannel

TABLE = "Hasil:\n\n| Model | Hasil |\n|---|---|\n| **Qwen** | OK |"


def test_caption_fits_short_text():
    assert telegram_caption_fits("Qwen Image, 1248x832, **12.1 detik**")


def test_caption_with_table_does_not_fit():
    assert not telegram_caption_fits(TABLE)


def test_caption_over_limit_does_not_fit():
    assert not telegram_caption_fits("x" * 1025)
    assert telegram_caption_fits("x" * 1024)


def test_markup_does_not_count_toward_limit():
    assert telegram_caption_fits("**" + "x" * 1020 + "**")


@pytest.fixture
def channel(tmp_path, monkeypatch):
    monkeypatch.setattr(sent_ids, "record_sent_ids", AsyncMock())
    ch = object.__new__(TelegramChannel)
    bot = MagicMock()
    bot.send_photo = AsyncMock(return_value=MagicMock(message_id=7))
    ch.app = MagicMock(bot=bot)
    ch._is_owner_dm = AsyncMock(return_value=True)
    ch._send_response = AsyncMock(return_value=MagicMock(message_id=8))
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    return ch, bot, str(img)


async def test_table_goes_as_message_after_photo(channel):
    ch, bot, img = channel
    await ch._send_response_with_media(1, f"{TABLE}\n\nMEDIA: {img}")
    assert bot.send_photo.call_args.kwargs["caption"] is None
    sent_text = ch._send_response.call_args.args[1]
    assert "| Model | Hasil |" in sent_text and "MEDIA:" not in sent_text


async def test_long_text_is_not_truncated(channel):
    ch, bot, img = channel
    long = "kata " * 400
    await ch._send_response_with_media(1, f"{long}\n\nMEDIA: {img}")
    assert bot.send_photo.call_args.kwargs["caption"] is None
    assert ch._send_response.call_args.args[1].strip() == long.strip()


async def test_short_text_stays_caption(channel):
    ch, bot, img = channel
    await ch._send_response_with_media(1, f"Qwen Image, **12 detik**\n\nMEDIA: {img}")
    kw = bot.send_photo.call_args.kwargs
    assert "<b>12 detik</b>" in kw["caption"] and kw["parse_mode"] == "HTML"
    assert not ch._send_response.called


async def test_rejected_caption_sends_bare_photo_then_message(channel):
    ch, bot, img = channel

    async def send_photo(**kw):
        if kw.get("caption"):
            raise Exception("Bad Request: can't parse entities")
        return MagicMock(message_id=9)

    bot.send_photo = AsyncMock(side_effect=send_photo)
    await ch._send_response_with_media(1, f"Qwen **cepat**\n\nMEDIA: {img}")
    assert bot.send_photo.call_args.kwargs["caption"] is None
    assert "Qwen **cepat**" in ch._send_response.call_args.args[1]
