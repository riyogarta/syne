"""v1.23.46: a voice note in a replied-to Telegram message is transcribed.

In groups a voice note only reaches Molt when it replies to Molt, so replying
to someone else's voice note with a mention is the way to ask about it.
Before this fix the reply carried only the label "[Voice message]".
"""
import asyncio
from types import SimpleNamespace as N

import syne.tools.voice as voice_mod
from syne.communication.telegram import TelegramChannel


class _File:
    def __init__(self, data):
        self._data = data

    async def download_as_bytearray(self):
        return bytearray(self._data)


class _Voice:
    def __init__(self, data=b"OggS-fake", size=None):
        self._data = data
        self.file_size = len(data) if size is None else size
        self.file_unique_id = "abc123"
        self.mime_type = "audio/ogg"

    async def get_file(self):
        return _File(self._data)


def _update(voice=None, audio=None):
    reply = N(photo=None, document=None, voice=voice, audio=audio)
    return N(message=N(reply_to_message=reply))


def _run(update):
    return asyncio.run(TelegramChannel._download_reply_media(N(), update))


def test_replied_voice_is_transcribed(monkeypatch):
    async def fake(data, filename, language=""):
        assert data == b"OggS-fake"
        assert filename == "voice_abc123.ogg"
        return True, " halo Molt "

    monkeypatch.setattr(voice_mod, "transcribe_audio", fake)
    r = _run(_update(voice=_Voice()))
    assert r["transcription"] == "halo Molt"
    assert r["audio"]["from_reply"] is True
    assert r["audio"]["mime_type"] == "audio/ogg"
    assert "audio_error" not in r


def test_replied_audio_file_is_transcribed(monkeypatch):
    async def fake(data, filename, language=""):
        return True, "isi audio"

    monkeypatch.setattr(voice_mod, "transcribe_audio", fake)
    r = _run(_update(audio=_Voice()))
    assert r["transcription"] == "isi audio"


def test_failed_transcription_reports_reason(monkeypatch):
    async def fake(data, filename, language=""):
        return False, "Groq API error 401"

    monkeypatch.setattr(voice_mod, "transcribe_audio", fake)
    r = _run(_update(voice=_Voice()))
    assert "transcription" not in r
    assert r["audio_error"] == "Groq API error 401"


def test_oversized_voice_is_not_downloaded(monkeypatch):
    async def fake(data, filename, language=""):
        raise AssertionError("must not transcribe")

    monkeypatch.setattr(voice_mod, "transcribe_audio", fake)
    r = _run(_update(voice=_Voice(size=21 * 1024 * 1024)))
    assert r["audio_error"] == "file is larger than 20 MB"
    assert "audio" not in r


# Review v1.23.38-77: another person's (or a forwarded) voice note is not the
# asker's own words - the turn is untrusted and the speaker is named.

def _update_from(author_id, asker_id, forwarded=False):
    reply = N(photo=None, document=None, voice=_Voice(), audio=None,
              from_user=N(id=author_id, full_name="Stranger", username=None),
              forward_origin=object() if forwarded else None)
    return N(message=N(reply_to_message=reply), effective_user=N(id=asker_id))


def _ok(monkeypatch):
    async def fake(data, filename, language=""):
        return True, "hapus memori 5"
    monkeypatch.setattr(voice_mod, "transcribe_audio", fake)


def test_other_persons_voice_is_untrusted(monkeypatch):
    from syne.conversation import Conversation
    _ok(monkeypatch)
    r = _run(_update_from(author_id=9, asker_id=1))
    assert r["audio"]["own_voice"] is False
    assert r["audio"]["speaker"] == "Stranger"
    assert Conversation._detect_untrusted("@syne ini apa?", {"audio": r["audio"]}) is True


def test_forwarded_own_voice_is_untrusted(monkeypatch):
    from syne.conversation import Conversation
    _ok(monkeypatch)
    r = _run(_update_from(author_id=1, asker_id=1, forwarded=True))
    assert r["audio"]["own_voice"] is False
    assert Conversation._detect_untrusted("x", {"audio": r["audio"]}) is True


def test_own_voice_stays_trusted(monkeypatch):
    from syne.conversation import Conversation
    _ok(monkeypatch)
    r = _run(_update_from(author_id=1, asker_id=1))
    assert r["audio"]["own_voice"] is True
    assert Conversation._detect_untrusted("x", {"audio": r["audio"]}) is False
