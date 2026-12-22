"""v1.25.01: times reach the checker in WIB with their date (Riyo 22 Dec 2026)."""

import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from syne import tool_trace as TT
from syne.memory.engine import format_local_time
from syne.tools.db_query import _fmt_dt

WIB = ZoneInfo("Asia/Jakarta")
UTC_DT = datetime(2026, 8, 27, 17, 16, 50, tzinfo=timezone.utc)


def setup_module(_):
    os.environ["TZ"] = "Asia/Jakarta"
    time.tzset()


def test_bare_clock_gets_date():
    e = TT.entry("shell", {}, "stdout:\n13:07:03.886123456\nexit_code: 0")
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    assert e["times"] == [f"{today} 13:07:03 WIB"]
    text, _ = TT.render([e], draft="Jam 13:07:03,886")
    assert f"times: {today} 13:07:03 WIB" in text


def test_utc_converted_to_wib():
    out = "id | created_at\n55375 | 2026-08-27 17:16:50.397046+00:00"
    e = TT.entry("db_query", {}, out)
    assert "2026-08-28 00:16:50 WIB" in e["times"]
    text, _ = TT.render([e], draft="dibuat 28 Agu 2026 00.16 WIB")
    assert "2026-08-28 00:16:50 WIB" in text


def test_log_line_is_not_utc():
    e = TT.entry("shell", {}, "2026-12-21 00:56:24,496 [INFO] x")
    assert e["times"] == ["2026-12-21 00:56:24"]


def test_format_local_time():
    assert format_local_time(UTC_DT, WIB) == "2026-08-28 00:16 WIB"
    assert format_local_time(None, WIB) == ""


def test_db_query_prints_wib():
    assert _fmt_dt(UTC_DT, WIB) == "2026-08-28 00:16:50 WIB"
    assert _fmt_dt(datetime(2026, 8, 28, 0, 16, 50), WIB) == "2026-08-28 00:16:50"
