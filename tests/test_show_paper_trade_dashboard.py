from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "show_paper_trade_dashboard.py"
SPEC = importlib.util.spec_from_file_location("show_paper_trade_dashboard", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_load_jsonl_skips_invalid_line(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        "{\"event\":\"paper_close\",\"trade_id\":\"t1\"}\n"
        "{invalid json}\n"
        "\n"
        "{\"event\":\"paper_close\",\"trade_id\":\"t2\"}\n",
        encoding="utf-8",
    )

    events, skipped = MODULE.load_jsonl(journal)

    assert skipped == 1
    assert len(events) == 2
    assert events[0]["trade_id"] == "t1"
    assert events[1]["trade_id"] == "t2"


def test_load_jsonl_strict_raises_on_invalid_line(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    journal.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSONL"):
        MODULE.load_jsonl(journal, strict=True)


def test_build_summary_exposes_skipped_invalid_lines() -> None:
    state = {
        "next_trade_id": 1,
        "open_trade": None,
        "total_signals": 0,
        "total_entries": 0,
        "closed_trades": 0,
        "wins": 0,
        "losses": 0,
        "total_realized_r": 0.0,
    }

    summary = MODULE.build_summary(state, events=[], recent=5, skipped_jsonl_lines=3)

    assert summary["skipped_invalid_jsonl_lines"] == 3
    assert summary["close_events"] == 0
