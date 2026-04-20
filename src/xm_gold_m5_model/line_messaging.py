from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError


LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_REPLY_URL = "https://api.line.me/v2/bot/message/reply"


@dataclass(slots=True)
class LineMessagingConfig:
    channel_access_token: str
    to: str | None = None


def load_line_config(
    token: str | None = None,
    to: str | None = None,
    token_env: str = "LINE_CHANNEL_ACCESS_TOKEN",
    to_env: str = "LINE_TO_USER_ID",
    require_to: bool = True,
) -> LineMessagingConfig:
    resolved_token = token or os.getenv(token_env)
    resolved_to = to or os.getenv(to_env)

    if not resolved_token:
        raise ValueError(
            f"Missing LINE channel access token. Set --line-token or env var {token_env}."
        )
    if require_to and not resolved_to:
        raise ValueError(
            f"Missing LINE target user/group/room ID. Set --line-to or env var {to_env}."
        )

    return LineMessagingConfig(channel_access_token=resolved_token, to=resolved_to)


def build_text_message(text: str) -> dict[str, Any]:
    return {
        "type": "text",
        "text": text,
    }


def send_push_messages(config: LineMessagingConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    if not config.to:
        raise ValueError("LINE push requires a target user/group/room ID.")
    payload = {
        "to": config.to,
        "messages": messages,
    }
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        LINE_PUSH_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {config.channel_access_token}",
            "Content-Type": "application/json",
        },
    )

    try:
        with request.urlopen(req, timeout=20) as response:
            raw = response.read().decode("utf-8")
            return {
                "status": response.status,
                "body": json.loads(raw) if raw else {},
            }
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LINE push failed with HTTP {exc.code}: {raw}") from exc
    except URLError as exc:
        raise RuntimeError(f"LINE push failed: {exc}") from exc


def send_reply_messages(config: LineMessagingConfig, reply_token: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "replyToken": reply_token,
        "messages": messages,
    }
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        LINE_REPLY_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {config.channel_access_token}",
            "Content-Type": "application/json",
        },
    )

    try:
        with request.urlopen(req, timeout=20) as response:
            raw = response.read().decode("utf-8")
            return {
                "status": response.status,
                "body": json.loads(raw) if raw else {},
            }
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LINE reply failed with HTTP {exc.code}: {raw}") from exc
    except URLError as exc:
        raise RuntimeError(f"LINE reply failed: {exc}") from exc


def format_line_trade_message(payload: dict) -> str:
    signal = payload["signal"]
    lines = [
        f"TRADE ALERT {payload['symbol']} {payload['timeframe']}",
        f"Bias: {signal.get('market_bias', 'neutral').upper()} | Action: {signal.get('action', signal['direction'].upper())}",
        f"Setup: {signal['setup_name']} | Side: {signal['direction'].upper()}",
        f"Entry: {signal['entry_min']:.2f} - {signal['entry_max']:.2f}",
        f"SL: {signal['stop_loss']:.2f}",
        f"TP1: {signal['take_profit_1']:.2f}",
        f"TP2: {signal['take_profit_2']:.2f}",
        f"Prob: {signal['probability']:.3f} | ExpR: {signal.get('expected_r', 0.0):.2f} | RR: {signal['reward_to_risk']:.2f}",
        f"Bar: {payload['latest_bar_timestamp']}",
    ]
    return "\n".join(lines)


def format_line_webhook_reply(event: dict[str, Any], target_record: dict[str, Any]) -> str:
    source_type = target_record.get("source_type") or "unknown"
    lines = [
        "Webhook connected successfully.",
        f"Event: {event.get('type', 'unknown')} | Source: {source_type}",
        "Your LINE target ID was captured on the local bot server.",
        "You can now use this ID for push alerts.",
        "Send 'status' to get the latest signal summary.",
    ]
    return "\n".join(lines)


def format_line_status_message(payload: dict) -> str:
    signal = payload["signal"]
    lines = [
        f"STATUS {payload['symbol']} {payload['timeframe']}",
        f"Bar: {payload['latest_bar_timestamp']}",
        f"Close: {payload['latest_close']:.2f} | Spread: {payload['latest_spread']:.2f}",
        f"Bias: {signal.get('market_bias', 'neutral').upper()} | Action: {signal.get('action', 'WAIT')}",
    ]

    if signal["signal_state"] == "trade":
        lines.extend(
            [
                f"Setup: {signal['setup_name']} | Side: {signal['direction'].upper()}",
                f"Entry: {signal['entry_min']:.2f} - {signal['entry_max']:.2f}",
                f"SL: {signal['stop_loss']:.2f}",
                f"TP1: {signal['take_profit_1']:.2f}",
                f"TP2: {signal['take_profit_2']:.2f}",
                f"Prob: {signal['probability']:.3f} | ExpR: {signal.get('expected_r', 0.0):.2f} | RR: {signal['reward_to_risk']:.2f}",
            ]
        )
    else:
        lines.append(f"Reason: {signal.get('reason', 'unknown')}")
        if "blocked_action" in signal:
            lines.append(f"Preview: {signal['blocked_action']} | Setup: {signal.get('setup_name', 'none')}")
        if "probability" in signal and "threshold" in signal:
            lines.append(
                f"Prob: {signal['probability']:.3f}/{signal['threshold']:.3f} | "
                f"ExpR: {signal.get('expected_r', 0.0):.2f}/{signal.get('expected_r_threshold', 0.0):.2f}"
            )

    return "\n".join(lines)


def format_line_help_message() -> str:
    return "\n".join(
        [
            "Available commands:",
            "- status : get the latest live signal summary",
            "- help : show this message",
        ]
    )
