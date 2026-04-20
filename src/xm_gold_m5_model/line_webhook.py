from __future__ import annotations

import base64
import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class LineWebhookConfig:
    channel_secret: str
    webhook_path: str = "/line/webhook"


def verify_line_signature(body: bytes, signature: str, channel_secret: str) -> bool:
    digest = hmac.new(channel_secret.encode("utf-8"), body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, signature or "")


def parse_webhook_body(body: bytes) -> dict[str, Any]:
    return json.loads(body.decode("utf-8"))


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    return target


def extract_targets(payload: dict[str, Any]) -> list[dict[str, Any]]:
    destination = payload.get("destination")
    events = payload.get("events", [])
    extracted: list[dict[str, Any]] = []

    for event in events:
        source = event.get("source", {}) or {}
        record = {
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "destination": destination,
            "webhook_event_id": event.get("webhookEventId"),
            "event_type": event.get("type"),
            "event_timestamp": event.get("timestamp"),
            "source_type": source.get("type"),
            "user_id": source.get("userId"),
            "group_id": source.get("groupId"),
            "room_id": source.get("roomId"),
            "reply_token": event.get("replyToken"),
        }
        extracted.append(record)

    return extracted


def build_latest_targets_index(targets: list[dict[str, Any]]) -> dict[str, Any]:
    latest_user: dict[str, Any] = {}
    latest_group: dict[str, Any] = {}
    latest_room: dict[str, Any] = {}

    for item in targets:
        user_id = item.get("user_id")
        group_id = item.get("group_id")
        room_id = item.get("room_id")
        if user_id:
            latest_user[user_id] = item
        if group_id:
            latest_group[group_id] = item
        if room_id:
            latest_room[room_id] = item

    return {
        "users": list(latest_user.values()),
        "groups": list(latest_group.values()),
        "rooms": list(latest_room.values()),
    }


def write_latest_targets(path: str | Path, targets: list[dict[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "targets": build_latest_targets_index(targets),
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
