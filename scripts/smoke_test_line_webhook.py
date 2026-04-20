from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.line_webhook import (  # noqa: E402
    build_latest_targets_index,
    extract_targets,
    parse_webhook_body,
    verify_line_signature,
)


def main() -> None:
    secret = "test-secret"
    payload = {
        "destination": "2009784316",
        "events": [
            {
                "type": "message",
                "message": {"type": "text", "id": "1", "text": "hello"},
                "webhookEventId": "01TESTEVENT",
                "timestamp": 1710000000000,
                "source": {
                    "type": "user",
                    "userId": "U1234567890abcdef1234567890abcdef",
                },
                "replyToken": "test-reply-token",
                "mode": "active",
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    signature = base64.b64encode(hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()).decode("utf-8")

    parsed = parse_webhook_body(body)
    assert verify_line_signature(body, signature, secret)
    targets = extract_targets(parsed)
    index = build_latest_targets_index(targets)

    print(
        json.dumps(
            {
                "signature_ok": True,
                "targets": targets,
                "index": index,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
