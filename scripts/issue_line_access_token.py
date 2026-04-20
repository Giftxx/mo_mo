from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


LINE_ISSUE_TOKEN_URL = "https://api.line.me/v2/oauth/accessToken"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue a short-lived LINE Messaging API channel access token.")
    parser.add_argument("--channel-id", help="LINE channel ID.")
    parser.add_argument("--channel-secret", help="LINE channel secret.")
    parser.add_argument(
        "--channel-id-env",
        default="LINE_CHANNEL_ID",
        help="Environment variable name for the LINE channel ID.",
    )
    parser.add_argument(
        "--channel-secret-env",
        default="LINE_CHANNEL_SECRET",
        help="Environment variable name for the LINE channel secret.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    channel_id = args.channel_id or os.getenv(args.channel_id_env)
    channel_secret = args.channel_secret or os.getenv(args.channel_secret_env)

    if not channel_id:
        raise ValueError(f"Missing LINE channel ID. Set --channel-id or env var {args.channel_id_env}.")
    if not channel_secret:
        raise ValueError(
            f"Missing LINE channel secret. Set --channel-secret or env var {args.channel_secret_env}."
        )

    body = parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": channel_id,
            "client_secret": channel_secret,
        }
    ).encode("utf-8")
    req = request.Request(
        LINE_ISSUE_TOKEN_URL,
        data=body,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    try:
        with request.urlopen(req, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
            print(json.dumps(payload, indent=2))
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LINE token issuance failed with HTTP {exc.code}: {raw}") from exc
    except URLError as exc:
        raise RuntimeError(f"LINE token issuance failed: {exc}") from exc


if __name__ == "__main__":
    main()
