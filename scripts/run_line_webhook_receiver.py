from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.line_webhook import (  # noqa: E402
    append_jsonl,
    extract_targets,
    parse_webhook_body,
    verify_line_signature,
    write_latest_targets,
)
from xm_gold_m5_model.line_messaging import (  # noqa: E402
    build_text_message,
    format_line_help_message,
    format_line_status_message,
    format_line_webhook_reply,
    load_line_config,
    send_reply_messages,
)
from xm_gold_m5_model.live_signal import fetch_live_signal_payload  # noqa: E402
from xm_gold_m5_model.mt5_io import Mt5ConnectionSettings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local LINE webhook receiver and capture user IDs.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind. Default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind. Default: 8000")
    parser.add_argument(
        "--path",
        default="/line/webhook",
        help="Webhook path. Default: /line/webhook",
    )
    parser.add_argument("--channel-secret", help="LINE channel secret.")
    parser.add_argument(
        "--channel-secret-env",
        default="LINE_CHANNEL_SECRET",
        help="Environment variable name for the LINE channel secret.",
    )
    parser.add_argument(
        "--webhooks-log",
        default="artifacts/line_webhooks.jsonl",
        help="JSONL file to append raw webhook payloads.",
    )
    parser.add_argument(
        "--targets-log",
        default="artifacts/line_targets.jsonl",
        help="JSONL file to append extracted LINE targets.",
    )
    parser.add_argument(
        "--latest-targets-json",
        default="artifacts/latest_line_targets.json",
        help="JSON file containing the latest unique users/groups/rooms seen so far.",
    )
    parser.add_argument(
        "--auto-reply",
        action="store_true",
        help="Reply automatically when LINE sends a follow/message/join event.",
    )
    parser.add_argument("--line-token", help="LINE channel access token.")
    parser.add_argument("--line-to", help="Optional LINE target ID for push usage; not required for webhook replies.")
    parser.add_argument(
        "--line-token-env",
        default="LINE_CHANNEL_ACCESS_TOKEN",
        help="Environment variable name for the LINE channel access token.",
    )
    parser.add_argument(
        "--line-to-env",
        default="LINE_TO_USER_ID",
        help="Environment variable name for the LINE target ID.",
    )
    parser.add_argument(
        "--status-model",
        default=os.getenv("LINE_STATUS_MODEL_PATH", "artifacts/GOLD_M5_meta_model.joblib"),
        help="Model bundle path for the LINE 'status' command.",
    )
    parser.add_argument(
        "--status-symbol",
        default=os.getenv("LINE_STATUS_SYMBOL", "GOLD"),
        help="MT5 symbol used by the LINE 'status' command.",
    )
    parser.add_argument(
        "--status-timeframe",
        default=os.getenv("LINE_STATUS_TIMEFRAME", "M5"),
        help="Timeframe used by the LINE 'status' command.",
    )
    parser.add_argument(
        "--status-bars",
        type=int,
        default=int(os.getenv("LINE_STATUS_BARS", "5000")),
        help="How many recent bars to load for the LINE 'status' command.",
    )
    parser.add_argument("--terminal-path", help="Optional MT5 terminal executable path for status replies.")
    parser.add_argument("--login", type=int, help="Optional MT5 account login for status replies.")
    parser.add_argument("--password", help="Optional MT5 account password for status replies.")
    parser.add_argument("--server", help="Optional MT5 server name for status replies.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    channel_secret = args.channel_secret or os.getenv(args.channel_secret_env)
    if not channel_secret:
        raise ValueError(
            f"Missing LINE channel secret. Set --channel-secret or env var {args.channel_secret_env}."
        )

    webhook_path = args.path if args.path.startswith("/") else f"/{args.path}"
    webhooks_log = Path(args.webhooks_log)
    targets_log = Path(args.targets_log)
    latest_targets_json = Path(args.latest_targets_json)
    line_config = None
    if args.auto_reply:
        line_config = load_line_config(
            token=args.line_token,
            to=args.line_to,
            token_env=args.line_token_env,
            to_env=args.line_to_env,
            require_to=False,
        )
    status_model_path = Path(args.status_model)
    mt5_settings = Mt5ConnectionSettings(
        terminal_path=args.terminal_path,
        login=args.login,
        password=args.password,
        server=args.server,
    )

    def build_reply_text(event: dict, target_record: dict) -> str:
        if event.get("type") != "message":
            return format_line_webhook_reply(event, target_record)

        message = event.get("message", {}) or {}
        if message.get("type") != "text":
            return "Unsupported message type. Send 'status' or 'help'."

        text = str(message.get("text", "")).strip().lower()
        if text == "status":
            try:
                payload = fetch_live_signal_payload(
                    model_path=status_model_path,
                    symbol=args.status_symbol,
                    timeframe=args.status_timeframe,
                    bars=args.status_bars,
                    mt5_settings=mt5_settings,
                )
                return format_line_status_message(payload)
            except Exception as exc:
                return f"STATUS ERROR\n{exc}"
        if text in {"help", "?"}:
            return format_line_help_message()
        return "Unknown command. Send 'status' or 'help'."

    class Handler(BaseHTTPRequestHandler):
        server_version = "LineWebhookReceiver/1.0"

        def do_POST(self) -> None:  # noqa: N802
            if self.path != webhook_path:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"not found")
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length)
            signature = self.headers.get("x-line-signature", "")

            if not verify_line_signature(body, signature, channel_secret):
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"invalid signature")
                return

            payload = parse_webhook_body(body)
            append_jsonl(webhooks_log, payload)

            targets = extract_targets(payload)
            all_targets: list[dict] = []
            if targets_log.exists():
                with targets_log.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if line:
                            all_targets.append(json.loads(line))

            for item in targets:
                append_jsonl(targets_log, item)
                all_targets.append(item)

            write_latest_targets(latest_targets_json, all_targets)

            events = payload.get("events", [])
            for event, item in zip(events, targets):
                print(json.dumps(item, ensure_ascii=False, indent=2))
                if line_config is not None and event.get("type") in {"follow", "message", "join"}:
                    reply_token = event.get("replyToken")
                    if reply_token:
                        text = build_reply_text(event, item)
                        try:
                            send_reply_messages(line_config, reply_token, [build_text_message(text)])
                        except Exception as exc:
                            print(json.dumps({"reply_error": str(exc), "event_type": event.get("type")}, ensure_ascii=False))

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                payload = {
                    "status": "ok",
                    "webhook_path": webhook_path,
                    "latest_targets_json": str(latest_targets_json),
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return

            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"not found")

        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": args.port,
                "webhook_path": webhook_path,
                "webhooks_log": str(webhooks_log),
                "targets_log": str(targets_log),
                "latest_targets_json": str(latest_targets_json),
            },
            indent=2,
        )
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
