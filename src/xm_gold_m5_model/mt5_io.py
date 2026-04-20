from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd


TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}

TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


@dataclass(slots=True)
class Mt5ConnectionSettings:
    terminal_path: str | None = None
    login: int | None = None
    password: str | None = None
    server: str | None = None


@dataclass(slots=True)
class SymbolSummary:
    symbol: str
    description: str
    path: str
    digits: int
    point: float
    volume_min: float
    volume_step: float
    trade_contract_size: float
    spread_float: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class TradeExecutionResult:
    ok: bool
    symbol: str
    action: str
    volume: float
    order_ticket: int | None
    deal_ticket: int | None
    requested_price: float | None
    executed_price: float | None
    stop_loss: float | None
    take_profit: float | None
    retcode: int | None
    comment: str
    raw: dict

    def to_dict(self) -> dict:
        return asdict(self)


def initialize_mt5(settings: Mt5ConnectionSettings) -> None:
    kwargs: dict = {}
    if settings.terminal_path:
        kwargs["path"] = settings.terminal_path
    if settings.login is not None:
        kwargs["login"] = settings.login
    if settings.password is not None:
        kwargs["password"] = settings.password
    if settings.server is not None:
        kwargs["server"] = settings.server

    ok = mt5.initialize(**kwargs) if kwargs else mt5.initialize()
    if not ok:
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")


def shutdown_mt5() -> None:
    mt5.shutdown()


def get_account_snapshot() -> dict:
    account = mt5.account_info()
    if account is None:
        return {}
    return account._asdict()


def is_demo_account() -> tuple[bool, dict]:
    snapshot = get_account_snapshot()
    if not snapshot:
        return False, {}

    trade_mode = snapshot.get("trade_mode")
    server = str(snapshot.get("server", "") or "").lower()
    name = str(snapshot.get("name", "") or "").lower()
    company = str(snapshot.get("company", "") or "").lower()

    demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    if trade_mode == demo_mode:
        return True, snapshot

    # Fallback for brokers/bridges that may not map trade_mode as expected.
    text_hints = " ".join([server, name, company])
    if "demo" in text_hints:
        return True, snapshot

    return False, snapshot


def get_open_positions(symbol: str | None = None, magic: int | None = None) -> list[dict]:
    positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
    if positions is None:
        return []

    rows = []
    for position in positions:
        row = position._asdict()
        if magic is not None and int(row.get("magic", 0) or 0) != int(magic):
            continue
        rows.append(row)
    return rows


def _normalize_volume(symbol: str, volume: float) -> float:
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"symbol_info failed for {symbol}: {mt5.last_error()}")

    min_volume = float(info.volume_min)
    max_volume = float(info.volume_max)
    step = float(info.volume_step)
    if step <= 0:
        step = 0.01

    clipped = max(min_volume, min(float(volume), max_volume))
    steps = round((clipped - min_volume) / step)
    normalized = min_volume + (steps * step)
    return round(max(min_volume, min(normalized, max_volume)), 8)


def send_market_order(
    *,
    symbol: str,
    action: str,
    volume: float,
    stop_loss: float,
    take_profit: float,
    deviation_points: int = 30,
    magic: int = 900510,
    comment: str = "xm-gold-m5-demo",
) -> TradeExecutionResult:
    action_upper = str(action or "").upper()
    if action_upper not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported action for market order: {action}")

    ensure_symbol_selected(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError(f"symbol_info_tick failed for {symbol}: {mt5.last_error()}")

    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"symbol_info failed for {symbol}: {mt5.last_error()}")

    normalized_volume = _normalize_volume(symbol, volume)
    side_is_buy = action_upper == "BUY"
    requested_price = float(tick.ask if side_is_buy else tick.bid)
    order_type = mt5.ORDER_TYPE_BUY if side_is_buy else mt5.ORDER_TYPE_SELL

    digits = int(info.digits)
    stop_loss = round(float(stop_loss), digits)
    take_profit = round(float(take_profit), digits)
    requested_price = round(float(requested_price), digits)

    if side_is_buy and not (stop_loss < requested_price < take_profit):
        raise ValueError(
            f"Invalid BUY protection levels: sl={stop_loss}, price={requested_price}, tp={take_profit}"
        )
    if (not side_is_buy) and not (take_profit < requested_price < stop_loss):
        raise ValueError(
            f"Invalid SELL protection levels: tp={take_profit}, price={requested_price}, sl={stop_loss}"
        )

    filling_candidates = [
        getattr(mt5, "ORDER_FILLING_IOC", None),
        getattr(mt5, "ORDER_FILLING_RETURN", None),
        getattr(mt5, "ORDER_FILLING_FOK", None),
    ]

    last_result = None
    for filling_mode in [mode for mode in filling_candidates if mode is not None]:
        request_payload = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": normalized_volume,
            "type": order_type,
            "price": requested_price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": int(deviation_points),
            "magic": int(magic),
            "comment": str(comment)[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }
        result = mt5.order_send(request_payload)
        if result is None:
            raise RuntimeError(f"order_send returned None: {mt5.last_error()}")

        result_dict = result._asdict()
        last_result = result_dict
        retcode_done = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        if int(result_dict.get("retcode", -1)) == int(retcode_done):
            return TradeExecutionResult(
                ok=True,
                symbol=symbol,
                action=action_upper,
                volume=float(normalized_volume),
                order_ticket=int(result_dict.get("order") or 0) or None,
                deal_ticket=int(result_dict.get("deal") or 0) or None,
                requested_price=requested_price,
                executed_price=float(result_dict.get("price") or 0.0) or requested_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                retcode=int(result_dict.get("retcode") or 0),
                comment=str(result_dict.get("comment") or "done"),
                raw=result_dict,
            )

    return TradeExecutionResult(
        ok=False,
        symbol=symbol,
        action=action_upper,
        volume=float(normalized_volume),
        order_ticket=None,
        deal_ticket=None,
        requested_price=requested_price,
        executed_price=None,
        stop_loss=stop_loss,
        take_profit=take_profit,
        retcode=int((last_result or {}).get("retcode") or 0) if last_result else None,
        comment=str((last_result or {}).get("comment") or "order_send_failed"),
        raw=last_result or {},
    )


def list_gold_symbols() -> list[SymbolSummary]:
    symbols = mt5.symbols_get()
    if symbols is None:
        raise RuntimeError(f"symbols_get failed: {mt5.last_error()}")

    filtered = []
    for symbol in symbols:
        haystack = " ".join(
            [
                symbol.name or "",
                getattr(symbol, "description", "") or "",
                getattr(symbol, "path", "") or "",
            ]
        ).upper()
        if "XAU" not in haystack and "GOLD" not in haystack:
            continue

        info = mt5.symbol_info(symbol.name)
        if info is None:
            continue

        filtered.append(
            SymbolSummary(
                symbol=info.name,
                description=info.description or "",
                path=info.path or "",
                digits=int(info.digits),
                point=float(info.point),
                volume_min=float(info.volume_min),
                volume_step=float(info.volume_step),
                trade_contract_size=float(info.trade_contract_size),
                spread_float=bool(info.spread_float),
            )
        )

    return sorted(filtered, key=lambda item: item.symbol)


def resolve_symbol_name(explicit_symbol: str | None = None) -> str:
    if explicit_symbol:
        info = mt5.symbol_info(explicit_symbol)
        if info is None:
            raise ValueError(f"Symbol not found in MT5: {explicit_symbol}")
        return explicit_symbol

    candidates = [item.symbol for item in list_gold_symbols()]
    if not candidates:
        raise ValueError("No gold-related symbols found in the current MT5 account.")

    priorities = ["XAUUSD", "XAUUSD.", "XAUUSDm", "GOLD", "GOLD."]
    upper_map = {name.upper(): name for name in candidates}
    for preferred in priorities:
        for candidate_upper, original in upper_map.items():
            if candidate_upper == preferred.upper():
                return original
        for candidate_upper, original in upper_map.items():
            if candidate_upper.startswith(preferred.upper()):
                return original

    return candidates[0]


def ensure_symbol_selected(symbol: str) -> None:
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"symbol_select failed for {symbol}: {mt5.last_error()}")


def _export_rates_single(symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
    tf = TIMEFRAME_MAP.get(timeframe.upper())
    if tf is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    ensure_symbol_selected(symbol)
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"symbol_info failed for {symbol}: {mt5.last_error()}")

    rates = mt5.copy_rates_range(symbol, tf, start, end)
    if rates is None:
        raise RuntimeError(f"copy_rates_range failed for {symbol}: {mt5.last_error()}")
    frame = pd.DataFrame(rates)
    if frame.empty:
        return frame

    frame["timestamp"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    frame["spread_points"] = frame["spread"]
    frame["spread"] = frame["spread_points"] * float(info.point)
    frame = frame.rename(columns={"real_volume": "real_volume_mt5"})
    frame = frame[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "tick_volume",
            "spread",
            "spread_points",
            "real_volume_mt5",
        ]
    ].copy()
    return frame


def _chunk_size_for_timeframe(timeframe: str) -> timedelta:
    tf = timeframe.upper()
    minutes = TIMEFRAME_MINUTES.get(tf)
    if minutes is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if minutes <= 5:
        return timedelta(days=45)
    if minutes <= 15:
        return timedelta(days=120)
    return timedelta(days=3650)


def export_rates(symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
    chunk_size = _chunk_size_for_timeframe(timeframe)
    current_start = start
    chunks: list[pd.DataFrame] = []

    while current_start < end:
        current_end = min(end, current_start + chunk_size)
        chunk = _export_rates_single(symbol, timeframe, current_start, current_end)
        if not chunk.empty:
            chunks.append(chunk)
        current_start = current_end

    if not chunks:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "tick_volume",
                "spread",
                "spread_points",
                "real_volume_mt5",
            ]
        )

    merged = pd.concat(chunks, ignore_index=True)
    merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return merged


def get_recent_rates(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    tf = TIMEFRAME_MAP.get(timeframe.upper())
    if tf is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if count <= 0:
        raise ValueError("count must be positive")

    ensure_symbol_selected(symbol)
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"symbol_info failed for {symbol}: {mt5.last_error()}")

    end = datetime.now(timezone.utc)
    rates = mt5.copy_rates_from(symbol, tf, end, count)
    if rates is None:
        raise RuntimeError(f"copy_rates_from failed for {symbol}: {mt5.last_error()}")

    frame = pd.DataFrame(rates)
    if frame.empty:
        return frame

    frame["timestamp"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    frame["spread_points"] = frame["spread"]
    frame["spread"] = frame["spread_points"] * float(info.point)
    frame = frame.rename(columns={"real_volume": "real_volume_mt5"})
    frame = frame[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "tick_volume",
            "spread",
            "spread_points",
            "real_volume_mt5",
        ]
    ].copy()
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return frame


def save_frame(frame: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    return path
