import json
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests


BYBIT_BASE = os.getenv("BYBIT_BASE_URL", "https://api.bybit.com")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "120"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "80"))
MIN_TURNOVER_24H = float(os.getenv("MIN_TURNOVER_24H", "5000000"))
MAX_LISTING_AGE_DAYS = int(os.getenv("MAX_LISTING_AGE_DAYS", "14"))
MIN_15M_PCT = float(os.getenv("MIN_15M_PCT", "4.0"))
MIN_30M_PCT = float(os.getenv("MIN_30M_PCT", "6.0"))
MIN_VOL_RATIO = float(os.getenv("MIN_VOL_RATIO", "1.8"))
MAX_DISTANCE_FROM_HIGH_PCT = float(os.getenv("MAX_DISTANCE_FROM_HIGH_PCT", "7.0"))
ALERT_COOLDOWN_MIN = int(os.getenv("ALERT_COOLDOWN_MIN", "90"))
STATE_FILE = os.getenv("STATE_FILE", "bybit_radar_state.json")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "15"))
CATEGORY = os.getenv("BYBIT_CATEGORY", "linear")
QUOTE_COIN = os.getenv("QUOTE_COIN", "USDT")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("bybit-radar")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "bybit-radar-bot/1.0"})


@dataclass
class SymbolSnapshot:
    symbol: str
    last_price: float
    turnover_24h: float
    volume_24h: float
    price_24h_pct: float
    funding_rate: Optional[float]
    launch_time_ms: Optional[int]


@dataclass
class Signal:
    symbol: str
    score: float
    last_price: float
    listing_age_days: Optional[float]
    price_15m_pct: float
    price_30m_pct: float
    volume_ratio: float
    distance_from_high_pct: float
    turnover_24h: float
    price_24h_pct: float
    reasoning: List[str]


class BybitRadarBot:
    def __init__(self) -> None:
        self.state = self._load_state()

    def _request(self, path: str, params: Dict) -> Dict:
        url = f"{BYBIT_BASE}{path}"
        resp = SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if str(data.get("retCode")) != "0":
            raise RuntimeError(f"Bybit error on {path}: {data}")
        return data["result"]

    def _load_state(self) -> Dict:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"alerts": {}}

    def _save_state(self) -> None:
        tmp = f"{STATE_FILE}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, STATE_FILE)

    def fetch_instruments(self) -> Dict[str, Dict]:
        cursor = None
        out: Dict[str, Dict] = {}
        while True:
            params = {"category": CATEGORY, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            data = self._request("/v5/market/instruments-info", params)
            for item in data.get("list", []):
                if item.get("status") != "Trading":
                    continue
                if item.get("quoteCoin") != QUOTE_COIN:
                    continue
                out[item["symbol"]] = item
            cursor = data.get("nextPageCursor")
            if not cursor:
                break
        return out

    def fetch_tickers(self) -> Dict[str, SymbolSnapshot]:
        data = self._request("/v5/market/tickers", {"category": CATEGORY})
        out: Dict[str, SymbolSnapshot] = {}
        for item in data.get("list", []):
            symbol = item["symbol"]
            try:
                out[symbol] = SymbolSnapshot(
                    symbol=symbol,
                    last_price=float(item.get("lastPrice") or 0.0),
                    turnover_24h=float(item.get("turnover24h") or 0.0),
                    volume_24h=float(item.get("volume24h") or 0.0),
                    price_24h_pct=float(item.get("price24hPcnt") or 0.0) * 100.0,
                    funding_rate=float(item["fundingRate"]) if item.get("fundingRate") not in (None, "") else None,
                    launch_time_ms=None,
                )
            except (TypeError, ValueError):
                continue
        return out

    def fetch_klines(self, symbol: str, interval: str = "5", limit: int = 24) -> List[Tuple[int, float, float, float, float, float]]:
        data = self._request(
            "/v5/market/kline",
            {"category": CATEGORY, "symbol": symbol, "interval": interval, "limit": limit},
        )
        rows = []
        for row in data.get("list", []):
            # Bybit returns reverse-sorted arrays: startTime, open, high, low, close, volume, turnover
            rows.append(
                (
                    int(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                )
            )
        rows.sort(key=lambda x: x[0])
        return rows

    @staticmethod
    def _pct_change(a: float, b: float) -> float:
        if a <= 0:
            return 0.0
        return (b / a - 1.0) * 100.0

    def analyze_symbol(self, snapshot: SymbolSnapshot, instrument: Dict) -> Optional[Signal]:
        if snapshot.turnover_24h < MIN_TURNOVER_24H:
            return None

        launch_time_raw = instrument.get("launchTime")
        launch_time_ms = int(launch_time_raw) if launch_time_raw else None
        snapshot.launch_time_ms = launch_time_ms

        listing_age_days = None
        if launch_time_ms:
            listing_age_days = max((time.time() * 1000 - launch_time_ms) / 1000 / 86400, 0.0)
            if listing_age_days > MAX_LISTING_AGE_DAYS:
                return None

        klines = self.fetch_klines(snapshot.symbol, interval="5", limit=24)
        if len(klines) < 12:
            return None

        closes = [x[4] for x in klines]
        vols = [x[5] for x in klines]
        last_price = closes[-1]
        high_2h = max(x[2] for x in klines[-24:])
        price_15m_pct = self._pct_change(closes[-4], closes[-1])
        price_30m_pct = self._pct_change(closes[-7], closes[-1])
        recent_vol = sum(vols[-3:])
        baseline_vol = sum(vols[-12:-3]) / 3.0 if sum(vols[-12:-3]) > 0 else 0.0
        volume_ratio = recent_vol / baseline_vol if baseline_vol > 0 else 0.0
        distance_from_high_pct = ((high_2h - last_price) / high_2h * 100.0) if high_2h > 0 else 100.0

        conditions = []
        if price_15m_pct >= MIN_15M_PCT:
            conditions.append(f"15m +{price_15m_pct:.1f}%")
        if price_30m_pct >= MIN_30M_PCT:
            conditions.append(f"30m +{price_30m_pct:.1f}%")
        if volume_ratio >= MIN_VOL_RATIO:
            conditions.append(f"vol x{volume_ratio:.1f}")
        if distance_from_high_pct <= MAX_DISTANCE_FROM_HIGH_PCT:
            conditions.append(f"near high ({distance_from_high_pct:.1f}% below)")
        if listing_age_days is not None:
            conditions.append(f"new listing {listing_age_days:.1f}d")

        if not (
            price_15m_pct >= MIN_15M_PCT
            and price_30m_pct >= MIN_30M_PCT
            and volume_ratio >= MIN_VOL_RATIO
            and distance_from_high_pct <= MAX_DISTANCE_FROM_HIGH_PCT
        ):
            return None

        score = 0.0
        score += min(price_15m_pct * 1.6, 25)
        score += min(price_30m_pct * 1.2, 25)
        score += min(volume_ratio * 8, 25)
        score += max(0.0, 12 - distance_from_high_pct)
        if listing_age_days is not None:
            score += max(0.0, 13 - listing_age_days)
        score = min(score, 100.0)

        return Signal(
            symbol=snapshot.symbol,
            score=score,
            last_price=snapshot.last_price or last_price,
            listing_age_days=listing_age_days,
            price_15m_pct=price_15m_pct,
            price_30m_pct=price_30m_pct,
            volume_ratio=volume_ratio,
            distance_from_high_pct=distance_from_high_pct,
            turnover_24h=snapshot.turnover_24h,
            price_24h_pct=snapshot.price_24h_pct,
            reasoning=conditions,
        )

    def should_alert(self, signal: Signal) -> bool:
        alerts = self.state.setdefault("alerts", {})
        now = time.time()
        last_ts = alerts.get(signal.symbol, 0)
        if now - last_ts < ALERT_COOLDOWN_MIN * 60:
            return False
        alerts[signal.symbol] = now
        return True

    def send_telegram(self, text: str) -> None:
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            logger.info("Telegram not configured; message:\n%s", text)
            return
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = SESSION.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()

    @staticmethod
    def format_signal(signal: Signal) -> str:
        age = f"{signal.listing_age_days:.1f}d" if signal.listing_age_days is not None else "n/a"
        turnover_m = signal.turnover_24h / 1_000_000
        reasons = " • ".join(signal.reasoning)
        return (
            f"🚨 <b>Bybit Radar Signal</b>\n"
            f"<b>{signal.symbol}</b>\n"
            f"Price: <b>{signal.last_price:.8f}</b>\n"
            f"Score: <b>{signal.score:.1f}/100</b>\n"
            f"Listing age: <b>{age}</b>\n"
            f"15m: <b>+{signal.price_15m_pct:.2f}%</b>\n"
            f"30m: <b>+{signal.price_30m_pct:.2f}%</b>\n"
            f"24h: <b>{signal.price_24h_pct:+.2f}%</b>\n"
            f"Volume accel: <b>x{signal.volume_ratio:.2f}</b>\n"
            f"24h turnover: <b>${turnover_m:.1f}M</b>\n"
            f"Distance from 2h high: <b>{signal.distance_from_high_pct:.2f}%</b>\n"
            f"Why now: {reasons}\n\n"
            f"Plan: wait for pullback / avoid chasing full candle."
        )

    def scan_once(self) -> List[Signal]:
        instruments = self.fetch_instruments()
        tickers = self.fetch_tickers()

        candidates = [
            t for sym, t in tickers.items()
            if sym in instruments and t.turnover_24h >= MIN_TURNOVER_24H
        ]
        candidates.sort(key=lambda x: x.turnover_24h, reverse=True)
        candidates = candidates[:MAX_SYMBOLS]

        logger.info("Scanning %s symbols", len(candidates))
        signals: List[Signal] = []
        for snap in candidates:
            try:
                signal = self.analyze_symbol(snap, instruments[snap.symbol])
                if signal:
                    signals.append(signal)
            except Exception as exc:
                logger.warning("Failed %s: %s", snap.symbol, exc)
            time.sleep(0.08)

        signals.sort(key=lambda s: s.score, reverse=True)
        return signals

    def run_forever(self) -> None:
        logger.info("Bybit radar started")
        while True:
            try:
                signals = self.scan_once()
                for signal in signals:
                    if self.should_alert(signal):
                        self.send_telegram(self.format_signal(signal))
                self._save_state()
                logger.info("Found %s signals", len(signals))
            except KeyboardInterrupt:
                logger.info("Stopped by user")
                break
            except Exception as exc:
                logger.exception("Main loop error: %s", exc)
            time.sleep(SCAN_INTERVAL_SEC)


def main() -> None:
    bot = BybitRadarBot()
    bot.run_forever()


if __name__ == "__main__":
    main()
