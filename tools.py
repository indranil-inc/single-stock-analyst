from __future__ import annotations

import math
import yfinance as yf
from crewai.tools import BaseTool


def _is_valid_number(value) -> bool:
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _extract_headline(item: dict) -> str:
    content = item.get("content") if isinstance(item, dict) else None
    if isinstance(content, dict) and content.get("title"):
        return str(content["title"]).strip()
    if isinstance(item, dict) and item.get("title"):
        return str(item["title"]).strip()
    return "Market Update"


def search_tickers(query: str, max_results: int = 8) -> list[dict]:
    """Search Yahoo Finance and return ranked equity matches."""
    cleaned = query.strip()
    if not cleaned:
        return []

    # Direct exchange-suffixed ticker (e.g., RELIANCE.NS, TCS.BO) bypasses menu
    if " " not in cleaned and "." in cleaned:
        symbol = cleaned.upper()
        return [{"symbol": symbol, "name": symbol, "exchange": "Direct"}]

    try:
        quotes = yf.Search(cleaned, max_results=max_results).quotes or []
    except Exception:
        return []

    equities = [
        q for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")
    ]
    candidates = equities or [q for q in quotes if q.get("symbol")]

    def _exchange_priority(item: dict) -> int:
        sym = item["symbol"]
        if sym.endswith(".NS"):
            return 0
        if sym.endswith(".BO"):
            return 1
        return 2

    # Prioritize NSE (.NS), then BSE (.BO), keeping Yahoo relevance order within each
    ranked = sorted(candidates, key=_exchange_priority)

    results = []
    seen = set()
    for item in ranked:
        symbol = item["symbol"]
        if symbol in seen:
            continue
        seen.add(symbol)
        results.append(
            {
                "symbol": symbol,
                "name": item.get("longname") or item.get("shortname") or symbol,
                "exchange": item.get("exchDisp") or item.get("exchange") or "Unknown",
            }
        )
    return results


class SimplePriceTool(BaseTool):
    name: str = "get_price"
    description: str = (
        "Get the latest market price and key 3-month technical indicators "
        "(support/resistance, 20/50 SMA, 14-day RSI, and volume) for a stock ticker."
    )

    def _run(self, ticker: str) -> str:
        symbol = ticker.strip().upper()
        try:
            stock = yf.Ticker(symbol)

            price = None
            currency = "INR"
            try:
                fast = stock.fast_info
                raw_price = getattr(fast, "last_price", None)
                if _is_valid_number(raw_price):
                    price = float(raw_price)
                raw_currency = getattr(fast, "currency", None)
                if raw_currency:
                    currency = str(raw_currency)
            except Exception:
                pass

            hist = stock.history(period="3mo")
            closes = (
                hist["Close"].dropna()
                if not hist.empty and "Close" in hist
                else None
            )

            if price is None and closes is not None and not closes.empty:
                price = float(closes.iloc[-1])

            if price is None:
                return f"Price data unavailable for {symbol}. Ensure the ticker is correct."

            lines = [
                f"Ticker: {symbol}",
                f"Current Price (LTP): {currency} {price:.2f}",
            ]

            if closes is not None and not closes.empty:
                highs = hist["High"].dropna() if "High" in hist else closes
                lows = hist["Low"].dropna() if "Low" in hist else closes
                lines.append(
                    f"3-Month Range: Low {currency} {float(lows.min()):.2f} | "
                    f"High (Resistance) {currency} {float(highs.max()):.2f}"
                )

                if len(closes) >= 20:
                    lines.append(
                        f"20-Day SMA: {currency} {float(closes.tail(20).mean()):.2f}"
                    )
                if len(closes) >= 50:
                    lines.append(
                        f"50-Day SMA: {currency} {float(closes.tail(50).mean()):.2f}"
                    )

                if len(closes) >= 15:
                    delta = closes.diff()
                    avg_gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
                    avg_loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
                    if _is_valid_number(avg_gain) and _is_valid_number(avg_loss):
                        avg_gain_f = float(avg_gain)
                        avg_loss_f = float(avg_loss)
                        if avg_gain_f == 0 and avg_loss_f == 0:
                            rsi = 50.0
                        elif avg_loss_f == 0:
                            rsi = 100.0
                        else:
                            rsi = 100.0 - (100.0 / (1.0 + avg_gain_f / avg_loss_f))
                        lines.append(f"14-Day RSI: {rsi:.1f}")

                if "Volume" in hist:
                    vols = hist["Volume"].dropna()
                    if len(vols) >= 20:
                        avg_vol = float(vols.tail(20).mean())
                        last_vol = float(vols.iloc[-1])
                        if avg_vol > 0:
                            lines.append(
                                f"Latest Volume vs 20-Day Avg: {last_vol / avg_vol:.2f}x"
                            )

            return "\n".join(lines)
        except Exception as exc:
            return f"Price data unavailable for {symbol} ({type(exc).__name__})."


class SimpleNewsTool(BaseTool):
    name: str = "get_news"
    description: str = "Get the 2 most recent news headlines for a stock ticker."

    def _run(self, ticker: str) -> str:
        symbol = ticker.strip().upper()
        try:
            stock = yf.Ticker(symbol)
            news = stock.news or []

            if not news:
                try:
                    news = yf.Search(symbol, news_count=2).news or []
                except Exception:
                    news = []

            if not news:
                return f"No recent news found for {symbol}."

            headlines = [_extract_headline(item) for item in news[:2]]
            return "\n".join(f"- {title}" for title in headlines)
        except Exception as exc:
            return (
                f"News feed unavailable for {symbol} ({type(exc).__name__}). "
                "Focus on price and technical data instead."
            )