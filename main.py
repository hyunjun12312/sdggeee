"""FVG 전략 실행 예시.

사용법:
    python main.py                      # 합성 데이터로 데모 실행
    python main.py AAPL 2023-01-01      # yfinance로 데이터 받아 실행 (설치 시)
"""
import sys
import numpy as np
import pandas as pd

from fvg import detect_fvgs
from strategy import backtest_fvg


def synthetic_ohlc(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.linspace(0, 20, n)
    noise = rng.normal(0, 1, n).cumsum()
    close = 100 + drift + noise
    high = close + rng.uniform(0.2, 1.5, n)
    low = close - rng.uniform(0.2, 1.5, n)
    open_ = close + rng.normal(0, 0.3, n)
    # 가격 변화가 큰 캔들일수록 거래량도 크게 생성 → 볼륨 필터가 의미있게 동작
    body = np.abs(np.diff(close, prepend=close[0]))
    volume = rng.uniform(800, 1200, n) + body * 400
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def load_yf(symbol: str, start: str) -> pd.DataFrame:
    import yfinance as yf  # optional
    df = yf.download(symbol, start=start, auto_adjust=True, progress=False)
    df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]]


def main():
    if len(sys.argv) >= 3:
        symbol, start = sys.argv[1], sys.argv[2]
        print(f"Loading {symbol} from {start}...")
        df = load_yf(symbol, start)
    else:
        print("Using synthetic OHLC data...")
        df = synthetic_ohlc()

    fvgs = detect_fvgs(df)
    print(f"Detected FVGs: {len(fvgs)} "
          f"(bull={sum(1 for f in fvgs if f.direction=='bull')}, "
          f"bear={sum(1 for f in fvgs if f.direction=='bear')})")

    res = backtest_fvg(
        df,
        ema_fast=20,
        ema_slow=50,
        rr=2.0,
        initial_capital=10_000.0,
        risk_pct=0.01,
        min_volume_ratio=1.2,
        min_gap_atr=0.3,
    )
    print("Backtest summary:", res.summary())
    print("\nLast 5 trades:")
    for t in res.trades[-5:]:
        print(f"  {t.direction:4s} entry={t.entry:.2f} stop={t.stop:.2f} "
              f"tp={t.target:.2f} size={t.size:.4f} pnl={t.pnl_cash:+.2f} "
              f"({t.pnl_r:+.2f}R) [{t.result}]")


if __name__ == "__main__":
    main()
