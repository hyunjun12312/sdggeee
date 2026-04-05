"""FVG 전략 백테스트 — 파라미터 스윕 + 여러 시장 환경."""
import numpy as np
import pandas as pd

from fvg import detect_fvgs
from strategy import backtest_fvg


def make_market(kind: str, n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if kind == "trend_up":
        drift = np.linspace(0, 60, n)
    elif kind == "trend_down":
        drift = np.linspace(0, -40, n)
    elif kind == "range":
        drift = 10 * np.sin(np.linspace(0, 8 * np.pi, n))
    else:  # mixed
        drift = np.concatenate([
            np.linspace(0, 30, n // 2),
            np.linspace(30, 10, n - n // 2),
        ])
    noise = rng.normal(0, 1, n).cumsum() * 0.5
    close = 100 + drift + noise
    high = close + rng.uniform(0.3, 1.8, n)
    low = close - rng.uniform(0.3, 1.8, n)
    open_ = close + rng.normal(0, 0.4, n)
    body = np.abs(np.diff(close, prepend=close[0]))
    volume = rng.uniform(800, 1200, n) + body * 500
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def fmt(v):
    if isinstance(v, float):
        return f"{v:10.3f}"
    return f"{v:>10}"


def run_sweep():
    print("=" * 92)
    print("FVG STRATEGY BACKTEST")
    print("=" * 92)

    markets = ["trend_up", "trend_down", "range", "mixed"]

    # 1) 시장 환경별 기본 파라미터 성능
    print("\n[1] Market regime comparison (default params: rr=2, risk=1%, vol>=1.2, gap>=0.3*ATR)")
    print("-" * 92)
    hdr = f"{'market':<12}{'trades':>8}{'tp':>6}{'sl':>6}{'win%':>8}" \
          f"{'pnl($)':>12}{'pnl(R)':>10}{'ord_vol':>12}{'notional($)':>16}"
    print(hdr)
    print("-" * 92)
    for m in markets:
        df = make_market(m)
        res = backtest_fvg(df)
        s = res.summary()
        print(f"{m:<12}{s['trades']:>8}{s['tp']:>6}{s['sl']:>6}"
              f"{s['win_rate']*100:>7.1f}%{float(s['total_pnl_cash']):>12.2f}"
              f"{float(s['total_pnl_R']):>10.2f}"
              f"{float(s['total_order_volume']):>12.1f}"
              f"{float(s['total_notional']):>16.0f}")

    # 2) RR 스윕 (mixed 시장)
    print("\n[2] RR sweep on 'mixed' market")
    print("-" * 92)
    df = make_market("mixed")
    print(f"{'rr':>6}{'trades':>8}{'win%':>8}{'pnl($)':>12}{'pnl(R)':>10}{'ord_vol':>12}")
    for rr in [1.0, 1.5, 2.0, 2.5, 3.0]:
        res = backtest_fvg(df, rr=rr)
        s = res.summary()
        print(f"{rr:>6.1f}{s['trades']:>8}{s['win_rate']*100:>7.1f}%"
              f"{float(s['total_pnl_cash']):>12.2f}{float(s['total_pnl_R']):>10.2f}"
              f"{float(s['total_order_volume']):>12.1f}")

    # 3) 볼륨 필터 스윕
    print("\n[3] Volume-ratio filter sweep on 'trend_up' market (rr=2)")
    print("-" * 92)
    df = make_market("trend_up")
    print(f"{'vol>=':>7}{'trades':>8}{'win%':>8}{'pnl($)':>12}{'pnl(R)':>10}")
    for v in [1.0, 1.2, 1.5, 1.8, 2.0]:
        res = backtest_fvg(df, min_volume_ratio=v)
        s = res.summary()
        print(f"{v:>7.2f}{s['trades']:>8}{s['win_rate']*100:>7.1f}%"
              f"{float(s['total_pnl_cash']):>12.2f}{float(s['total_pnl_R']):>10.2f}")

    # 4) Gap/ATR 품질 필터 스윕
    print("\n[4] Gap/ATR quality filter sweep on 'mixed' market (rr=2, vol>=1.2)")
    print("-" * 92)
    df = make_market("mixed")
    print(f"{'gap/ATR':>9}{'trades':>8}{'win%':>8}{'pnl($)':>12}{'pnl(R)':>10}")
    for g in [0.1, 0.3, 0.5, 0.8, 1.0]:
        res = backtest_fvg(df, min_gap_atr=g)
        s = res.summary()
        print(f"{g:>9.2f}{s['trades']:>8}{s['win_rate']*100:>7.1f}%"
              f"{float(s['total_pnl_cash']):>12.2f}{float(s['total_pnl_R']):>10.2f}")

    # 5) 최종 상세 — trend_up 시장 최적 근사 파라미터
    print("\n[5] Detailed trade log (trend_up, rr=2.5, vol>=1.5, gap>=0.5*ATR)")
    print("-" * 92)
    df = make_market("trend_up")
    res = backtest_fvg(df, rr=2.5, min_volume_ratio=1.5, min_gap_atr=0.5)
    s = res.summary()
    print(f"summary: {s}")
    if res.equity_curve:
        eq = res.equity_curve
        peak = eq[0]
        max_dd = 0.0
        for v in eq:
            peak = max(peak, v)
            max_dd = max(max_dd, (peak - v) / peak)
        print(f"final_equity=${eq[-1]:.2f}  max_drawdown={max_dd*100:.2f}%")
    print("\nfirst 10 trades:")
    for t in res.trades[:10]:
        print(f"  {t.direction:4s} entry={t.entry:7.2f} stop={t.stop:7.2f} "
              f"tp={t.target:7.2f} size={t.size:8.4f} notional=${t.notional:9.2f} "
              f"pnl={t.pnl_cash:+8.2f} ({t.pnl_r:+.2f}R) [{t.result}]")


if __name__ == "__main__":
    run_sweep()
