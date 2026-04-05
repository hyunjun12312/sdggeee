"""FVG 기반 매매 전략 + 간이 백테스트.

전략 규칙 (간단 버전):
1) 추세 필터: EMA(fast) vs EMA(slow) 로 현재 방향 결정.
2) 추세 방향과 일치하는 FVG가 형성되면 "미충족" 상태로 관찰.
3) 이후 캔들이 FVG 내부로 되돌아오면 갭 경계에서 진입 (리테스트).
4) 손절: 갭 반대편 경계 밖으로 stop_buffer 만큼.
5) 익절: RR(risk:reward) 배수로 고정.
6) 포지션은 동시에 1개만 보유. 바 종가 기준으로 TP/SL 체크.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd

from fvg import FVG, detect_fvgs


@dataclass
class Trade:
    entry_index: int
    exit_index: int
    direction: str
    entry: float
    stop: float
    target: float
    exit_price: float
    size: float         # 주문 수량 (계약수/주식수)
    notional: float     # 진입 명목가 = entry * size
    pnl_cash: float     # 현금 손익
    pnl_r: float        # R 단위 손익 (리스크 대비)
    result: str         # "tp" | "sl" | ""


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)

    @property
    def total_pnl(self) -> float:
        return sum(t.pnl_cash for t in self.trades)

    @property
    def total_volume(self) -> float:
        """누적 체결 수량 (진입+청산 모두 포함)."""
        return sum(t.size * 2 for t in self.trades)

    @property
    def total_notional(self) -> float:
        return sum(t.notional for t in self.trades)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.pnl_cash > 0)
        return wins / len(self.trades)

    def summary(self) -> dict:
        tps = sum(1 for t in self.trades if t.result == "tp")
        sls = sum(1 for t in self.trades if t.result == "sl")
        n = len(self.trades)
        return {
            "trades": n,
            "tp": tps,
            "sl": sls,
            "win_rate": round(self.win_rate, 3),
            "total_pnl_cash": round(self.total_pnl, 2),
            "total_pnl_R": round(sum(t.pnl_r for t in self.trades), 2),
            "avg_size": round(sum(t.size for t in self.trades) / n, 4) if n else 0,
            "total_order_volume": round(self.total_volume, 4),
            "total_notional": round(self.total_notional, 2),
        }


def backtest_fvg(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    rr: float = 2.0,
    stop_buffer: float = 0.0,
    initial_capital: float = 10_000.0,
    risk_pct: float = 0.01,
    min_volume_ratio: float = 1.2,
    atr_period: int = 14,
    min_gap_atr: float = 0.3,
) -> BacktestResult:
    """FVG 리테스트 전략 백테스트 (volume 필터 + position sizing).

    Args:
        df: OHLC(+volume) columns
        ema_fast/ema_slow: 추세 필터 EMA 기간
        rr: 손절 대비 익절 비율
        stop_buffer: 손절가 버퍼 (가격 단위)
        initial_capital: 초기 자본
        risk_pct: 거래당 자본 대비 리스크 비율 (e.g. 0.01 = 1%)
        min_volume_ratio: 추진 캔들의 볼륨/평균볼륨 최소 배수 (볼륨 필터)
    """
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=ema_fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=ema_slow, adjust=False).mean()
    trend = (df["ema_fast"] > df["ema_slow"]).values  # True=bull

    # ATR (true range 기반) - 갭 품질 필터용
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=1).mean().values

    fvgs = detect_fvgs(df)
    # (1) 볼륨 필터: 추진 캔들이 평균 대비 일정 배수 이상
    if "volume" in df.columns:
        fvgs = [f for f in fvgs if f.volume_ratio >= min_volume_ratio]
    # (2) 크기 필터: 갭 크기가 ATR 대비 일정 배수 이상 → 클린한 "자리"만 거래
    fvgs = [f for f in fvgs if f.size >= min_gap_atr * atr[f.index]]

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    result = BacktestResult()
    equity = initial_capital
    open_trade: Optional[Trade] = None

    # 진입 후보 추적: (방향별) 확정됐지만 아직 리테스트 전인 FVG 목록
    pending: List[FVG] = []
    pending_set = set()
    fvgs_sorted = sorted(fvgs, key=lambda f: f.index)
    fvg_ptr = 0

    for i in range(len(df)):
        # 새로 확정된 FVG 추가
        while fvg_ptr < len(fvgs_sorted) and fvgs_sorted[fvg_ptr].index <= i:
            f = fvgs_sorted[fvg_ptr]
            if (f.direction == "bull" and trend[i]) or (f.direction == "bear" and not trend[i]):
                pending.append(f)
                pending_set.add(id(f))
            fvg_ptr += 1

        # 오픈 포지션 관리: 바의 high/low로 TP/SL 체크
        if open_trade is not None:
            hit_sl = hit_tp = False
            if open_trade.direction == "bull":
                if lows[i] <= open_trade.stop:
                    hit_sl = True
                if highs[i] >= open_trade.target:
                    hit_tp = True
            else:
                if highs[i] >= open_trade.stop:
                    hit_sl = True
                if lows[i] <= open_trade.target:
                    hit_tp = True

            if hit_sl and hit_tp:
                exit_price = open_trade.stop  # 보수적으로 SL 우선
                open_trade.result = "sl"
            elif hit_sl:
                exit_price = open_trade.stop
                open_trade.result = "sl"
            elif hit_tp:
                exit_price = open_trade.target
                open_trade.result = "tp"
            else:
                result.equity_curve.append(equity)
                continue

            # 현금/R 손익 계산
            if open_trade.direction == "bull":
                pnl_cash = (exit_price - open_trade.entry) * open_trade.size
                risk_per_unit = open_trade.entry - open_trade.stop
            else:
                pnl_cash = (open_trade.entry - exit_price) * open_trade.size
                risk_per_unit = open_trade.stop - open_trade.entry

            risk_cash = risk_per_unit * open_trade.size
            open_trade.exit_index = i
            open_trade.exit_price = exit_price
            open_trade.pnl_cash = pnl_cash
            open_trade.pnl_r = pnl_cash / risk_cash if risk_cash > 0 else 0.0
            equity += pnl_cash
            result.trades.append(open_trade)
            result.equity_curve.append(equity)
            open_trade = None
            continue

        result.equity_curve.append(equity)

        # 신규 진입 탐색: pending FVG 중 현재 바가 "정확한" 리테스트 가격에 터치하면 limit 체결
        for f in list(pending):
            touched = False
            entry = stop = target = 0.0
            # 정확한 진입가: 갭 50% 되돌림 레벨 (f.mid). limit-order 방식.
            entry_level = f.mid
            if f.direction == "bull" and trend[i]:
                # 바가 entry_level 까지 내려와야 체결
                if lows[i] <= entry_level and closes[i] >= f.bottom:
                    entry = entry_level
                    stop = f.bottom - stop_buffer
                    risk_unit = entry - stop
                    if risk_unit > 0:
                        target = entry + rr * risk_unit
                        touched = True
            elif f.direction == "bear" and not trend[i]:
                if highs[i] >= entry_level and closes[i] <= f.top:
                    entry = entry_level
                    stop = f.top + stop_buffer
                    risk_unit = stop - entry
                    if risk_unit > 0:
                        target = entry - rr * risk_unit
                        touched = True

            if touched:
                # Position sizing: 계좌의 risk_pct 만큼만 리스크
                risk_cash = equity * risk_pct
                size = risk_cash / risk_unit if risk_unit > 0 else 0.0
                if size <= 0:
                    pending.remove(f)
                    continue
                open_trade = Trade(
                    entry_index=i,
                    exit_index=-1,
                    direction=f.direction,
                    entry=entry,
                    stop=stop,
                    target=target,
                    exit_price=0.0,
                    size=size,
                    notional=entry * size,
                    pnl_cash=0.0,
                    pnl_r=0.0,
                    result="",
                )
                pending.remove(f)
                break
            # 갭이 완전히 메워졌다면(반대편 이탈) 후보에서 제거
            if f.direction == "bull" and closes[i] < f.bottom:
                pending.remove(f)
            elif f.direction == "bear" and closes[i] > f.top:
                pending.remove(f)

        if open_trade is None:
            result.equity_curve.append(equity)

    return result
