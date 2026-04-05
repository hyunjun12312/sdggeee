"""Fair Value Gap (FVG) 탐지 모듈.

FVG 정의 (ICT):
- Bullish FVG: candle[i-1].high < candle[i+1].low  → gap = [candle[i-1].high, candle[i+1].low]
- Bearish FVG: candle[i-1].low  > candle[i+1].high → gap = [candle[i+1].high, candle[i-1].low]
중간 캔들(i)은 추진 캔들이며, 갭은 i-1과 i+1 사이에서 형성된다.
"""
from dataclasses import dataclass
from typing import List
import pandas as pd


@dataclass
class FVG:
    index: int          # 갭이 확정된 시점 (i+1 캔들 인덱스)
    direction: str      # "bull" or "bear"
    top: float
    bottom: float
    impulse_volume: float = 0.0  # 추진 캔들(i)의 거래량
    volume_ratio: float = 1.0    # 추진 캔들 vol / 평균 vol
    filled_index: int = -1       # 갭이 채워진 시점 (-1이면 미충족)

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def size(self) -> float:
        return self.top - self.bottom


def detect_fvgs(df: pd.DataFrame, vol_ma: int = 20) -> List[FVG]:
    """OHLC(+volume) DataFrame에서 FVG 목록을 반환.

    df columns: open, high, low, close, [volume]
    volume 컬럼이 있으면 추진 캔들의 거래량과 평균 대비 비율을 함께 저장한다.
    """
    highs = df["high"].values
    lows = df["low"].values
    has_vol = "volume" in df.columns
    if has_vol:
        vols = df["volume"].values
        vol_avg = df["volume"].rolling(vol_ma, min_periods=1).mean().values
    fvgs: List[FVG] = []

    for i in range(1, len(df) - 1):
        prev_high, prev_low = highs[i - 1], lows[i - 1]
        next_high, next_low = highs[i + 1], lows[i + 1]

        fvg = None
        if prev_high < next_low:
            fvg = FVG(index=i + 1, direction="bull", top=next_low, bottom=prev_high)
        elif prev_low > next_high:
            fvg = FVG(index=i + 1, direction="bear", top=prev_low, bottom=next_high)

        if fvg is not None:
            if has_vol:
                fvg.impulse_volume = float(vols[i])
                fvg.volume_ratio = float(vols[i] / vol_avg[i]) if vol_avg[i] > 0 else 1.0
            fvgs.append(fvg)

    # 갭 충족 시점 계산 (이후 캔들이 갭 내부로 진입한 첫 순간)
    for fvg in fvgs:
        for j in range(fvg.index + 1, len(df)):
            if fvg.direction == "bull" and lows[j] <= fvg.top:
                fvg.filled_index = j
                break
            if fvg.direction == "bear" and highs[j] >= fvg.bottom:
                fvg.filled_index = j
                break

    return fvgs
