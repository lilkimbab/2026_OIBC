"""시각 칸과 대기 상단 일사.

HOURS : 발전이 있는 시각 칸의 시작 시각 (KST 4–20시, 17개)
toa1  : 날짜 → HOURS 각 칸의 1시간 평균 대기 상단 일사 (W/m², 한반도 가운데 한 점 기준)
_index: 예측 표의 행 (ts = 칸이 끝나는 시각) → (날, 행별 날 번호, HOURS 칸 번호, 칸 안 여부)
"""
from functools import lru_cache

import numpy as np
import pandas as pd

LAT0, LON0 = 35.9, 127.5
HOURS = np.arange(4, 21)


def _toa(start_utc, hours):
    t = start_utc + pd.to_timedelta(np.arange(5, hours * 60, 10), unit='min')
    doy = t.dayofyear.to_numpy(); hr = (t.hour + t.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * LON0) / 4 - 180); la = np.deg2rad(LAT0)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return float(np.mean(1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * np.maximum(cz, 0)))


@lru_cache(maxsize=None)
def toa1(date_str):
    d = pd.Timestamp(date_str, tz='Asia/Seoul')
    return np.array([_toa((d + pd.Timedelta(hours=int(h))).tz_convert('UTC'), 1) for h in HOURS])


def _index(rows):
    slot = pd.DatetimeIndex(rows.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    day = slot.normalize().tz_localize(None)
    j = np.asarray(slot.hour) - HOURS[0]
    ok = (j >= 0) & (j < len(HOURS))
    uniq, inv = np.unique(np.asarray(day), return_inverse=True)
    return uniq, inv, np.where(ok, j, 0), ok
