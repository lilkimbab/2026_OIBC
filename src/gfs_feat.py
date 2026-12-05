"""GFS·GEFS 예보 (전날 00Z 실행) 의 고정 상자 평균 하루 표: 일사 맑음 지수, 전운량, 하층운량 등.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GFS = ROOT / 'cache/gfs_korea_v1'
LAT0, LON0 = 35.9, 127.5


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
def day_table(date_str):
    d = pd.Timestamp(date_str)
    f6, f3 = GFS / f'{d:%Y%m%d}.npz', GFS / f'{d:%Y%m%d}_3h.npz'
    if not f6.exists():
        return None
    v6 = np.nanmean(np.load(f6)['values'], (2, 3))
    sw6, tcc6, lcc6 = v6[0], v6[1], v6[2]
    if f3.exists():
        a = np.nanmean(np.load(f3)['values'][0], (1, 2))
        sw3 = np.ravel([[x, 2 * y - x] for x, y in zip(a, sw6)])
    else:
        sw3 = np.repeat(sw6, 2)
    start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa3 = np.array([_toa((start + pd.Timedelta(hours=3 * j)).tz_convert('UTC'), 3) for j in range(6)])
    return np.maximum(sw3, 0), toa3, tcc6, lcc6


@lru_cache(maxsize=None)
def day_table2(date_str):
    d = pd.Timestamp(date_str)
    out = []
    for suf, n in (('_ext', 8), ('_gefs', 4)):
        f = GFS / f'{d:%Y%m%d}{suf}.npz'
        out.append(np.nanmean(np.load(f)['values'], (2, 3)) if f.exists() else np.full((n, 3), np.nan))
    start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa6 = np.array([_toa((start + pd.Timedelta(hours=6 * j)).tz_convert('UTC'), 6) for j in range(3)])
    return out[0], out[1], toa6


@lru_cache(maxsize=None)
def day_table8(date_str):
    d = pd.Timestamp(date_str)
    sw = np.full((4, 3), np.nan); tc = np.full((4, 3), np.nan)
    for i, s in enumerate(('', '_lag18', '_lag12', '_lag06')):
        f = GFS / f'{d:%Y%m%d}{s}.npz'
        if f.exists():
            v = np.nanmean(np.load(f)['values'], (2, 3))
            sw[i], tc[i] = v[0], v[1]
    start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa6 = np.array([_toa((start + pd.Timedelta(hours=6 * j)).tz_convert('UTC'), 6) for j in range(3)])
    return sw, tc, toa6
