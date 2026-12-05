"""CAMS 대기질 예보의 고정 상자 평균 하루 표: 일사 맑음 지수, 에어로졸 광학 두께 등.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from solar import HOURS, toa1

ROOT = Path(__file__).resolve().parents[1]
CAMS = ROOT / 'cache/cams_korea_v1'
BOX = tuple(float(v) for v in __import__('os').environ.get('CAMS_BOX', '33.0,38.75,124.5,130.5').split(','))


LAG = ROOT / 'cache/cams_lag_v1'


@lru_cache(maxsize=4096)
def day_table(date_str, n, kind='', src=''):
    f = (LAG if src == 'lag' else CAMS) / f'{pd.Timestamp(date_str):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    lat, lon, leads = z['lat'], z['lon'], list(z['leads'])
    r = (lat >= BOX[0]) & (lat <= BOX[1]); c = (lon >= BOX[2]) & (lon <= BOX[3])
    off = 39 if src == 'lag' else 27
    i0 = [leads.index(h + off) for h in HOURS]; i1 = [leads.index(h + off + 1) for h in HOURS]
    rad = z['rad'][:, :, r][:, :, :, c].astype(np.float64)
    sw = np.maximum(rad[0, i1] - rad[0, i0], 0) / 3600.
    cs = np.maximum(rad[1, i1] - rad[1, i0], 0) / 3600.
    tcc = z['tcc'][:, r][:, :, c][i1].astype(np.float64)
    t = toa1(date_str)
    box = sw.mean((1, 2))
    k = np.clip(np.where(t > 1, box / np.maximum(t, 1e-9), 0.), 0, 1.5)
    kday = float(box.sum() / max(t.sum(), 1e-9))
    cbox = np.clip(np.where(cs.mean((1, 2)) > 1, box / np.maximum(cs.mean((1, 2)), 1e-9), np.nan), 0, 1.5)
    tiles = None
    if n:
        rows, cols = np.array_split(np.arange(sw.shape[1]), n), np.array_split(np.arange(sw.shape[2]), n)
        tm = np.array([sw[:, rr][:, :, cc].mean((1, 2)) for rr in rows for cc in cols])
        if kind == 'c':
            tc = np.array([cs[:, rr][:, :, cc].mean((1, 2)) for rr in rows for cc in cols])
            tiles = np.clip(np.where(tc > 1, tm / np.maximum(tc, 1e-9), np.nan), 0, 1.5)
        else:
            tiles = np.clip(np.where(t[None] > 1, tm / np.maximum(t[None], 1e-9), 0.), 0, 1.5)
    return k, kday, cbox, tcc.mean((1, 2)), tiles


