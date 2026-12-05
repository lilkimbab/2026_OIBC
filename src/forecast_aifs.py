"""AIFS 판 개별 예측: forecast_um 과 같은 구조를 다시 학습한다. 하루 일사 입력으로 학습 때는 기상청 UM 총 일사,
평가 기간에는 ECMWF AIFS 예보를 같은 열 이름으로 넣는다. 학습한 모델은 cache/forecast_aifs/ 에 저장한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

_BASE = Path(__file__).with_name('forecast_um.py')
exec(compile(_BASE.read_text(encoding='utf-8'), str(_BASE), 'exec'))

CACHE = ROOT/'cache/forecast_aifs'
REUSE = CACHE
NEURAL_SHARED = (ROOT/'cache/forecast_um',)
H_SET_TREES = {}
H_FALLBACK_KEYS = ('umttile6',)
H_SETS = (('tile6',), ('lag',), ('gefstile6',), ('umtile6',))
RUN_VARIANTS = (((('tile6', 'umttile6'), ('lag', 'umttile6'), ('gefstile6', 'umttile6'), ('camstile6', 'umttile6'), ('tile6',), ('lag',), ('gefstile6',), ('camstile6',)), None),)


UMT_COLS = [f'umtT6_{k}_k3' for k in range(36)] + ['umt_k3', 'umt_kday']


def _umt_add(tr, ev):
    import grid_features as UF
    tx = UF.attach_total(pd.DataFrame(index=tr.index), tr, 6)[UMT_COLS]
    ax = UF.attach_aifs(ev).rename(columns=lambda c: c.replace('umT6_', 'umtT6_').replace('um_k3', 'umt_k3').replace('um_kday', 'umt_kday'))[UMT_COLS]
    t2, e2 = tr.copy(), ev.copy(); t2.attrs, e2.attrs = tr.attrs, ev.attrs
    for c in UMT_COLS:
        t2[c] = tx[c].to_numpy(dtype=np.float32); e2[c] = ax[c].to_numpy(dtype=np.float32)
    contract = dict(tr.attrs['strict_context']); contract['gfs_variant_columns'] = dict(contract.get('gfs_variant_columns') or {}, umttile6=list(UMT_COLS))
    t2.attrs = dict(tr.attrs, strict_context=contract); e2.attrs = dict(ev.attrs, strict_context=contract)
    print(f'[umt] 학습 행 UM 총 일사 있음 {np.isfinite(t2.umt_k3).mean():.3f} · 평가 행 AIFS 있음 {np.isfinite(e2.umt_kday).mean():.3f}', flush=True)
    return t2, e2


_run_base = run


def run(tr, ev, vcut, score):
    t2, e2 = _umt_add(tr, ev)
    return _run_base(t2, e2, vcut, score)
