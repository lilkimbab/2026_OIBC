"""실행기: 전처리 → 개별 예측 → 묶음 나누기 → 판별 예측 파일, 그다음 세 판 결합.

  python src/run.py forecast_um      UM 판 (가장 먼저)
  python src/run.py forecast_uk      영국 판 (UM 판이 학습한 모델을 읽는다)
  python src/run.py forecast_aifs    AIFS 판
  python src/run.py final            세 판 → submission/final/

대회 자료는 data/ (sites.csv, smp.csv, train/, test/), 외부 예보는 cache/<원천>/ 에 둔다.
"""
import gc
import importlib
import shutil
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
OUT = SRC.parent / 'submission'
CUT, VCUT = '2025-06-01', '2024-06-01'     # 평가 시작, 내부 검증 시작
EVAL = ('2025-06-01', '2026-05-31')


def build(name):
    import features
    import grouping
    model = importlib.import_module(name)
    m = features.build(CUT)
    tr = m[(m.split == 'train') & (m.ts < CUT)]
    ev = m[m.split == 'test']
    del m
    gc.collect()
    val_pred, ev_pred = model.run(tr, ev, VCUT, grouping.penalty)
    groups = grouping.compose(tr[tr.ts >= VCUT], val_pred)
    out = OUT / name
    grouping.write(groups, ev, ev_pred, out)
    e = ev[['ts', 'site_id', 'cap', 'cs_cf']].assign(site_id=ev.site_id.astype(str))
    e['group'] = e.site_id.map(groups.rename(index=str))
    e['kwh'] = e.cs_cf.astype(float).clip(lower=0) * e.cap.astype(float)
    cs = e.groupby(['group', pd.to_datetime(e.ts).dt.strftime('%Y-%m-%d %H:%M:%S%z')]).kwh.sum()
    cs.rename_axis(['group', 'ts']).reset_index().to_csv(out / 'clear_sky.csv', index=False)


def final():
    import combine
    names = ('forecast_um', 'forecast_uk', 'forecast_aifs')
    comps = [pd.read_csv(OUT / n / 'composition.csv').sort_values('site_id').reset_index(drop=True) for n in names]
    assert all(c.equals(comps[0]) for c in comps), '세 판의 묶음 구성이 다르다'
    um, uk, ai = (pd.read_csv(OUT / n / 'forecast.csv') for n in names)
    c = pd.read_csv(OUT / 'forecast_um' / 'clear_sky.csv')
    cs = pd.Series(c.kwh.to_numpy(float), index=pd.MultiIndex.from_arrays([c.group, c.ts]))
    fc = combine.combine(um, uk, ai, cs, *EVAL)
    out = OUT / 'final'
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT / 'forecast_um' / 'composition.csv', out / 'composition.csv')
    fc.to_csv(out / 'forecast.csv', index=False)


if __name__ == '__main__':
    final() if sys.argv[1] == 'final' else build(sys.argv[1])
