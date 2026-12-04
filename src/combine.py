"""세 판 (UM·영국·AIFS) 의 묶음 예측을 하나로 합치고 마지막 배율을 건다.

판마다 입력은 (group, ts, forecast_kwh) 표다. ts 는 시각 칸이 끝나는 시각이고, 정산일은 ts − 1시간 (KST) 의 날짜다.
  family_combine            앙상블 여섯 계열 → 하루 총량은 여섯 평균, 시간 모양은 네 계열 평균 (판마다)
  uk_days                   영국 예보를 믿는 날: 최근 30일 영국/UM 맑음 비가 0.95–1.05 이거나 직전 3일 UM 이 없는 날
  mean·level_shape·splice   UM·영국 판을 반씩 평균하고, 고른 날은 하루 총량만 영국 판으로 바꾼다
  aifs_blend                하루 총량에 AIFS 판을 1/3 (고른 날) 또는 2/3 (나머지 날) 섞는다. 최근 30일 합의 비로 수준을 먼저 맞춘다
  scale·cap                 ×1.01 뒤 청천 발전량으로 자른다
제출 파일에는 이 밖에 작은 보정 단계가 몇 개 더 들어갔고, 여기서는 뺐다.
"""
import numpy as np
import pandas as pd

import grid_features as U

FAM = ['ens', 'ens600', 'pool', 'pool01', 'c3', 'bday']   # 앙상블 계열 (하루 총량은 여섯 평균)
SHAPE = ['ens', 'ens600', 'pool', 'pool01']             # 시간 모양을 평균할 계열
LO, HI = 0.95, 1.05                                     # 영국/UM 맑음 비 범위
W_MEAN = 0.5                                            # UM·영국 평균 비중
A_IN, A_OUT = 0.3333333, 0.6666667                      # AIFS 몫 (고른 날, 나머지 날)
WIN, MINP = 30, 10                                      # 수준 맞춤 창 (날), 최소 날
SCALE = 1.01


def _settle_day(fc):
    """정산일 = ts − 1시간 (KST) 의 날짜."""
    return (pd.to_datetime(fc.ts, utc=True).dt.tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d')


def _pair(fa, fb):
    """두 판을 (group, ts) 로 맞춘다. 행 순서는 fa 를 따른다."""
    m = fa.merge(fb, on=['group', 'ts'], suffixes=('', '_b'), how='left', validate='one_to_one')
    assert len(m) == len(fa) == len(fb) and m.forecast_kwh_b.notna().all(), '행이 맞지 않는다'
    return m


def family_combine(E, tot, day, shape=SHAPE):
    """E[f]: 계열 f 의 묶음 예측 (시각, 묶음 2), tot[f]: 계열 f 의 날·묶음 총량, day: 시각별 날 번호.
    하루 총량 = 여섯 계열 총량의 평균, 시간 모양 = shape 계열 각자 (예측 / 자기 하루 총량) 의 평균."""
    L = np.mean([tot[f] for f in FAM], 0)[day]
    S = np.mean([np.where(tot[f][day] > 0, E[f] / np.maximum(tot[f][day], 1e-9), 0.) for f in shape], 0)
    return L * S


def kday(ds, which):
    """정산일 ds 의 하루 직달 맑음 (창 4개를 대기 상단 일사로 가중 평균). which = 'uk' 또는 'um'. 파일이 없으면 None."""
    tw = U.tw(ds)
    if which == 'uk':
        k = U.uk_k4(ds)
        return None if k is None else float(np.nansum(np.nanmean(k[0], 1) * tw) / tw.sum())
    u = U.um_tile_k(ds)
    return None if u is None else float(np.nansum(np.nanmean(u, 1) * tw) / tw.sum())


def uk_days(start, end):
    """start–end 정산일 중 하루 총량을 영국 판으로 쓸 날 (문자열 집합)."""
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=30), end)
    K = pd.Series({d: kday(str(d.date()), 'uk') for d in days}, dtype=float).reindex(days)
    M = pd.Series({d: kday(str(d.date()), 'um') for d in days}, dtype=float).reindex(days)
    both = K.notna() & M.notna(); Ks, Ms = K.where(both), M.where(both)
    r30 = Ks.shift(1).rolling(30, min_periods=10).mean() / Ms.shift(1).rolling(30, min_periods=10).mean()
    um_recent = M.shift(1).rolling(3, min_periods=1).count() > 0
    ev = pd.DataFrame({'r30': r30, 'um_recent': um_recent}).loc[start:end]
    use = ~ev.um_recent | ((ev.r30 >= LO) & (ev.r30 <= HI))
    return set(ev.index[use].strftime('%Y-%m-%d'))


def mean(fa, fb, w=W_MEAN):
    m = _pair(fa, fb)
    m['forecast_kwh'] = (1 - w) * m.forecast_kwh + w * m.forecast_kwh_b
    return m[fa.columns]


def level_shape(level, shape):
    """하루 총량은 level, 그날 안의 시간 모양은 shape 에서 가져온다."""
    m = _pair(level, shape)
    g = m.groupby(['group', _settle_day(m)])
    total = g.forecast_kwh.transform('sum'); s = g.forecast_kwh_b.transform('sum')
    m['forecast_kwh'] = np.where(s > 0, m.forecast_kwh_b / s.where(s > 0, 1) * total, m.forecast_kwh)
    m['forecast_kwh'] = m.forecast_kwh.clip(lower=0)
    return m[level.columns]


def splice(base, other, days):
    """days 에 든 정산일만 other 값으로 바꾼다."""
    m = _pair(base, other)
    use = _settle_day(m).isin(days)
    m.loc[use, 'forecast_kwh'] = m.loc[use, 'forecast_kwh_b']
    return m[base.columns]


def aifs_blend(base, aifs, days):
    """묶음·정산일마다 하루 총량 = (1−a)·A + a·k·B (A = base, B = AIFS 판), 시간 모양은 A 그대로.
    k = 직전 30일 (최소 10일) Σ A ÷ Σ B. 날이 모자라거나 k 가 0.5–2 밖이면 1."""
    m = _pair(base, aifs)
    day = _settle_day(m)
    out = m.forecast_kwh.to_numpy(float).copy()
    for g in sorted(m.group.unique()):
        sel = (m.group == g).to_numpy()
        d = m[sel].assign(day=day[sel]).groupby('day')[['forecast_kwh', 'forecast_kwh_b']].sum().sort_index()
        A, B = d.forecast_kwh, d.forecast_kwh_b
        k = (A.shift(1).rolling(WIN, min_periods=MINP).sum() / B.shift(1).rolling(WIN, min_periods=MINP).sum())
        k = k.where(np.isfinite(k) & (k > .5) & (k < 2.), 1.).fillna(1.)
        a = pd.Series(np.where(d.index.isin(days), A_IN, A_OUT), index=d.index)
        r = (((1 - a) * A + a * k * B) / A.where(A > 0)).fillna(1.)
        out[sel] = out[sel] * r.reindex(day[sel]).to_numpy()
    return base.assign(forecast_kwh=out)


def scale(fc, s=SCALE):
    return fc.assign(forecast_kwh=fc.forecast_kwh * s)


def cap(fc, cs):
    """cs: (group, 'YYYY-mm-dd HH:MM:SS+zzzz') → 청천 발전량 (발전소별 맑은 날 이용률 × 용량의 묶음 합, kWh)."""
    key = pd.to_datetime(fc.ts).dt.strftime('%Y-%m-%d %H:%M:%S%z')
    limit = cs.reindex(list(zip(fc.group, key))).to_numpy()
    old = fc.forecast_kwh.to_numpy(float)
    return fc.assign(forecast_kwh=np.where(np.isfinite(limit), np.minimum(old, limit), old))


def combine(um, uk, ai, cs, start, end):
    """세 판 → 최종 예측."""
    um, uk, ai = (cap(f, cs) for f in (um, uk, ai))
    days = uk_days(start, end)
    avg = mean(um, uk)
    fc = splice(avg, level_shape(uk, avg), days)
    fc = aifs_blend(fc, ai, days)
    return cap(scale(fc), cs)
