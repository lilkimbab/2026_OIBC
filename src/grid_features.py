"""격자 일사 예보 → 6×6 칸 맑음 지수 ('구름 지도').

한반도를 감싸는 고정 상자 (북위 33–38.75°, 동경 124.5–130.5°) 를 n×n 칸으로 나누고, 칸마다 예보 일사를 평균해
같은 시간의 대기 상단 일사로 나눈다 (맑음 지수, 0–1.5 로 자름). 예보는 3시간 창 4개 (KST 06–09·09–12·12–15·15–18시) 로 읽고,
창 밖 칸 (4·5시, 18–20시) 은 가장 가까운 창 값을 쓴다. 모든 발전소에 같은 값을 넣는다.

  day_table·attach_tile    기상청 UM 직달 → umT{n}_{k}_k3 (칸 맑음), um_k3 (상자 맑음), um_kday (하루 맑음)
  attach_total             기상청 UM 총 일사 → umtT{n}_{k}_k3, umt_k3, umt_kday
  uk_day_table             영국 기상청 직달 → UM 직달과 같은 꼴 (영국 판에서 UM 자리에 넣는 입력)
  uk_total_day_table       영국 기상청 총 일사 → UM 총 일사와 같은 꼴
  attach_aifs              ECMWF AIFS → 같은 열 이름 (AIFS 판에서 UM 자리에 넣는 입력)
  um_tile_k·uk_k4          UM·영국 기상청의 창별 칸 맑음 (combine.uk_days 가 씀)

예보는 모두 대상일 전날 00Z 실행이고, 날짜별 npz (cache/<원천>/YYYYMMDD.npz) 로 미리 받아 둔다.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from solar import HOURS, toa1, _index

CACHE = Path(__file__).resolve().parents[1] / 'cache'
UM = CACHE / 'um_g120_v1'       # 기상청 UM 지역모델 12 km, 하향 직달 일사 swdr (앞 3시간 평균), arr (창 4, 변수, 상자 안 격자점)
UMT = CACHE / 'um_g120_tdsw_v1'  # 같은 실행의 하향 총 일사 tdsw
UK = CACHE / 'ukmo_g10_v1'      # 영국 기상청 전구 모델 10 km, 시간별 직달·총 일사, arr (예보 시간, 변수, 위도, 경도)
AI = CACHE / 'aifs_g25_v1'      # ECMWF AIFS 0.25°, 누적 일사 ssrd (6시간 간격)
BOX = (33.0, 38.75, 124.5, 130.5)
WIN = np.clip((HOURS - 6) // 3, 0, 3)      # 칸 시작 시각 4–20 → 창 0–3
EC_LAT, EC_LON = np.arange(38.75, 32.99, -0.25), np.arange(124.5, 130.51, 0.25)


def _tile(lat, lon, n):
    la = np.clip(np.floor((lat - BOX[0]) / (BOX[1] - BOX[0]) * n), 0, n - 1)
    lo = np.clip(np.floor((lon - BOX[2]) / (BOX[3] - BOX[2]) * n), 0, n - 1)
    return (la * n + lo).astype(int)


@lru_cache(maxsize=2)
def tiles_of_box(n):
    """UM 격자점 → 칸 번호 (위도 칸 × n + 경도 칸, 위도 칸 0 = 남쪽)."""
    g = np.load(UM / 'um_g120_grid.npz'); box = g['box']
    return _tile(g['lat'][box], g['lon'][box], n)


def tw(ds):
    """창 4개의 평균 대기 상단 일사."""
    t = toa1(str(pd.Timestamp(ds).date()))
    return np.array([t[(HOURS >= 6 + 3 * w) & (HOURS < 9 + 3 * w)].mean() for w in range(4)])


def um_tile_k(ds, n=6):
    """UM → 창 4개 × 칸 맑음 (4, n²). 파일이 없으면 None."""
    f = UM / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); sw = z['arr'][:, list(z['vars']).index('swdr')].astype(np.float64)
    if not np.isfinite(sw).any():
        return None
    ti = tiles_of_box(n)
    tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)]).T
    return np.clip(tm / np.maximum(tw(ds)[:, None], 1e-9), 0, 1.5)


def day_table(date_str, n):
    """UM → (상자 맑음 (17,), 하루 맑음, 칸 맑음 (n², 17)). 파일이 없는 날 (UM 제공이 끝난 2026년 4월부터 등) 은 None."""
    f = UM / f'{pd.Timestamp(date_str):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); sw = z['arr'][:, list(z['vars']).index('swdr')].astype(np.float64)     # (창 4, 점)
    if not np.isfinite(sw).any():
        return None
    t = toa1(date_str)
    w4 = np.array([t[(HOURS >= 6 + 3 * w) & (HOURS < 9 + 3 * w)].mean() for w in range(4)])
    box = np.nanmean(sw, 1)
    k4 = np.clip(np.where(w4 > 1, box / np.maximum(w4, 1e-9), np.nan), 0, 1.5)
    kday = float(np.nansum(box) / max(w4[np.isfinite(box)].sum(), 1e-9))
    tiles = None
    if n:
        ti = tiles_of_box(n)
        tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)])    # (n², 4)
        tiles = np.clip(np.where(w4[None] > 1, tm / np.maximum(w4[None], 1e-9), np.nan), 0, 1.5)[:, WIN]
    return k4[WIN], kday, tiles


def attach_tile(x, rows, n):
    """UM 칸 맑음 umT{n}_{k}_k3·상자 맑음 um_k3·하루 맑음 um_kday 를 x 에 붙인다 (없는 날 NaN)."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan)
    for i, u in enumerate(uniq):
        r = day_table(str(pd.Timestamp(u).date()), n)
        if r is not None:
            K[i], KD[i], TT[i] = r
    cols = {f'umT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan).astype(np.float32) for k in range(n * n)}
    return x.assign(um_k3=np.where(ok, K[inv, jj], np.nan), um_kday=KD[inv], **cols)


@lru_cache(maxsize=1)
def _uk_tiles(n=6):
    d = next(UK.glob('2*.npz')); z = np.load(d)
    A, O = np.meshgrid(z['lat'], z['lon'], indexing='ij')
    return _tile(A, O, n).ravel()


@lru_cache(maxsize=2048)
def uk_k4(ds, n=6):
    """영국 기상청 → (창 4개 × 칸 직달 맑음 (4, n²), 창 대기 상단 일사 (4,)). 시간별 값을 사다리꼴로 3시간 평균한다. 없으면 None."""
    f = UK / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); v = list(z['vars'])
    if 'direct' not in v:
        return None
    a = z['arr'][:, v.index('direct')].astype(np.float64)
    if not np.isfinite(a).any():
        return None
    w = np.stack([(.5 * a[3 * i] + a[3 * i + 1] + a[3 * i + 2] + .5 * a[3 * i + 3]) / 3. for i in range(4)])
    ti = _uk_tiles(n); w4 = tw(ds)
    tm = np.stack([np.bincount(ti, w[i].ravel(), minlength=n * n) / np.maximum(np.bincount(ti, minlength=n * n), 1) for i in range(4)])
    return np.clip(np.where(w4[:, None] > 1, tm / np.maximum(w4[:, None], 1e-9), np.nan), 0, 1.5), w4


@lru_cache(maxsize=2048)
def ai_k4(ds, n=6):
    """AIFS → (창 4개 × 칸 맑음 (4, n²), 창 대기 상단 일사). 6시간 값이라 06–09 창은 03–09시, 09–12·12–15 창은 09–15시, 15–18 창은 15–21시 값을 쓴다."""
    f = AI / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); v = z['values'].astype(np.float64); st = list(z['steps']); t = toa1(str(pd.Timestamp(ds).date()))
    LA, LO = np.meshgrid(EC_LAT, EC_LON, indexing='ij')
    ti = _tile(LA, LO, n).ravel(); cnt = np.maximum(np.bincount(ti, minlength=n * n), 1)

    def part(a, b, s0, s1):
        tt = t[(HOURS >= s0) & (HOURS < s1)]
        tt = tt.sum() / 6. if len(tt) else 0.
        fl = np.maximum(v[st.index(b)] - v[st.index(a)], 0).ravel() / 21600.
        return np.bincount(ti, fl, minlength=n * n) / cnt / max(tt, 1e-9)

    a0, a1, a2 = part(18, 24, 3, 9), part(24, 30, 9, 15), part(30, 36, 15, 21)
    return np.clip(np.stack([a0, a1, a1, a2]), 0, 1.5), tw(ds)


def attach_aifs(rows, n=6):
    """UM 열 이름 그대로 AIFS 맑음을 만든다 (없는 날 NaN)."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan)
    for i, u in enumerate(uniq):
        r = ai_k4(str(pd.Timestamp(u).date()), n)
        if r is not None:
            k, w4 = r; box = np.nanmean(k, 1)
            K[i], KD[i], TT[i] = box[WIN], float(np.nansum(box * w4) / max(w4[np.isfinite(box)].sum(), 1e-9)), k.T[:, WIN]
    out = {f'umT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan) for k in range(n * n)}
    out['um_k3'] = np.where(ok, K[inv, jj], np.nan); out['um_kday'] = KD[inv]
    return pd.DataFrame(out, index=range(len(rows)))


@lru_cache(maxsize=4096)
def _total_table(date_str, n):
    """UM 총 일사 → (상자 맑음 (17,), 하루 맑음, 칸 맑음 (n², 17), 상자 직달 몫 (17,)). 없으면 None."""
    d = pd.Timestamp(date_str); ft, fd = UMT / f'{d:%Y%m%d}.npz', UM / f'{d:%Y%m%d}.npz'
    if not ft.exists():
        return None
    z = np.load(ft); sw = z['arr'][:, list(z['vars']).index('tdsw')].astype(np.float64)
    if not np.isfinite(sw).any():
        return None
    w4 = tw(date_str); box = np.nanmean(sw, 1)
    k4 = np.clip(np.where(w4 > 1, box / np.maximum(w4, 1e-9), np.nan), 0, 1.5)
    kday = float(np.nansum(box) / max(w4[np.isfinite(box)].sum(), 1e-9))
    ti = tiles_of_box(n)
    tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)])
    tiles = np.clip(np.where(w4[None] > 1, tm / np.maximum(w4[None], 1e-9), np.nan), 0, 1.5)[:, WIN]
    frac = np.full(4, np.nan)
    if fd.exists():
        y = np.load(fd); dr = y['arr'][:, list(y['vars']).index('swdr')].astype(np.float64)
        frac = np.clip(np.nanmean(dr, 1) / np.maximum(box, 1e-9), 0, 1)
    return k4[WIN], kday, tiles, frac[WIN]


def attach_total(x, rows, n):
    """UM 총 일사 umtT{n}_{k}_k3·umt_k3·umt_kday·umt_dirfrac 를 x 에 붙인다 (없는 날 NaN)."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan); FR = np.full((len(uniq), len(HOURS)), np.nan)
    for i, u in enumerate(uniq):
        r = _total_table(str(pd.Timestamp(u).date()), n)
        if r is not None:
            K[i], KD[i], TT[i], FR[i] = r
    cols = {f'umtT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan).astype(np.float32) for k in range(n * n)}
    return x.assign(umt_k3=np.where(ok, K[inv, jj], np.nan).astype(np.float32), umt_kday=KD[inv].astype(np.float32), umt_dirfrac=np.where(ok, FR[inv, jj], np.nan).astype(np.float32), **cols)


def uk_day_table(ds, n=6):
    """영국 기상청 직달 → (상자 맑음 (17,), 하루 맑음, 칸 맑음 (n², 17)). 값은 바꾸지 않고 그대로 쓴다. 없으면 None."""
    r = uk_k4(ds, n)
    if r is None:
        return None
    k, w4 = r
    box = np.nanmean(k, 1)
    kday = float(np.nansum(box * w4) / max(w4[np.isfinite(box)].sum(), 1e-9))
    return box[WIN], kday, k.T[:, WIN]


def _uk_tot_dir_centroid(ds):
    f = UK / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); v = list(z['vars'])
    if 'total' not in v or 'direct' not in v:
        return None
    a = z['arr'].astype(np.float64); T = np.nanmean(a[:, v.index('total')], (1, 2)); D = np.nanmean(a[:, v.index('direct')], (1, 2))
    if not (np.isfinite(T).all() and np.isfinite(D).all()) or D.sum() < 50 or T.sum() <= 0:
        return None
    h = np.asarray(z['leads'], dtype=np.float64) if 'leads' in z.files else np.arange(21, 34, dtype=np.float64)
    return float((T * h).sum() / T.sum() - (D * h).sum() / D.sum())


@lru_cache(maxsize=4096)
def uk_total_convention(ds):
    """영국 총 일사 파일이 '그 시각 뒤 1시간 평균' ('mean') 인지 '그 시각 값' ('inst') 인지.
    그날과 앞 두 날 파일에서 총 일사와 직달의 시간 무게중심 차를 재어 중앙값으로 정한다. 판정할 파일이 없으면 'mean'."""
    d = pd.Timestamp(ds)
    c = [_uk_tot_dir_centroid(str((d - pd.Timedelta(days=b)).date())) for b in (0, 1, 2)]
    c = [x for x in c if x is not None]
    if not c:
        return 'mean'
    return 'inst' if float(np.median(c)) > -0.25 else 'mean'


@lru_cache(maxsize=2048)
def _uk_k4_total_conv(ds, n=6):
    f = UK / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); v = list(z['vars'])
    if 'total' not in v:
        return None
    a = z['arr'][:, v.index('total')].astype(np.float64)
    if not np.isfinite(a).any():
        return None
    if uk_total_convention(ds) == 'inst':
        w = np.stack([(.5 * a[3 * i] + a[3 * i + 1] + a[3 * i + 2] + .5 * a[3 * i + 3]) / 3. for i in range(4)])
    else:
        w = np.stack([np.nanmean(a[3 * i:3 * i + 3], 0) for i in range(4)])
    ti = _uk_tiles(n); w4 = tw(ds)
    tm = np.stack([np.bincount(ti, w[i].ravel(), minlength=n * n) / np.maximum(np.bincount(ti, minlength=n * n), 1) for i in range(4)])
    return np.clip(np.where(w4[:, None] > 1, tm / np.maximum(w4[:, None], 1e-9), np.nan), 0, 1.5), w4


def uk_total_day_table(ds, n=6):
    """영국 기상청 총 일사 → UM 총 일사와 같은 꼴 (상자 맑음 (17,), 하루 맑음, 칸 맑음 (n², 17)). 없으면 None."""
    r = _uk_k4_total_conv(ds, n)
    if r is None:
        return None
    k, w4 = r
    box = np.nanmean(k, 1)
    if not np.isfinite(box).all():
        return None
    kday = float(np.nansum(box * w4) / max(w4[np.isfinite(box)].sum(), 1e-9))
    return box[WIN], kday, k.T[:, WIN]
