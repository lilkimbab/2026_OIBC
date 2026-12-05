"""UM 판 개별 예측: 발전소별 부스팅 트리 (H), 신경망 여섯 (A·P·D·As·Ps·Ds), 묶음 합계 직접 예측 (G·G2) 을 학습하고
하루 총량 가중과 시간 모양 가중을 따로 골라 섞는다. 계열 여섯 (ens·ens600·pool·pool01·c3·bday) 을 만든 뒤
하루 총량은 여섯 계열 평균, 시간 모양은 네 계열 (SHAPE_FAMILIES) 평균으로 합친다.
결합 가중은 내부 검증 해에서 고른 값을 weights.json 에 고정해 두었다 (없으면 다시 고른다).
학습한 모델은 cache/forecast_um/ 에 저장하고 다시 읽는다.
"""
from __future__ import annotations

import copy as _nn_copy
import hashlib as _nn_hashlib
import json as _nn_json
from pathlib import Path as _nn_Path
import time as _nn_time
import numpy as _nn_np
import pandas as _nn_pd
import torch as _nn_torch
from torch import nn as _nn_nn
from torch.nn import functional as _nn_F
_nn_LEVELS = (0.05, 0.2, 0.5, 0.8, 0.95)
_nn_WIDTH = 32
_nn_SITE_WIDTH = 64
_nn_SITE_EMBEDDING = 8
_nn_REGION_WIDTH = 8
_nn_REGIONS = 4
_nn_AUXILIARY_WEIGHT = 0.1
_nn_SITE_REGULARIZATION = 0.0005
_nn_SUBSETS = (0.5, 0.75, 1.0)

def _nn_stamp(value):
    t = _nn_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _nn_load(pack):
    if not isinstance(pack, (str, _nn_Path)):
        return pack
    path = _nn_Path(pack)
    with _nn_np.load(path, allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    result['pack_path'] = str(path.resolve())
    if path.with_suffix('.json').is_file():
        result['manifest'] = _nn_json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    return result

def _nn_load_response(value, metadata_path=None):
    if isinstance(value, dict):
        if not {'baseline_cf', 'global_baseline_cf', 'site_features', 'metadata'}.issubset(value):
            raise ValueError('DataFrame attrs 자체는 발전소 응답 묶음이 아니다.')
        return value
    if not isinstance(value, (str, _nn_Path)):
        raise ValueError('발전소 응답은 배열 묶음이나 response_path여야 한다.')
    path = _nn_Path(value)
    with _nn_np.load(path, allow_pickle=False) as z:
        response = {k: z[k] for k in z.files}
    meta_path = _nn_Path(metadata_path) if metadata_path is not None else path.with_suffix('.json')
    response['metadata'] = _nn_json.loads(meta_path.read_text(encoding='utf-8'))
    return response


def _nn_codes(groups, ids, cap):
    if groups is None:
        result, totals = (_nn_np.zeros(len(cap), _nn_np.int64), _nn_np.zeros(2))
        for i in _nn_np.argsort(-cap, kind='stable'):
            g = int(_nn_np.argmin(totals))
            result[i] = g
            totals[g] += cap[i]
        return result
    if isinstance(groups, _nn_pd.Series):
        groups = groups.reindex(ids).to_numpy()
    values = _nn_np.asarray(groups)
    values = _nn_np.where(values == 'G1', 0, _nn_np.where(values == 'G2', 1, values)).astype(_nn_np.int64)
    if values.shape != (len(ids),) or not _nn_np.isin(values, (0, 1)).all():
        raise ValueError('집합 배정은 발전소 순서의 0/1이어야 한다.')
    return values

_nn_B_CLOUD_UV = (11, 20)


def _nn_view_drops(view, n, a_channels, b_channels):
    a = _nn_np.zeros((n, 2, a_channels), bool)
    b = _nn_np.zeros((n, 2, b_channels), bool)
    if view == 'AB2':
        b[:, 1, list(_nn_B_CLOUD_UV)] = True
        b[:, 0, :] = True
    elif view == 'AB2D':
        b[:, 0, :] = True
    elif view != 'full':
        raise ValueError('입력 시점은 full·AB2·AB2D')
    return {'a': a if view != 'full' else None, 'b': b if view != 'full' else None}


def _nn_stats(values, mask, days):
    mean, scale = (_nn_np.zeros(values.shape[-1], _nn_np.float32), _nn_np.ones(values.shape[-1], _nn_np.float32))
    for c in range(len(mean)):
        x = _nn_np.asarray(values[days, ..., c], dtype=_nn_np.float64)
        valid = mask[days, ..., c] & _nn_np.isfinite(x)
        if valid.any():
            mean[c], scale[c] = (x[valid].mean(), max(x[valid].std(), 0.0001))
    return (mean, scale)

_sd_MEAN_TOL, _sd_SCALE_TOL = 0.2, 0.15


def _sd_standardize(raw, days, constants=None):
    with _nn_np.errstate(invalid='ignore'):
        tr = raw[days]
        mean = _nn_np.nanmean(tr, axis=(0, 1)).astype(_nn_np.float64)
        sd = _nn_np.maximum(_nn_np.nanstd(tr, axis=(0, 1)), 1e-4).astype(_nn_np.float64)
    fitted = dict(mean=mean.tolist(), sd=sd.tolist(), nan_frac=_nn_np.isnan(tr).mean(axis=(0, 1)).tolist())
    m, s_ = (mean, sd) if constants is None else (_nn_np.asarray(constants['mean'], float), _nn_np.asarray(constants['sd'], float))
    out = _nn_np.nan_to_num((raw - m) / s_, nan=0.0, posinf=0.0, neginf=0.0).astype(_nn_np.float32)
    return _nn_np.ascontiguousarray(out), fitted


class _nn_Data:

    def __init__(self, pack, response, origin, personalization):
        self.pack, self.response = (pack, response)
        self.origin, self.personalization = (_nn_stamp(origin), bool(personalization))
        self.times = _nn_np.asarray(pack['times_ns'], dtype=_nn_np.int64)
        self.cap = _nn_np.asarray(pack['capacities'], dtype=_nn_np.float64)
        self.ids = _nn_np.asarray(pack['site_ids']).astype(str)
        self.geometry = _nn_np.asarray(pack['geometry'], dtype=_nn_np.float32)
        self.target = _nn_np.asarray(pack['target_cf'])
        self.eligible = _nn_np.asarray(pack['actual_mask'], dtype=bool) & _nn_np.isfinite(self.target) & (self.times[:, None, :] <= self.origin.value)
        self.daylight_mask = self.geometry[..., 5] > 0
        self.days = _nn_np.flatnonzero(self.eligible.any(axis=(1, 2)))
        if not len(self.days):
            raise ValueError('기준 시각 이전 학습 정답이 없다.')
        meta = response.get('metadata', {})
        if 'fit_origin' not in meta or _nn_stamp(meta['fit_origin']) > self.origin:
            raise ValueError('발전소 응답 적합 시각이 학습 기준을 넘는다.')
        for name in ('label_max_ts', 'generation_label_max_ts'):
            if meta.get(name) is not None and _nn_stamp(meta[name]) > _nn_stamp(meta['fit_origin']):
                raise ValueError('발전소 응답에 적합 시각 이후 정답이 사용됐다.')
        if 'site_ids' in response and (not _nn_np.array_equal(_nn_np.asarray(response['site_ids']).astype(str), self.ids)):
            raise ValueError('발전소 응답의 발전소 축이 다르다.')
        if 'times_ns' in response and (not _nn_np.array_equal(response['times_ns'], self.times)):
            raise ValueError('발전소 응답의 시각 축이 다르다.')
        base_key = 'baseline_cf' if personalization else 'global_baseline_cf'
        if base_key not in response:
            raise ValueError('개인화 비교에는 명시적인 global_baseline_cf가 필요하다.')
        self.baseline = _nn_np.asarray(response[base_key], dtype=_nn_np.float32)
        if self.baseline.shape != self.target.shape or not _nn_np.isfinite(self.baseline).all() or (self.baseline < 0).any():
            raise ValueError('발전소 응답 baseline의 축·값이 유효하지 않다.')
        features = _nn_np.asarray(response['site_features'], dtype=_nn_np.float32)
        if features.shape[0] != len(self.cap) or not _nn_np.isfinite(features).all():
            raise ValueError('발전소 응답 특징이 유효하지 않다.')
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = _nn_np.maximum(features.std(axis=0), 0.0001)
        self.features = ((features - self.feature_mean) / self.feature_scale).astype(_nn_np.float32)
        self.static_raw = _nn_np.asarray(pack['site_static'], dtype=_nn_np.float32)
        self.static_mean = _nn_np.nanmean(self.static_raw, axis=0)
        self.static_scale = _nn_np.maximum(_nn_np.nanstd(self.static_raw, axis=0), 0.0001)
        self.static = _nn_np.nan_to_num((self.static_raw - self.static_mean) / self.static_scale).astype(_nn_np.float32)
        counts = (self.eligible & self.daylight_mask).any(axis=2).sum(axis=0)
        columns = list(meta.get('feature_columns', []))
        confidence = features[:, columns.index('shrink_confidence')] if 'shrink_confidence' in columns else features[:, -1]
        self.support = (counts / (counts + 90.0) * _nn_np.clip(confidence, 0.0, 1.0)).astype(_nn_np.float32)
        if not personalization:
            self.features = _nn_np.zeros_like(self.features)
            self.support = _nn_np.zeros_like(self.support)
        lat, lon = (self.static_raw[:, 0], self.static_raw[:, 1])
        self.region = ((lat >= _nn_np.median(lat)).astype(_nn_np.int64) * 2 + (lon >= _nn_np.median(lon))).astype(_nn_np.int64)
        self.a_index = _nn_np.asarray(pack['station_a_index'], dtype=_nn_np.int64)
        self.b_index = _nn_np.asarray(pack['station_b_index'], dtype=_nn_np.int64)
        self.weather_stats = {p: _nn_stats(_nn_np.asarray(pack[p + '_forecast']), _nn_np.asarray(pack[p + '_mask']), self.days) for p in ('a', 'b')}
        w = _nn_np.asarray(pack['weight'], dtype=_nn_np.float64)[self.eligible.any(axis=1)]
        if not _nn_np.isfinite(w).all() or (w < 0).any() or w.mean() <= 0:
            raise ValueError('과거 정산 가중치가 유효하지 않다.')
        self.price_scale = float(w.mean())
        target_days = (_nn_pd.to_datetime(self.times[:, 0], utc=True).tz_convert('Asia/Seoul') - _nn_pd.Timedelta(hours=1)).tz_localize(None).to_numpy(dtype='datetime64[D]').astype(_nn_np.int64)
        phase = 2 * _nn_np.pi * target_days / 365.2425
        self.season = _nn_np.stack((_nn_np.sin(phase), _nn_np.cos(phase)), axis=1).astype(_nn_np.float32)
        hour = 2 * _nn_np.pi * _nn_np.arange(1, 25) / 24
        self.clock = _nn_np.stack((_nn_np.sin(hour), _nn_np.cos(hour)), axis=1).astype(_nn_np.float32)

    def weather(self, provider, days, drop=None):
        x = _nn_np.asarray(self.pack[provider + '_forecast'])[days].astype(_nn_np.float32)
        valid = _nn_np.asarray(self.pack[provider + '_mask'])[days] & _nn_np.isfinite(x)
        if drop is not None:
            valid = valid & ~drop[:, None, :, None, :]
        mean, scale = self.weather_stats[provider]
        x = _nn_np.where(valid, (x - mean) / scale, 0.0).transpose(0, 1, 2, 4, 3).reshape(len(days), x.shape[1], -1, 24)
        valid = valid.transpose(0, 1, 2, 4, 3).reshape(len(days), valid.shape[1], -1, 24)
        clock = _nn_np.broadcast_to(self.clock.T, (len(days), x.shape[1], 2, 24))
        return _nn_torch.from_numpy(_nn_np.ascontiguousarray(_nn_np.concatenate((x, valid, clock), axis=2), dtype=_nn_np.float32))

    def inputs(self, days, view='full'):
        drop = _nn_view_drops(view, len(days), self.pack['a_forecast'].shape[-1], self.pack['b_forecast'].shape[-1])
        return (self.weather('a', days, drop['a']), self.weather('b', days, drop['b']), _nn_torch.from_numpy(_nn_np.ascontiguousarray(self.geometry[days])), _nn_torch.from_numpy(self.static), _nn_torch.from_numpy(self.features), _nn_torch.from_numpy(_nn_np.ascontiguousarray(self.baseline[days])), _nn_torch.from_numpy(self.season[days]), _nn_torch.from_numpy(self.clock))

    def labels(self, days):
        mask = self.eligible[days]
        y = _nn_np.where(mask, self.target[days], 0.0).astype(_nn_np.float32)
        price = _nn_np.asarray(self.pack['weight'])[days] / self.price_scale
        return (_nn_torch.from_numpy(y), _nn_torch.from_numpy(mask), _nn_torch.from_numpy(_nn_np.nan_to_num(price).astype(_nn_np.float32)))

class _nn_WeatherEncoder(_nn_nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.stem = _nn_nn.Conv1d(channels, _nn_WIDTH, 1)
        self.layers = _nn_nn.ModuleList((_nn_nn.Conv1d(_nn_WIDTH, _nn_WIDTH, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)))

    def forward(self, x, full_day):
        z = _nn_F.silu(self.stem(x))
        if full_day:
            for conv in self.layers:
                z = z + 0.25 * _nn_F.silu(conv(z))
            global_context = z.mean(dim=-1, keepdim=True).expand_as(z)
        else:
            for conv in self.layers[:2]:
                z = z + 0.25 * _nn_F.silu(_nn_F.conv1d(z, conv.weight, conv.bias, padding=1, dilation=1))
            global_context = _nn_torch.zeros_like(z)
        return _nn_torch.cat((z, global_context), dim=1)

def _nn_aggregate(z, region_z, point, daylight, selected, cap, region):
    weights = selected.to(z.dtype) * cap[None, :, None]
    capacity = weights.sum(dim=1)
    denominator = capacity.clamp_min(1e-08)
    mean = (z * weights[..., None]).sum(dim=1) / denominator[..., None]
    variance = ((z - mean[:, None]).square() * weights[..., None]).sum(dim=1) / denominator[..., None]
    base_energy = (point * weights).sum(dim=1)
    extra = [capacity / cap.sum(), base_energy / denominator, (daylight * weights).sum(dim=1) / denominator]
    regions, region_points, shares = ([], [], [])
    for r in range(_nn_REGIONS):
        local = weights * (region[None, :, None] == r)
        local_cap = local.sum(dim=1)
        local_denominator = local_cap.clamp_min(1e-08)
        regions.append((region_z * local[..., None]).sum(dim=1) / local_denominator[..., None])
        region_points.append((point * local).sum(dim=1) / local_denominator)
        shares.append(local_cap / denominator)
    features = _nn_torch.cat((mean, variance, _nn_torch.stack(extra, dim=-1), *regions, _nn_torch.stack(region_points, dim=-1), _nn_torch.stack(shares, dim=-1)), dim=-1)
    return (features, base_energy, capacity)

_pc_D, _pc_M, _pc_HEADS, _pc_DROP, _pc_FOURIER = 64, 8, 4, 0.25, 4


def _pc_fourier(xy, n=_pc_FOURIER):
    f = 2.0 ** _nn_np.arange(n) * _nn_np.pi
    a = xy[..., None] * f
    return _nn_np.concatenate((_nn_np.sin(a), _nn_np.cos(a)), axis=-1).reshape(*xy.shape[:-1], -1).astype(_nn_np.float32)


def _pc_positions(data, na, nb):
    ll = data.static_raw[:, :2].astype(_nn_np.float64)
    st = []
    for idx, n in ((data.a_index, na), (data.b_index, nb)):
        for i in range(n):
            r = ll[idx == i]
            st.append(r.mean(0) if len(r) else ll.mean(0))
    st = _nn_np.array(st)
    lo, hi = ll.min(0), ll.max(0)
    return _pc_fourier((st - lo) / (hi - lo) * 2 - 1), _pc_fourier((ll - lo) / (hi - lo) * 2 - 1)


class _pc_Perceiver(_nn_nn.Module):

    def __init__(self, st_pos, site_pos, na, nb, daylevel):
        super().__init__()
        D, P = _pc_D, st_pos.shape[1]
        self.daylevel = bool(daylevel)
        self.register_buffer('st_pos', _nn_torch.from_numpy(st_pos))
        self.register_buffer('site_pos', _nn_torch.from_numpy(site_pos))
        self.register_buffer('prov', _nn_torch.cat((_nn_torch.zeros(na), _nn_torch.ones(nb))).float()[:, None])
        self.tok = _nn_nn.Linear(2 * _nn_WIDTH + P + 1, D)
        self.latents = _nn_nn.Parameter(_nn_torch.randn(_pc_M, D) * 0.1)
        self.cross = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.ln1, self.ln2, self.ln3 = _nn_nn.LayerNorm(D), _nn_nn.LayerNorm(D), _nn_nn.LayerNorm(D)
        self.self_attn = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.mlp = _nn_nn.Sequential(_nn_nn.Linear(D, 2 * D), _nn_nn.SiLU(), _nn_nn.Linear(2 * D, D))
        self.q = _nn_nn.Linear(4 * _nn_WIDTH + site_pos.shape[1], D)
        self.dec = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.inject = _nn_nn.Linear(D, _nn_SITE_WIDTH)
        _nn_nn.init.zeros_(self.inject.weight)
        _nn_nn.init.zeros_(self.inject.bias)

    def forward(self, za_full, zb_full, za, zb, drop=None):
        B = za_full.shape[0]
        tok = _nn_torch.cat((za_full, zb_full), 1).permute(0, 3, 1, 2)
        T, n = tok.shape[1], tok.shape[2]
        tok = _nn_torch.cat((tok, self.st_pos[None, None].expand(B, T, n, -1), self.prov[None, None].expand(B, T, n, 1)), -1)
        tok = self.tok(tok).reshape(B * T, n, _pc_D)
        kpm = None if drop is None else drop[:, None, :].expand(B, T, n).reshape(B * T, n)
        lat = self.latents[None].expand(B * T, _pc_M, _pc_D)
        lat = lat + self.cross(self.ln1(lat), tok, tok, key_padding_mask=kpm, need_weights=False)[0]
        y = self.ln2(lat)
        lat = lat + self.self_attn(y, y, y, need_weights=False)[0]
        lat = lat + self.mlp(self.ln3(lat))
        local = _nn_torch.cat((za, zb), -1).permute(0, 2, 1, 3)
        S = local.shape[2]
        qin = _nn_torch.cat((local, self.site_pos[None, None].expand(B, T, S, -1)), -1).reshape(B * T, S, -1)
        r = self.dec(self.q(qin), lat, lat, need_weights=False)[0].reshape(B, T, S, _pc_D).permute(0, 2, 1, 3)
        if self.daylevel:
            r = r.mean(dim=2, keepdim=True).expand_as(r)
        return self.inject(r)


class _nn_Model(_nn_nn.Module):

    def __init__(self, data, full_day=True, personalization=True, perceiver=None):
        super().__init__()
        self.full_day, self.personalization = (bool(full_day), bool(personalization))
        self.a_encoder = _nn_WeatherEncoder(4 * data.pack['a_forecast'].shape[-1] + 2)
        self.b_encoder = _nn_WeatherEncoder(4 * data.pack['b_forecast'].shape[-1] + 2)
        feature_width = 4 * _nn_WIDTH + data.static.shape[1] + data.features.shape[1] + data.geometry.shape[-1] + _nn_SITE_EMBEDDING + 1 + 2 + 2 + 1
        self.site_encoder = _nn_nn.Sequential(_nn_nn.Linear(feature_width, _nn_SITE_WIDTH), _nn_nn.SiLU(), _nn_nn.Linear(_nn_SITE_WIDTH, _nn_SITE_WIDTH), _nn_nn.SiLU())
        self.site_embedding = _nn_nn.Parameter(_nn_torch.zeros(len(data.cap), _nn_SITE_EMBEDDING))
        self.site_phase = _nn_nn.Parameter(_nn_torch.zeros(len(data.cap), 3))
        self.point_head = _nn_nn.Linear(_nn_SITE_WIDTH, 1)
        self.quantile_head = _nn_nn.Linear(_nn_SITE_WIDTH, len(_nn_LEVELS))
        self.region_projection = _nn_nn.Linear(_nn_SITE_WIDTH, _nn_REGION_WIDTH)
        group_features = 2 * _nn_SITE_WIDTH + 3 + _nn_REGIONS * _nn_REGION_WIDTH + 2 * _nn_REGIONS
        self.group_head = _nn_nn.Sequential(_nn_nn.Linear(group_features, _nn_WIDTH), _nn_nn.SiLU(), _nn_nn.Linear(_nn_WIDTH, 1))
        _nn_nn.init.constant_(self.point_head.bias, -0.3)
        _nn_nn.init.normal_(self.group_head[-1].weight, mean=0.0, std=0.001)
        _nn_nn.init.constant_(self.group_head[-1].bias, float(_nn_np.log(_nn_np.expm1(1.0))))
        with _nn_torch.no_grad():
            self.quantile_head.bias.copy_(_nn_torch.tensor(_nn_np.log(_nn_np.expm1([0.05, 0.15, 0.25, 0.25, 0.3])), dtype=_nn_torch.float32))
        for name in ('a_index', 'b_index', 'support', 'region'):
            self.register_buffer(name, _nn_torch.from_numpy(getattr(data, name).copy()))
        self.pc_drop = None
        self.pc = perceiver is not None
        if self.pc:
            na, nb = (data.pack['a_forecast'].shape[1], data.pack['b_forecast'].shape[1])
            st_pos, site_pos = _pc_positions(data, na, nb)
            self.perceiver = _pc_Perceiver(st_pos, site_pos, na, nb, perceiver == 'day')
        self.sd = getattr(data, 'siteday', None) is not None
        self.sd_x = None
        if self.sd:
            with _nn_torch.random.fork_rng(devices=[]):
                self.sd_inject = _nn_nn.Linear(int(data.siteday.shape[-1]), _nn_SITE_WIDTH)
            _nn_nn.init.zeros_(self.sd_inject.weight)
            _nn_nn.init.zeros_(self.sd_inject.bias)

    def forward(self, a, b, geometry, static, response_features, baseline, season, clock):
        batch, sites, hours, _ = geometry.shape

        full = []

        def encode(values, encoder, index):
            n, stations, channels, slots = values.shape
            z = encoder(values.reshape(n * stations, channels, slots), self.full_day).reshape(n, stations, 2 * _nn_WIDTH, slots)
            full.append(z)
            return z[:, index].permute(0, 1, 3, 2)
        za, zb = (encode(a, self.a_encoder, self.a_index), encode(b, self.b_encoder, self.b_index))
        support = self.support if self.personalization else _nn_torch.zeros_like(self.support)
        embedding = _nn_torch.tanh(self.site_embedding) * support[:, None]
        phase_inputs = _nn_torch.cat((season[:, None, None, :].expand(batch, sites, hours, -1), geometry[..., 1, None]), dim=-1)
        phase = 0.15 * _nn_torch.tanh(self.site_phase) * support[:, None]
        correction = _nn_torch.exp((phase_inputs * phase[None, :, None]).sum(dim=-1))
        physical = baseline.clamp_min(0.02) * (geometry[..., 5] > 0).to(baseline.dtype) * correction
        blocks = (za, zb, static[None, :, None].expand(batch, sites, hours, -1), response_features[None, :, None].expand(batch, sites, hours, -1), geometry, embedding[None, :, None].expand(batch, sites, hours, -1), baseline[..., None], season[:, None, None].expand(batch, sites, hours, -1), clock[None, None].expand(batch, sites, hours, -1), correction[..., None])
        h = self.site_encoder[0](_nn_torch.cat(blocks, dim=-1))
        if self.pc:
            h = h + self.perceiver(full[0], full[1], za, zb, self.pc_drop if self.training else None)
        if self.sd:
            h = h + self.sd_inject(self.sd_x)[:, :, None]
        z = self.site_encoder[3](self.site_encoder[2](self.site_encoder[1](h)))
        point = physical * _nn_F.softplus(self.point_head(z).squeeze(-1))
        context = _nn_torch.cat((za[..., _nn_WIDTH:], zb[..., _nn_WIDTH:]), dim=-1).mean(dim=1)
        return (point, z, physical, context)

    def quantiles(self, z, physical):
        return physical[..., None] * _nn_F.softplus(self.quantile_head(z)).cumsum(dim=-1)

    def query(self, z, point, geometry, selected, cap):
        features, base_energy, capacity = _nn_aggregate(z, self.region_projection(z), point, geometry[..., 5], selected, cap, self.region)
        return (base_energy * _nn_F.softplus(self.group_head(features).squeeze(-1)), capacity)

def _nn_individual_loss(point, target, mask, cap):
    w = mask.to(point.dtype) * cap[None, :, None]
    return ((point - target).square() * w).sum() / w.sum().clamp_min(1e-08)

def _nn_pinball(q, target, mask, cap):
    error = target[..., None] - q
    p = _nn_torch.tensor(_nn_LEVELS, dtype=q.dtype)
    w = mask.to(q.dtype) * cap[None, :, None]
    return (_nn_torch.maximum(p * error, (p - 1) * error) * w[..., None]).sum() / (len(_nn_LEVELS) * w.sum().clamp_min(1e-08))

def _nn_group_loss(model, z, point, geometry, target, mask, price, cap, codes, rng):
    losses = []
    for rate in _nn_SUBSETS:
        keep = _nn_torch.ones((len(target), len(cap), 1), dtype=_nn_torch.bool) if rate == 1 else _nn_torch.rand((len(target), len(cap), 1), generator=rng) < rate
        for g in (0, 1):
            selected = mask & keep & (codes[None, :, None] == g)
            energy, capacity = model.query(z, point, geometry, selected, cap)
            actual = (target * selected * cap[None, :, None]).sum(dim=1)
            active = capacity > 0
            losses.append((price * (energy - actual).abs() / cap.sum() * active).sum() / active.sum().clamp_min(1))
    return _nn_torch.stack(losses).mean()

def _nn_extended_quantiles(values, levels):
    values = _nn_np.sort(_nn_np.maximum(_nn_np.asarray(values, dtype=float), 0.0), axis=-1)
    lower = _nn_np.maximum(0.0, values[..., 0] - levels[0] * (values[..., 1] - values[..., 0]) / (levels[1] - levels[0]))
    upper = values[..., -1] + (1 - levels[-1]) * (values[..., -1] - values[..., -2]) / (levels[-1] - levels[-2])
    return (_nn_np.concatenate((lower[..., None], values, upper[..., None]), axis=-1), _nn_np.r_[0.0, levels, 1.0])

def _nn_inverse_quantiles(nodes, probabilities, uniform):
    output = _nn_np.zeros(uniform.shape, dtype=_nn_np.float64)
    for k in range(len(probabilities) - 1):
        chosen = (uniform >= probabilities[k]) & (uniform <= probabilities[k + 1])
        value = nodes[:, k] + (nodes[:, k + 1] - nodes[:, k]) * (uniform - probabilities[k]) / (probabilities[k + 1] - probabilities[k])
        output = _nn_np.where(chosen, value, output)
    return output

class _nn_Query:

    def __init__(self, point, z, region_z, daylight, cap, ids, region, head, quantiles=None):
        self.point, self.z, self.region_z, self.daylight = (point, z, region_z, daylight)
        self.cap, self.ids, self.region, self.head, self.quantiles = (cap, ids, region, head, quantiles)

    def generate_scenarios(self, seed, count, time_indices=None):
        ix = _nn_np.arange(len(self.point)) if time_indices is None else _nn_np.asarray(time_indices, dtype=int)
        if self.quantiles is None:
            return _nn_np.broadcast_to(self.point[ix, None], (len(ix), count, len(self.cap))).copy()
        output = _nn_np.empty((len(ix), count, len(self.cap)), _nn_np.float32)
        for j, i in enumerate(ix):
            u = _nn_np.random.default_rng(_nn_np.random.SeedSequence([int(seed), int(i)])).uniform(size=(count, len(self.cap)))
            nodes, probabilities = _nn_extended_quantiles(self.quantiles[i], _nn_np.asarray(_nn_LEVELS))
            output[j] = _nn_inverse_quantiles(nodes, probabilities, u)
        return output

    def group_query(self, groups, site_mask=None, time_indices=None):
        ix = _nn_np.arange(len(self.point)) if time_indices is None else _nn_np.asarray(time_indices, dtype=int)
        mask = _nn_np.ones((len(ix), len(self.cap)), dtype=bool) if site_mask is None else _nn_np.asarray(site_mask, dtype=bool)
        if mask.shape == self.point.shape and len(ix) != len(self.point):
            mask = mask[ix]
        if mask.shape != (len(ix), len(self.cap)):
            raise ValueError('질의 mask는 요청 시간×발전소 축이어야 한다.')
        codes = _nn_codes(groups, self.ids, self.cap)
        result = _nn_np.zeros((len(ix), 2), _nn_np.float64)
        for start in range(0, len(ix), 48):
            take = ix[start:start + 48]
            member = mask[start:start + 48]
            if self.head is None:
                for g in (0, 1):
                    result[start:start + len(take), g] = (self.point[take] * self.cap * member * (codes == g)).sum(axis=1)
                continue
            with _nn_torch.inference_mode():
                z = _nn_torch.from_numpy(self.z[take, :, None])
                rz = _nn_torch.from_numpy(self.region_z[take, :, None])
                point = _nn_torch.from_numpy(self.point[take, :, None])
                daylight = _nn_torch.from_numpy(self.daylight[take, :, None])
                cap = _nn_torch.from_numpy(self.cap.astype(_nn_np.float32))
                region = _nn_torch.from_numpy(self.region)
                for g in (0, 1):
                    selected = _nn_torch.from_numpy((member * (codes == g))[:, :, None])
                    features, base, _ = _nn_aggregate(z, rz, point, daylight, selected, cap, region)
                    energy = base * _nn_F.softplus(self.head(features).squeeze(-1))
                    result[start:start + len(take), g] = energy[:, 0].numpy()
        return result

def _nn_predict(model, data, start, end, mode, meta, batch_days, view='full'):
    select = (data.times >= _nn_stamp(start).value) & (data.times <= _nn_stamp(end).value)
    days = _nn_np.flatnonzero(select.any(axis=1))
    arrays = {key: [] for key in ('point', 'z', 'region_z', 'daylight', 'times', 'q', 'context')}
    began = _nn_time.perf_counter()
    model.eval()
    with _nn_torch.inference_mode():
        for pos in range(0, len(days), batch_days):
            take = days[pos:pos + batch_days]
            inputs = data.inputs(take, view)
            if getattr(model, 'sd', False):
                model.sd_x = _nn_torch.from_numpy(data.siteday[take])
            point, z, physical, context = model(*inputs)
            keep = select[take].reshape(-1)

            def flatten(x):
                return x.permute(0, 2, 1, *range(3, x.ndim)).reshape(-1, len(data.cap), *x.shape[3:]).numpy()[keep].copy()
            if mode == 'quantile':
                q = flatten(model.quantiles(z, physical))
                arrays['q'].append(q)
                arrays['point'].append(q[..., 2].copy())
            else:
                arrays['point'].append(flatten(point))
            if mode == 'group':
                arrays['z'].append(flatten(z))
                arrays['region_z'].append(flatten(model.region_projection(z)))
            arrays['daylight'].append(flatten(inputs[2][..., 5]))
            arrays['times'].append(data.times[take].reshape(-1)[keep])
            arrays['context'].append(context.reshape(-1, 2 * _nn_WIDTH).numpy()[keep].copy())
    if not arrays['point']:
        raise ValueError('평가 예보 시각이 없다.')
    point, daylight = (_nn_np.concatenate(arrays['point']), _nn_np.concatenate(arrays['daylight']))
    q = _nn_np.concatenate(arrays['q']) if mode == 'quantile' else None
    z = _nn_np.concatenate(arrays['z']) if mode == 'group' else None
    region_z = _nn_np.concatenate(arrays['region_z']) if mode == 'group' else None
    query = _nn_Query(point, z, region_z, daylight, data.cap.copy(), data.ids.copy(), data.region.copy(), _nn_copy.deepcopy(model.group_head).eval() if mode == 'group' else None, q)
    times = _nn_pd.to_datetime(_nn_np.concatenate(arrays['times']), utc=True).tz_convert('Asia/Seoul')
    metadata = dict(meta, predict_seconds=_nn_time.perf_counter() - began, point_cf_role='marginal_median' if mode == 'quantile' else 'individual_mean_estimate', group_query_role='personalized_point_sum_times_learned_ratio' if mode == 'group' else 'sum_or_scenario_median', scenario_kind='independent_piecewise_quantile' if mode == 'quantile' else 'degenerate_point', quantile_tails='linear_extrapolation_to_0_1', joint_dependence_fitted=False, context_features_role='diagnostic_latent_model_features_not_for_dependence_policy', prediction_start=times.min().isoformat(), prediction_end=times.max().isoformat())
    bundle = dict(ts=times, site_ids=data.ids.copy(), cap_kw=data.cap.copy(), point_cf=point, night_mask=daylight <= 0, context_features=_nn_np.concatenate(arrays['context']), generate_scenarios=query.generate_scenarios, group_query=None if mode == 'quantile' else query.group_query, metadata=metadata)
    if q is not None:
        bundle.update(quantiles_cf=q, quantile_cf=q, quantile_levels=_nn_np.asarray(_nn_LEVELS))
    return bundle

def _nn_save(path, model, data, bundle, codes):
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle['metadata']['checkpoint_path'] = str(path.resolve())
    _nn_torch.save(dict(format_version=1, model_state_dict=model.state_dict(), metadata=bundle['metadata'], architecture=dict(weather_width=_nn_WIDTH, site_width=_nn_SITE_WIDTH, site_embedding=_nn_SITE_EMBEDDING, region_width=_nn_REGION_WIDTH, regions=_nn_REGIONS, levels=list(_nn_LEVELS), a_channels=int(data.pack['a_forecast'].shape[-1]), b_channels=int(data.pack['b_forecast'].shape[-1]), static_width=int(data.static.shape[-1]), response_width=int(data.features.shape[-1]), geometry_width=int(data.geometry.shape[-1])), normalization=dict(weather={p: dict(mean=_nn_torch.from_numpy(m.copy()), scale=_nn_torch.from_numpy(s.copy())) for p, (m, s) in data.weather_stats.items()}, static_mean=_nn_torch.from_numpy(data.static_mean.copy()), static_scale=_nn_torch.from_numpy(data.static_scale.copy()), static=_nn_torch.from_numpy(data.static.copy()), feature_mean=_nn_torch.from_numpy(data.feature_mean.copy()), feature_scale=_nn_torch.from_numpy(data.feature_scale.copy()), response_features=_nn_torch.from_numpy(data.features.copy()), support=_nn_torch.from_numpy(data.support.copy()), price_scale=data.price_scale), axes=dict(site_ids=data.ids.tolist(), cap_kw=_nn_torch.from_numpy(data.cap.copy()), a_index=_nn_torch.from_numpy(data.a_index.copy()), b_index=_nn_torch.from_numpy(data.b_index.copy()), region=_nn_torch.from_numpy(data.region.copy()), train_groups=codes.clone()), response_parameters=_nn_torch.from_numpy(_nn_np.asarray(data.response.get('parameters', _nn_np.empty((len(data.cap), 0))), dtype=_nn_np.float32)), response_parameters_shared=_nn_torch.from_numpy(_nn_np.asarray(data.response.get('parameters_shared', _nn_np.empty(0)), dtype=_nn_np.float32)), response_metadata=data.response.get('metadata', {})), path)

def _nn_fit_predict(pack, fit_origin, eval_start, eval_end, response, mode='point', epochs=20, checkpoint_epochs=(20,), seed=0, threads=4, batch_days=8, learning_rate=0.002, groups=None, output_dir=None, enable_full_day=True, enable_personalization=True, schedule='constant', view='full', perceiver=None, siteday_raw=None):
    if mode not in ('point', 'quantile', 'group') or _nn_stamp(eval_start) <= _nn_stamp(fit_origin):
        raise ValueError('모드 또는 학습·평가 경계가 유효하지 않다.')
    _nn_torch.set_num_threads(int(threads))
    _nn_torch.manual_seed(int(seed))
    data = _nn_Data(_nn_load(pack), response, fit_origin, enable_personalization)
    data.siteday, siteday_info = None, None
    if siteday_raw is not None:
        data.siteday, fitted = _sd_standardize(siteday_raw, data.days)
        siteday_info = dict(columns=list(SITEDAY_COLUMNS), mean=fitted['mean'], sd=fitted['sd'], nan_frac=fitted['nan_frac'], fit_origin=data.origin.isoformat())
    model = _nn_Model(data, enable_full_day, enable_personalization, perceiver)
    optimizer = _nn_torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    if schedule not in ('constant', 'cosine_warm'):
        raise ValueError('학습률 일정은 constant 또는 cosine_warm')
    steps_per_epoch = int(_nn_np.ceil(len(data.days) / int(batch_days)))
    drop_rng = _nn_np.random.default_rng(int(seed) + 7919)
    total_steps, step_count = (int(epochs) * steps_per_epoch, 0)
    cap, codes = (_nn_torch.from_numpy(data.cap.astype(_nn_np.float32)), _nn_torch.from_numpy(_nn_codes(groups, data.ids, data.cap)))
    checkpoints = sorted({int(e) for e in checkpoint_epochs if 0 < int(e) <= epochs} | {int(epochs)})
    rng, query_rng = (_nn_np.random.default_rng(seed), _nn_torch.Generator().manual_seed(seed + 11))
    used_ts = _nn_np.broadcast_to(data.times[:, None, :], data.target.shape)[data.eligible]
    metadata = dict(siteday_info=siteday_info, candidate='day_regime_' + mode, mode=mode, schedule=schedule, input_view=view, perceiver=perceiver, fit_origin=data.origin.isoformat(), label_max_ts=_nn_pd.Timestamp(int(used_ts.max()), tz='UTC').tz_convert('Asia/Seoul').isoformat(), seed=int(seed), threads=int(threads), batch_days=int(batch_days), learning_rate=float(learning_rate), enable_full_day=bool(enable_full_day), enable_personalization=bool(enable_personalization), temporal_receptive_field=31 if enable_full_day else 5, temporal_global_pool=bool(enable_full_day), available_forecast_rounds=[10, 17], future_actuals_or_price_input=False, autoregressive_generation_input=False, source_hash=_nn_hashlib.sha256(_nn_Path(__file__).read_bytes()).hexdigest(), source_sha256=_nn_hashlib.sha256(_nn_Path(__file__).read_bytes()).hexdigest(), pack_sha256=data.pack.get('manifest', {}).get('pack_sha256'), pack_path=str(data.pack.get('pack_path', 'in_memory')), pack_manifest=data.pack.get('manifest', {}), response_metadata=_nn_copy.deepcopy(response.get('metadata', {})), baseline_kind='site_response' if enable_personalization else 'global_response_applied_to_each_site_geometry', normalization_fit_origin=data.origin.isoformat(), price_scale=data.price_scale, train_days=len(data.days), observed_labels=int(data.eligible.sum()), group_training_mask='observed_actual_including_night_at_or_before_origin', individual_training_mask='observed_actual_daylight_at_or_before_origin', loss={'point': 'capacity_weighted_cf_mse', 'quantile': 'capacity_weighted_cf_pinball', 'group': 'observed_subset_price_energy_mae+0.1_capacity_weighted_cf_mse'}[mode], group_representation='mean+variance+regional_embeddings+regional_cf+regional_capacity+personalized_point_sum', group_personalization_explicit=True, region_definition='four_metadata_lat_lon_median_cells', subset_rates=list(_nn_SUBSETS), site_regularization=_nn_SITE_REGULARIZATION, selection_end=data.origin.isoformat(), epoch_selected_on_prediction_target=False, quantile_policy_frozen=True, policy_fit_origin=data.origin.isoformat(), joint_model=False)
    bundles, trace, elapsed_fit = ({}, [], 0.0)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        began = _nn_time.perf_counter()
        total, individual_total, group_total, steps = (0.0, 0.0, 0.0, 0)
        order = rng.permutation(data.days)
        for pos in range(0, len(order), int(batch_days)):
            days = order[pos:pos + int(batch_days)]
            if schedule == 'cosine_warm':
                factor = 0.5 * (1 + _nn_np.cos(_nn_np.pi * step_count / total_steps)) * min(1.0, (step_count + 1) / steps_per_epoch)
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate * factor
            if model.pc:
                model.pc_drop = _nn_torch.from_numpy(drop_rng.random((len(days), model.perceiver.prov.shape[0])) < _pc_DROP)
            if model.sd:
                model.sd_x = _nn_torch.from_numpy(data.siteday[days])
            step_count += 1
            inputs = data.inputs(days, view)
            target, mask, price = data.labels(days)
            daylight = mask & (inputs[2][..., 5] > 0)
            optimizer.zero_grad(set_to_none=True)
            point, z, physical, _ = model(*inputs)
            individual = _nn_pinball(model.quantiles(z, physical), target, daylight, cap) if mode == 'quantile' else _nn_individual_loss(point, target, daylight, cap)
            aggregate = _nn_group_loss(model, z, point, inputs[2], target, mask, price, cap, codes, query_rng) if mode == 'group' else individual.new_zeros(())
            loss = aggregate + _nn_AUXILIARY_WEIGHT * individual if mode == 'group' else individual
            loss = loss + _nn_SITE_REGULARIZATION * (model.site_embedding.square().mean() + model.site_phase.square().mean())
            loss.backward()
            _nn_nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach())
            individual_total += float(individual.detach())
            group_total += float(aggregate.detach())
            steps += 1
        duration = _nn_time.perf_counter() - began
        elapsed_fit += duration
        trace.append(dict(epoch=epoch, steps=steps, seconds=duration, training_loss=total / steps, individual_loss=individual_total / steps, group_loss=group_total / steps))
        print(f'[day_regime] {mode} epoch={epoch}/{epochs} loss={total / steps:.6f} seconds={duration:.2f}', flush=True)
        if epoch in checkpoints:
            info = dict(metadata, epochs=epoch, quantile_epochs=epoch, fit_seconds=elapsed_fit, trace=_nn_copy.deepcopy(trace))
            bundles[epoch] = _nn_predict(model, data, eval_start, eval_end, mode, info, int(batch_days), view)
            if output_dir is not None:
                _nn_save(_nn_Path(output_dir) / f'checkpoint_{epoch}.pt', model, data, bundles[epoch], codes)
    return dict(bundles[int(epochs)], checkpoints=bundles)


import gc as _boost_gc
import os as _boost_os
import time as _boost_time
_boost_os.environ.setdefault('OMP_NUM_THREADS', '4')
_boost_os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
_boost_os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as _boost_np
import pandas as _boost_pd
from sklearn.ensemble import ExtraTreesRegressor as _boost_ExtraTreesRegressor, HistGradientBoostingRegressor as _boost_HistGradientBoostingRegressor
from sklearn.ensemble._hist_gradient_boosting import binning as _boost_binning
from sklearn.utils.parallel import Parallel as _boost_SklearnParallel
from threadpoolctl import threadpool_limits as _boost_threadpool_limits
_boost_FAMILY = 'hgb'
_boost_USE_META = False
_boost_REPRESENTATION = 'raw'
_boost_USE_ARRAY = False
_boost_SEED = 0
_boost_THREADS = 4
_boost_BOOST_STEPS = (25, 50, 75, 100, 150, 200, 300, 400, 600)
_boost_FOREST_STEPS = (64, 128)
_boost_LAST_RUN = None

class _boost_SerialBinning(_boost_SklearnParallel):

    def __init__(self, *args, **kwargs):
        kwargs['n_jobs'] = 1
        super().__init__(*args, **kwargs)
_boost_binning.Parallel = _boost_SerialBinning

def _boost_stamp(value):
    t = _boost_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _boost_settings():
    return {'family': _boost_FAMILY, 'use_meta': bool(_boost_USE_META), 'representation': _boost_REPRESENTATION, 'use_array': bool(_boost_USE_ARRAY), 'steps': _boost_FOREST_STEPS if _boost_FAMILY == 'extra' else _boost_BOOST_STEPS}

def _boost_contract(tr):
    return tr.attrs['strict_context']

def _boost_feature_frame(rows, contract, settings, inner):
    columns = list(contract['base_numeric_columns']) + list(contract['context_columns'])
    categories = []
    if settings['use_meta']:
        columns += list(contract['metadata_columns'])
        categories = list(contract['categorical_columns'])
    if settings['use_array']:
        names = contract.get('array_columns', [c for c in rows if c.startswith('arr_')])
        columns += list(names)
    replacements = set(contract['physical_columns'] + contract['metadata_columns'])
    source = ['inner_' + c if inner and c in replacements else c for c in columns]
    x = rows[source].copy()
    x.columns = columns
    if settings['representation'] == 'direction':
        beta, gamma = (_boost_np.deg2rad(x.tilt.to_numpy(dtype=float)), _boost_np.deg2rad(x.paz.to_numpy(dtype=float)))
        x['panel_south'] = _boost_np.sin(beta) * _boost_np.cos(gamma)
        x['panel_west'] = _boost_np.sin(beta) * _boost_np.sin(gamma)
        columns = [c for c in columns if c not in ('tilt', 'paz')] + ['panel_south', 'panel_west']
        x = x[columns]
    family = settings['family']
    if family == 'hgb':
        for name in categories:
            x[name] = _boost_pd.Categorical(x[name])
    elif family == 'cat':
        for name in categories:
            x[name] = x[name].map(lambda value: '__MISSING__' if _boost_pd.isna(value) else f'C{int(value)}')
    elif family == 'extra':
        x = _boost_np.array(x.to_numpy(), dtype=_boost_np.float32, order='C', copy=True)
    return (x, columns, categories)

def _boost_norm(rows, inner):
    name = 'inner_cs_cf' if inner else 'cs_cf'
    value = rows[name].to_numpy(dtype=float).clip(min=0.02)
    return value

def _boost_params(family, trees):
    if family == 'hgb':
        return dict(loss='squared_error', learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20, early_stopping=False, max_iter=trees, random_state=_boost_SEED)
    if family == 'cat':
        return dict(loss_function='RMSE', learning_rate=0.08, depth=6, l2_leaf_reg=3.0, iterations=trees, random_seed=_boost_SEED, thread_count=_boost_THREADS, has_time=True, boosting_type='Plain', max_ctr_complexity=1, one_hot_max_size=2, allow_writing_files=False, use_best_model=False, verbose=False)
    if family == 'extra':
        return dict(n_estimators=trees, criterion='squared_error', max_depth=16, max_leaf_nodes=2048, min_samples_leaf=40, max_features=0.7, bootstrap=False, n_jobs=1, random_state=_boost_SEED)
    return dict(objective='regression', learning_rate=0.08, num_leaves=63, min_child_samples=20, max_bin=255, n_estimators=trees, n_jobs=_boost_THREADS, random_state=_boost_SEED, verbosity=-1, deterministic=True, force_col_wise=True)

def _boost_fit(rows, contract, settings, inner, trees):
    rows = rows.sort_values(['ts', 'site_id'], kind='stable', ignore_index=True)
    x, columns, categories = _boost_feature_frame(rows, contract, settings, inner)
    n = _boost_norm(rows, inner)
    y = rows.cf.to_numpy(dtype=float) / n
    family, params = (settings['family'], _boost_params(settings['family'], trees))
    if family == 'hgb':
        cst = _mono_cst(columns)
        if any(cst):
            params = dict(params, monotonic_cst=cst)
        model = _boost_HistGradientBoostingRegressor(**params)
    elif family == 'cat':
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(**params)
    elif family == 'extra':
        model = _boost_ExtraTreesRegressor(**params)
    else:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(**params)
    started = _boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        kwargs = {'sample_weight': n}
        if family == 'cat':
            kwargs['cat_features'] = categories
        model.fit(x, y, **kwargs)
    info = {'rows': len(rows), 'features': len(columns), 'trees': trees, 'fit_seconds': _boost_time.perf_counter() - started, 'max_training_ts': rows.ts.max().isoformat(), 'normalized_target_min': float(y.min()), 'normalized_target_max': float(y.max()), 'target_clipping': False, 'estimator_params': params}
    return (model, info)

def _boost_predict(model, x, family, trees=None):
    if family == 'cat':
        return model.predict(x, ntree_end=trees or 0, thread_count=_boost_THREADS)
    if family == 'lgb':
        return model.predict(x, num_iteration=trees)
    return model.predict(x)

def _boost_staged(model, x, family, steps):
    if family == 'hgb':
        for iteration, pred in enumerate(model.staged_predict(x), 1):
            if iteration in steps:
                yield (iteration, pred)
    elif family in ('cat', 'lgb'):
        for iteration in steps:
            yield (iteration, _boost_predict(model, x, family, iteration))
    else:
        accumulator = _boost_np.zeros(len(x), dtype=float)
        for iteration, tree in enumerate(model.estimators_, 1):
            accumulator += tree.predict(x)
            if iteration in steps:
                yield (iteration, accumulator / iteration)

def _boost_decode(raw, normalization):
    prediction = _boost_np.maximum(_boost_np.asarray(raw, dtype=float) * normalization, 0)
    return prediction

def _boost_run(tr, ev, vcut, score, settings):
    global _boost_LAST_RUN
    contract = _boost_contract(tr)
    inner_origin, outer_origin = (_boost_stamp(contract['inner_origin']), _boost_stamp(contract['outer_origin']))
    fit_d = tr.loc[tr.ts <= inner_origin]
    val = tr.loc[tr.ts >= _boost_stamp(vcut)]
    select = (val.ts > _boost_stamp(vcut)) & (val.ts <= outer_origin)
    selected_rows, select_mask = (val.loc[select], select.to_numpy(dtype=bool))
    model, inner_info = _boost_fit(fit_d, contract, settings, True, max(settings['steps']))
    x, _, _ = _boost_feature_frame(val, contract, settings, True)
    normalization = _boost_norm(val, True)
    scores, best, best_prediction = ({}, None, None)
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        for trees, raw in _boost_staged(model, x, settings['family'], settings['steps']):
            prediction = _boost_decode(raw, normalization)
            loss = float(score(selected_rows, prediction[select_mask]))
            scores[trees] = loss
            if best is None or loss < scores[best]:
                best, best_prediction = (trees, prediction.copy())
    del model, x
    _boost_gc.collect()
    full = tr.loc[tr.ts <= outer_origin]
    model, outer_info = _boost_fit(full, contract, settings, False, best)
    x, _, _ = _boost_feature_frame(ev, contract, settings, False)
    started = _boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        prediction = _boost_decode(_boost_predict(model, x, settings['family']), _boost_norm(ev, False))
    _boost_LAST_RUN = {'settings': settings, 'chosen_trees': best, 'inner_scores': scores, 'inner_selection_rows': len(selected_rows), 'inner_selection_label_max_ts': selected_rows.ts.max().isoformat(), 'inner_fit': inner_info, 'outer_fit': outer_info, 'prediction_seconds': _boost_time.perf_counter() - started, 'validation_rows_returned': len(val), 'evaluation_rows': len(ev), 'stage_selected_at_maximum': best == max(settings['steps'])}
    print(f"[strict_boost] {settings['family']} meta={settings['use_meta']} {settings['representation']}: trees={best}, inner two-group scores={scores}", flush=True)
    return (best_prediction, prediction)


import hashlib as _joint_hashlib
from pathlib import Path as _joint_Path
import warnings as _joint_warnings
import numpy as _joint_np
import pandas as _joint_pd
from scipy.optimize import nnls as _joint_nnls
from scipy.special import ndtr as _joint_ndtr, ndtri as _joint_ndtri, softmax as _joint_softmax
from sklearn.cluster import KMeans as _joint_KMeans
from threadpoolctl import threadpool_limits as _joint_threadpool_limits
_joint_ROOT = _joint_Path(__file__).resolve().parents[1]
_joint_DATA = _joint_ROOT / 'data'
_joint_CAP_MIN = 20000.0
_joint_SCENARIO_COUNT = 129
_joint_SCENARIO_SEED = 20261009
_joint_TIME_CHUNK = 48
_joint_MIN_PAIR_OVERLAP = 200
_joint_PRIOR_EFFECTIVE_HOURS = 800.0
_joint_LEVELS = _joint_np.array([0.05, 0.2, 0.5, 0.8, 0.95])
_joint_QUANTILE_TAILS = 'linear_extrapolation_to_0_1'
_joint_CONTEXT_COLUMNS = ('a_cloud17_mean', 'a_cloud17_spatial_std', 'b_cloud17_mean', 'b_cloud17_spatial_std', 'provider_cloud17_abs_difference', 'a_cloud_revision17_minus10', 'b_cloud_revision17_minus10', 'a_targetday_cloud17_mean', 'b_targetday_cloud17_mean')
_joint_COMPONENT_NAMES = ('global', 'station_a', 'station_b', 'distance100km_rbf')

def _joint_stamp(value):
    value = _joint_pd.Timestamp(value)
    return value.tz_localize('Asia/Seoul') if value.tzinfo is None else value.tz_convert('Asia/Seoul')

def _joint_times(values):
    return _joint_pd.DatetimeIndex(_joint_pd.to_datetime(values, utc=True)).tz_convert('Asia/Seoul')

def _joint_ns(values):
    values = _joint_np.asarray(values)
    if _joint_np.issubdtype(values.dtype, _joint_np.integer):
        return values.astype(_joint_np.int64, copy=False)
    return _joint_times(values).as_unit('ns').asi8

def _joint_smp(path):
    frame = _joint_pd.read_csv(path)
    frame['ts_str'] = frame.ts
    frame['ts'] = _joint_times(frame.ts)
    if 'k' not in frame:
        frame['k'] = _joint_np.where(frame.ts.dt.hour.between(11, 15), 3.0, 1.0)
    return frame.set_index('ts')
def _joint_axis(path):
    frame = _joint_pd.read_csv(path, usecols=['ts'])
    frame['ts_str'] = frame.ts
    frame['ts'] = _joint_times(frame.ts)
    return frame.set_index('ts')
_joint_SMP_TEST = _joint_axis(_joint_DATA / 'smp.csv')
_joint_SMP = _joint_smp(_joint_DATA / 'train' / 'smp.csv')
_joint_SITES = _joint_pd.read_csv(_joint_DATA / 'sites.csv').set_index('site_id')

def _joint_balance_cost(sign, cap, station):
    total = cap.sum()
    cost = 4 * (_joint_np.dot(sign, cap) / total) ** 2
    for codes in station:
        totals = _joint_np.bincount(codes, weights=cap)
        difference = _joint_np.bincount(codes, weights=sign * cap, minlength=len(totals))
        cost += _joint_np.sum(difference ** 2 / totals) / total
    return float(cost)

def _joint_compose(val, val_pred):
    frame = _joint_SITES.sort_index()
    cap = frame.capacity_kw.to_numpy(dtype=float)
    station = []
    for column in ('wa_station', 'wb_station'):
        values = frame[column].astype(object).where(frame[column].notna(), 'missing_' + frame.index.astype(str))
        station.append(_joint_pd.factorize(values, sort=True)[0])
    sign = _joint_np.zeros(len(frame), dtype=_joint_np.int8)
    for i in _joint_np.argsort(-cap, kind='stable'):
        sign[i] = 1
        positive = _joint_balance_cost(sign, cap, station)
        sign[i] = -1
        negative = _joint_balance_cost(sign, cap, station)
        sign[i] = 1 if positive <= negative else -1
    for _ in range(len(frame)):
        first = cap[sign == 1].sum()
        second = cap.sum() - first
        if min(first, second) >= _joint_CAP_MIN - 1e-08:
            break
        small = 1 if first < second else -1
        donors = _joint_np.flatnonzero((sign != small) & (cap <= max(first, second) - _joint_CAP_MIN + 1e-08))
        moved = donors[_joint_np.argmin(_joint_np.abs(cap[donors] - abs(first - second) / 2))]
        sign[moved] *= -1
    return _joint_pd.Series(_joint_np.where(sign == 1, 'G1', 'G2'), index=frame.index, name='group')
_joint_FIXED_GROUPS = _joint_compose(None, None)

def _joint_codes(groups, site_ids):
    if isinstance(groups, _joint_pd.Series):
        values = groups.reindex(_joint_np.asarray(site_ids).astype(str)).to_numpy()
    elif isinstance(groups, dict):
        values = _joint_np.asarray([groups[str(site)] for site in site_ids])
    else:
        values = _joint_np.asarray(groups)
    return _joint_np.where(values == 'G1', 0, _joint_np.where(values == 'G2', 1, values)).astype(_joint_np.int8)

def _joint_lookup(pack, times):
    axis = _joint_np.asarray(pack['times_ns'], dtype=_joint_np.int64).reshape(-1)
    times = _joint_ns(times)
    indices = _joint_np.searchsorted(axis, times)
    if _joint_np.any(indices >= len(axis)) or not _joint_np.array_equal(axis[_joint_np.minimum(indices, len(axis) - 1)], times):
        raise ValueError('Requested timestamps are absent from the pack')
    return (indices // 24, indices % 24)

def _joint_weighted_mean(values, cap):
    mask = _joint_np.isfinite(values)
    weights = mask * cap[None, :, None]
    numerator = (_joint_np.where(mask, values, 0.0) * cap[None, :, None]).sum(axis=1)
    denominator = weights.sum(axis=1)
    return _joint_np.divide(numerator, denominator, out=_joint_np.full_like(numerator, _joint_np.nan), where=denominator > 0)

def _joint_weather_context(pack, times):
    day, slot = _joint_lookup(pack, times)
    chosen, inverse = _joint_np.unique(day, return_inverse=True)
    cap = _joint_np.asarray(pack['capacities'], dtype=float)
    manifest = pack.get('manifest', {})
    a_column = list(manifest.get('a_channels', ['wa_cloud'])).index('wa_cloud')
    b_column = list(manifest.get('b_channels', ['unused'] * 20 + ['wb_cloud'])).index('wb_cloud')
    rounds = list(manifest.get('rounds', [10, 17]))
    morning, evening = (rounds.index(10), rounds.index(17))
    cloud = {}
    for provider, column in (('a', a_column), ('b', b_column)):
        stations = _joint_np.asarray(pack['station_' + provider + '_index'], dtype=int)
        raw = _joint_np.asarray(pack[provider + '_forecast'])
        cloud[provider] = (raw[chosen, :, morning, :, column][:, stations, :], raw[chosen, :, evening, :, column][:, stations, :])
    means, deviations, revisions, day_mean = ({}, {}, {}, {})
    for provider in ('a', 'b'):
        earlier, later = cloud[provider]
        means[provider] = _joint_weighted_mean(later, cap)
        deviations[provider] = _joint_np.sqrt(_joint_np.maximum(_joint_weighted_mean((later - means[provider][:, None, :]) ** 2, cap), 0.0))
        revisions[provider] = _joint_weighted_mean(later - earlier, cap)
        with _joint_warnings.catch_warnings():
            _joint_warnings.simplefilter('ignore', RuntimeWarning)
            day_mean[provider] = _joint_np.nanmean(means[provider], axis=1)
    disagreement = _joint_weighted_mean(_joint_np.abs(cloud['a'][1] - cloud['b'][1]), cap)
    fields = (means['a'], deviations['a'], means['b'], deviations['b'], disagreement, revisions['a'], revisions['b'], _joint_np.broadcast_to(day_mean['a'][:, None], means['a'].shape), _joint_np.broadcast_to(day_mean['b'][:, None], means['b'].shape))
    return _joint_np.stack(fields, axis=-1)[inverse, slot].astype(_joint_np.float64)

def _joint_gate(context, law):
    context = _joint_np.asarray(context, dtype=float)
    context = _joint_np.where(_joint_np.isfinite(context), context, _joint_np.asarray(law['context_fill']))
    standardized = (context - _joint_np.asarray(law['context_mean'])) / _joint_np.asarray(law['context_scale'])
    distances = ((standardized[:, None, :] - _joint_np.asarray(law['context_centers'])[None, :, :]) ** 2).sum(axis=2)
    return _joint_softmax(-distances / (2 * float(law['gate_temperature'])), axis=1)

def _joint_membership(pack, times, law, context=None, context_columns=None):
    if list(law['context_columns']) != list(_joint_CONTEXT_COLUMNS):
        raise ValueError('The law uses a different forecast context definition')
    if context is None:
        context = _joint_weather_context(pack, times)
    elif list(context_columns or ()) != list(_joint_CONTEXT_COLUMNS):
        raise ValueError('Context overrides must name the exact fitted forecast columns')
    if _joint_np.asarray(context).shape != (len(times), len(_joint_CONTEXT_COLUMNS)):
        raise ValueError('Forecast context shape does not match the timestamp axis')
    return _joint_gate(context, law)

def _joint_quantile_policy(metadata):
    if metadata.get('quantile_tails', _joint_QUANTILE_TAILS) != _joint_QUANTILE_TAILS:
        raise ValueError('Quantile tails must use the same fixed linear extrapolation')
    source_origin = _joint_stamp(metadata['fit_origin'])
    if metadata.get('quantile_policy_frozen') is True:
        policy_origin = _joint_stamp(metadata['policy_fit_origin'])
        epochs = metadata.get('quantile_epochs')
        if metadata.get('epoch_selected_on_prediction_target') is not False or not isinstance(epochs, (int, _joint_np.integer)) or epochs < 1 or (policy_origin > source_origin):
            raise ValueError('Quantile epochs must be fixed before the source prediction origin')
        return {'kind': 'fixed_epochs', 'epochs': int(epochs)}
    iterations = metadata.get('quantile_iterations', metadata.get('iterations'))
    if iterations == 250 and metadata.get('quantile_iteration_selection') is False:
        return {'kind': 'legacy_fixed_iterations', 'iterations': 250}
    raise ValueError('OOF dependence requires an explicit frozen quantile policy')

def _joint_extended_quantiles(values, levels):
    values = _joint_np.sort(_joint_np.maximum(_joint_np.asarray(values, dtype=float), 0.0), axis=-1)
    lower = _joint_np.maximum(0.0, values[..., 0] - levels[0] * (values[..., 1] - values[..., 0]) / (levels[1] - levels[0]))
    upper = values[..., -1] + (1 - levels[-1]) * (values[..., -1] - values[..., -2]) / (levels[-1] - levels[-2])
    return (_joint_np.concatenate((lower[..., None], values, upper[..., None]), axis=-1), _joint_np.r_[0.0, levels, 1.0])

def _joint_pit(actual, quantiles, levels):
    nodes, probabilities = _joint_extended_quantiles(quantiles, levels)
    result = _joint_np.zeros(actual.shape, dtype=float)
    for index in range(len(probabilities) - 1):
        lower, upper = (nodes[..., index], nodes[..., index + 1])
        chosen = (actual >= lower) & (actual < upper)
        fraction = _joint_np.divide(actual - lower, upper - lower, out=_joint_np.zeros_like(actual), where=upper > lower)
        result[chosen] = (probabilities[index] + (probabilities[index + 1] - probabilities[index]) * fraction)[chosen]
    result[actual >= nodes[..., -1]] = 1.0
    tied = (nodes == actual[..., None]).sum(axis=-1) > 1
    if tied.any():
        matching = nodes == actual[..., None]
        lower = _joint_np.min(_joint_np.where(matching, probabilities, _joint_np.inf), axis=-1)
        upper = _joint_np.max(_joint_np.where(matching, probabilities, -_joint_np.inf), axis=-1)
        random = _joint_np.random.default_rng(_joint_SCENARIO_SEED).uniform(size=int(tied.sum()))
        result[tied] = lower[tied] + random * (upper[tied] - lower[tied])
    return _joint_np.clip(result, 0.01, 0.99)

def _joint_masked_correlation(normal, mask, weight):
    valid = mask.astype(float)
    observed = _joint_np.where(mask, normal, 0.0)
    weighted = valid * _joint_np.asarray(weight)[:, None]
    overlap = weighted.T @ valid
    squared_weight = (valid * (_joint_np.asarray(weight) ** 2)[:, None]).T @ valid
    effective = _joint_np.divide(overlap ** 2, squared_weight, out=_joint_np.zeros_like(overlap), where=squared_weight > 0)
    pair_sum = weighted.T @ observed
    pair_square = weighted.T @ (observed * observed)
    mean = _joint_np.divide(pair_sum, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0)
    second = _joint_np.divide(pair_square, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0)
    variance = _joint_np.maximum(second - mean * mean, 0.0)
    product = (observed * _joint_np.asarray(weight)[:, None]).T @ observed
    covariance = _joint_np.divide(product, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0) - mean * mean.T
    scale = _joint_np.sqrt(variance * variance.T)
    correlation = _joint_np.divide(covariance, scale, out=_joint_np.zeros_like(overlap), where=scale > 1e-10)
    return (_joint_np.clip(correlation, -1.0, 1.0), effective)

def _joint_components(pack):
    a, b = (_joint_np.asarray(pack['station_a_index']), _joint_np.asarray(pack['station_b_index']))
    latitude, longitude = _joint_np.deg2rad(_joint_np.asarray(pack['site_static'])[:, :2].astype(float)).T
    xyz = 6371 * _joint_np.column_stack((_joint_np.cos(latitude) * _joint_np.cos(longitude), _joint_np.cos(latitude) * _joint_np.sin(longitude), _joint_np.sin(latitude)))
    distance_square = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(axis=2)
    return _joint_np.stack((_joint_np.ones_like(distance_square), (a[:, None] == a[None, :]).astype(float), (b[:, None] == b[None, :]).astype(float), _joint_np.exp(-distance_square / (2 * 100.0 ** 2))), axis=-1)

def _joint_coefficients(components, correlation, effective, prior):
    first, second = _joint_np.triu_indices(len(correlation), 1)
    reliable = effective[first, second] >= _joint_MIN_PAIR_OVERLAP
    design = components[first[reliable], second[reliable]]
    target = correlation[first[reliable], second[reliable]]
    weight = _joint_np.sqrt(effective[first[reliable], second[reliable]] / max(float(effective.max()), 1.0))
    coefficients, _ = _joint_nnls(_joint_np.vstack((design * weight[:, None], _joint_np.eye(4))), _joint_np.r_[target * weight, _joint_np.asarray(prior)])
    if coefficients.sum() > 0.98:
        coefficients *= 0.98 / coefficients.sum()
    error = float(_joint_np.sqrt(_joint_np.mean((design @ coefficients - target) ** 2))) if len(target) else None
    return (coefficients, int(reliable.sum()), error)

def _joint_factor(components, coefficients, rank):
    matrix = _joint_np.einsum('ijk,k->ij', components, coefficients)
    values, vectors = _joint_np.linalg.eigh(matrix)
    selected = _joint_np.argsort(values)[-rank:]
    loading = vectors[:, selected] * _joint_np.sqrt(_joint_np.maximum(values[selected], 0.0))
    noise = _joint_np.sqrt(_joint_np.maximum(1.0 - (loading * loading).sum(axis=1), 0.02))
    scale = _joint_np.sqrt((loading * loading).sum(axis=1) + noise * noise)
    return (loading / scale[:, None], noise / scale)

def _joint_fit_dependence(pack, oof_bundle, fit_origin, rank=8, regimes=3):
    origin = _joint_stamp(fit_origin)
    metadata = oof_bundle.get('metadata', oof_bundle.get('meta', {}))
    source_origin = _joint_stamp(metadata['fit_origin'])
    policy = _joint_quantile_policy(metadata)
    for key in ('generation_label_max_ts', 'label_max_ts', 'selection_end'):
        if metadata.get(key) is not None and _joint_stamp(metadata[key]) > source_origin:
            raise ValueError('Source predictions used labels after their fit origin')
    sites = _joint_np.asarray(pack['site_ids']).astype(str)
    if not _joint_np.array_equal(sites, _joint_np.asarray(oof_bundle['site_ids']).astype(str)):
        raise ValueError('OOF predictions must use the exact pack site axis')
    if not _joint_np.array_equal(_joint_np.asarray(pack['capacities'], dtype=float), _joint_np.asarray(oof_bundle['cap_kw'], dtype=float)):
        raise ValueError('OOF predictions must use the provided capacities')
    pack_hash = pack.get('manifest', {}).get('pack_sha256')
    source_pack_hash = metadata.get('pack_sha256', metadata.get('manifest', {}).get('pack_sha256'))
    if pack_hash is not None and source_pack_hash != pack_hash:
        raise ValueError('OOF prediction and pack provenance differ')
    all_times = _joint_ns(oof_bundle['ts'])
    if len(_joint_np.unique(all_times)) != len(all_times):
        raise ValueError('OOF timestamps must be unique')
    keep = (all_times > source_origin.value) & (all_times <= origin.value)
    times = all_times[keep]
    if not len(times):
        raise ValueError('No pure OOF timestamps precede the calibration origin')
    day, slot = _joint_lookup(pack, times)
    actual = _joint_np.asarray(pack['target_cf'])[day, :, slot]
    quantiles = _joint_np.asarray(oof_bundle.get('quantile_cf', oof_bundle.get('quantiles_cf')))[keep]
    levels = _joint_np.asarray(oof_bundle['quantile_levels'], dtype=float)
    if quantiles.shape != actual.shape + (5,) or not _joint_np.array_equal(levels, _joint_LEVELS) or (not _joint_np.isfinite(quantiles).all()):
        raise ValueError('Dependence requires finite five-node quantiles on matching axes')
    mask = _joint_np.isfinite(actual) & (_joint_np.asarray(pack['geometry'])[day, :, slot, 5] > 0)
    if not mask.any():
        raise ValueError('OOF calibration has no observed daylight labels')
    context = _joint_weather_context(pack, times)
    with _joint_warnings.catch_warnings():
        _joint_warnings.simplefilter('ignore', RuntimeWarning)
        fill = _joint_np.nanmedian(context, axis=0)
    fill = _joint_np.where(_joint_np.isfinite(fill), fill, 0.0)
    filled = _joint_np.where(_joint_np.isfinite(context), context, fill)
    mean, scale = (filled.mean(axis=0), filled.std(axis=0))
    scale = _joint_np.where(scale > 1e-06, scale, 1.0)
    standardized = (filled - mean) / scale
    regime_count = min(int(regimes), len(_joint_np.unique(standardized, axis=0)))
    if regime_count < 1 or rank < 1:
        raise ValueError('Regimes and rank must be positive')
    with _joint_threadpool_limits(limits=1):
        clustering = _joint_KMeans(n_clusters=regime_count, n_init=10, random_state=_joint_SCENARIO_SEED).fit(standardized)
        centers = clustering.cluster_centers_
        distances = ((standardized[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        temperature = max(float(_joint_np.median(distances.min(axis=1))), 0.25)
        law = {'context_columns': list(_joint_CONTEXT_COLUMNS), 'context_fill': fill.tolist(), 'context_mean': mean.tolist(), 'context_scale': scale.tolist(), 'context_centers': centers.tolist(), 'gate_temperature': temperature}
        gate = _joint_gate(context, law)
        normal = _joint_ndtri(_joint_pit(actual, quantiles, levels))
        components = _joint_components(pack)
        shared_correlation, shared_effective = _joint_masked_correlation(normal, mask, _joint_np.ones(len(times)))
        shared_coefficients, shared_pairs, shared_error = _joint_coefficients(components, shared_correlation, shared_effective, _joint_np.array([0.08, 0.12, 0.12, 0.3]))
        shared_loading, shared_noise = _joint_factor(components, shared_coefficients, min(int(rank), len(sites)))
        loading, noise, coefficients, diagnostics = ([], [], [], [])
        observed_time = mask.any(axis=1)
        for regime in range(regime_count):
            weight = gate[:, regime]
            correlation, effective = _joint_masked_correlation(normal, mask, weight)
            fitted, pairs, error = _joint_coefficients(components, correlation, effective, shared_coefficients)
            observed_weight = weight[observed_time]
            effective_hours = float(observed_weight.sum() ** 2 / max(float((observed_weight ** 2).sum()), 1e-12))
            shrink = effective_hours / (effective_hours + _joint_PRIOR_EFFECTIVE_HOURS) if pairs else 0.0
            coefficient = shrink * fitted + (1 - shrink) * shared_coefficients
            factor, independent = _joint_factor(components, coefficient, min(int(rank), len(sites)))
            loading.append(factor)
            noise.append(independent)
            coefficients.append(coefficient.tolist())
            diagnostics.append({'regime': regime, 'gate_mass_hours': float(weight.sum()), 'effective_observed_hours': effective_hours, 'reliable_pairs': pairs, 'regime_retention': shrink, 'pair_fit_rmse': error})
    label_max = _joint_times(times[mask.any(axis=1)]).max()
    law.update({'loading': _joint_np.stack(loading), 'noise': _joint_np.stack(noise), 'shared_loading': shared_loading, 'shared_noise': shared_noise, 'site_ids': sites.tolist(), 'fit_origin': origin.isoformat(), 'generation_label_max_ts': label_max.isoformat(), 'oof_prediction_fit_origin': source_origin.isoformat(), 'oof_first_ts': _joint_times(times).min().isoformat(), 'oof_last_ts': _joint_times(times).max().isoformat(), 'oof_rows': len(times), 'oof_observed_labels': int(mask.sum()), 'context_fit_last_ts': _joint_times(times).max().isoformat(), 'source_quantile_policy': policy, 'quantile_levels': levels.tolist(), 'quantile_tails': _joint_QUANTILE_TAILS, 'rank': min(int(rank), len(sites)), 'regimes': regime_count, 'requested_regimes': int(regimes), 'variance_components': shared_coefficients.tolist(), 'regime_variance_components': coefficients, 'component_names': list(_joint_COMPONENT_NAMES), 'observed_pair_min_overlap': _joint_MIN_PAIR_OVERLAP, 'prior_effective_hours': _joint_PRIOR_EFFECTIVE_HOURS, 'shared_reliable_pairs': shared_pairs, 'shared_pair_fit_rmse': shared_error, 'regime_diagnostics': diagnostics, 'forecast_conditional_correlation': True, 'margins_are_forecast_conditional': True, 'marginal_normal_variance': 1.0, 'unobserved_targets_imputed': False, 'negative_covariance_components': False, 'source_sha256': _joint_hashlib.sha256(_joint_Path(__file__).read_bytes()).hexdigest(), 'oof_source_sha256': metadata.get('source_sha256', metadata.get('source_hash')), 'pack_sha256': pack_hash})
    return law

def _joint_scenario_generator(quantiles, times, law, gate, levels=_joint_LEVELS):
    nodes, probabilities = _joint_extended_quantiles(quantiles, _joint_np.asarray(levels, dtype=float))
    times = _joint_ns(times)
    loading, noise = (_joint_np.asarray(law['loading']), _joint_np.asarray(law['noise']))
    gate = _joint_np.asarray(gate, dtype=float)
    sites, rank = (nodes.shape[1], loading.shape[2])
    if gate.shape != (len(times), len(loading)) or loading.shape[1] != sites:
        raise ValueError('Regime factors and gate must match the quantile axes')
    scale = _joint_np.sqrt((loading * loading).sum(axis=2) + noise * noise)

    def generate(seed, count, time_indices=None):
        indices = _joint_np.arange(len(times)) if time_indices is None else _joint_np.asarray(time_indices, dtype=int)
        output = _joint_np.empty((len(indices), count, sites), dtype=_joint_np.float32)
        for j, index in enumerate(indices):
            hour = int(times[index] // 3600000000000)
            random = _joint_np.random.default_rng(_joint_np.random.SeedSequence([int(seed), hour % 2 ** 32, hour // 2 ** 32]))
            half = count // 2
            selected = random.choice(len(loading), size=half, p=gate[index])
            standard = random.standard_normal((half, rank + sites))
            normal = _joint_np.empty((half, sites), dtype=float)
            for regime in _joint_np.unique(selected):
                choose = selected == regime
                normal[choose] = (standard[choose, :rank] @ loading[regime].T + standard[choose, rank:] * noise[regime]) / scale[regime]
            paired = _joint_np.concatenate((normal, -normal), axis=0)
            if count % 2:
                paired = _joint_np.concatenate((paired, _joint_np.zeros((1, sites))), axis=0)
            uniform = _joint_ndtr(paired)
            interval = _joint_np.clip(_joint_np.searchsorted(probabilities, uniform, side='right') - 1, 0, len(probabilities) - 2)
            site_axis = _joint_np.arange(sites)[None, :]
            lower = nodes[index][site_axis, interval]
            upper = nodes[index][site_axis, interval + 1]
            fraction = (uniform - probabilities[interval]) / (probabilities[interval + 1] - probabilities[interval])
            output[j] = _joint_np.maximum(lower + (upper - lower) * fraction, 0.0)
        return output
    return generate

def _joint_attach_dependence(bundle, pack, law, conditional=True):
    metadata = dict(bundle.get('metadata', bundle.get('meta', {})))
    policy = _joint_quantile_policy(metadata)
    if law['quantile_tails'] != _joint_QUANTILE_TAILS:
        raise ValueError('Applied quantile tails differ from the fitted law')
    if policy != law['source_quantile_policy'] or _joint_stamp(law['fit_origin']) > _joint_stamp(metadata['fit_origin']):
        raise ValueError('Applied quantile policy or forecast origin differs from calibration')
    if not _joint_np.array_equal(_joint_np.asarray(bundle['site_ids']).astype(str), _joint_np.asarray(law['site_ids'])):
        raise ValueError('Applied site axis differs from the fitted law')
    quantiles = bundle.get('quantile_cf', bundle.get('quantiles_cf'))
    if quantiles is None or not _joint_np.isfinite(quantiles).all():
        raise ValueError('Applied quantiles must be finite')
    if conditional:
        gate = _joint_membership(pack, bundle['ts'], law)
        scenario_law = law
    else:
        gate = _joint_np.ones((len(bundle['ts']), 1))
        scenario_law = {**law, 'loading': _joint_np.asarray(law['shared_loading'])[None, :, :], 'noise': _joint_np.asarray(law['shared_noise'])[None, :]}
    attached = dict(bundle)
    for key in ('group_prediction_kwh', 'group_prediction_mask', 'group_codes', 'score_mask'):
        attached.pop(key, None)
    attached['group_query'] = None
    attached['generate_scenarios'] = _joint_scenario_generator(quantiles, bundle['ts'], scenario_law, gate, bundle['quantile_levels'])
    attached['regime_membership'] = gate
    metadata.update({'dependence_fit_origin': law['fit_origin'], 'dependence_generation_label_max_ts': law['generation_label_max_ts'], 'forecast_conditional_correlation': bool(conditional), 'dependence_mode': 'forecast_regime' if conditional else 'shared_static', 'scenario_kind': 'forecast_regime_gaussian_copula' if conditional else 'shared_static_gaussian_copula', 'quantile_tails': _joint_QUANTILE_TAILS, 'regime_set_source_sha256': law['source_sha256'], 'dependence_context_columns': law['context_columns'], 'dependence_context_used': bool(conditional), 'dependence_source_quantile_policy': law['source_quantile_policy']})
    attached['metadata'] = metadata
    return attached

def _joint_predict_groups(bundle, groups, site_mask=None, time_indices=None, count=_joint_SCENARIO_COUNT, seed=_joint_SCENARIO_SEED):
    point = _joint_np.asarray(bundle['point_cf'])
    cap = _joint_np.asarray(bundle['cap_kw'], dtype=float)
    codes = _joint_codes(groups, bundle['site_ids'])
    indices = _joint_np.arange(len(point)) if time_indices is None else _joint_np.asarray(time_indices, dtype=int)
    mask = _joint_np.ones((len(indices), len(cap)), dtype=bool) if site_mask is None else _joint_np.asarray(site_mask, dtype=bool)
    if mask.shape != (len(indices), len(cap)):
        raise ValueError('Subset membership must match requested time/site axes')
    frozen = bundle.get('group_prediction_kwh')
    if frozen is not None:
        saved_codes = _joint_codes(bundle['group_codes'], bundle['site_ids'])
        saved_mask = bundle.get('group_prediction_mask', bundle.get('score_mask'))
        same_mask = mask.all() if saved_mask is None else _joint_np.array_equal(_joint_np.asarray(saved_mask)[indices], mask)
        if _joint_np.array_equal(codes, saved_codes) and same_mask:
            return _joint_np.asarray(frozen, dtype=float)[indices]
        if not callable(bundle.get('group_query')) and (not callable(bundle.get('generate_scenarios'))):
            raise ValueError('Frozen predictions cannot score a different subset or partition')
    query, factory = (bundle.get('group_query'), bundle.get('generate_scenarios'))
    result = _joint_np.zeros((len(indices), 2), dtype=float)
    for start in range(0, len(indices), _joint_TIME_CHUNK):
        stop = min(start + _joint_TIME_CHUNK, len(indices))
        chosen, members = (indices[start:stop], mask[start:stop])
        if callable(query):
            values = _joint_np.array(query(codes, site_mask=members, time_indices=chosen), dtype=float, copy=True)
        elif callable(factory):
            draws = _joint_np.asarray(factory(seed=seed, count=count, time_indices=chosen))
            if draws.shape != (len(chosen), count, len(cap)):
                raise ValueError('Scenario factory must return time-by-draw-by-site CF')
            energy = _joint_np.maximum(draws, 0.0) * cap[None, None, :] * members[:, None, :]
            sums = _joint_np.stack([energy[:, :, codes == group].sum(axis=2) for group in (0, 1)], axis=2)
            values = _joint_np.quantile(sums, 0.5, axis=1)
        else:
            energy = _joint_np.maximum(point[chosen], 0.0) * cap * members
            values = _joint_np.stack([energy[:, codes == group].sum(axis=1) for group in (0, 1)], axis=1)
        if values.shape != (len(chosen), 2) or not _joint_np.isfinite(values).all():
            raise ValueError('Group predictions must be finite time-by-two kWh')
        for group in (0, 1):
            values[~members[:, codes == group].any(axis=1), group] = 0.0
        result[start:stop] = _joint_np.maximum(values, 0.0)
    return result

import hashlib
import json
from pathlib import Path
import gc
import itertools
import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'cache/forecast_um'
WEIGHTS = Path(__file__).with_name('weights.json')
REUSE = CACHE
HGB_SHARED = ()
SNOW_COLUMNS = ('snc_wa', 'snc_wa_nn8', 'snc_wb', 'snc_wb_nn8')
SNOW_GATE = 0.01
SELECT_BAG = 60
ALT_TREES = 600
SELECT_BAG_BLOCK = 14
SELECT_BAG_SEED = 20261029
PLAIN_TREES = None
FIXED_TREES = None
NEURAL_SHARED = ()
SEEDS = (0, 1, 2, 3)
SHAPE_MU = 0.3
SHAPE_FAMILIES = ('ens', 'ens600', 'pool', 'pool01')
SHAPE_TREES = 600
SHAPE_CS_MIN = 0.02
SHAPE_DAY_MIN = 0.05
SHAPE_KEYS = ('cloud', 'uv', 'precip', 'rain', 'humid', 'rel_hum', 'temp', 'ceiling', 'vis')
SITEDAY_COLUMNS = ('am_wb_tamp_nn8', 'ta_wa_nn8', 'ta_wb_nn8', 'sh_wa_rise_sd_nn8')
SITEDAY_INNER = ('ta_wa_nn8', 'ta_wb_nn8', 'sh_wa_rise_sd_nn8')
NEURAL_EPOCHS = 48
NEURAL_SCHEDULE = 'cosine_warm'
NEURAL_VIEW = 'AB2'
FULL_EPOCHS = 20
MEMBERS = {'A': ('neural_ab2', None, False), 'P': ('neural_p2', 'hour', False), 'D': ('neural_pday', 'day', False),
           'As': ('neural_ab2sd', None, True), 'Ps': ('neural_p2sd', 'hour', True), 'Ds': ('neural_pdaysd', 'day', True)}
ORDER = ('A', 'P', 'D', 'As', 'Ps', 'Ds', 'H', 'G', 'G2')
START_LEVEL = {'P': .15, 'Ps': .15, 'H': .7}

G_ENABLED = True
G_PARAMS = dict(loss='squared_error', max_iter=1200, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0)
G_STATE = {}
G_ACTIVE = None
G2_PARAMS = dict(loss='squared_error', max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
G2_DROP = ('wa_', 'ctx_a', 'rk_a', 'ta_wa', 'ph_wa', 'sh_wa', '_cA', 'dcloud_A')
G2_STATE = {}
G2_ACTIVE = None


def _gm_key(rows):
    return (len(rows), int(pd.DatetimeIndex(rows.ts).min().value), int(pd.DatetimeIndex(rows.ts).max().value))


def _gm_prepare(tr, ev, val, vcut):
    import importlib
    import joblib
    gm = importlib.import_module('group_member')
    contract = tr.attrs['strict_context']
    var = contract.get('gfs_variant_columns') or {}
    extra = [c for g in H_SETS for k in g if k != 'umspread' for c in var.get(k, ())]
    sub = dict(contract, base_numeric_columns=list(contract['base_numeric_columns']) + [c for c in dict.fromkeys(extra) if c not in contract['base_numeric_columns']])
    settings = _boost_settings()
    sites_meta = pd.read_csv(ROOT / 'data' / 'sites.csv').set_index('site_id')
    smp = (_joint_SMP.smp * _joint_SMP.k)

    def price_k(ts_ns):
        v = smp.reindex(pd.to_datetime(np.asarray(ts_ns), utc=True)).to_numpy(dtype=float)
        return np.where(np.isfinite(v), v, np.nanmedian(v))

    def frame_of(rows, inner, drop=()):
        x, _, _ = _boost_feature_frame(rows, sub, settings, inner)
        x = x.select_dtypes(include=[np.number])
        if drop:
            x = x.loc[:, [c for c in x.columns if not any(t in c for t in drop)]]
        return gm.Frame(rows, x, inner, sites_meta)

    for fold, rows_fit, rows_pred, inner in (('inner', tr.loc[tr.ts < _nn_stamp(vcut)], val, True), ('outer', tr, ev, False)):
        site_cap = rows_fit.groupby('site_id').cap.max()
        site_ids = site_cap.index.astype(str).to_numpy()
        cap = site_cap.to_numpy(dtype=float)
        for tag, params, drop, state in (('G', G_PARAMS, (), G_STATE), ('G2', G2_PARAMS, G2_DROP, G2_STATE)):
            fr_fit = frame_of(rows_fit, inner, drop)
            d = gm.digest(fr_fit, params)
            path = _origin_dir(tr.attrs['origin']) / 'gmodel' / f'{fold}_{d}.joblib'
            reuse = REUSE / path.parent.parent.name / 'gmodel' / path.name
            if not path.exists() and reuse.exists():
                path = reuse
            if path.exists():
                fitted = joblib.load(path)
                print(f'[gmember] {tag} {fold} 재생 {d}', flush=True)
            else:
                fitted = gm.fit(fr_fit, price_k, site_ids, cap, params=params)
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(fitted, path)
                print(f'[gmember] {tag} {fold} 학습 {fitted["n_rows"]:,} 행 × {fitted["n_feat"]} 열 → {d}', flush=True)
            del fr_fit
            state[_gm_key(rows_pred)] = _gm_query_fn(gm, fitted, frame_of(rows_pred, inner, drop))
    print(f'[gmember] 조회 등록 G {len(G_STATE)} · G2 {len(G2_STATE)}', flush=True)


def _gm_query_smooth(fitted, frame, codes_of_site, row_site_index, mask_rows, selected_ts_ns):
    gr = codes_of_site[row_site_index]
    T = frame.aggregate(gr, mask_rows)
    out = np.zeros((len(selected_ts_ns), 2))
    if len(T['X']) == 0:
        return out
    r = np.clip(fitted['model'].predict(T['X']), 0, 1.5)
    e, ts, g = np.asarray(T['csE'], float), np.asarray(T['ts'], dtype=np.int64), np.asarray(T['g'], dtype=int)
    order = np.lexsort((ts, g))
    sg, st, sr, se = g[order], ts[order], r[order], e[order]
    day = (st + 8 * 3_600_000_000_000) // (24 * 3_600_000_000_000)
    _, kinv = np.unique(sg.astype(np.int64) * 10_000_000 + (day - day.min()), return_inverse=True)
    dtop = np.zeros(kinv.max() + 1); np.maximum.at(dtop, kinv, se)
    lit = se > 0.02 * dtop[kinv]
    link = (sg[1:] == sg[:-1]) & (st[1:] - st[:-1] == 3_600_000_000_000) & (day[1:] == day[:-1]) & lit[1:] & lit[:-1]
    a = SMOOTH_A
    wu = np.r_[False, link] * a; wd = np.r_[link, False] * a
    sm = wu * np.r_[sr[:1], sr[:-1]] + wd * np.r_[sr[1:], sr[-1:]] + (1 - wu - wd) * sr
    r2 = r.copy(); r2[order] = np.where(lit, sm, sr)
    pos = pd.Series(np.arange(len(selected_ts_ns)), index=selected_ts_ns)
    p = pos.reindex(ts).to_numpy()
    okp = np.isfinite(p)
    out[p[okp].astype(int), g[okp]] = (r2 * e)[okp]
    return out


def _gm_query_fn(gm, fitted, frame):
    memo = {}

    def q(ref, codes, mask, selected):
        key = id(ref)
        if key not in memo:
            axis = pd.DatetimeIndex(ref['ts']).as_unit('ns').asi8
            memo[key] = (pd.Index(ref['site_ids']).get_indexer(frame.site), np.searchsorted(axis, frame.ts_ns), axis)
        si, hi, axis = memo[key]
        selected = np.asarray(selected, dtype=int)
        pos = np.full(len(axis), -1)
        pos[selected] = np.arange(len(selected))
        hic = np.minimum(hi, len(axis) - 1)
        okr = (si >= 0) & (hi < len(axis)) & (axis[hic] == frame.ts_ns)
        p = np.where(okr, pos[hic], -1)
        use = p >= 0
        use[use] &= np.asarray(mask, dtype=bool)[p[use], si[use]]
        return _gm_query_smooth(fitted, frame, np.asarray(codes, dtype=int), si, use, axis[selected])
    return q

START_SHAPE = {'P': .05, 'D': .25, 'Ps': .05, 'Ds': .25, 'H': .4}
SELECT_ROUNDS = 2
SELECT_GRID = 10
PROV_MEMBERS = ('full', 'A', 'B', 'AB2')
PROV_GRID = .1
THREADS = 3
LAST_RUN = None
SMOOTH_A = 0.3
_MONO_CLOUD = ('r17_wa_cloud', 'r17_wb_cloud', 'r10_wa_cloud', 'r10_wb_cloud',
               'ctx_a_cloud_day_mean', 'ctx_b_cloud_day_mean', 'ctx_a_cloud_peak_mean', 'ctx_b_cloud_peak_mean',
               'ctx_a_neighbor_cloud_mean', 'ctx_b_neighbor_cloud_mean', 'ctx_a_global_cloud_mean', 'ctx_b_global_cloud_mean')
_MONO_PHYS = ('ghi_cA', 'poa_cA', 'phys_cA', 'ghi_cB', 'poa_cB', 'phys_cB', 'ghi_cAB', 'poa_cAB', 'phys_cAB',
              'ta_wa_nn8', 'ta_wb_nn8')
HGB_MODES = {'plain': ((), ()), 'mono': (_MONO_CLOUD, _MONO_PHYS),
             'monoNPh': (_MONO_CLOUD, tuple(c for c in _MONO_PHYS if not c.startswith('phys_')))}
MONO_DECREASING, MONO_INCREASING = (), ()


def _mono_cst(columns):
    return [(-1 if c in MONO_DECREASING else 1 if c in MONO_INCREASING else 0) for c in columns]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')


def _key(rows):
    return hashlib.sha256(pd.util.hash_pandas_object(rows[['site_id','ts']],index=False).to_numpy().tobytes()).hexdigest()


def _origin_dir(origin):
    return CACHE/_nn_stamp(origin).strftime('%Y%m%d')


def _load_response(attrs,prefix=''):
    return _nn_load_response(attrs[prefix+'response_path'],attrs[prefix+'response_metadata_path'])


def _siteday_tables(tr,ev,pack):
    need={''+c for c in SITEDAY_COLUMNS}|{'inner_'+c for c in SITEDAY_INNER}
    missing=sorted(c for c in need if c not in tr.columns or c not in ev.columns)
    if missing:
        raise ValueError(f'hybrid_forecast_levelshape_sd: 전처리 프레임에 신경망 날 입력 열이 없다 {missing} — '
                         'hybrid_context_amp (또는 같은 열을 주는 전처리)와 함께 써야 한다.')
    pdays=np.asarray(pack['days']).astype('datetime64[D]')
    ids=pd.Index(np.asarray(pack['site_ids']).astype(str))
    cols=['site_id','ts']+sorted(need)
    rows=pd.concat([tr[cols],ev[cols]],ignore_index=True)
    local=(rows.ts-pd.Timedelta(hours=1)).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    day=np.searchsorted(pdays,local.dt.normalize().to_numpy().astype('datetime64[D]'))
    site=ids.get_indexer(rows.site_id.astype(str))
    ok=(site>=0)&(day<len(pdays))
    ok[ok]&=pdays[day[ok]]==local[ok].dt.normalize().to_numpy().astype('datetime64[D]')
    out={}
    for prefix in ('','inner_'):
        table=np.full((len(pdays),len(ids),len(SITEDAY_COLUMNS)),np.nan,np.float32)
        for k,c in enumerate(SITEDAY_COLUMNS):
            name=(prefix+c) if (prefix=='' or c in SITEDAY_INNER) else c
            v=rows[name].to_numpy(dtype=np.float32)
            table[day[ok],site[ok],k]=v[ok]
            g=pd.Series(v[ok]).groupby(day[ok].astype(np.int64)*4096+site[ok])
            spread=(g.max()-g.min()).to_numpy()
            if spread.size and float(np.nanmax(np.nan_to_num(spread))) > 1e-5:
                raise ValueError(f'{name} 가 발전소·날 안에서 일정하지 않다 (날 단위 열이 아님)')
        out[prefix]=table
    return out


def _replay(path,pack,response,origin,start,end,view='full',perceiver=None,siteday_raw=None):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    torch.set_num_threads(THREADS)
    data=_nn_Data(pack,response,origin,True)
    data.siteday=None
    has_sd=any(k.startswith('sd_inject.') for k in saved['model_state_dict'])
    sd_check=None
    if has_sd:
        info=saved['metadata'].get('siteday_info') or saved['metadata'].get('w1_siteday_info')
        if info is None or siteday_raw is None:
            raise ValueError(f'{path}: 날 입력 체크포인트인데 저장 상수 또는 날 입력 표가 없다')
        cols=list(info.get('columns') or info.get('cols'))
        if cols!=list(SITEDAY_COLUMNS):
            raise ValueError(f'{path}: 날 입력 열 {cols} != 모듈 {list(SITEDAY_COLUMNS)}')
        data.siteday,fitted=_sd_standardize(siteday_raw,data.days,info)
        dm=np.abs(np.asarray(fitted['mean'])-np.asarray(info['mean']))/np.asarray(info['sd'])
        rs=np.asarray(fitted['sd'])/np.asarray(info['sd'])
        sd_check=dict(saved_mean=info['mean'],saved_sd=info['sd'],frame_mean=fitted['mean'],frame_sd=fitted['sd'],mean_diff_in_sd=dm.tolist(),sd_ratio=rs.tolist())
        if (dm>_sd_MEAN_TOL).any() or (np.abs(rs-1)>_sd_SCALE_TOL).any():
            raise ValueError(f'{path}: 프레임 날 입력의 표준화 상수가 저장 상수와 다르다 {sd_check}')
        print(f'[hybrid_sd] replay siteday check ok mean_diff_in_sd={np.round(dm,4).tolist()} sd_ratio={np.round(rs,4).tolist()}',flush=True)
    norm=saved['normalization']
    data.weather_stats={p:(v['mean'].numpy().copy(),v['scale'].numpy().copy()) for p,v in norm['weather'].items()}
    for field,key in [('static','static'),('features','response_features'),('support','support'),
                      ('static_mean','static_mean'),('static_scale','static_scale'),
                      ('feature_mean','feature_mean'),('feature_scale','feature_scale')]:
        setattr(data,field,norm[key].numpy().copy())
    data.price_scale=norm['price_scale']
    model=_nn_Model(data,True,True,perceiver)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    meta=dict(saved['metadata'],siteday_replay_check=sd_check)
    meta['training_pack_sha256']=meta.get('pack_sha256')
    meta['pack_sha256']=pack['manifest']['pack_sha256']
    meta['pack_path']=str(pack['pack_path'])
    meta['execution_source_sha256']=_sha(__file__)
    meta['checkpoint_path']=str(path)
    result=_nn_predict(model,data,start,end,'quantile',meta,8,view)
    del model,data
    gc.collect()
    return result


def _neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver=None,siteday_raw=None,seed=0):
    folder=name if seed==0 else f'{name}_s{seed}'
    checkpoint=_origin_dir(origin)/folder/f'checkpoint_{epochs}.pt'
    day=_nn_stamp(origin).strftime('%Y%m%d')
    for path in (checkpoint,*(c/day/folder/f'checkpoint_{epochs}.pt' for c in NEURAL_SHARED)):
        if path.exists():
            print(f'[hybrid] neural replay {folder} origin={origin} from {path.parent.parent.parent.name}',flush=True)
            return _replay(path,pack,response,origin,start,end,view,perceiver,siteday_raw)
    print(f'[hybrid] neural train {folder} origin={origin}',flush=True)
    return _nn_fit_predict(pack,origin,start,end,response,mode='quantile',epochs=epochs,
        checkpoint_epochs=(epochs,),seed=int(seed),threads=THREADS,batch_days=8,learning_rate=.002,
        groups=_joint_FIXED_GROUPS,output_dir=checkpoint.parent,
        enable_full_day=True,enable_personalization=True,schedule=schedule,view=view,perceiver=perceiver,siteday_raw=siteday_raw)


def _route(pack,origin,long,full,name):
    assert np.array_equal(np.asarray(full['ts']),np.asarray(long['ts'])) and np.array_equal(full['site_ids'],long['site_ids'])
    order=pd.Index(np.asarray(pack['site_ids']).astype(str)).get_indexer(np.asarray(long['site_ids']).astype(str))
    seen=(np.isfinite(np.asarray(pack['target_cf']))&(np.asarray(pack['times_ns'])[:,None,:]<=_nn_stamp(origin).value)).any(axis=(0,2))
    known=seen[order]
    q=np.where(known[None,:,None],long['quantile_cf'],full['quantile_cf']).astype(np.float32)
    meta=dict(long['metadata'],member=name,routing='history_before_origin',known_sites=int(known.sum()))
    return dict(ts=long['ts'],site_ids=long['site_ids'],cap_kw=long['cap_kw'],point_cf=q[...,2].copy(),quantile_cf=q,quantiles_cf=q,
                quantile_levels=np.asarray(_nn_LEVELS),metadata=meta)


def _slim(bundle):
    return dict(ts=bundle['ts'],site_ids=bundle['site_ids'],cap_kw=bundle['cap_kw'],
                quantile_cf=np.asarray(bundle['quantile_cf'],dtype=np.float32),metadata=bundle['metadata'])


UM_EXT_SWAP = {'neural_ab2sd': 'neural_ab2su'}
EXT_COLUMNS = ('x_gfs_kday', 'x_gefs_kday', 'x_lag18_kday', 'x_gefs_spread', 'x_gfs_k3_0', 'x_gfs_k3_1', 'x_gfs_k3_2', 'x_gfs_k3_3', 'x_gfs_k3_4', 'x_gfs_k3_5',
               'x_cams_kday') + tuple(f'x_cams_k1_{h}' for h in range(4, 21)) + ('x_um_kday', 'x_um_k3_0', 'x_um_k3_1', 'x_um_k3_2', 'x_um_k3_3')
_EXT_MEMO = {}


def _ext_day(ds):
    import gfs_feat as GF, cams_feat as CF, grid_features as UF
    v = np.full(len(EXT_COLUMNS), np.nan)
    r = GF.day_table(ds)
    if r is not None:
        sw, toa = np.asarray(r[0], float), np.asarray(r[1], float)
        v[0] = sw.sum() / max(toa.sum(), 1e-9)
        v[4:10] = np.clip(np.where(toa > 1, sw / np.maximum(toa, 1e-9), 0.), 0, 1.5)
    ext, gm, toa6 = GF.day_table2(ds)
    if np.isfinite(gm[0]).all():
        v[1] = gm[0].sum() / max(np.nansum(toa6), 1e-9)
        v[3] = gm[2].sum() / max(gm[0].sum(), 1.0)
    sw8, _, _ = GF.day_table8(ds)
    if np.isfinite(sw8[1]).all():
        v[2] = sw8[1].sum() / max(np.nansum(toa6), 1e-9)
    m = CF.day_table(ds, 0)
    if m is not None:
        v[10] = m[1]
        v[11:28] = m[0]
    u = UF.day_table(ds, 0)
    if u is not None:
        v[28] = u[1]
        v[29:33] = [u[0][3], u[0][6], u[0][9], u[0][12]]
    return v


def _ext_table(pack):
    days = np.asarray(pack['days']).astype('datetime64[D]')
    key = (len(days), str(days[0]), str(days[-1]))
    if key not in _EXT_MEMO:
        f = CACHE / f'ext_{key[1]}_{key[2]}_{key[0]}.npy'
        if f.exists():
            day_v = np.load(f)
        else:
            day_v = np.stack([_ext_day(str(d)) for d in days]).astype(np.float32)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(f, day_v)
        n = len(np.asarray(pack['site_ids']))
        _EXT_MEMO[key] = np.ascontiguousarray(np.broadcast_to(day_v[:, None, :], (len(days), n, len(EXT_COLUMNS)))).astype(np.float32)
    return _EXT_MEMO[key]


_neural_one_base = _neural_one


def _neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver=None,siteday_raw=None,seed=0):
    if name in UM_EXT_SWAP and siteday_raw is not None:
        sd = np.concatenate([np.asarray(siteday_raw, np.float32), _ext_table(pack)], axis=2)
        return _neural_one_base(pack,response,origin,start,end,UM_EXT_SWAP[name],epochs,schedule,view,perceiver,sd,seed=seed)
    return _neural_one_base(pack,response,origin,start,end,name,epochs,schedule,view,perceiver,siteday_raw,seed=seed)


def _seed_mean(bundles):
    ref=bundles[0]
    for b in bundles[1:]:
        assert np.array_equal(np.asarray(b['ts']),np.asarray(ref['ts'])) and np.array_equal(b['site_ids'],ref['site_ids'])
    q=np.mean([b['quantile_cf'] for b in bundles],axis=0).astype(np.float32)
    meta=dict(ref['metadata'],seeds=list(SEEDS),seed_checkpoints=[b['metadata'].get('checkpoint_path') for b in bundles])
    return dict(ref,quantile_cf=q,metadata=meta)


def _neural(pack,response,origin,start,end,siteday_raw):
    def runs(name,epochs,schedule,view,perceiver=None,sd=None):
        out=[]
        for seed in SEEDS:
            out.append(_slim(_neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver,sd,seed=seed)))
            gc.collect()
        return out
    full=runs('neural_full',FULL_EPOCHS,'constant','full')
    full_mean=_seed_mean(full)
    out0,out_mean={},{}
    for m,(name,kind,sd) in MEMBERS.items():
        long=runs(name,NEURAL_EPOCHS,NEURAL_SCHEDULE,NEURAL_VIEW,kind,siteday_raw if sd else None)
        out0[m]=_route(pack,origin,long[0],full[0],m)
        out_mean[m]=_route(pack,origin,_seed_mean(long),full_mean,m)
        del long
        gc.collect()
    return out0,out_mean


def _hgb_penalty(frame,prediction):
    rows=frame[['site_id','ts','cf','cap']].copy()
    rows['error']=(np.asarray(prediction)-rows.cf)*rows.cap
    rows['group']=rows.site_id.map(_joint_FIXED_GROUPS)
    errors=rows.groupby(['ts','group'],observed=True).error.sum().unstack(fill_value=0.).abs().sum(axis=1)
    prices=_joint_SMP.reindex(errors.index)
    return float(.1*np.dot(errors.to_numpy(),(prices.smp*prices.k).to_numpy()))


def _is_a(c):
    return 'wa_' in c or c.endswith('_cA') or c.startswith(('ctx_a_', 'rk_a_')) or c == 'dcloud_A'


def _is_b(c):
    return 'wb_' in c or c.endswith('_cB') or c.startswith(('ctx_b_', 'rk_b_')) or c == 'dpd_b'


def _is_b_cloudtime(c):
    return (c.startswith('r10_wb_') or c in ('r17_wb_cloud', 'r17_wb_uv_idx')
            or (c.startswith('ctx_b_') and ('cloud' in c or 'uv' in c)) or c.endswith('_cB'))


def _keep(member, c):
    if member == 'full':
        return True
    if c.endswith('_cAB') or c == 'dcloud_AB':
        return False
    if member == 'A':
        return not _is_b(c)
    if member == 'B':
        return not _is_a(c)
    return not (_is_b(c) and _is_b_cloudtime(c))


def _member_contract(contract, member):
    return {**contract, 'base_numeric_columns': [c for c in contract['base_numeric_columns'] if _keep(member, c)],
            'context_columns': [c for c in contract['context_columns'] if _keep(member, c)]}


def _hgb_one(tr,ev,vcut):
    import itertools
    val=tr.loc[tr.ts>=_nn_stamp(vcut)]
    contract=tr.attrs['strict_context']
    spec=[list(contract['base_numeric_columns']),list(contract['context_columns']),
          sorted(set(contract['physical_columns'])|set(contract['metadata_columns']))]
    if MONO_DECREASING or MONO_INCREASING:
        spec.append({'monotone_decreasing':list(MONO_DECREASING),'monotone_increasing':list(MONO_INCREASING)})
    fixed=FIXED_TREES if not (MONO_DECREASING or MONO_INCREASING) else None
    if fixed is not None:
        spec.append({'fixed_trees':int(fixed)})
    digest=hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:12]
    day=_nn_stamp(tr.attrs['origin']).strftime('%Y%m%d')
    directory=_origin_dir(tr.attrs['origin'])/'hgb'/digest
    settings=_boost_settings()
    if fixed is not None:
        settings=dict(settings,steps=(int(fixed),))
    for found in (directory,*(c/day/'hgb'/digest for c in HGB_SHARED)):
        info_path=found/'info.json'
        val_path=found/'validation.npy'
        model_paths={m:found/f'model_{m}.joblib' for m in PROV_MEMBERS}
        if info_path.exists() and val_path.exists() and all(p.exists() for p in model_paths.values()):
            info=json.loads(info_path.read_text(encoding='utf8'))
            if info['validation_key_sha256']==_key(val):
                print(f'[hybrid_c3] HGB 재생 {digest} from {found.parent.parent.parent.name}',flush=True)
                weights=np.array([info['prov_weights'][m] for m in PROV_MEMBERS])
                pred=np.zeros(len(ev))
                for m,w in zip(PROV_MEMBERS,weights):
                    if w==0:
                        continue
                    x,_,_=_boost_feature_frame(ev,_member_contract(contract,m),settings,False)
                    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
                        pred+=w*_boost_decode(_boost_predict(joblib.load(model_paths[m]),x,settings['family']),_boost_norm(ev,False))
                return np.load(val_path),pred,info
    info_path=directory/'info.json'
    val_path=directory/'validation.npy'
    model_paths={m:directory/f'model_{m}.joblib' for m in PROV_MEMBERS}
    directory.mkdir(parents=True,exist_ok=True)
    original_fit=_boost_fit
    preds,runs={},{}
    try:
        for member in PROV_MEMBERS:
            def fit_and_save(*args,_path=model_paths[member],**kwargs):
                model,fit_info=original_fit(*args,**kwargs)
                inner=kwargs.get('inner',args[3] if len(args)>3 else False)
                if not inner:
                    joblib.dump(model,_path)
                return model,fit_info
            globals()['_boost_fit']=fit_and_save
            sub=_member_contract(contract,member)
            tr.attrs['strict_context']=sub
            ev.attrs['strict_context']=sub
            preds[member]=_boost_run(tr,ev,vcut,_hgb_penalty,settings)
            runs[member]=_boost_LAST_RUN
            gc.collect()
    finally:
        globals()['_boost_fit']=original_fit
        tr.attrs['strict_context']=contract
        ev.attrs['strict_context']=contract
    outer_origin=_boost_stamp(contract['outer_origin'])
    mask=((val.ts>_boost_stamp(vcut))&(val.ts<=outer_origin)).to_numpy(dtype=bool)
    rows=val.loc[mask]
    k=int(round(1/PROV_GRID))
    V=np.stack([np.asarray(preds[m][0],float) for m in PROV_MEMBERS]); E=np.stack([np.asarray(preds[m][1],float) for m in PROV_MEMBERS])
    scores={tuple(x/k for x in w):_hgb_penalty(rows,(np.array(w,float)/k)@V[:,mask])
            for w in itertools.product(range(k+1),repeat=len(PROV_MEMBERS)) if sum(w)==k}
    best=min(scores,key=lambda w:(scores[w],-w[0]))
    weights=np.array(best)
    print(f'[hybrid_prov] HGB 구성원 가중 {dict(zip(PROV_MEMBERS,best))}',flush=True)
    vp,ep=weights@V,weights@E
    info=dict(runs['full'],prov_weights=dict(zip(PROV_MEMBERS,best)),prov_score=scores[best],
              member_trees={m:runs[m]['chosen_trees'] for m in PROV_MEMBERS},
              validation_key_sha256=_key(val),execution_source_sha256=_sha(__file__))
    np.save(val_path,vp)
    _json(info_path,info)
    return vp,ep,info


H_WEIGHTS = None
H_SET_TREES = {('camstile6', 'umtile6'): 600}
H_FALLBACK_KEYS = ('umtile6', 'umtot6')
H_SETS = (('tile6',), ('lag',), ('gefstile6',), ('umtile6', 'umtot6'))
H_VARIANT_DROP = {'land': ('gefs_sw6', 'gefs_tcc6', 'gefs_kday')}


def _hgb(tr,ev,vcut):
    contract=tr.attrs['strict_context']
    var=contract.get('gfs_variant_columns') or {}
    if MONO_DECREASING or MONO_INCREASING or FIXED_TREES is not None or not all(k in var for g in H_SETS for k in g):
        return _hgb_one(tr,ev,vcut)
    vps,eps,infos,head=[],[],{},None
    try:
        val_rows=tr.loc[tr.ts>=_nn_stamp(vcut)]
        fbcols=[c for k in H_FALLBACK_KEYS if k in var for c in var[k] if c in tr.columns]
        fb_v=np.isfinite(val_rows[fbcols].to_numpy(dtype=float)).any(axis=1) if fbcols else np.ones(len(val_rows),bool)
        fb_e=np.isfinite(ev[fbcols].to_numpy(dtype=float)).any(axis=1) if fbcols else np.ones(len(ev),bool)
        okv,oke=[],[]
        for g in H_SETS:
            drop=set().union(*(H_VARIANT_DROP.get(k,()) for k in g))
            sub=dict(contract,base_numeric_columns=[c for c in contract['base_numeric_columns'] if c not in drop]+[c for k in g for c in var[k]])
            tr.attrs['strict_context']=sub
            ev.attrs['strict_context']=sub
            _ft_prev=globals()['FIXED_TREES']; _ft=H_SET_TREES.get(tuple(g))
            if _ft: globals()['FIXED_TREES']=_ft
            try:
                v,e,i=_hgb_one(tr,ev,vcut)
            finally:
                globals()['FIXED_TREES']=_ft_prev
            vps.append(np.asarray(v,dtype=float)); eps.append(np.asarray(e,dtype=float))
            has_fb=any(k in H_FALLBACK_KEYS for k in g)
            okv.append(fb_v if has_fb else ~fb_v); oke.append(fb_e if has_fb else ~fb_e)
            head=i if head is None else head
            infos['+'.join(g) or 'contract']={key:i[key] for key in ('prov_weights','member_trees','prov_score') if key in i}
    finally:
        tr.attrs['strict_context']=contract
        ev.attrs['strict_context']=contract
    print(f'[hgb_var] 기본 H 열 구성 {len(H_SETS)}벌 평균 ({" · ".join("+".join(g) or "계약 그대로" for g in H_SETS)})',flush=True)
    hw=np.asarray(H_WEIGHTS if H_WEIGHTS else [1.]*len(H_SETS),float); hw=hw/hw.sum()
    def _avg(preds,oks):
        P=np.asarray(preds); W=hw[:,None]*np.asarray(oks,dtype=float)
        W=np.where(W.sum(0,keepdims=True)>0,W,hw[:,None]); W=W/W.sum(0,keepdims=True)
        return (W*P).sum(0)
    nfb=int((~np.asarray(okv)).any(0).sum()); nfe=int((~np.asarray(oke)).any(0).sum())
    if nfb or nfe:
        print(f'[hgb_var] 대체 평균 (변형 열 없는 행): 검증 {nfb:,} 행 · 평가 {nfe:,} 행',flush=True)
    return _avg(vps,okv),_avg(eps,oke),dict(head,h_variants=infos,h_weights=hw.tolist())


def _hgb_committee(tr,ev,vcut):
    global MONO_DECREASING, MONO_INCREASING
    vps, eps, infos = [], [], {}
    try:
        for mode, (dec, inc) in HGB_MODES.items():
            MONO_DECREASING, MONO_INCREASING = tuple(dec), tuple(inc)
            vp, ep, info = _hgb(tr, ev, vcut)
            vps.append(np.asarray(vp, dtype=float))
            eps.append(np.asarray(ep, dtype=float))
            infos[mode] = info
            print(f'[committee] HGB 모드 {mode} 완료', flush=True)
    finally:
        MONO_DECREASING, MONO_INCREASING = (), ()
    return np.mean(vps, axis=0), np.mean(eps, axis=0), infos


def _hgb_smooth(frame, prediction, column, a=SMOOTH_A):
    cs = frame[column].to_numpy(dtype=float)
    n = np.clip(cs, .02, None)
    lit = cs > .02
    pred = np.asarray(prediction, dtype=float)
    stamps = pd.DatetimeIndex(frame.ts)
    ts = stamps.as_unit('ns').asi8
    day = (stamps.tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)).normalize().as_unit('ns').asi8
    site = pd.factorize(frame.site_id.astype(str).to_numpy())[0]
    order = np.lexsort((ts, site))
    s, t, d, L = site[order], ts[order], day[order], lit[order]
    k = pred[order] / n[order]
    link = (s[1:] == s[:-1]) & (t[1:] - t[:-1] == 3_600_000_000_000) & (d[1:] == d[:-1]) & L[1:] & L[:-1]
    wu = np.where(np.r_[False, link], a, 0.)
    wd = np.where(np.r_[link, False], a, 0.)
    smooth = wu * np.r_[k[:1], k[:-1]] + wd * np.r_[k[1:], k[-1:]] + (1 - wu - wd) * k
    out = pred.copy()
    out[order] = np.where(L, smooth * n[order], pred[order])
    return out


def _hgb_grid(bundle,rows,prediction):
    axis=pd.DatetimeIndex(bundle['ts']).as_unit('ns').asi8
    stamps=pd.DatetimeIndex(rows.ts).as_unit('ns').asi8
    indices=np.searchsorted(axis,stamps)
    valid=(indices<len(axis))
    valid &= axis[np.minimum(indices,len(axis)-1)]==stamps
    sites=pd.Index(bundle['site_ids']).get_indexer(rows.site_id)
    result=np.zeros_like(bundle['point_cf'],dtype=np.float64)
    result[indices[valid],sites[valid]]=np.asarray(prediction)[valid]
    return result


def _days(ts):
    t=pd.DatetimeIndex(ts).tz_convert('Asia/Seoul')-pd.Timedelta(hours=1)
    return np.unique(t.normalize().asi8,return_inverse=True)[1]


def _member_values(nns,src,grid,cap,codes,mask,selected):
    bundles,laws,pack=src
    out={m:_memo_groups(nns[m],bundles[m],laws[m],pack,codes,mask,selected) for m in MEMBERS}
    energy=np.where(mask,grid[selected],0.)*cap
    out['H']=np.stack([energy[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)
    if 'G' in ORDER:
        if G_ACTIVE is None:
            raise RuntimeError('G 조회 함수가 등록되지 않은 행 집합')
        out['G']=G_ACTIVE(nns['P'],codes,mask,selected)
    if 'G2' in ORDER:
        if G2_ACTIVE is None:
            raise RuntimeError('G2 조회 함수가 등록되지 않은 행 집합')
        out['G2']=G2_ACTIVE(nns['P'],codes,mask,selected)
    return out


def _weights_grid(n,k=SELECT_GRID):
    return np.array([w for w in itertools.product(range(k+1),repeat=n) if sum(w)==k],dtype=float)/k


_SELECT_CALL=[0]


def _select(bundles,pack,laws,val,hgb,score):
    global G_ACTIVE, G2_ACTIVE
    i=_SELECT_CALL[0]; _SELECT_CALL[0]+=1
    fixed=json.loads(WEIGHTS.read_text(encoding='utf8')) if WEIGHTS.exists() else []
    if i<len(fixed):
        G_ACTIVE=G_STATE.get(_gm_key(val)) if G_ENABLED else None
        G2_ACTIVE=G2_STATE.get(_gm_key(val)) if G_ENABLED else None
        return dict(level_weights=fixed[i]['level_weights'],shape_weights=fixed[i]['shape_weights'])
    return _select_compute(bundles,pack,laws,val,hgb,score)


def _select_compute(bundles,pack,laws,val,hgb,score):
    global G_ACTIVE, G2_ACTIVE
    G_ACTIVE=G_STATE.get(_gm_key(val)) if G_ENABLED else None
    G2_ACTIVE=G2_STATE.get(_gm_key(val)) if G_ENABLED else None
    nns={m:_attach_shared(bundles[m],pack,laws[m]) for m in MEMBERS}
    ref=nns['P']
    cap=np.asarray(ref['cap_kw'],dtype=float)
    calls=[]

    def probe(codes,site_mask=None,time_indices=None):
        calls.append((np.asarray(codes,dtype=np.int8).copy(),np.asarray(site_mask,dtype=bool).copy(),np.asarray(time_indices,dtype=int).copy()))
        return np.zeros((len(time_indices),2))
    score(val,dict(ts=ref['ts'],site_ids=ref['site_ids'],cap_kw=ref['cap_kw'],point_cf=ref['point_cf'],group_query=probe))
    codes=calls[0][0]
    assert all(np.array_equal(c[0],codes) for c in calls)
    chosen=np.concatenate([c[2] for c in calls]); mask=np.concatenate([c[1] for c in calls])
    grid=_hgb_grid(ref,val,hgb)
    actual=_hgb_grid(ref,val,val.cf.to_numpy(dtype=float))
    Y=np.stack([(np.where(mask,actual[chosen],0.)*cap)[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)
    ts=pd.DatetimeIndex(ref['ts'])[chosen]
    price=(_joint_SMP.smp*_joint_SMP.k).reindex(ts).to_numpy(dtype=float)
    if not np.isfinite(price).all():
        raise ValueError('가중 선택: 정산 가격이 없는 시각')
    avail=_hgb_grid(ref,val,np.ones(len(val)))>0
    day=_days(ref['ts']); nd=day.max()+1; dc=day[chosen]
    on_rows=_member_values(nns,(bundles,laws,pack),grid,cap,codes,mask,chosen)
    full_day=_member_values(nns,(bundles,laws,pack),grid,cap,codes,avail,np.arange(len(ref['ts'])))
    X=np.stack([on_rows[m] for m in ORDER])
    Dk=np.stack([np.stack([np.bincount(day,weights=full_day[m][:,g],minlength=nd) for g in (0,1)],axis=1) for m in ORDER])
    del full_day
    pen=lambda P:.1*(price[:,None]*np.abs(P-Y)).sum(axis=(-2,-1))/1e8
    def ratio(dl,ds):
        return np.where(ds>1e-6,dl/np.maximum(ds,1e-9),1.)
    def evaluate(wL,wS):
        return float(pen((np.tensordot(wS,X,1))*ratio(np.tensordot(wL,Dk,1),np.tensordot(wS,Dk,1))[dc]))
    W=_weights_grid(len(ORDER))

    def descend(pr):
        pn=lambda P:.1*(pr[:,None]*np.abs(P-Y)).sum(axis=(-2,-1))/1e8
        wL=np.array([START_LEVEL.get(m,0.) for m in ORDER]); wS=np.array([START_SHAPE.get(m,0.) for m in ORDER])
        tr=[]
        for r in range(SELECT_ROUNDS):
            S=np.tensordot(wS,X,1); ds=np.tensordot(wS,Dk,1)
            best=(np.inf,None)
            for i in range(0,len(W),256):
                dl=np.einsum('ck,kdg->cdg',W[i:i+256],Dk)
                v=pn(S[None]*ratio(dl,ds[None])[:,dc])
                j=int(np.argmin(v))
                if v[j]<best[0]-1e-12: best=(float(v[j]),W[i+j])
            wL=best[1]; tr.append(dict(step=f'L{r}',score=best[0]))
            dl=np.tensordot(wL,Dk,1)
            best=(np.inf,None)
            for i in range(0,len(W),256):
                Sc=np.einsum('ck,ktg->ctg',W[i:i+256],X); dsc=np.einsum('ck,kdg->cdg',W[i:i+256],Dk)
                v=pn(Sc*ratio(dl[None],dsc)[:,dc])
                j=int(np.argmin(v))
                if v[j]<best[0]-1e-12: best=(float(v[j]),W[i+j])
            wS=best[1]; tr.append(dict(step=f'S{r}',score=best[0]))
        return wL,wS,tr

    start=evaluate(np.array([START_LEVEL.get(m,0.) for m in ORDER]),np.array([START_SHAPE.get(m,0.) for m in ORDER]))
    wL,wS,trace=descend(price)
    trace=[dict(step='start',score=start)]+trace
    single=dict(level={m:float(round(w,1)) for m,w in zip(ORDER,wL)},shape={m:float(round(w,1)) for m,w in zip(ORDER,wS)},score=evaluate(wL,wS))
    if SELECT_BAG:
        rng=np.random.default_rng(SELECT_BAG_SEED)
        Ls,Ss=[],[]
        for b in range(SELECT_BAG):
            starts=rng.integers(0,nd,size=nd//SELECT_BAG_BLOCK+1)
            days=np.concatenate([np.arange(a,a+SELECT_BAG_BLOCK)%nd for a in starts])[:nd]
            cnt=np.bincount(days,minlength=nd).astype(float)
            l,w_,_=descend(price*cnt[dc])
            Ls.append(l); Ss.append(w_)
        wL,wS=np.mean(Ls,axis=0),np.mean(Ss,axis=0)
    level={m:float(round(w,3)) for m,w in zip(ORDER,wL)}; shape={m:float(round(w,3)) for m,w in zip(ORDER,wS)}
    info=dict(level_weights=level,shape_weights=shape,start_score=start,selected_score=evaluate(wL,wS),trace=trace,single_selection=single,bag=SELECT_BAG,
              start_level=START_LEVEL,start_shape=START_SHAPE,grid=1/SELECT_GRID,rounds=SELECT_ROUNDS,scored_hours=int(len(chosen)))
    print(f'[levelshape_pool] 내부 선택 가중 L {dict((k,v) for k,v in level.items() if v)} S {dict((k,v) for k,v in shape.items() if v)} '
          f'내부 {start:.5f} → {info["selected_score"]:.5f}',flush=True)
    return info


def _mix(bundles,pack,laws,rows,hgb,level_w,shape_w):
    global G_ACTIVE, G2_ACTIVE
    G_ACTIVE=G_STATE.get(_gm_key(rows)) if G_ENABLED else None
    G2_ACTIVE=G2_STATE.get(_gm_key(rows)) if G_ENABLED else None
    g_fn,g2_fn=G_ACTIVE,G2_ACTIVE
    nns={m:_attach_shared(bundles[m],pack,laws[m]) for m in MEMBERS}
    ref=nns['P']
    grid=_hgb_grid(ref,rows,hgb)
    avail=_hgb_grid(ref,rows,np.ones(len(rows)))>0
    cap=np.asarray(ref['cap_kw'],dtype=float)
    day=_days(ref['ts'])
    nd=day.max()+1
    ratios={}
    used=[m for m in MEMBERS if level_w.get(m,0.)>0 or shape_w.get(m,0.)>0]

    def members(codes,mask,selected):
        out={m:_memo_groups(nns[m],bundles[m],laws[m],pack,codes,mask,selected) for m in used}
        energy=np.where(mask,grid[selected],0.)*cap
        out['H']=np.stack([energy[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)
        if 'G' in ORDER and (level_w.get('G',0.)>0 or shape_w.get('G',0.)>0):
            if g_fn is None:
                raise RuntimeError('G 조회 함수가 등록되지 않은 행 집합')
            out['G']=g_fn(ref,codes,mask,selected)
        if 'G2' in ORDER and (level_w.get('G2',0.)>0 or shape_w.get('G2',0.)>0):
            if g2_fn is None:
                raise RuntimeError('G2 조회 함수가 등록되지 않은 행 집합')
            out['G2']=g2_fn(ref,codes,mask,selected)
        return out

    def ratio(codes):
        key=codes.tobytes()
        if key not in ratios:
            allt=np.arange(len(ref['ts']))
            v=members(codes,avail,allt)
            level=sum(level_w.get(k,0.)*v[k] for k in v)
            shape=sum(shape_w.get(k,0.)*v[k] for k in v)
            dl=np.stack([np.bincount(day,weights=level[:,g],minlength=nd) for g in (0,1)],axis=1)
            ds=np.stack([np.bincount(day,weights=shape[:,g],minlength=nd) for g in (0,1)],axis=1)
            ratios[key]=np.where(ds>1e-6,dl/np.maximum(ds,1e-9),1.)
        return ratios[key]

    def group_query(codes,site_mask=None,time_indices=None):
        codes=np.asarray(codes,dtype=np.int8)
        selected=np.arange(len(ref['ts'])) if time_indices is None else np.asarray(time_indices,dtype=int)
        mask=np.ones((len(selected),len(cap)),dtype=bool) if site_mask is None else np.asarray(site_mask,dtype=bool)
        v=members(codes,mask,selected)
        shape=sum(shape_w.get(k,0.)*v[k] for k in v)
        return shape*ratio(codes)[day[selected]]

    pts={m:np.where(avail,nns[m]['point_cf'],0.) for m in used}
    pts['H']=grid
    _lw={k:level_w.get(k,0.) for k in pts}; _sw={k:shape_w.get(k,0.) for k in pts}
    _ls=sum(_lw.values()) or 1.; _ss=sum(_sw.values()) or 1.
    level=sum(_lw[k]/_ls*pts[k] for k in pts)
    shape=sum(_sw[k]/_ss*pts[k] for k in pts)
    dl=np.stack([np.bincount(day,weights=level[:,s],minlength=nd) for s in range(level.shape[1])],axis=1)
    ds=np.stack([np.bincount(day,weights=shape[:,s],minlength=nd) for s in range(shape.shape[1])],axis=1)
    point=np.where(avail,shape*np.where(ds>1e-6,dl/np.maximum(ds,1e-9),1.)[day],nns['P']['point_cf'])
    meta=dict(ref['metadata'],candidate='hybrid_forecast_levelshape_pool_c3',hgb_modes=list(HGB_MODES),hgb_smooth_a=SMOOTH_A,siteday_columns=list(SITEDAY_COLUMNS),level_weights=level_w,shape_weights=shape_w,
              neural_epochs=NEURAL_EPOCHS,neural_schedule=NEURAL_SCHEDULE,neural_view=NEURAL_VIEW,execution_source_sha256=_sha(__file__),
              group_query_role='level_shape_split_mix over pooled members: day total from level weights, intraday shape from shape weights (weights selected on validation)')
    return dict(ref,point_cf=point,hgb_point_cf=grid,group_query=group_query,metadata=meta)


def _shape_rows(rows,contract,settings,inner):
    x,columns,_=_boost_feature_frame(rows,contract,settings,inner)
    x=x.apply(pd.to_numeric,errors='coerce').astype(np.float32)
    cs=rows['inner_cs_cf' if inner else 'cs_cf'].to_numpy(dtype=float)
    lit=np.flatnonzero(np.nan_to_num(cs)>SHAPE_CS_MIN)
    local=rows.ts.iloc[lit].dt.tz_convert('Asia/Seoul')-pd.Timedelta(hours=1)
    key=pd.MultiIndex.from_arrays([rows.site_id.astype(str).to_numpy()[lit],local.dt.normalize().dt.tz_localize(None).to_numpy()])
    code,uniq=pd.factorize(key)
    n=len(uniq)
    c=cs[lit]
    wsum=np.bincount(code,weights=c,minlength=n)
    xv=x.to_numpy()[lit]
    folded=[]
    for j in range(xv.shape[1]):
        v=xv[:,j].astype(float)
        ok=np.isfinite(v)
        num=np.bincount(code[ok],weights=(v*c)[ok],minlength=n)
        den=np.bincount(code[ok],weights=c[ok],minlength=n)
        with np.errstate(all='ignore'):
            folded.append((num/den).astype(np.float32))
    shape_cols=[j for j,name in enumerate(columns) if str(name).startswith(('r17_','r10_')) and any(k in str(name) for k in SHAPE_KEYS)]
    g=pd.DataFrame(xv[:,shape_cols],columns=range(len(shape_cols)))
    g['_k']=code
    agg=g.groupby('_k')
    for stat in ('min','max','std'):
        t=getattr(agg,stat)().reindex(range(n))
        folded+= [t[k].to_numpy(np.float32) for k in range(len(shape_cols))]
    am=local.dt.hour.to_numpy()+1<=12
    for sel in (am,~am):
        t=g[sel].groupby('_k').mean().reindex(range(n))
        folded+= [t[k].to_numpy(np.float32) for k in range(len(shape_cols))]
    folded+= [wsum.astype(np.float32),np.bincount(code,minlength=n).astype(np.float32)]
    day=np.stack(folded,1)
    matrix=np.hstack([xv,day[code]])
    out=dict(lit=lit,code=code,cs=c,n=n)
    if 'cf' in rows:
        cf=np.nan_to_num(rows.cf.to_numpy(dtype=float)[lit])
        level=np.bincount(code,weights=cf,minlength=n)/np.maximum(wsum,1e-9)
        out['s']=np.where(level[code]>SHAPE_DAY_MIN,(cf/c)/np.maximum(level[code],1e-9),np.nan)
        out['w']=c*level[code]
    return matrix,out


def _shape_cf(train,target,hgb,contract,inner):
    settings=_boost_settings()
    x,r=_shape_rows(train,contract,settings,inner)
    ok=np.isfinite(r['s'])
    params=dict(_boost_params('hgb',SHAPE_TREES))
    model=_boost_HistGradientBoostingRegressor(**params)
    started=_boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
        model.fit(x[ok],r['s'][ok],sample_weight=r['w'][ok])
    del x,r
    gc.collect()
    xe,re=_shape_rows(target,contract,settings,inner)
    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
        shat=np.maximum(model.predict(xe),0.)
    del xe
    h=np.maximum(np.asarray(hgb,dtype=float),0.)[re['lit']]
    hd=np.bincount(re['code'],weights=h,minlength=re['n'])/np.maximum(np.bincount(re['code'],weights=re['cs'],minlength=re['n']),1e-9)
    out=np.zeros(len(target))
    out[re['lit']]=shat*re['cs']*hd[re['code']]
    print(f'[shape] 모양 HGB 학습 {int(len(train)):,}행 → 예측 {len(target):,}행, {_boost_time.perf_counter()-started:.0f}초',flush=True)
    return out


def _ens_bundle(bundles,rows,shape_cf,mu,info):
    ref=bundles[0]
    grid=_hgb_grid(ref,rows,shape_cf)
    avail=_hgb_grid(ref,rows,np.ones(len(rows)))>0
    cap=np.asarray(ref['cap_kw'],dtype=float)
    day=_days(ref['ts'])
    nd=day.max()+1
    allt=np.arange(len(ref['ts']))
    cache={}

    def shape_sums(codes,mask,selected):
        e=np.where(mask,grid[selected],0.)*cap
        return np.stack([e[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)

    def scale(codes):
        key=codes.tobytes()
        if key not in cache:
            g=np.mean([b['group_query'](codes,avail,allt) for b in bundles],axis=0)
            s_=shape_sums(codes,avail,allt)
            dl=np.stack([np.bincount(day,weights=g[:,k],minlength=nd) for k in (0,1)],axis=1)
            ds=np.stack([np.bincount(day,weights=s_[:,k],minlength=nd) for k in (0,1)],axis=1)
            cache[key]=np.where(ds>1e-6,dl/np.maximum(ds,1e-9),0.)
        return cache[key]

    def group_query(codes,site_mask=None,time_indices=None):
        codes=np.asarray(codes,dtype=np.int8)
        selected=allt if time_indices is None else np.asarray(time_indices,dtype=int)
        mask=np.ones((len(selected),len(cap)),dtype=bool) if site_mask is None else np.asarray(site_mask,dtype=bool)
        g=np.mean([b['group_query'](codes,mask,selected) for b in bundles],axis=0)
        return (1-mu)*g+mu*shape_sums(codes,mask,selected)*scale(codes)[day[selected]]

    point=np.mean([np.asarray(b['point_cf'],dtype=float) for b in bundles],axis=0)
    hgb_point=np.mean([np.asarray(b['hgb_point_cf'],dtype=float) for b in bundles],axis=0)
    meta=dict(ref['metadata'],candidate='forecast_um',ensemble=info,shape_mu=mu,execution_source_sha256=_sha(__file__),
              group_query_role='mean of three level/shape pool mixes, intraday shape blended with a relative-clearness HGB')
    return dict(ref,point_cf=point,hgb_point_cf=hgb_point,group_query=group_query,metadata=meta)


def run(tr,ev,vcut,score):
    global LAST_RUN
    if not H_USE_GFS:
        for fr in (tr,ev):
            _gfs_strip(fr)
    attrs=tr.attrs
    pack=_nn_load(attrs['pack_path'])
    origin=_nn_stamp(attrs['origin']); inner_origin=_nn_stamp(attrs['inner_origin'])
    calibration_origin=_nn_stamp(attrs['calibration_origin'])
    val=tr.loc[tr.ts>=_nn_stamp(vcut)]
    if G_ENABLED and 'G' in ORDER:
        _gm_prepare(tr,ev,val,vcut)
    inner_response=_load_response(attrs,'inner_')
    calibration_response=_load_response(attrs,'calibration_')
    outer_response=_load_response(attrs)
    calibration_start=(calibration_origin.normalize()+pd.Timedelta(days=1,hours=1))
    sd_tables=_siteday_tables(tr,ev,pack)
    global MONO_DECREASING, MONO_INCREASING
    MONO_DECREASING, MONO_INCREASING = (), ()
    contract_full=dict(tr.attrs['strict_context'])
    snow_cols=list(contract_full.get('snow_columns',SNOW_COLUMNS))
    contract_base=dict(contract_full,base_numeric_columns=[c for c in contract_full['base_numeric_columns'] if c not in snow_cols])
    tr.attrs['strict_context']=contract_base
    global FIXED_TREES
    FIXED_TREES=PLAIN_TREES
    try:
        vp1,ep1,info1=_hgb(tr,ev,vcut)
    finally:
        FIXED_TREES=None
    contract=_boost_contract(tr)
    shape_val=_shape_cf(tr.loc[tr.ts<_nn_stamp(vcut)],val,vp1,contract,True)
    shape_ev=_shape_cf(tr,ev,ep1,contract,False)
    gc.collect()
    FIXED_TREES=PLAIN_TREES
    try:
        vp2,ep2,info2=_hgb_committee(tr,ev,vcut)
    finally:
        FIXED_TREES=None
    vp2=_hgb_smooth(val,vp2,'inner_cs_cf')
    ep2=_hgb_smooth(ev,ep2,'cs_cf')
    vp2_plain,ep2_plain=np.asarray(vp2,dtype=float).copy(),np.asarray(ep2,dtype=float).copy()
    tr.attrs['strict_context']=contract_full
    vps,eps,info_snow=_hgb(tr,ev,vcut)
    tr.attrs['strict_context']=contract_base
    gate_v=val[snow_cols].max(axis=1).to_numpy(dtype=float)>SNOW_GATE
    gate_e=ev[snow_cols].max(axis=1).to_numpy(dtype=float)>SNOW_GATE
    vp_plain,ep_plain=np.asarray(vp1,dtype=float).copy(),np.asarray(ep1,dtype=float).copy()
    vp1=np.where(gate_v,vps,vp1)
    ep1=np.where(gate_e,eps,ep1)
    tr.attrs['strict_context']=contract_full
    vp2s,ep2s,info2s=_hgb_committee(tr,ev,vcut)
    tr.attrs['strict_context']=contract_base
    vp2=np.where(gate_v,_hgb_smooth(val,vp2s,'inner_cs_cf'),vp2)
    ep2=np.where(gate_e,_hgb_smooth(ev,ep2s,'cs_cf'),ep2)
    print(f'[snow] 눈 덮임 HGB 칸: 내부 {gate_v.mean():.2%}, 평가 {gate_e.mean():.2%}',flush=True)
    calibration=_neural(pack,calibration_response,calibration_origin,calibration_start,inner_origin,sd_tables['inner_'])
    inner=_neural(pack,inner_response,inner_origin,_nn_stamp(vcut)+pd.Timedelta(hours=1),origin,sd_tables['inner_'])
    with _joint_threadpool_limits(limits=1):
        inner_laws=[{m:_joint_fit_dependence(pack,c[m],inner_origin,rank=8,regimes=3) for m in MEMBERS} for c in calibration]
        outer_laws=[{m:_joint_fit_dependence(pack,i[m],origin,rank=8,regimes=3) for m in MEMBERS} for i in inner]
    del calibration
    gc.collect()
    if ev.split.eq('test').all():
        eval_start,eval_end=_joint_SMP_TEST.index.min(),_joint_SMP_TEST.index.max()
    else:
        eval_start=origin.normalize()+pd.Timedelta(days=1,hours=1)
        eval_end=(_nn_stamp(ev.ts.max())-pd.Timedelta(hours=1)).normalize()+pd.Timedelta(days=1)
    outer=_neural(pack,outer_response,origin,eval_start,eval_end,sd_tables[''])
    pack_b=_bday_pack(pack)
    cal_b=_neural_bday(pack,pack_b,calibration_response,calibration_origin,calibration_start,inner_origin,sd_tables['inner_'])
    inn_b=_neural_bday(pack,pack_b,inner_response,inner_origin,_nn_stamp(vcut)+pd.Timedelta(hours=1),origin,sd_tables['inner_'])
    out_b=_neural_bday(pack,pack_b,outer_response,origin,eval_start,eval_end,sd_tables[''])
    with _joint_threadpool_limits(limits=1):
        inner_laws_b={m:_joint_fit_dependence(pack,cal_b[m],inner_origin,rank=8,regimes=3) for m in MEMBERS}
        outer_laws_b={m:_joint_fit_dependence(pack,inn_b[m],origin,rank=8,regimes=3) for m in MEMBERS}
    del cal_b,pack_b
    gc.collect()
    del calibration_response,inner_response,outer_response,sd_tables
    plans={'E1':(0,vp1,ep1),'E2':(0,vp2,ep2),'E3':(1,vp1,ep1),'E4':(1,vp2,ep2)}
    vbs,ebs,selections={},{},{}
    for name,(k,vp,ep) in plans.items():
        selection=_select(inner[k],pack,inner_laws[k],val,vp,score)
        selections[name]=selection
        level_w,shape_w=selection['level_weights'],selection['shape_weights']
        vbs[name]=_mix(inner[k],pack,inner_laws[k],val,vp,level_w,shape_w)
        ebs[name]=_mix(outer[k],pack,outer_laws[k],ev,ep,level_w,shape_w)
        gc.collect()
    _json(_origin_dir(origin)/'weights.json',selections)
    info=dict(plans={k:dict(neural_seeds=[0] if v[0]==0 else list(SEEDS),hgb='plain+snow gate' if k in ('E1','E3') else 'committee+smooth+snow gate') for k,v in plans.items()},
              snow_gate=SNOW_GATE,snow_columns=snow_cols,snow_rows=dict(inner=float(gate_v.mean()),outer=float(gate_e.mean())),hgb_snow=info_snow,hgb_committee_snow=info2s)
    vb=_ens_bundle(list(vbs.values()),val,shape_val,SHAPE_MU,info)
    eb=_ens_bundle(list(ebs.values()),ev,shape_ev,SHAPE_MU,info)
    LAST_RUN={'ensemble':info,'shape_mu':SHAPE_MU,'shape_trees':SHAPE_TREES,'seeds':list(SEEDS),'hgb_modes':list(HGB_MODES),'hgb_smooth_a':SMOOTH_A,
              'siteday_columns':list(SITEDAY_COLUMNS),'neural_epochs':NEURAL_EPOCHS,'neural_schedule':NEURAL_SCHEDULE,'neural_view':NEURAL_VIEW,
              'routing':'history_before_origin','selection':selections,'origin':origin.isoformat(),'inner_origin':inner_origin.isoformat(),
              'hgb':info1,'hgb_committee':info2,'source_sha256':_sha(__file__)}
    FIXED_TREES=ALT_TREES
    try:
        vp1a,ep1a,info1a=_hgb(tr,ev,vcut)
        vp2a,ep2a,info2a=_hgb_committee(tr,ev,vcut)
    finally:
        FIXED_TREES=None
    shape_val_a=_shape_cf(tr.loc[tr.ts<_nn_stamp(vcut)],val,vp1a,contract,True)
    shape_ev_a=_shape_cf(tr,ev,ep1a,contract,False)
    vp2a=np.where(gate_v,_hgb_smooth(val,vp2s,'inner_cs_cf'),_hgb_smooth(val,vp2a,'inner_cs_cf'))
    ep2a=np.where(gate_e,_hgb_smooth(ev,ep2s,'cs_cf'),_hgb_smooth(ev,ep2a,'cs_cf'))
    vp1a=np.where(gate_v,vps,vp1a)
    ep1a=np.where(gate_e,eps,ep1a)
    vbs_a,ebs_a,sel_a={},{},{}
    for name,(k,vp,ep) in {'F1':(0,vp1a,ep1a),'F2':(0,vp2a,ep2a),'F3':(1,vp1a,ep1a),'F4':(1,vp2a,ep2a)}.items():
        sel=_select(inner[k],pack,inner_laws[k],val,vp,score)
        sel_a[name]=sel
        vbs_a[name]=_mix(inner[k],pack,inner_laws[k],val,vp,sel['level_weights'],sel['shape_weights'])
        ebs_a[name]=_mix(outer[k],pack,outer_laws[k],ev,ep,sel['level_weights'],sel['shape_weights'])
        gc.collect()
    vb_a=_ens_bundle(list(vbs_a.values()),val,shape_val_a,SHAPE_MU,info)
    eb_a=_ens_bundle(list(ebs_a.values()),ev,shape_ev_a,SHAPE_MU,info)
    LAST_RUN['ens600']=dict(trees=ALT_TREES,selection=sel_a,hgb=info1a,hgb_committee=info2a)
    pools={}
    for k,tag in ((0,'pool'),(1,'pool01')):
        sel=_select(inner[k],pack,inner_laws[k],val,vp_plain,score)
        v=_mix(inner[k],pack,inner_laws[k],val,vp_plain,sel['level_weights'],sel['shape_weights'])
        e=_mix(outer[k],pack,outer_laws[k],ev,ep_plain,sel['level_weights'],sel['shape_weights'])
        gc.collect()
        LAST_RUN[f'{tag}_selection']=sel
        pools[tag]=(v,e)
    for tag,(nn_i,nn_o,law_i,law_o,vp,ep) in {'c3':(inner[0],outer[0],inner_laws[0],outer_laws[0],vp2_plain,ep2_plain),
                                              'bday':(inn_b,out_b,inner_laws_b,outer_laws_b,vp_plain,ep_plain)}.items():
        sel=_select(nn_i,pack,law_i,val,vp,score)
        v=_mix(nn_i,pack,law_i,val,vp,sel['level_weights'],sel['shape_weights'])
        e=_mix(nn_o,pack,law_o,ev,ep,sel['level_weights'],sel['shape_weights'])
        gc.collect()
        LAST_RUN[f'{tag}_selection']=sel
        pools[tag]=(v,e)
    fam_v=dict(ens=vb,ens600=vb_a,**{t:p[0] for t,p in pools.items()})
    fam_e=dict(ens=eb,ens600=eb_a,**{t:p[1] for t,p in pools.items()})
    vb=_level_multi([fam_v[t] for t in SHAPE_FAMILIES],list(fam_v.values()),val)
    eb=_level_multi([fam_e[t] for t in SHAPE_FAMILIES],list(fam_e.values()),ev)
    LAST_RUN['inner_score']=float(score(val,vb))
    _json(_origin_dir(origin)/'run.json',LAST_RUN)
    return vb,eb


def _level_multi(shape_bundles, level_bundles, rows):
    ref = shape_bundles[0]
    avail = _hgb_grid(ref, rows, np.ones(len(rows))) > 0
    day = _days(ref['ts'])
    nd = day.max() + 1
    allt = np.arange(len(ref['ts']))
    cache = {}

    def totals(b, codes):
        g = np.asarray(b['group_query'](codes, site_mask=avail, time_indices=allt), float)
        return np.stack([np.bincount(day, weights=g[:, k], minlength=nd) for k in (0, 1)], 1)

    def daily(codes):
        key = codes.tobytes()
        if key not in cache:
            tot = {id(b): totals(b, codes) for b in {id(x): x for x in list(shape_bundles) + list(level_bundles)}.values()}
            cache[key] = ([tot[id(b)] for b in shape_bundles], np.mean([tot[id(b)] for b in level_bundles], axis=0))
        return cache[key]

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = allt if time_indices is None else np.asarray(time_indices, dtype=int)
        ts_, tl = daily(codes)
        out = 0.
        for b, tb in zip(shape_bundles, ts_):
            g = np.asarray(b['group_query'](codes, site_mask=site_mask, time_indices=sel), float)
            t = tb[day[sel]]
            out = out + np.where(t > 1e-6, g / np.maximum(t, 1e-9), 0.)
        return out / len(shape_bundles) * tl[day[sel]]
    out = dict(ref)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    return out


_bday_DAY = slice(6, 18)
MEMBERS_BDAY = {'A': ('neural_ab2d', None, False), 'P': ('neural_p2d', 'hour', False), 'D': ('neural_pdayd', 'day', False),
                'As': ('neural_ab2dsd', None, True), 'Ps': ('neural_p2dsd', 'hour', True), 'Ds': ('neural_pdaydsd', 'day', True)}


def _bday_pack(pack):
    b = np.array(pack['b_forecast'], copy=True)
    m = np.array(pack['b_mask'], copy=True)
    uv, cloud = _nn_B_CLOUD_UV
    with _joint_warnings.catch_warnings():
        _joint_warnings.simplefilter('ignore', RuntimeWarning)
        x = np.where(m[:, :, 1, :, uv], b[:, :, 1, :, uv], np.nan)
        day_max = np.nanmax(x, axis=-1)
        x = np.where(m[:, :, 1, _bday_DAY, cloud], b[:, :, 1, _bday_DAY, cloud], np.nan)
        day_mean = np.nanmean(x, axis=-1)
    for c, v in ((uv, day_max), (cloud, day_mean)):
        ok = np.isfinite(v)
        b[:, :, 1, :, c] = np.where(ok, v, 0.0)[..., None]
        m[:, :, 1, :, c] = ok[..., None]
    return dict(pack, b_forecast=b.astype(np.float32), b_mask=m)


def _neural_bday(pack, pack_b, response, origin, start, end, siteday_raw):
    full = _slim(_neural_one(pack, response, origin, start, end, 'neural_full', FULL_EPOCHS, 'constant', 'full', seed=0))
    out = {}
    for m, (name, kind, sd) in MEMBERS_BDAY.items():
        long = _slim(_neural_one(pack_b, response, origin, start, end, name, NEURAL_EPOCHS, NEURAL_SCHEDULE, 'AB2D', kind,
                                 siteday_raw if sd else None, seed=0))
        out[m] = _route(pack, origin, long, full, m)
        del long
        gc.collect()
    return out


_MEMO = {}
_MEMO_KEEP = {}


def _memo_groups(nn, bundle, law, pack, codes, mask, selected):
    codes = np.asarray(codes, dtype=np.int8)
    mask = np.asarray(mask, dtype=bool)
    selected = np.asarray(selected, dtype=np.int64)
    h = hashlib.blake2b(digest_size=16)
    for a in (codes, np.asarray(mask.shape, dtype=np.int64), np.packbits(mask, axis=None), selected):
        h.update(np.ascontiguousarray(a).tobytes())
    key = (id(bundle), id(law), id(pack), h.digest())
    if key not in _MEMO:
        _MEMO_KEEP[key[:3]] = (bundle, law, pack)
        _MEMO[key] = np.asarray(_joint_predict_groups(nn, codes, site_mask=mask, time_indices=selected, count=129, seed=20261009), dtype=float)
    return _MEMO[key].copy()


_ATTACH = {}


def _attach_shared(bundle, pack, law):
    key = (id(bundle), id(law), id(pack))
    if key not in _ATTACH:
        _MEMO_KEEP[key] = (bundle, law, pack)
        _ATTACH[key] = _joint_attach_dependence(bundle, pack, law, conditional=True)
    return _ATTACH[key]


H_USE_GFS = True


def _gfs_strip(frame):
    c=dict(frame.attrs['strict_context'])
    keep=[x for x in c['base_numeric_columns'] if not x.startswith(('gfs_','gefs_'))]
    c['outer_input_count']=c['outer_input_count']-(len(c['base_numeric_columns'])-len(keep))
    c['base_numeric_columns']=keep
    frame.attrs['strict_context']=c


RUN_VARIANTS = (((('tile6', 'umtile6', 'umtot6'), ('lag', 'umtile6', 'umtot6'), ('gefstile6', 'umtile6', 'umtot6'), ('camstile6', 'umtile6', 'umtot6'), ('camstile6', 'umtile6'), ('camstile6', 'umtile6', 'umspread'), ('tile6',), ('lag',), ('gefstile6',), ('camstile6',)), None),)


def _bundle_mean(bundles):
    ref = bundles[0]
    for b in bundles[1:]:
        assert np.array_equal(np.asarray(b['ts']), np.asarray(ref['ts'])) and np.array_equal(np.asarray(b['site_ids']), np.asarray(ref['site_ids']))
    queries = [b['group_query'] for b in bundles]

    def group_query(codes, site_mask=None, time_indices=None):
        return np.mean([np.asarray(q(codes, site_mask=site_mask, time_indices=time_indices), float) for q in queries], axis=0)
    out = dict(ref)
    out['group_query'] = group_query
    out['point_cf'] = np.mean([np.asarray(b['point_cf'], float) for b in bundles], axis=0)
    for k in ('quantile_cf', 'quantiles_cf'):
        if all(k in b for b in bundles):
            out[k] = np.mean([np.asarray(b[k], float) for b in bundles], axis=0)
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    return out


_run_one = run


def run(tr, ev, vcut, score):
    import copy
    global H_SETS, H_WEIGHTS
    keep = (copy.deepcopy(tr.attrs), copy.deepcopy(ev.attrs))
    outs = []
    for k, (sets, weights) in enumerate(RUN_VARIANTS):
        tr.attrs.clear(); tr.attrs.update(copy.deepcopy(keep[0]))
        ev.attrs.clear(); ev.attrs.update(copy.deepcopy(keep[1]))
        H_SETS, H_WEIGHTS = sets, weights
        print(f'[run_variants] 판 {k + 1}/{len(RUN_VARIANTS)}: H {sets} 비중 {weights}', flush=True)
        outs.append(_run_one(tr, ev, vcut, score))
    if len(outs) == 1:
        return outs[0]
    return _bundle_mean([o[0] for o in outs]), _bundle_mean([o[1] for o in outs])
