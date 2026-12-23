"""합성 편향 변환 (10-06): GT 에 전역 톤·색 변환 T_k 를 입혀 '가짜 데이터셋 편향'을 만든다.

T_k = 노출 gain → 대비(0.5 중심) → 채널별 감마 → 채도 → 화이트밸런스 → 검정 들어올림(lift). k = 0 은 항등(실제 데이터셋 그대로).
변환 K_TRAIN 개(학습)와 K_TEST 개(학습에 안 쓴 변환, 연속 읽기 검증용)를 시드로 고정 생성. 세기는 실제 데이터셋 간 GT 곡선 차이(L1 0.03~0.09) 수준으로 맞춤.
같은 변환을 인코더(참조 GT 크롭)와 어댑터(목표 GT)에 똑같이 적용한다.
"""
import numpy as np
import torch

K_TRAIN, K_TEST = 96, 16
LUM = (0.299, 0.587, 0.114)


def sample_params(rng):
    wb = np.exp(rng.normal(0, 0.05, 3))
    return dict(gain=float(np.clip(np.exp(rng.normal(0, 0.16)), 0.6, 1.7)),
                contrast=float(np.clip(np.exp(rng.normal(0, 0.13)), 0.7, 1.5)),
                gamma=[float(v) for v in np.clip(np.exp(rng.normal(0, 0.16, 3)), 0.6, 1.7)],
                sat=float(np.clip(np.exp(rng.normal(0, 0.22)), 0.4, 1.7)),
                wb=[float(v) for v in wb / wb.mean()],
                lift=float(np.clip(rng.normal(0, 0.02), -0.05, 0.08)))


IDENTITY = dict(gain=1.0, contrast=1.0, gamma=[1.0, 1.0, 1.0], sat=1.0, wb=[1.0, 1.0, 1.0], lift=0.0)


def make_bank(seed=0):
    """[항등] + K_TRAIN−1 개 학습 변환 + K_TEST 개 검증 변환 (총 K_TRAIN + K_TEST)"""
    rng = np.random.default_rng(seed)
    return [IDENTITY] + [sample_params(rng) for _ in range(K_TRAIN - 1 + K_TEST)]


def _t(v, x, shape):
    return torch.as_tensor(v, dtype=x.dtype, device=x.device).view(*shape)


def apply(x, p):
    """x (3,H,W) 또는 (B,3,H,W) in [0,1], p = 파라미터 dict 하나 → 변환된 x (같은 모양)"""
    batched = x.dim() == 4
    y = x if batched else x[None]
    B = y.shape[0]
    g = lambda v, c: _t(v, y, (1, c, 1, 1)).expand(B, c, 1, 1)
    y = y * g(p['gain'], 1)
    y = (y - 0.5) * g(p['contrast'], 1) + 0.5
    y = y.clamp(0, 1) ** g(p['gamma'], 3)
    L = (y * _t(LUM, y, (1, 3, 1, 1))).sum(1, keepdim=True)
    y = L + g(p['sat'], 1) * (y - L)
    y = y * g(p['wb'], 3)
    y = y + g(p['lift'], 1) * (1 - y)
    y = y.clamp(0, 1)
    return y if batched else y[0]


def apply_batch(x, P):
    """x (B,3,H,W), P = 샘플마다 다른 파라미터 dict 리스트(길이 B) → 변환된 x"""
    return torch.stack([apply(xi, p) for xi, p in zip(x, P)])


def apply_u8(arr, p):
    """numpy (H,W,3) uint8 → 변환 → uint8"""
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div(255)
    return (apply(x, p) * 255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
