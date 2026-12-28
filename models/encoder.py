"""ECG 인코더 모델 정의 (학습은 train_encoder.py)

입력: 정답 K장의 특징 (models/siglip_features.py) — 이미지당 crop 4개 × 6,144
구조: 이미지 토큰 + 데이터셋 토큰 → 트랜스포머 블록 2개 → 데이터셋 토큰 출력 → 128차원 정답 편향 벡터(L2 정규화)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_IN, N_LAYER, N_CROP = 6144, 4, 4


class SetTF(nn.Module):
    """경량 Set Transformer: 이미지 토큰 + [DATASET] 토큰 → Transformer 블록 → [DATASET] 출력 = z.
    위치 임베딩 없음(순서 무관), 가변 K 는 padding mask."""

    def __init__(self, d=256, depth=2, heads=4, mlp=2, d_z=128, drop=0.1):
        super().__init__()
        d_part = D_IN // N_LAYER
        self.tok = nn.ModuleList([nn.Sequential(nn.LayerNorm(d_part), nn.Linear(d_part, d // N_LAYER))
                                  for _ in range(N_LAYER)])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * mlp, dropout=drop, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d_z)

    def embed(self, x):  # (..., 6144) 표준화된 특징 → 이미지 토큰 (..., d)
        parts = x.split(D_IN // N_LAYER, -1)
        return torch.cat([m(p) for m, p in zip(self.tok, parts)], -1)

    def forward(self, x, mask):  # 집합 묶음 (B,K,6144), mask (B,K) → z (B,128)
        t = self.embed(x)
        B = len(t)
        t = torch.cat([self.cls.expand(B, -1, -1), t], 1)
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), mask], 1)
        h = self.blocks(t, src_key_padding_mask=~m)
        return F.normalize(self.proj(self.norm(h[:, 0])), dim=-1)


def build_encoder(a):
    """a = encoder.pt 의 args"""
    return SetTF(d=a.get('d', 256), depth=a.get('depth', 2))


@torch.no_grad()
def encode_feats(enc, x, chunk=64):
    """표준화된 집합 특징 x (n, crop 4, 6144) → z.
    학습 때 집합 크기(≤64장, 이미지당 crop 1개)를 넘지 않게 이미지를 64장 이하 묶음으로 나누고 crop 4가지 × 묶음마다 z 를 구해 평균."""
    enc.eval()
    n = len(x)
    g = torch.Generator(device='cpu').manual_seed(n)
    order = torch.randperm(n, generator=g).to(x.device)
    n_chunk = max(1, math.ceil(n / chunk))
    sets = [order[i::n_chunk] for i in range(n_chunk)]          # 크기가 고른 묶음
    kmax = max(len(s) for s in sets)
    X = torch.zeros(n_chunk * N_CROP, kmax, D_IN, device=x.device)
    M = torch.zeros(n_chunk * N_CROP, kmax, dtype=torch.bool, device=x.device)
    for j, s in enumerate(sets):
        for c in range(N_CROP):
            X[j * N_CROP + c, :len(s)] = x[s, c]
            M[j * N_CROP + c, :len(s)] = True
    z = torch.cat([enc(X[i:i + 256], M[i:i + 256]) for i in range(0, len(X), 256)])
    return F.normalize(z.mean(0), dim=-1)


class ProtoHead(nn.Module):  # DINO 손실용 공유 프로토타입
    def __init__(self, d_z=128, hid=256, bott=64, n_proto=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_z, hid), nn.GELU(), nn.Linear(hid, bott))
        self.protos = nn.Parameter(torch.randn(n_proto, bott) * 0.1)

    def forward(self, z):
        return F.normalize(self.mlp(z), dim=-1) @ F.normalize(self.protos, dim=-1).T
