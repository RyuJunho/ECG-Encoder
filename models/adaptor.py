"""어댑터 구조 (학습은 train_adaptor.py)

입력 = 동결 사전학습 모델의 출력 한 장, 조건 = 정답 편향 벡터 z(128), 출력 = 보정한 이미지(잔차, 0 초기화).
U-Net 2.23M: 다운샘플 4번, 단계마다 FiLM 잔차 블록 2개, 가장 깊은 층에 이미지 전체 문맥.
"""
import torch.nn as nn
import torch.nn.functional as F

CH = (32, 48, 64, 80, 96)                                                    # 단계별 채널 (2.23M)
SIDE = 640                                                                   # 어댑터가 보는 긴 변. 추론은 이 크기에서 보정량을 구해 원래 크기로 올려 더함


class FiLMRes(nn.Module):
    def __init__(self, cin, cout, zd=128):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.f = nn.Linear(zd, 2 * cin + 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.split = (cin, cin, cout, cout)
        for m in (self.f, self.c2):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, z):
        g1, b1, g2, b2 = (t[..., None, None] for t in self.f(z).split(self.split, -1))
        h = self.c1(F.silu(self.n1(x) * (1 + g1) + b1))
        h = self.c2(F.silu(self.n2(h) * (1 + g2) + b2))
        return self.skip(x) + h


class UNetDeep(nn.Module):
    """다운샘플 4번(H/16). 단계마다 FiLMRes 2개(인코더·디코더), 덧셈 skip, 가장 깊은 층에 이미지 전체 문맥, 잔차 출력"""

    def __init__(self, ch=CH, zd=128):
        super().__init__()
        self.ch, self.k = ch, 2 ** (len(ch) - 1)
        self.stem = nn.Conv2d(3, ch[0], 3, 1, 1)
        self.enc = nn.ModuleList([nn.ModuleList([FiLMRes(c, c, zd), FiLMRes(c, c, zd)]) for c in ch[:-1]])
        self.down = nn.ModuleList([nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(ch[:-1], ch[1:])])
        self.mid = nn.ModuleList([FiLMRes(ch[-1], ch[-1], zd), FiLMRes(ch[-1], ch[-1], zd)])
        c = ch[-1]
        self.ctx = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, c))
        nn.init.zeros_(self.ctx[2].weight), nn.init.zeros_(self.ctx[2].bias)
        self.up = nn.ModuleList([nn.Conv2d(b, a, 3, 1, 1) for a, b in zip(ch[:-1], ch[1:])][::-1])
        self.dec = nn.ModuleList([nn.ModuleList([FiLMRes(c, c, zd), FiLMRes(c, c, zd)]) for c in ch[:-1]][::-1])
        self.no, self.out = nn.GroupNorm(8, ch[0]), nn.Conv2d(ch[0], 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, y, z):
        Hh, Ww = y.shape[-2:]
        ph, pw = (-Hh) % self.k, (-Ww) % self.k
        h = self.stem(F.pad(y, (0, pw, 0, ph), mode='replicate') * 2 - 1)
        skips = []
        for blocks, dn in zip(self.enc, self.down):
            for m in blocks:
                h = m(h, z)
            skips.append(h)
            h = dn(h)
        for m in self.mid:
            h = m(h, z)
        h = h + self.ctx(h.mean((2, 3)))[..., None, None]
        for up, blocks, s in zip(self.up, self.dec, skips[::-1]):
            h = up(F.interpolate(h, size=s.shape[-2:], mode='bilinear', align_corners=False)) + s
            for m in blocks:
                h = m(h, z)
        r = self.out(F.silu(self.no(h)))[..., :Hh, :Ww]
        return (y + r).clamp(0, 1)
