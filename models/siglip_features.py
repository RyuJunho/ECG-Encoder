"""ECG 인코더의 이미지 특징: 동결 SigLIP 2 ViT-B/16

이미지마다 짧은 변 448 → 224 crop 4장(위치·좌우 반전은 key 로 시드 고정) → 형식 무작위화(해상도·JPEG)
→ 블록 3·6·9·12 토큰 196개의 채널별 평균·표준편차 = 4 × 1,536 = 6,144 차원
학습용 캐시는 train_encoder.py cache, 새 이미지 한 장은 Feat 로 뽑는다.
"""
import hashlib
import io
import os

import numpy as np
import torch
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
DEV = 'cuda'
REPO = 'google/siglip2-base-patch16-224'
LAYERS = (2, 5, 8, 11)          # 블록 3·6·9·12
N_CROP, CROP, SHORT = 4, 224, 448


def seed_of(key):
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def degrade(c, rng):
    """형식 무작위화(10-02, 지름길 차단): 해상도(0.5~1배로 줄였다 되돌림) + JPEG(70% 확률, q 60~95).
    데이터셋마다 다른 원본 해상도·압축(예: MSEC JPEG ~1000px vs LCDP PNG 1620px)을 인코더가 단서로 못 쓰게 한다. 톤은 그대로."""
    im = Image.fromarray(c)
    s = round(CROP * rng.uniform(0.5, 1.0))
    im = im.resize((s, s), Image.BICUBIC).resize((CROP, CROP), Image.BICUBIC)
    if rng.random() < 0.7:
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=int(rng.integers(60, 96)))
        im = Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
    return np.asarray(im, np.uint8)


def load_model():
    from transformers import SiglipVisionModel
    m = SiglipVisionModel.from_pretrained(REPO, dtype=torch.float16).cuda().eval()
    layers = m.vision_model.encoder.layers
    assert len(layers) == 12
    return m, [layers[i] for i in LAYERS]


def crops_u8(a, key):
    """train_encoder.TCrops 와 같은 전처리 (k=0: 변환 없음, 형식 무작위화 포함)"""
    im = Image.fromarray(a)
    w, h = im.size
    s = SHORT / min(w, h)
    tw, th = max(SHORT, round(w * s)), max(SHORT, round(h * s))
    b = np.asarray(im.resize((tw, th), Image.LANCZOS), np.uint8)
    rng = np.random.default_rng(seed_of(f'{key}|0'))
    out = []
    for _ in range(N_CROP):
        y0, x0 = rng.integers(0, b.shape[0] - CROP + 1), rng.integers(0, b.shape[1] - CROP + 1)
        c = b[y0:y0 + CROP, x0:x0 + CROP]
        c = np.ascontiguousarray(c[:, ::-1]) if rng.random() < 0.5 else c
        out.append(degrade(c, rng))
    return np.stack(out)


class Feat:
    def __init__(self):
        self.model, self.hooked = load_model()

    @torch.no_grad()
    def __call__(self, t01, key):
        a = (t01[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
        x = torch.from_numpy(crops_u8(a, key)).to(DEV).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5).half()
        outs = []
        hs = [h.register_forward_hook(lambda mod, inp, out: outs.append(out[0] if isinstance(out, tuple) else out)) for h in self.hooked]
        try:
            self.model(pixel_values=x)
        finally:
            for h in hs:
                h.remove()
        return torch.cat([torch.cat([t.float().mean(1), t.float().std(1)], 1) for t in outs], 1).half().cpu().numpy()   # [N_CROP, 6144]
