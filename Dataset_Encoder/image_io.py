"""이미지 읽기 공통 함수"""
import numpy as np
import torch
from PIL import Image

MAXSIDE = 1024


def load_u8(path, maxside=MAXSIDE):
    """이미지 → uint8 (3,H,W). maxside 를 주면 긴 변을 그 크기로 줄임(None = 원본 크기)"""
    im = Image.open(path)
    w, h = im.size
    if maxside and max(w, h) > maxside:
        s = maxside / max(w, h)
        im.draft('RGB', (int(w * s) + 1, int(h * s) + 1))
        im = im.convert('RGB')
        w, h = im.size
        s = maxside / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS) if s < 1 else im
    return torch.from_numpy(np.asarray(im.convert('RGB'), np.uint8).copy()).permute(2, 0, 1)


def to01(u8, dev='cuda'):
    """uint8 (3,H,W) → [0,1] (1,3,H,W)"""
    return u8[None].to(dev).float().div_(255)
