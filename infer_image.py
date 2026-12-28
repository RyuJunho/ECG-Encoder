"""이미지 추론: 사전학습 모델의 출력을 정답 편향 벡터로 보정해 저장 (eval_benchmark.py 와 같은 처리)

명령줄:
  python infer_image.py --input_path <이미지 또는 폴더> --gt_dir <목표 데이터셋 정답 폴더> --output_dir results/out
    --gt_dir    정답 이미지에서 K장(--k, 기본 8, --seed 로 고정)을 뽑아 ECG 인코더로 정답 편향 벡터를 만든다 (GPU 필요)
    --dataset   학습에 쓴 8개 데이터셋 이름. 특징 캐시(cache/encoder_feats)의 train 정답 K장을 쓴다 (CPU 가능)
    둘 다 없으면 0 벡터(편향 정보 없음)로 보정한다
  긴 변 640 에서 보정량을 구해 원래 크기로 올려 더하고, 입력 파일 이름 그대로 저장한다 (확장자가 jpg 면 JPEG q75)

파이썬에서 (8개 데이터셋 test 이미지, CPU 가능):
  from infer_image import Infer
  inf = Infer('cpu'); it = inf.items('MSEC')[0]
  outs = inf.run(it, 'FECNet_LOL', {'z0': inf.Z0, 'z8': inf.Z['MSEC']})   # {'backbone', 'z0', 'z8'} uint8 H×W×3
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import encoder as DT
from models.adaptor import SIDE, UNetDeep
from utils import paths as P
from utils.image_io import load_u8, to01

NAMES = ['LOLv1', 'LOLv2-Real', 'LOLv2-Syn', 'LSRW-Huawei', 'LSRW-Nikon', 'MSEC', 'LCDP', 'SICE-v2']
EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def load_encoder(dev):
    """→ (ECG 인코더, 특징 평균, 특징 표준편차)"""
    ck = torch.load(P.ENC_FINAL, map_location=dev, weights_only=False)
    enc = DT.build_encoder(ck['args']).to(dev).eval()
    enc.load_state_dict(ck['encoder'])
    return enc, ck['mu'].to(dev).float(), ck['sd'].to(dev).float()


def load_adaptor(dev, path=None):
    net = UNetDeep().to(dev)
    net.load_state_dict(torch.load(path or P.ADP_FINAL, map_location=dev, weights_only=False)['state'])
    return net.eval()


@torch.no_grad()
def z_from_cache(enc, mu, sd, col, k, dev):
    """학습에 쓴 데이터셋 col 의 train 정답 K장(고정 순위가 작은 순서) → (정답 편향 벡터, 정답 경로)"""
    meta = json.load(open(os.path.join(P.SYN_CACHE, 'meta_syn.json'), encoding='utf-8'))
    fm = np.load(os.path.join(P.SYN_CACHE, 'feats_syn.npy'), mmap_mode='r')
    pool = [j for j, m in enumerate(meta) if m['dataset'] == col and m['k'] == 0]
    x = torch.from_numpy(np.asarray(fm[pool[:k]])).to(dev).float()
    return DT.encode_feats(enc, (x - mu) / sd).float(), [meta[j]['path'] for j in pool[:k]]


@torch.no_grad()
def z_from_dir(enc, mu, sd, gt_dir, k, seed, name, dev):
    """정답 폴더에서 K장을 무작위로 뽑아(시드 고정) → (정답 편향 벡터, 정답 경로). eval_unseen.py 와 같은 방법"""
    from models import siglip_features as X
    gts = sorted(p for p in glob.glob(os.path.join(gt_dir, '*')) if p.lower().endswith(EXTS))
    assert gts, f'정답 이미지가 없음: {gt_dir}'
    idx = sorted(random.Random(seed).sample(range(len(gts)), min(k, len(gts))))
    feat = X.Feat()
    fs = torch.from_numpy(np.stack([feat(to01(load_u8(gts[i], None)), f'new:{name}:{os.path.basename(gts[i])}') for i in idx])).to(dev).float()
    del feat
    torch.cuda.empty_cache()
    return DT.encode_feats(enc, (fs - mu) / sd).float(), [gts[i] for i in idx]


@torch.no_grad()
def correct(net, y, z):
    """y (1,3,H,W) [0,1], z (128) → 보정한 (1,3,H,W). 긴 변 SIDE 에서 보정량을 구해 원래 크기로 올려 더함"""
    H, W = y.shape[-2:]
    sc = min(1.0, SIDE / max(H, W))
    ys = F.interpolate(y, scale_factor=sc, mode='bilinear', antialias=True, align_corners=False) if sc < 1 else y
    if y.is_cuda:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            d = net(ys, z[None]).float() - ys
    else:
        d = net(ys, z[None]).float() - ys
    return (y + F.interpolate(d, size=(H, W), mode='bilinear', align_corners=False)).clamp(0, 1) if sc < 1 else (ys + d).clamp(0, 1)


class Infer:
    def __init__(self, dev='cpu', k=8, threads=8):
        torch.set_num_threads(threads)
        from dataset import pairs as D
        from utils import metrics as BM
        self.BM, self.D = BM, D
        self.dev = dev
        enc, mu, sd = load_encoder(dev)
        self.Z, self.support = {}, {}
        for col in NAMES:
            self.Z[col], self.support[col] = z_from_cache(enc, mu, sd, col, k, dev)
        self.Z0 = torch.zeros(128, device=dev)
        self.net = load_adaptor(dev)
        self._items = None

    def items(self, col):
        if self._items is None:
            self._items = {}
            for it in self.D.eval_items():
                self._items.setdefault(it['col'], []).append(it)
        return sorted(self._items[col], key=lambda it: os.path.basename(it['inp']))

    def key_name(self, it):
        return self.D.item_name(it)

    def gt(self, it):
        return (np.clip(self.BM.load_rgb_float01(it['gt']), 0, 1) * 255 + 0.5).astype(np.uint8)

    def inp(self, it, size):
        im = Image.open(it['inp']).convert('RGB')
        if im.size != (size[1], size[0]):
            im = im.resize((size[1], size[0]), Image.BICUBIC)
        return np.asarray(im)

    @torch.no_grad()
    def run(self, it, m, zs):
        """zs = {이름: 128 벡터} → {'backbone': u8, 이름: u8 ...}"""
        BM = self.BM
        name = os.path.basename(it['inp'])
        gt = BM.load_rgb_float01(it['gt'])
        Hg, Wg = gt.shape[:2]
        p = self.D.pred_path(m, it)
        y = to01(load_u8(p, None), self.dev)
        if y.shape[-2:] != (Hg, Wg):
            y = F.interpolate(y, size=(Hg, Wg), mode='bilinear', antialias=True, align_corners=False).clamp(0, 1)
        outs = {'backbone': np.ascontiguousarray(BM.to_uint8(y))}           # 채점과 같음: 사전학습 출력은 저장 파일 값 그대로(크기만 맞춤)
        for v, z in zs.items():
            outs[v] = BM.bench_roundtrip(BM.to_uint8(correct(self.net, y, z)), name)
        return outs

    def psnr(self, u8, it):
        p, s = self.BM.ssim_psnr(u8, it['gt'])
        return p, s


def main():
    ap = argparse.ArgumentParser(description='사전학습 노출 보정 모델의 출력을 목표 데이터셋의 정답 편향 벡터로 보정')
    ap.add_argument('--input_path', required=True, help='보정할 이미지 또는 폴더 (사전학습 모델의 출력)')
    ap.add_argument('--output_dir', required=True, help='결과 폴더. 입력 파일 이름 그대로 저장')
    ap.add_argument('--gt_dir', help='목표 데이터셋의 정답 이미지 폴더 (GPU 필요)')
    ap.add_argument('--dataset', choices=NAMES, help='학습에 쓴 데이터셋 이름 (특징 캐시 사용)')
    ap.add_argument('--k', type=int, default=8, help='정답 장수 (기본 8)')
    ap.add_argument('--seed', type=int, default=0, help='--gt_dir 에서 K장을 뽑는 시드')
    ap.add_argument('--name', default='custom', help='--gt_dir 특징 추출의 crop 시드에 쓰는 데이터셋 이름')
    ap.add_argument('--weights_path', default=P.ADP_FINAL, help='어댑터 가중치')
    ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    a = ap.parse_args()
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    assert not (a.gt_dir and a.dataset), '--gt_dir 와 --dataset 중 하나만'
    assert not (a.gt_dir and dev != 'cuda'), '--gt_dir 는 SigLIP 2 특징 추출에 GPU 가 필요함'
    if a.gt_dir or a.dataset:
        enc, mu, sd = load_encoder(dev)
        z, support = z_from_dir(enc, mu, sd, a.gt_dir, a.k, a.seed, a.name, dev) if a.gt_dir else z_from_cache(enc, mu, sd, a.dataset, a.k, dev)
        print(f'정답 편향 벡터: 정답 {len(support)}장 ({os.path.basename(support[0])} …)', flush=True)
    else:
        z = torch.zeros(128, device=dev)
        print('정답 편향 벡터: 없음 (0 벡터)', flush=True)
    net = load_adaptor(dev, a.weights_path)
    files = [a.input_path] if os.path.isfile(a.input_path) else sorted(p for p in glob.glob(os.path.join(a.input_path, '*')) if p.lower().endswith(EXTS))
    assert files, f'입력 이미지가 없음: {a.input_path}'
    os.makedirs(a.output_dir, exist_ok=True)
    from utils.metrics import to_uint8
    for p in files:
        o = correct(net, to01(load_u8(p, None), dev), z)
        Image.fromarray(to_uint8(o)).save(os.path.join(a.output_dir, os.path.basename(p)))
    print(f'saved {len(files)}장 → {a.output_dir}')


if __name__ == '__main__':
    main()
