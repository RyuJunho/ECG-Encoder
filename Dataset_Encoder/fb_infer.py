"""이미지 한 장 추론 도우미 (CPU 가능, bench_full_adaptor 와 같은 처리)

- 정답 편향 벡터: 데이터셋마다 train 정답 8장 → 최종 ECG 인코더
- 사전학습 모델 출력을 읽어 긴 변 640 에서 어댑터 → 보정량을 원래 크기로 올림, 저장 왕복(JPEG 입력이면 q75)
  from fb_infer import Infer
  inf = Infer('cpu'); it = inf.items('MSEC')[0]
  outs = inf.run(it, 'FECNet_LOL', {'z0': inf.Z0, 'z8': inf.Z['MSEC']})   # {'backbone', 'z0', 'z8'} uint8 H×W×3
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HU)
import de_paths as P                                                      # noqa: E402

ADP = os.path.join(P.DE, P.ADP_FINAL_DIR, 'unet_all.pt')
NAMES = ['LOLv1', 'LOLv2-Real', 'LOLv2-Syn', 'LSRW-Huawei', 'LSRW-Nikon', 'MSEC', 'LCDP', 'SICE-v2']


class Infer:
    def __init__(self, dev='cpu', k=8, threads=8):
        torch.set_num_threads(threads)
        import bench_full_adaptor as BF
        import bench_metrics as BM
        import data_pairs as D
        import dsenc_train as DT
        import syn_encoder as SE
        import unet_pilot as U
        self.BF, self.BM, self.D, self.U = BF, BM, D, U
        self.dev = dev
        ck = torch.load(os.path.join(SE.OUT, 'none', 'encoder.pt'), map_location=dev, weights_only=False)
        enc = DT.build_encoder(ck['args']).to(dev).eval()
        enc.load_state_dict(ck['encoder'])
        mu, sd = ck['mu'].to(dev).float(), ck['sd'].to(dev).float()
        meta = json.load(open(os.path.join(SE.NEW, 'meta_syn.json'), encoding='utf-8'))
        fm = np.load(os.path.join(SE.NEW, 'feats_syn.npy'), mmap_mode='r')
        self.Z, self.support = {}, {}
        with torch.no_grad():
            for col in NAMES:
                pool = [j for j, m in enumerate(meta) if m['dataset'] == col and m['k'] == 0]
                x = torch.from_numpy(np.asarray(fm[pool[:k]])).to(dev).float()
                self.Z[col] = DT.encode_feats(enc, (x - mu) / sd).float()
                self.support[col] = [meta[j]['path'] for j in pool[:k]]
        self.Z0 = torch.zeros(128, device=dev)
        self.net = U.UNetDeep().to(dev)
        self.net.load_state_dict(torch.load(ADP, map_location=dev, weights_only=False)['state'])
        self.net.eval()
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
        from PIL import Image
        im = Image.open(it['inp']).convert('RGB')
        if im.size != (size[1], size[0]):
            im = im.resize((size[1], size[0]), Image.BICUBIC)
        return np.asarray(im)

    @torch.no_grad()
    def run(self, it, m, zs):
        """zs = {이름: 128 벡터} → {'backbone': u8, 이름: u8 ...}"""
        from image_io import load_u8, to01
        BM, U = self.BM, self.U
        name = os.path.basename(it['inp'])
        gt = self.BM.load_rgb_float01(it['gt'])
        Hg, Wg = gt.shape[:2]
        p = self.D.pred_path(m, it)
        y = to01(load_u8(p, None), self.dev)
        if y.shape[-2:] != (Hg, Wg):
            y = F.interpolate(y, size=(Hg, Wg), mode='bilinear', antialias=True, align_corners=False).clamp(0, 1)
        sc = min(1.0, U.SIDE / max(Hg, Wg))
        ys = F.interpolate(y, scale_factor=sc, mode='bilinear', antialias=True, align_corners=False) if sc < 1 else y
        outs = {'backbone': np.ascontiguousarray(BM.to_uint8(y))}           # 채점과 같음: 사전학습 출력은 저장 파일 값 그대로(크기만 맞춤)
        for v, z in zs.items():
            if self.dev == 'cuda':
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    d = self.net(ys, z[None]).float() - ys
            else:
                d = self.net(ys, z[None]).float() - ys
            o = (y + F.interpolate(d, size=(Hg, Wg), mode='bilinear', align_corners=False)).clamp(0, 1) if sc < 1 else (ys + d).clamp(0, 1)
            outs[v] = BM.bench_roundtrip(BM.to_uint8(o), name)
        return outs

    def psnr(self, u8, it):
        p, s = self.BF.ssim_psnr(u8, it['gt'])
        return p, s
