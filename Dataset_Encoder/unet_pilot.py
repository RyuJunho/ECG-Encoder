"""어댑터 정의와 학습. 기본값 = 논문 최종 설정

입력 = 동결 사전학습 모델의 출력 한 장(20% 는 train 입력), 조건 = 정답 편향 벡터 z(128), 출력 = 보정한 이미지(잔차, 0 초기화).
학습 데이터 (train split 만): 목록 vblab_request_1005 + _1006 의 train_lists, 사전학습 출력 Benchmark/preds/exp_result/<모델>/{train30,train_rest}/<입력 경로>
  표집 = 데이터셋 균등 → 쌍 → 출처 균등. 긴 변 640 으로 줄인 뒤 256 crop, 좌우 반전
  정답에 합성 톤 변환 T_k 를 적용하고(30% 는 변환 없음) 같은 변환의 벡터를 z 로 줌, 10% 는 z = 0
손실 = L1 + 0.2·(1 − SSIM). AdamW 2e-4 cosine, 150,000 스텝, 배치 12, 시드 1, bf16. train 3% 는 학습에서 빼고 학습 곡선용 검증에만 씀.
사용: python unet_pilot.py train      → runs_unet_pilot<UNET_TAG>/unet_all.pt (이미 있으면 건너뜀)
환경 변수: UNET_TAG 결과 폴더, UNET_ENC 인코더, UNET_STEPS, UNET_VAL_EVERY, UNET_WANDB=1 로그, UNET_STOP 이 스텝에서 멈춤, UNET_RESUME 이어하기 파일
"""
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HU)
import data_pairs as D                                                    # noqa: E402
import de_paths as P                                                      # noqa: E402
import synth_bias as SB                                                   # noqa: E402
from image_io import load_u8                                              # noqa: E402

DEV = 'cuda'
ENC = os.environ.get('UNET_ENC') or P.ENC_FINAL
TAG = os.environ.get('UNET_TAG', P.ADP_FINAL_DIR.removeprefix('runs_unet_pilot'))
RUN = os.path.join(HU, 'runs_unet_pilot' + TAG)
LISTS = [os.path.join(HU, r, 'train_lists') for r in ('vblab_request_1005', 'vblab_request_1006')]
RANK = os.path.join(HU, 'vblab_request_1006', 'train_rank.csv')
STYLES = ['LOLv1', 'LOLv2-Real', 'LOLv2-Syn', 'LSRW-Huawei', 'LSRW-Nikon', 'MSEC', 'LCDP', 'SICE-v2']
CH = (32, 48, 64, 80, 96)                                                    # 단계별 채널 (2.23M)
SIDE, CROP, BS, LR = 640, 256, 12, 2e-4
STEPS = int(os.environ.get('UNET_STEPS', 150000))
P_INPUT, P_ID, P_ZDROP = 0.2, 0.3, 0.1                                       # train 입력을 쓰는 비율, 톤 변환 없음 비율, z = 0 비율
VAL = 0.03                                                                   # 학습 곡선용 검증: 고정 순위 r ≥ 1 − VAL 인 train 이미지 (test 아님)
VAL_EVERY = int(os.environ.get('UNET_VAL_EVERY', 2000))
STOP = int(os.environ.get('UNET_STOP', 0))                                   # 이 스텝에서 멈추고 이어하기 파일 저장 (학습률 일정은 STEPS 그대로)
RESUME = os.environ.get('UNET_RESUME')
WB = None


# ----------------------------------------------------------------------------- 모델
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


# ----------------------------------------------------------------------------- 데이터
def build_pairs():
    """→ (학습 쌍, 검증 쌍) [(데이터셋, [(출처, 경로)…], 정답)]. 출처 = train 입력 + 사전학습 모델 8개의 출력"""
    rank = {r['input']: float(r['r']) for r in csv.DictReader(open(RANK, encoding='utf-8'))}
    tr, va = [], []
    for s in STYLES:
        for line in (ln for d in LISTS for ln in open(os.path.join(d, f'{s}.txt'), encoding='utf-8')):
            if not line.strip():
                continue
            rx = line.strip().split(',')[0]
            x, g = (P.data_path(p) for p in line.strip().split(','))
            srcs = [('input', x)]
            for m in D.TRAIN_BB:
                for sub in ('train30', 'train_rest'):
                    if os.path.exists(q := os.path.join(D.PRED, m, sub, rx)):
                        srcs.append((m, q))
                        break
            if rank[rx] >= 1 - VAL:
                va.append((s, srcs, g, rank[rx]))
            else:
                tr.append((s, srcs, g))
    return tr, va


@torch.no_grad()
def val_curve(net, bank, styles, sel, step, path):
    """검증(학습에서 뺀 train 이미지): 출처(입력·모델 출력)마다 PSNR — 편향 정보 z(그 데이터셋 train GT 묶음) / z=0, 640 전체 이미지"""
    net.eval()
    acc = {}
    for i, (s, srcs, g, _) in enumerate(sel):
        gt = g.to(DEV).float().div(255)[None]
        for m, yu in srcs:
            y = yu.to(DEV).float().div(255)[None]
            kind = 'input' if m == 'input' else ('in' if (m, s) in D.IN else 'out')
            for zn, z in (('z', bank[styles.index(s), i % bank.shape[1]][None]), ('z0', torch.zeros(1, bank.shape[-1], device=DEV))):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o = net(y, z).float()
                o = (o.clamp(0, 1) * 255).round() / 255
                acc.setdefault((kind, zn), []).append(float(-10 * torch.log10(((o - gt) ** 2).mean() + 1e-10)))
            acc.setdefault((kind, 'src'), []).append(float(-10 * torch.log10(((y - gt) ** 2).mean() + 1e-10)))
    net.train()
    row = {f'{k}_{zn}': float(np.mean(v)) for (k, zn), v in acc.items()}
    new = not os.path.exists(path)
    keys = sorted(row)
    with open(path, 'a', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['step'] + keys)
        w.writerow([step] + [f'{row[k]:.4f}' for k in keys])
    print(f"  [val {step}] out 출력 {row.get('out_src', 0):.2f} → z0 {row.get('out_z0', 0):.2f} / z {row.get('out_z', 0):.2f} | "
          f"in {row.get('in_src', 0):.2f} → z {row.get('in_z', 0):.2f} | 입력 {row.get('input_src', 0):.2f} → z {row.get('input_z', 0):.2f}", flush=True)
    if WB is not None:
        WB.log({**{f'val/{k}': v for k, v in row.items()}, 'val/out_bias_gain': row.get('out_z', 0) - row.get('out_z0', 0)}, step=step)


def load(p, side):
    return load_u8(p, side).float().div(255)


class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, pairs, styles, seed):
        self.by = {s: [p for p in pairs if p[0] == s] for s in styles}
        self.styles, self.seed = styles, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            s = rng.choice(self.styles)
            _, srcs, g = rng.choice(self.by[s])
            outs = [p for m, p in srcs if m != 'input']
            # train 입력은 20%, 나머지는 사전학습 모델 출력 (출력이 없는 쌍은 입력 사용)
            src = rng.choice(outs) if outs and rng.random() >= P_INPUT else srcs[0][1]
            gt = load(g, SIDE)
            y = load(src, SIDE)
            if y.shape != gt.shape:
                y = F.interpolate(y[None], size=gt.shape[-2:], mode='bilinear', antialias=True, align_corners=False)[0].clamp(0, 1)
            Hh, Ww = gt.shape[-2:]
            t, l = rng.randint(0, max(0, Hh - CROP)), rng.randint(0, max(0, Ww - CROP))
            y, gt = y[:, t:t + CROP, l:l + CROP], gt[:, t:t + CROP, l:l + CROP]
            if rng.random() < 0.5:
                y, gt = y.flip(-1), gt.flip(-1)
            yield y, gt, self.styles.index(s)


def ssim_t(a, b):
    k = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    k = (k / k.sum())
    w = (k[:, None] * k[None]).expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x, w, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean()


def train():
    if os.path.exists(os.path.join(RUN, 'unet_all.pt')):
        print('이미 있음', RUN)
        return
    torch.manual_seed(1), np.random.seed(1), random.seed(1)
    ck = torch.load(ENC, map_location='cpu', weights_only=False)
    styles, KT, params = STYLES, ck['k_train'], ck['params']
    sbank = torch.stack([torch.stack([ck['syn_bank'][(s, k)] for k in range(KT)]) for s in styles]).to(DEV)   # [데이터셋, KT, 8, 128]
    rbank = torch.stack([ck['z_bank'][s] for s in styles]).to(DEV)        # 변환 없는 정답 편향 벡터 (검증용)
    pairs, val_pairs = build_pairs()
    cnt = {s: (sum(p[0] == s for p in pairs), sum(len(p[1]) - 1 for p in pairs if p[0] == s)) for s in styles}
    print('쌍(입력 수, 사전학습 출력 수): ' + '  '.join(f'{s} {a},{b}' for s, (a, b) in cnt.items()), flush=True)
    vsel = []
    for s in styles:                                                        # 검증 표본: 데이터셋마다 10장, 출처 전부 (uint8 로 메모리에)
        for _, srcs, g, _ in sorted([p for p in val_pairs if p[0] == s], key=lambda p: -p[3])[:10]:
            gu = load_u8(g, SIDE)
            ys = []
            for m, p in srcs:
                yu = load_u8(p, SIDE)
                if yu.shape != gu.shape:
                    yu = (F.interpolate(yu[None].float(), size=gu.shape[-2:], mode='bilinear', antialias=True, align_corners=False)[0].clamp(0, 255)).round().to(torch.uint8)
                ys.append((m, yu))
            vsel.append((s, ys, gu, 0))
    print(f'  검증(학습 제외 train): 전체 {len(val_pairs)}장 중 {len(vsel)}장 × 출처 {sum(len(v[1]) for v in vsel)}개', flush=True)
    os.makedirs(RUN, exist_ok=True)
    vpath = os.path.join(RUN, 'val_curve_all.csv')
    if os.path.exists(vpath) and not RESUME:
        os.replace(vpath, vpath.replace('.csv', f'_old{int(time.time())}.csv'))
    dl = torch.utils.data.DataLoader(Pairs(pairs, styles, 1), batch_size=BS, num_workers=4, persistent_workers=True, prefetch_factor=4)
    net = UNetDeep().to(DEV)
    print(f'  파라미터 {sum(p.numel() for p in net.parameters()):,}', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    global WB
    if os.environ.get('UNET_WANDB') == '1':
        import wandb_util
        WB = wandb_util.init(os.environ.get('UNET_WANDB_PROJECT', 'HVR-adaptor'), 'adaptor' + TAG,
                             dict(steps=STEPS, bs=BS, lr=LR, crop=CROP, side=SIDE, val=VAL, p_input=P_INPUT, ch=CH, enc=ENC,
                                  n_pairs=len(pairs), n_outputs=sum(len(p[1]) - 1 for p in pairs)))
    t0, it, run = time.time(), iter(dl), 0.0
    start = 0
    if RESUME:
        rk = torch.load(RESUME, map_location=DEV, weights_only=False)
        net.load_state_dict(rk['state'])
        opt.load_state_dict(rk['opt'])
        start = int(rk['step'])
        print(f'  이어서 학습: step {start} 부터 ({RESUME})', flush=True)
    if not start:
        val_curve(net, rbank, styles, vsel, 0, vpath)                       # 0 스텝 = 영 초기화라 출력 = 입력
    for step in range(start + 1, STEPS + 1):
        lr = LR * min(1, step / 500) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for gr in opt.param_groups:
            gr['lr'] = lr
        y, g, s = (t.to(DEV, non_blocking=True) for t in next(it))
        ks = torch.where(torch.rand(len(s), device=DEV) < P_ID, torch.zeros(len(s), dtype=torch.long, device=DEV), torch.randint(1, KT, (len(s),), device=DEV))
        z = sbank[s, ks, torch.randint(0, sbank.shape[2], (len(s),), device=DEV)]
        g = SB.apply_batch(g, [params[int(k)] for k in ks.tolist()])
        z = z * (torch.rand(len(s), 1, device=DEV) >= P_ZDROP).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = net(y, z)
        o = o.float()
        loss = (o - g).abs().mean() + 0.2 * (1 - ssim_t(o, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if WB is not None and step % 100 == 0:
            WB.log({'train/loss': run, 'train/lr': lr}, step=step)
        if step % 1000 == 0:
            print(f'  step {step:6d} loss {run:.4f} lr {lr:.2e} ({time.time() - t0:.0f}s)', flush=True)
        if step % VAL_EVERY == 0 or step == STEPS:
            val_curve(net, rbank, styles, vsel, step, vpath)
            if step % 10000 == 0:
                torch.save(dict(state=net.state_dict(), step=step), os.path.join(RUN, f'unet_all_step{step}.pt'))
        if STOP and step == STOP:
            q = os.path.join(RUN, f'resume_all_step{step}.pt')
            torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), step=step), q)
            print(f'  멈춤: step {step} → {q} (이어서 = UNET_RESUME)', flush=True)
            if WB is not None:
                WB.finish()
            return
    q = os.path.join(RUN, 'unet_all.pt')
    torch.save(dict(state=net.state_dict(), ch=CH, styles=styles, enc=ENC, steps=STEPS), q)
    print('saved', q, f'({time.time() - t0:.0f}s)')
    if WB is not None:
        WB.finish()


if __name__ == '__main__':
    if sys.argv[1:2] == ['train']:
        train()
    else:
        sys.exit(__doc__)
