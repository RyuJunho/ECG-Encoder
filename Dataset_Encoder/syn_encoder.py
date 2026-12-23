"""ECG 인코더 학습. 그룹 = (데이터셋 d, 톤 변환 k): 같은 장면에 수십 가지 톤 변환이 걸리므로 장면이 아니라 톤·색으로만 그룹을 구분하게 된다.
특징 추출에 형식 무작위화(해상도·JPEG, dsenc_extract.degrade)를 켜 파일 형식 단서도 막는다.

사용:
  python syn_encoder.py cache          → cache/dsenc/_syn_1006/{meta_syn.json, feats_syn.npy, meta_test.json, feats_test.npy, params.json}
      행 = (d, k, 정답 경로): k=0(변환 없음)은 r<0.30 정답 최대 64장, k≥1 은 변환마다 32장씩. test 정답은 변환 없음.
  python syn_encoder.py train <fold>   → runs_dsenc/_syn_1006/<fold>/encoder.pt  (최종 = none. 나머지 fold 는 그 데이터셋을 학습에서 뺌)
      손실 = SigLIP 쌍 손실(같은 그룹 = 양성, 나머지 = 음성) + DINO 프로토타입, EMA 교사. 스텝마다 그룹 48개 × 뷰 2.
      저장: encoder, mu, sd, args, names(학습 데이터셋), held, z4(데이터셋별 train 정답 4장 벡터), z_bank(변환 없음),
            syn_bank {(d,k): [8,128]}, params, k_train
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HU)
import data_pairs as D                                                    # noqa: E402
import de_paths as P                                                      # noqa: E402
import dsenc_extract as X                                                 # noqa: E402
import dsenc_train as DT                                                  # noqa: E402
import synth_bias as SB                                                   # noqa: E402
from dsenc_index import key_of                                            # noqa: E402

dev = 'cuda'
OLD = P.SICEV2_META                                                     # dsenc_index.py 가 만든 정답 목록
NEW = P.SYN_CACHE
OUT = os.path.join(HU, 'runs_dsenc', '_syn_1006')
NAMES = ['MSEC', 'LCDP', 'LOLv1', 'LOLv2-Real', 'LOLv2-Syn', 'LSRW-Huawei', 'LSRW-Nikon', 'SICE-v2']
MERGE = {'LCDP': 'MSEC', 'LOLv2-Real': 'LOLv1'}
FOLDS = {'none': [], 'msec_lcdp': ['MSEC', 'LCDP'], 'lol': ['LOLv1', 'LOLv2-Real'], 'syn': ['LOLv2-Syn'], 'lsrw': ['LSRW-Huawei', 'LSRW-Nikon'], 'sicev2': ['SICE-v2']}
N_ID, N_K, STEPS, LR, G_PER_STEP, NV = 64, 32, 4000, 5e-4, 48, 2


class TCrops(Dataset):
    """GT 한 장 → 크롭 4개 → 변환 T_k → 형식 무작위화(degrade)"""
    def __init__(self, rows, params):
        self.rows, self.params = rows, params

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(P.data_path(r['path']))
        w, h = im.size
        s = X.SHORT / min(w, h)
        tw, th = max(X.SHORT, round(w * s)), max(X.SHORT, round(h * s))
        im.draft('RGB', (tw, th))
        a = np.asarray(im.convert('RGB').resize((tw, th), Image.LANCZOS), np.uint8)
        rng = np.random.default_rng(X.seed_of(f"{r['key']}|{r['k']}"))
        p = self.params[r['k']]
        out = []
        for _ in range(X.N_CROP):
            y0, x0 = rng.integers(0, a.shape[0] - X.CROP + 1), rng.integers(0, a.shape[1] - X.CROP + 1)
            c = a[y0:y0 + X.CROP, x0:x0 + X.CROP]
            c = np.ascontiguousarray(c[:, ::-1]) if rng.random() < 0.5 else c
            if r['k']:
                c = SB.apply_u8(c, p)
            out.append(X.degrade(c, rng))
        return torch.from_numpy(np.ascontiguousarray(np.stack(out)))


@torch.no_grad()
def extract(rows, params, out_path):
    model, hooked = X.load_model()
    feats = np.lib.format.open_memmap(out_path, mode='w+', dtype=np.float16, shape=(len(rows), X.N_CROP, 6144))
    dl = DataLoader(TCrops(rows, params), batch_size=16, num_workers=4, persistent_workers=False)
    i, t0 = 0, time.time()
    for b in dl:
        x = b.cuda().view(-1, X.CROP, X.CROP, 3).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5).half()
        outs = []
        hs = [h.register_forward_hook(lambda mod, inp, out: outs.append(out[0] if isinstance(out, tuple) else out)) for h in hooked]
        try:
            model(pixel_values=x)
        finally:
            for h in hs:
                h.remove()
        f = torch.cat([torch.cat([t.float().mean(1), t.float().std(1)], 1) for t in outs], 1)
        feats[i:i + len(b)] = f.view(len(b), X.N_CROP, -1).half().cpu().numpy()
        i += len(b)
        if (i // 16) % 200 == 0:
            print(f'  {i}/{len(rows)}  {time.time() - t0:.0f}s', flush=True)
    feats.flush()
    del feats, model
    torch.cuda.empty_cache()
    print(f'saved {out_path} ({len(rows)}장, {time.time() - t0:.0f}s)', flush=True)


def cache():
    os.makedirs(NEW, exist_ok=True)
    if os.path.exists(os.path.join(NEW, 'feats_syn.npy')) and os.path.exists(os.path.join(NEW, 'feats_test.npy')):
        print('이미 있음', NEW)
        return
    params = SB.make_bank(0)
    json.dump(params, open(os.path.join(NEW, 'params.json'), 'w'), indent=1)
    meta = json.load(open(os.path.join(OLD, 'meta_train.json'), encoding='utf-8'))
    leak = {key_of(g, False) for n, x, g, r in D.fewshot_pairs()[1]}         # LOLv1 eval15 와 같은 장면
    rows = []
    for n in NAMES:
        pool = [m for m in meta if m['dataset'] == n and m['r'] < 0.30 and m['key'] not in leak]
        pool.sort(key=lambda m: m['r'])
        rows += [dict(dataset=n, k=0, path=m['path'], key=m['key'], r=m['r']) for m in pool[:N_ID]]
        for k in range(1, len(params)):
            rng = np.random.default_rng(1000 * k + NAMES.index(n))
            for j in rng.choice(len(pool), min(N_K, len(pool)), replace=False):
                m = pool[j]
                rows.append(dict(dataset=n, k=int(k), path=m['path'], key=m['key'], r=m['r']))
    json.dump(rows, open(os.path.join(NEW, 'meta_syn.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    mte = [dict(**m, k=0) for m in json.load(open(os.path.join(OLD, 'meta_test.json'), encoding='utf-8'))]
    json.dump(mte, open(os.path.join(NEW, 'meta_test.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'  행: 학습 {len(rows)} (데이터셋 8 × (항등 ≤{N_ID} + 변환 {len(params) - 1} × ≤{N_K})), test GT {len(mte)}', flush=True)
    extract(rows, params, os.path.join(NEW, 'feats_syn.npy'))
    extract(mte, params, os.path.join(NEW, 'feats_test.npy'))


def load_cache():
    meta = json.load(open(os.path.join(NEW, 'meta_syn.json'), encoding='utf-8'))
    feats = torch.from_numpy(np.load(os.path.join(NEW, 'feats_syn.npy'))).to(dev)
    mte = json.load(open(os.path.join(NEW, 'meta_test.json'), encoding='utf-8'))
    fte = torch.from_numpy(np.load(os.path.join(NEW, 'feats_test.npy'))).to(dev)
    params = json.load(open(os.path.join(NEW, 'params.json')))
    return meta, feats, mte, fte, params


def enc_set(enc, feats, ids, mu, sd):
    return DT.encode_feats(enc, (feats[ids].float() - mu) / sd)


def train(fold):
    held = FOLDS[fold]
    seen = [n for n in NAMES if n not in held]
    out = os.path.join(OUT, fold)
    if os.path.exists(os.path.join(out, 'encoder.pt')):
        print('이미 있음', out)
        return
    torch.manual_seed(0), np.random.seed(0)
    meta, feats, mte, fte, params = load_cache()
    KT = SB.K_TRAIN
    groups = {}
    for j, m in enumerate(meta):
        if m['dataset'] in seen and m['k'] < KT:
            groups.setdefault((m['dataset'], m['k']), []).append(j)
    gkeys = sorted(groups)
    gpool = [torch.tensor(groups[g], device=dev) for g in gkeys]
    used = torch.cat(gpool)
    x = feats[used].float().reshape(-1, DT.D_IN)
    mu, sd = x.mean(0), x.std(0) + 1e-4
    del x
    std = lambda t: (t.float() - mu) / sd
    a = dict(arch='tf', depth=2, d=256)
    stu, tea = DT.build_encoder(a).to(dev), DT.build_encoder(a).to(dev)
    tea.load_state_dict(stu.state_dict()), tea.requires_grad_(False)
    hs, ht = DT.ProtoHead().to(dev), DT.ProtoHead().to(dev)
    ht.load_state_dict(hs.state_dict()), ht.requires_grad_(False)
    center = torch.zeros(1, 64, device=dev)
    tp, bias = nn.Parameter(torch.tensor(math.log(10.0), device=dev)), nn.Parameter(torch.tensor(-2.0, device=dev))
    ps = list(stu.parameters()) + list(hs.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in ps if p.ndim >= 2], weight_decay=0.04),
                             dict(params=[p for p in ps if p.ndim < 2] + [tp, bias], weight_decay=0.0)], lr=LR)
    rng = np.random.default_rng(0)
    print(f'[{fold}] 빠진 {held}, 그룹 {len(gkeys)} (데이터셋 {len(seen)} × 변환 {KT}), 행 {len(used)}', flush=True)

    def views(gi, ks, kmax):
        B = len(gi) * NV
        Xv = torch.zeros(B, kmax, DT.D_IN, device=dev)
        Mv = torch.zeros(B, kmax, dtype=torch.bool, device=dev)
        for b in range(B):
            pool = gpool[gi[b // NV]]
            k = min(int(rng.choice(ks)), len(pool))
            sel = pool[torch.randperm(len(pool), device=dev)[:k]]
            Xv[b, :k] = std(feats[sel, torch.randint(0, DT.N_CROP, (k,), device=dev)])
            Mv[b, :k] = True
        return Xv, Mv

    t0 = time.time()
    for step in range(STEPS):
        lr = LR * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for g in opt.param_groups:
            g['lr'] = lr
        gi = rng.choice(len(gkeys), G_PER_STEP, replace=False)
        lab = torch.arange(G_PER_STEP, device=dev).repeat_interleave(NV)
        Xs, Ms = views(gi, (2, 4, 8), 8)
        Xt, Mt = views(gi, (12, 20, 32), 32)
        stu.train()
        zs = stu(Xs, Ms)
        with torch.no_grad():
            zt = tea.eval()(Xt, Mt)
        same = (lab[:, None] == lab[None]).float()
        l_sig = F.softplus(-(same * 2 - 1) * (tp.exp() * zs @ zt.T + bias)).sum(1).mean()
        tau = 0.04 + 0.03 * min(1.0, step / (0.3 * STEPS))
        with torch.no_grad():
            gt = ht(zt)
            qt = F.softmax((gt - center) / tau, -1)
            center = 0.9 * center + 0.1 * gt.mean(0, keepdim=True)
        ce = -(qt[None] * F.log_softmax(hs(zs) / 0.1, -1)[:, None]).sum(-1)
        l_dino = (ce * same).sum() / same.sum()
        loss = l_sig + l_dino
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 3.0)
        opt.step()
        m = 1 - 0.004 * (math.cos(math.pi * step / STEPS) + 1) / 2
        with torch.no_grad():
            for pt_, ps_ in zip(list(tea.parameters()) + list(ht.parameters()), list(stu.parameters()) + list(hs.parameters())):
                pt_.mul_(m).add_(ps_.detach(), alpha=1 - m)
        if (step + 1) % 1000 == 0:
            print(f'  step {step + 1} loss {float(loss):.3f} ({time.time() - t0:.0f}s)', flush=True)
    enc = stu.eval()
    # ---- 저장용 벡터
    with torch.no_grad():
        z4, bank, syn_bank, support = {}, {}, {}, {}
        rows_id = {n: [j for j, m in enumerate(meta) if m['dataset'] == n and m['k'] == 0] for n in NAMES}
        for n in NAMES:
            ids = sorted(rows_id[n], key=lambda j: meta[j]['r'])[:4]
            z4[n] = enc_set(enc, feats, torch.tensor(ids, device=dev), mu, sd).cpu()
            support[n] = [meta[j]['path'] for j in ids]
        for n in seen:
            pool = rows_id[n]
            bank[n] = torch.stack([enc_set(enc, feats, torch.tensor(rng.choice(pool, 4, replace=False), device=dev), mu, sd).cpu() for _ in range(64)])
            for k in range(len(params)):
                pool = [j for j, m in enumerate(meta) if m['dataset'] == n and m['k'] == k]
                syn_bank[(n, k)] = torch.stack([enc_set(enc, feats, torch.tensor(rng.choice(pool, 4, replace=False), device=dev), mu, sd).cpu() for _ in range(8)])
        os.makedirs(out, exist_ok=True)
        torch.save(dict(encoder=enc.state_dict(), mu=mu.cpu(), sd=sd.cpu(), args=a, cfg='syn', names=seen, held=held, z4=z4, z_bank=bank,
                        syn_bank=syn_bank, params=params, k_train=KT, support=support), os.path.join(out, 'encoder.pt'))
        # ---- 진단
        A = torch.stack([z4[n] for n in NAMES]).to(dev)
        print('  z4 코사인: MSEC–LCDP %.3f  LOLv1–LOLv2-Real %.3f  MSEC–SICE-v2 %.3f' % (float(A[0] @ A[1]), float(A[2] @ A[3]), float(A[0] @ A[7])), flush=True)
        trow = {n: [j for j, m in enumerate(mte) if m['dataset'] == n] for n in NAMES}
        acc_s, acc_m, tight = [], [], []
        for n in seen:
            Z = torch.stack([enc_set(enc, fte, torch.tensor(rng.choice(trow[n], 4, replace=False), device=dev), mu, sd) for _ in range(40)])
            pred = [NAMES[i] for i in (Z @ A.T).argmax(1).tolist()]
            acc_s.append(np.mean([p == n for p in pred])), acc_m.append(np.mean([MERGE.get(p, p) == MERGE.get(n, n) for p in pred]))
            tight.append(float((Z @ A[NAMES.index(n)]).mean()))
        print(f'  test GT 식별 (본 데이터셋 {len(seen)}): 엄격 {np.mean(acc_s):.2f} 완화 {np.mean(acc_m):.2f}, test GT ↔ z4 코사인 {np.mean(tight):.3f}', flush=True)
        # 변환 민감도: 같은 d 다른 k vs 같은 k 다른 d
        sk = np.mean([float((syn_bank[(n, k)].mean(0) @ syn_bank[(n, 0)].mean(0))) for n in seen for k in range(1, KT)])
        sd_ = np.mean([float((syn_bank[(n, k)].mean(0) @ syn_bank[(n2, k)].mean(0))) for n in seen for n2 in seen if n < n2 for k in range(0, KT, 8)])
        print(f'  변환 민감도: cos(z(d,k), z(d,항등)) 평균 {sk:.3f}  |  cos(z(d,k), z(d\',k)) 평균 {sd_:.3f}', flush=True)
        for h in held:
            near = sorted(((float(A[NAMES.index(h)] @ A[NAMES.index(s)]), s) for s in seen), reverse=True)[:3]
            print(f'  빠진 {h}: 참조 z 와 가장 가까운 본 데이터셋 ' + ', '.join(f'{s} {c:.2f}' for c, s in near), flush=True)
    print('saved', os.path.join(out, 'encoder.pt'), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'cache':
        cache()
    elif cmd == 'train':
        train(sys.argv[2])
