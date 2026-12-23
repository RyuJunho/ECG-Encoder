"""8개 데이터셋 전체 추론과 채점: 사전학습 모델 출력 / 어댑터(0 벡터) / 어댑터(정답 편향 벡터, 정답 K장)

정답 편향 벡터: 목표 데이터셋 train 정답 K장 (고정 순위 r 이 작은 순서, BENCH_KS 기본 8 = 논문)
어댑터: 긴 변 640 에서 보정량을 구해 원본 해상도로 올려 더함
채점: bench_metrics (benchmark_exp 방식) — 어댑터 출력은 uint8 → 입력 파일 형식으로 저장·재로딩(MSEC·LSRW·SICE = JPEG q75) 후 PSNR·SSIM(CPU) + LPIPS(alex, GPU).
      사전학습 모델 출력은 저장된 파일 그대로
환경 변수: BENCH_KS, BENCH_TAG 결과 이름 (기본 _k8), ADP_DIR·ADP_FILE 다른 어댑터, BENCH_WORKERS, BENCH_SMOKE=1 데이터셋마다 2장만
결과: results/csv/bench_full_adaptor<TAG>.csv, bench_full_adaptor_summary<TAG>.csv, 이미지별 runs_zsteer/bench_full_adaptor_raw<TAG>.pt
"""
import concurrent.futures as cf
import csv
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

HU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HU)
import bench_metrics as BM                                                # noqa: E402
import data_pairs as D                                                    # noqa: E402
import de_paths as P                                                      # noqa: E402
from image_io import load_u8, to01                                        # noqa: E402

DEV = 'cuda'
COLS = ['MSEC', 'LCDP', 'LOLv1', 'LOLv2-Real', 'LOLv2-Syn', 'LSRW-Huawei', 'LSRW-Nikon', 'SICE-v2']
KS = tuple(int(k) for k in os.environ.get('BENCH_KS', '8').split(','))
VARS = ['backbone', 'z0'] + [f'z{k}' for k in KS]
_GT = OrderedDict()


def ssim_psnr(pred_u8, gt_path):                                           # 프로세스 풀 작업 (GT 는 작업자마다 최근 몇 장 캐시)
    if gt_path not in _GT:
        _GT[gt_path] = BM.load_rgb_float01(gt_path)
        while len(_GT) > 4:
            _GT.popitem(last=False)
    s, p, status, note = BM.compare_arrays(pred_u8.astype(np.float32) / np.float32(255.0), _GT[gt_path])
    if status != 'ok':
        raise ValueError(note)
    return float(p), float(s)


@torch.no_grad()
def main():
    import dsenc_train as DT
    import syn_encoder as SE
    import unet_pilot as U
    ck = torch.load(os.path.join(SE.OUT, 'none', 'encoder.pt'), map_location=DEV, weights_only=False)
    enc = DT.build_encoder(ck['args']).to(DEV).eval()
    enc.load_state_dict(ck['encoder'])
    mu, sd = ck['mu'].to(DEV), ck['sd'].to(DEV)
    meta, feats, _, _, _ = SE.load_cache()
    Z = {}
    for col in COLS:
        pool = [j for j, m in enumerate(meta) if m['dataset'] == col and m['k'] == 0]        # r 오름차순 (cache 생성 순서)
        Z[col] = {'z0': torch.zeros(128, device=DEV)}
        for k in KS:
            Z[col][f'z{k}'] = DT.encode_feats(enc, (feats[torch.tensor(pool[:k], device=DEV)].float() - mu) / sd).float()
        print(f'  {col}: train 정답 {len(pool)}장', flush=True)
    adp = os.environ.get('ADP_FILE') or os.path.join(HU, os.environ.get('ADP_DIR', P.ADP_FINAL_DIR), 'unet_all.pt')
    st = torch.load(adp, map_location=DEV, weights_only=False)['state']
    net = U.UNetDeep().to(DEV)
    net.load_state_dict(st)
    print(f'  어댑터 {adp}', flush=True)
    net.eval()
    scorer = BM.BenchScorer(DEV, lpips=True)
    BBS = D.TRAIN_BB + D.EVAL_ONLY
    items = sorted(D.eval_items(), key=lambda it: (COLS.index(it['col']), os.path.basename(it['inp'])))
    if os.environ.get('BENCH_SMOKE') == '1':                               # 점검용: 데이터셋마다 2장
        items = [it for c in COLS for it in [x for x in items if x['col'] == c][:2]]
        OUTSFX = '_smoke'
    else:
        OUTSFX = os.environ.get('BENCH_TAG', '_k' + '-'.join(map(str, KS)))
    pool = cf.ProcessPoolExecutor(max_workers=int(os.environ.get('BENCH_WORKERS', 14)))
    futs, res, t0, n_resized = [], {}, time.time(), 0
    for n_i, it in enumerate(items):
        col, name = it['col'], os.path.basename(it['inp'])
        key_name = D.item_name(it)
        gt = scorer.load_gt(it['gt'])
        Hg, Wg = gt['f32'].shape[:2]
        for m in BBS:
            p = D.pred_path(m, it)
            if not p:
                continue
            yu8 = load_u8(p, None)
            y = to01(yu8)
            if y.shape[-2:] != (Hg, Wg):
                y = F.interpolate(y, size=(Hg, Wg), mode='bilinear', antialias=True, align_corners=False).clamp(0, 1)
                n_resized += 1
            yu8 = BM.to_uint8(y)                                           # HWC uint8 (크기가 같으면 저장 파일 값 그대로)
            sc = min(1.0, U.SIDE / max(Hg, Wg))
            ys = F.interpolate(y, scale_factor=sc, mode='bilinear', antialias=True, align_corners=False) if sc < 1 else y
            outs = {'backbone': np.ascontiguousarray(yu8)}
            for v in VARS[1:]:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    d = net(ys, Z[col][v][None]).float() - ys
                o = (y + F.interpolate(d, size=(Hg, Wg), mode='bilinear', align_corners=False)).clamp(0, 1) if sc < 1 else (ys + d).clamp(0, 1)
                outs[v] = BM.bench_roundtrip(BM.to_uint8(o), name)
            for v, u8 in outs.items():
                lp = float(scorer.lp(scorer._lp_tensor(u8.astype(np.float64) / 255.0), gt['lp']).item())
                futs.append(((col, m, v, key_name), lp, pool.submit(ssim_psnr, u8, it['gt'])))
        if len(futs) > 3000:                                                    # 메모리: 완료된 것 회수
            keep = []
            for key, lp, f in futs:
                if f.done():
                    p_, s_ = f.result()
                    res[key] = (p_, s_, lp)
                else:
                    keep.append((key, lp, f))
            futs = keep
        if (n_i + 1) % 200 == 0:
            print(f'  {n_i + 1}/{len(items)} ({time.time() - t0:.0f}s, 대기 {len(futs)})', flush=True)
    for key, lp, f in futs:
        p_, s_ = f.result()
        res[key] = (p_, s_, lp)
    pool.shutdown()
    torch.save(res, os.path.join(HU, 'runs_zsteer', f'bench_full_adaptor_raw{OUTSFX}.pt'))
    print(f'  채점 {len(res)}건, 크기 맞춤(리사이즈) 백본 출력 {n_resized}건, {time.time() - t0:.0f}s', flush=True)
    # ---- 집계
    rows, cells = [], {}
    for (col, m, v, name), val in res.items():
        cells.setdefault((col, m), {}).setdefault(v, []).append(val)
    hdr = ['dataset', 'backbone', 'kind', 'domain', 'n'] + [f'{v}_{k}' for v in VARS for k in ('PSNR', 'SSIM', 'LPIPS')]
    for col in COLS:
        for m in BBS:
            if (col, m) not in cells:
                continue
            c = cells[(col, m)]
            kind = 'train' if m in D.TRAIN_BB else 'eval_only'
            dom = 'in' if (m, col) in D.IN else 'out'
            r = [col, m, kind, dom, len(c['backbone'])]
            for v in VARS:
                a = np.mean(c[v], 0)
                r += [f'{a[0]:.4f}', f'{a[1]:.4f}', f'{a[2]:.4f}']
            rows.append(r)
    with open(os.path.join(HU, 'results', 'csv', 'bench_full_adaptor' + OUTSFX + '.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
    srows = []
    for col in COLS:
        for kind in ('train', 'eval_only'):
            for dom in ('out', 'in'):
                sel = [r for r in rows if r[0] == col and r[2] == kind and r[3] == dom]
                if not sel:
                    continue
                a = np.mean([[float(x) for x in r[5:]] for r in sel], 0)
                srows.append([col, kind, dom, len(sel)] + [f'{x:.4f}' for x in a])
    with open(os.path.join(HU, 'results', 'csv', 'bench_full_adaptor_summary' + OUTSFX + '.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'kind', 'domain', 'n_backbones'] + hdr[5:])
        w.writerows(srows)
    print('\n| 데이터셋 | 백본 구분 | 칸 | 백본 수 | 사전학습 출력 PSNR/SSIM/LPIPS | z=0 | ' + ' | '.join(f'z={k}' for k in KS) + ' |')
    print('|---' * (5 + len(KS) + 1) + '|')
    for r in srows:
        a = [float(x) for x in r[4:]]
        f = lambda i: f'{a[3 * i]:.2f} / {a[3 * i + 1]:.3f} / {a[3 * i + 2]:.3f}'
        print(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | ' + ' | '.join(f(i) for i in range(len(VARS))) + ' |')
    print(f'saved results/csv/bench_full_adaptor{OUTSFX}.csv, bench_full_adaptor_summary{OUTSFX}.csv')


if __name__ == '__main__':
    main()
