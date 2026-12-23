"""외부 데이터셋(SID, PPR10K) 추론과 채점 — 재학습 없이 최종 인코더·어댑터를 그대로 적용 (논문 표 6)

정답 편향 벡터: 목표 데이터셋 train 정답 K장을 무작위로 R번 뽑음(시드 0..R-1) → 결과는 R번 평균. 기본 K = 8, R = 3 (논문)
사전학습 모델: 어댑터 학습에 안 쓴 5개. 출력 = Benchmark/preds/exp_result/<모델>/<데이터셋> (queues/q_sid.sh, q_ppr10k.sh)
환경 변수: KSHOT_SET 데이터셋(NEW1024/<이름>), KSHOT_PRED_SET 출력 폴더(PPR10K-b·c 는 PPR10K-a), KSHOT_KS, KSHOT_R, KSHOT_ADP 다른 어댑터, KSHOT_TAG 결과 이름,
          KSHOT_SMOKE=1 3장만
결과: results/csv/sid_kshot<TAG>.csv (모델·추출별), sid_kshot_summary<TAG>.csv (모델 평균), runs_zsteer/sid_kshot_raw<TAG>.pt (이미지별)
"""
import concurrent.futures as cf
import csv
import glob
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HU)
import bench_metrics as BM                                                # noqa: E402
import de_paths as P                                                      # noqa: E402
from bench_full_adaptor import ssim_psnr                                  # noqa: E402
from data_pairs import PRED                                               # noqa: E402
from image_io import load_u8, to01                                        # noqa: E402

DEV = 'cuda'
ADP = os.environ.get('KSHOT_ADP') or os.path.join(P.DE, P.ADP_FINAL_DIR, 'unet_all.pt')
NW = os.path.join(P.BENCH, 'NEW1024')
MODELS = ['Retinexformer_LOLv1', 'Diff-Retinex-Plus_LOLv2-syn', 'Zero-DCE_extension', 'Exposure_Correction', 'LightenDiffusion']
R = int(os.environ.get('KSHOT_R', 3))
KS = tuple(int(k) for k in os.environ.get('KSHOT_KS', '8').split(','))
SET = os.environ.get('KSHOT_SET', 'SID')
TAG = os.environ.get('KSHOT_TAG', f'_{SET}_k' + '-'.join(map(str, KS)))
PRED_SET = os.environ.get('KSHOT_PRED_SET', SET)
GTDIR = 'gt_all' if SET == 'SID' else 'gt'                                   # train 정답 폴더 (SID 는 gt_all = 161장)


def items():
    return [dict(inp=x, gt=os.path.join(NW, SET, 'test', 'gt', os.path.basename(x))) for x in sorted(glob.glob(os.path.join(NW, SET, 'test', 'input', '*.png')))]


@torch.no_grad()
def run():
    import dsenc_train as DT
    import dsenc_extract as X
    import syn_encoder as SE
    import unet_pilot as U
    ck = torch.load(os.path.join(SE.OUT, 'none', 'encoder.pt'), map_location=DEV, weights_only=False)
    enc = DT.build_encoder(ck['args']).to(DEV).eval()
    enc.load_state_dict(ck['encoder'])
    mu, sd = ck['mu'].to(DEV), ck['sd'].to(DEV)
    feat = X.Feat()
    gts = sorted(glob.glob(os.path.join(NW, SET, 'train', GTDIR, '*.png')))
    print(f'  {SET} train GT {len(gts)}장', flush=True)
    fs = torch.from_numpy(np.stack([feat(to01(load_u8(g, None)), f'new:{SET}:{os.path.basename(g)}') for g in gts])).to(DEV).float()
    Z = {('z0', 0): torch.zeros(128, device=DEV)}
    draws = {}
    for k in KS:
        for r in range(1 if k >= len(gts) else R):
            idx = sorted(random.Random(r).sample(range(len(gts)), min(k, len(gts))))
            Z[(f'z{k}', r)] = DT.encode_feats(enc, (fs[idx] - mu) / sd).float()
            draws[(k, r)] = [os.path.basename(gts[i]) for i in idx]
    del feat
    torch.cuda.empty_cache()
    st = torch.load(ADP, map_location=DEV, weights_only=False)['state']
    net = U.UNetDeep().to(DEV)
    net.load_state_dict(st)
    net.eval()
    print(f'  어댑터 {ADP} | z 변형 {len(Z)}개', flush=True)
    scorer = BM.BenchScorer(DEV, lpips=True)
    its = items()
    if os.environ.get('KSHOT_SMOKE') == '1':
        its = its[:3]
    ex = cf.ProcessPoolExecutor(max_workers=int(os.environ.get('BENCH_WORKERS', 8)))
    futs, res, t0 = [], {}, time.time()

    def drain(limit):
        while len(futs) > limit:
            key, lp, f = futs.pop(0)
            p_, s_ = f.result()
            res[key] = (p_, s_, lp)

    for n_i, it in enumerate(its):
        name = os.path.basename(it['inp'])
        gt = scorer.load_gt(it['gt'])
        Hg, Wg = gt['f32'].shape[:2]
        for m, p in [('input', it['inp'])] + [(m, os.path.join(PRED, m, PRED_SET, name)) for m in MODELS]:
            if not os.path.exists(p):
                continue
            y = to01(load_u8(p, None))
            if y.shape[-2:] != (Hg, Wg):
                y = F.interpolate(y, size=(Hg, Wg), mode='bilinear', antialias=True, align_corners=False).clamp(0, 1)
            yu8 = np.ascontiguousarray(BM.to_uint8(y))
            outs = {('input', 0): yu8} if m == 'input' else {('backbone', 0): yu8}
            if m != 'input':
                sc = min(1.0, U.SIDE / max(Hg, Wg))
                ys = F.interpolate(y, scale_factor=sc, mode='bilinear', antialias=True, align_corners=False) if sc < 1 else y
                for v, z in Z.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        d = net(ys, z[None]).float() - ys
                    o = (y + F.interpolate(d, size=(Hg, Wg), mode='bilinear', align_corners=False)).clamp(0, 1) if sc < 1 else (ys + d).clamp(0, 1)
                    outs[v] = BM.bench_roundtrip(BM.to_uint8(o), name)
            for v, u8 in outs.items():
                lp = float(scorer.lp(scorer._lp_tensor(u8.astype(np.float64) / 255.0), gt['lp']).item())
                futs.append(((m, v[0], v[1], name), lp, ex.submit(ssim_psnr, u8, it['gt'])))
        drain(800)
        if (n_i + 1) % 50 == 0:
            print(f'  {n_i + 1}/{len(its)} ({time.time() - t0:.0f}s)', flush=True)
    drain(0)
    ex.shutdown()
    torch.save(dict(res=res, draws=draws, adp=ADP), os.path.join(HU, 'runs_zsteer', f'sid_kshot_raw{TAG}.pt'))
    print(f'  채점 {len(res)}건, {time.time() - t0:.0f}s', flush=True)
    return res


def report(res):
    inp = np.mean([v for (m, *_), v in res.items() if m == 'input'], 0)
    cell = {}
    for (m, v, r, n), val in res.items():
        if m != 'input':
            cell.setdefault((m, v, r), []).append(val)
    cell = {k: np.mean(v, 0) for k, v in cell.items()}
    models = sorted({k[0] for k in cell})
    rows = [[m, v, r] + [f'{x:.4f}' for x in val] for (m, v, r), val in sorted(cell.items())]
    with open(os.path.join(HU, 'results', 'csv', f'sid_kshot{TAG}.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'variant', 'draw', 'PSNR', 'SSIM', 'LPIPS'])
        w.writerows(rows)
    order = ['backbone', 'z0'] + [f'z{k}' for k in KS]
    summ = {}
    for v in order:                                                         # 추출마다 모델 평균 → 추출 사이 평균 ± 표준편차
        per_draw = [np.mean([cell[(m, v, r)] for m in models], 0) for r in sorted({k[2] for k in cell if k[1] == v})]
        summ[v] = (np.mean(per_draw, 0), np.std(per_draw, 0), len(per_draw))
    with open(os.path.join(HU, 'results', 'csv', f'sid_kshot_summary{TAG}.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow([f'{SET} - 사전학습 모델 {len(models)}개 평균, 편향 정보 = {SET} train GT K장 무작위 {R}회(전체 장수는 1회), 입력 = {inp[0]:.2f}/{inp[1]:.3f}/{inp[2]:.3f}'])
        w.writerow(['variant', 'K', 'n_draws', 'PSNR', 'PSNR_std', 'SSIM', 'SSIM_std', 'LPIPS', 'LPIPS_std', 'PSNR - z0'])
        for v in order:
            m_, s_, n_ = summ[v]
            w.writerow([v, v[1:] if v.startswith('z') else '', n_, f'{m_[0]:.2f}', f'{s_[0]:.2f}', f'{m_[1]:.3f}', f'{s_[1]:.3f}', f'{m_[2]:.3f}', f'{s_[2]:.3f}',
                        f"{m_[0] - summ['z0'][0][0]:+.2f}"])
    print(f'입력 {inp[0]:.2f}/{inp[1]:.3f}/{inp[2]:.3f}')
    print('| 변형 | PSNR (± 추출 간 표준편차) | SSIM | LPIPS | z0 대비 |')
    for v in order:
        m_, s_, n_ = summ[v]
        print(f"| {v} | {m_[0]:.2f} ± {s_[0]:.2f} | {m_[1]:.3f} | {m_[2]:.3f} | {m_[0] - summ['z0'][0][0]:+.2f} |")
    print(f'saved results/csv/sid_kshot{TAG}.csv, sid_kshot_summary{TAG}.csv')


if __name__ == '__main__':
    if 'report' in sys.argv:
        report(torch.load(os.path.join(HU, 'runs_zsteer', f'sid_kshot_raw{TAG}.pt'), weights_only=False)['res'])
    else:
        report(run())
