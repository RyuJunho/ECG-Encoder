"""benchmark_exp 평가 방식 그대로 채점하는 단일 경로 — 논문 표의 모든 수치(우리·베이스라인)를 여기로만 낸다.

  · SSIM·PSNR : benchmark_exp/metrics_eval/evaluate_full_benchmark.py 의 load_rgb_float01 · compare_arrays 를
                import 해서 그대로 호출한다(복사본 아님). skimage SSIM(gaussian σ1.5, data_range 1, channel_axis −1),
                skimage PSNR(data_range 1), float32 [0,1], 크기가 다르면 채점하지 않음(리사이즈 없음).
  · LPIPS     : benchmark_exp/metrics_eval/evaluate_ssim_psnr.py 의 방식(표준 lpips alex, 로더 load_image_float01
                → torch float → 2x−1). benchmark_exp 의 MSEC 표에는 LPIPS 가 없어 LPIPS 는 우리가 직접 돌린 모델끼리만 비교.
  · 예측 저장 : benchmark_exp 베이스라인 러너(LACT·FECNet·Exposure-slot 의 agent/run_infer.py)와 같은 규약.
                ① 반올림 uint8 (torchvision save_image: mul(255).add(0.5).clamp(0,255).to(uint8) = LACT (x*255+0.5).astype(uint8))
                ② 저장 경로 = out_dir / <입력 파일명> → PIL 이 확장자로 포맷을 정한다.
                   MSEC(.JPG)·LSRW(.jpg) 입력은 JPEG(PIL 기본 q75, 4:2:0)로 재인코딩된 예측이 채점되고, LOL(.png)은 무손실.
                   (2026-09-22 검증: ES-L3 를 이 규약으로 재현하면 benchmark 이미지별 점수와 |ΔPSNR|≤0.0035 dB,
                    |ΔSSIM|≤6e-5 — 남은 차이는 GPU 수치 차. PNG 로 채점하면 +0.03 dB/+0.002 SSIM 어긋난다.)
                bench_roundtrip 은 이 저장→재로딩을 메모리에서 똑같이 한다(파일 경로와 비트 동일, 검증함).
"""
import io
import os
import sys
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark_exp', 'metrics_eval')
if BENCH_DIR not in sys.path:
    sys.path.append(BENCH_DIR)                   # 뒤에 붙여 저장소 모듈을 가리지 않게
from evaluate_full_benchmark import load_rgb_float01, compare_arrays    # noqa: E402  (SSIM·PSNR 원본)
from evaluate_ssim_psnr import load_image_float01                       # noqa: E402  (LPIPS 로더 원본)


_GT = OrderedDict()


def ssim_psnr(pred_u8, gt_path):
    """프로세스 풀 작업: uint8 예측 → (PSNR, SSIM). 정답은 작업자마다 최근 몇 장 캐시"""
    if gt_path not in _GT:
        _GT[gt_path] = load_rgb_float01(gt_path)
        while len(_GT) > 4:
            _GT.popitem(last=False)
    s, p, status, note = compare_arrays(pred_u8.astype(np.float32) / np.float32(255.0), _GT[gt_path])
    if status != 'ok':
        raise ValueError(note)
    return float(p), float(s)


def to_uint8(t):
    """(1,3,H,W)/(3,H,W) [0,1] 텐서 → HWC uint8. torchvision.utils.save_image 와 같은 반올림(러너 저장 방식)."""
    t = t.detach()
    if t.dim() == 4:
        t = t[0]
    return t.float().clamp(0, 1).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()


def save_png(u8, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(u8).save(path)


def bench_roundtrip(u8, input_name):
    """러너가 out_dir/<input_name> 로 저장한 파일을 benchmark 로더가 다시 읽은 uint8 배열.
    PIL 은 확장자로 포맷을 고르고(.jpg/.JPG → JPEG q75), 추가 인자 없이 저장한다(save_image·LACT 러너와 동일)."""
    fmt = Image.registered_extensions().get(os.path.splitext(input_name)[1].lower())
    if fmt is None:
        raise ValueError(f'확장자로 PIL 포맷을 알 수 없음: {input_name}')
    if fmt == 'PNG':
        return u8                                   # 무손실
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format=fmt)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert('RGB'))


class BenchScorer:
    """gt = score_gt(gt_path) 로 한 번 읽고, 변형(항등·상수·정책 …)마다 score(pred_u8, gt) 를 부른다."""

    def __init__(self, device='cuda', lpips=True):
        self.device = device
        self.lp = None
        if lpips:
            import lpips as _lpips
            self.lp = _lpips.LPIPS(net='alex', verbose=False).to(device).eval()   # evaluate_ssim_psnr L354 과 동일

    def load_gt(self, gt_path):
        g = {'f32': load_rgb_float01(gt_path)}
        if self.lp is not None:
            g['lp'] = self._lp_tensor(load_image_float01(gt_path))
        return g

    def _lp_tensor(self, x64):                   # evaluate_ssim_psnr.eval_pair.to_tensor 와 동일
        return (torch.from_numpy(x64).permute(2, 0, 1).unsqueeze(0).float() * 2.0 - 1.0).to(self.device)

    def score_output(self, y, input_name, gt):
        """모델 출력 텐서 → 러너 저장 규약(반올림 uint8 → 입력 파일명 포맷) → benchmark 채점."""
        return self.score(bench_roundtrip(to_uint8(y), input_name), gt)

    @torch.no_grad()
    def score(self, pred_u8, gt):
        """pred_u8 = 벤치마크 로더가 읽을 예측(이미 저장 규약을 거친 uint8)."""
        pred = pred_u8.astype(np.float32) / np.float32(255.0)          # == load_rgb_float01(저장 파일)
        ssim, psnr, status, note = compare_arrays(pred, gt['f32'])
        if status != 'ok':
            raise ValueError(f'benchmark_exp compare_arrays: {note}')
        out = {'psnr': psnr, 'ssim': ssim}
        if self.lp is not None:
            out['lpips'] = float(self.lp(self._lp_tensor(pred_u8.astype(np.float64) / 255.0), gt['lp']).item())
        return out
