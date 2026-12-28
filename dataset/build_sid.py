"""SID (Sony, CVPR 2018) sRGB 평가 세트 구성 (10-11): zip 에서 필요한 RAW 만 직접 읽어 변환 (디스크 여유 < 압축 해제 크기 72.5 GB)

원본: Benchmark/Sony2025.zip (Sony/{short,long}/*.ARW + Sony_{train,val,test}_list.txt)
변환 (SNR-Aware·Retinexformer 의 SID sRGB 관례):
  입력(short) = rawpy 기본 ISP (postprocess 기본값, 8비트)
  GT(long)    = SID 공식 GT 스크립트 설정 (use_camera_wb=True, no_auto_bright=True, output_bps=16 → 8비트)
  둘 다 half_size=True 로 현상 후 긴 변 1024 로 줄임(LANCZOS), PNG.
결과: Benchmark/NEW1024/SID/test/input/<short 이름>.png (598장), test/gt/<short 이름>.png (그 장면 long GT 복사, 이름 일치),
      train/gt/<long 이름>.png (train long 161장 중 시드 0 무작위 64장 — z 용)
점검: 모든 파일 현상 성공 여부, 장수, test/train 장면 겹침, 평균 밝기
"""
import io
import json
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from utils import paths as P                                              # noqa: E402

sys.path.insert(0, os.path.join(P.DE, 'third_party', 'rawpy'))
import rawpy                                                              # noqa: E402

ZIP = os.path.join(P.BENCH, 'Sony2025.zip')
OUT = os.path.join(P.BENCH, 'NEW1024', 'SID')
LONG = 1024


def develop(z, name, gt):
    r = rawpy.imread(io.BytesIO(z.read(name)))
    if gt:
        a = r.postprocess(use_camera_wb=True, half_size=True, no_auto_bright=True, output_bps=16)
        a = (a.astype(np.float32) / 65535 * 255 + 0.5).clip(0, 255).astype(np.uint8)
    else:
        a = r.postprocess(half_size=True)
    im = Image.fromarray(a)
    s = LONG / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im


def main():
    z = zipfile.ZipFile(ZIP)
    lst = {k: [l.split()[:2] for l in z.read(f'Sony_{k}_list.txt').decode().strip().splitlines()] for k in ('train', 'test')}
    strip = lambda p: p[2:] if p.startswith('./') else p
    for d in ('test/input', 'test/gt', 'train/gt'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = dict(fail=[], n={})
    gts = {}
    for i, (s, l) in enumerate(lst['test']):
        s, l = strip(s), strip(l)
        stem = os.path.splitext(os.path.basename(s))[0]
        try:
            pi = os.path.join(OUT, 'test', 'input', stem + '.png')
            if not os.path.exists(pi):
                develop(z, s, False).save(pi)
            if l not in gts:
                gts[l] = develop(z, l, True)
            pg = os.path.join(OUT, 'test', 'gt', stem + '.png')
            if not os.path.exists(pg):
                gts[l].save(pg)
        except Exception as e:                                             # noqa: BLE001
            log['fail'].append((s, l, repr(e)))
        if (i + 1) % 100 == 0:
            print(f'  test {i + 1}/{len(lst["test"])}', flush=True)
    tr_long = sorted({strip(l) for _, l in lst['train']})
    pick = sorted(random.Random(0).sample(tr_long, 64))
    for l in pick:
        try:
            p = os.path.join(OUT, 'train', 'gt', os.path.splitext(os.path.basename(l))[0] + '.png')
            if not os.path.exists(p):
                develop(z, l, True).save(p)
        except Exception as e:                                             # noqa: BLE001
            log['fail'].append(('train', l, repr(e)))
    sc = lambda ps: {os.path.basename(p).split('_')[0] for p in ps}
    log['n'] = dict(test_pairs=len(lst['test']), test_long=len({strip(l) for _, l in lst['test']}), train_long=len(tr_long), train_gt_saved=len(pick),
                    scene_overlap_train_test=len(sc([l for _, l in lst['train']]) & sc([l for _, l in lst['test']])))
    json.dump(dict(log, train_gt=pick), open(os.path.join(OUT, 'build_log.json'), 'w'), indent=1)
    print('  실패:', len(log['fail']), log['fail'][:3])
    print('  ', log['n'])


if __name__ == '__main__':
    main()
