"""PPR10K (CVPR 2021, 인물 사진, 전문 보정가 a·b·c 정답) → Benchmark/NEW1024/PPR10K-{a,b,c} (10-23)
원본(압축 그대로 읽음): Benchmark/PPR10K/{source,target_a,target_b,target_c}.zip — 360p(540x360·360x540), 입력 16bit TIFF, 정답 8bit TIFF, 이름 = <그룹>_<순번>.tif
분할 = 공식 "앞 8,875장 train / 뒤 2,286장 평가" 를 (그룹, 순번) 숫자순으로 → train 그룹 0~1355 (1,356명), 평가 그룹 1356~1680 (325명), 겹침 0 (논문과 일치; 문자열순은 그룹이 섞임)
평가: 인물(그룹)마다 첫 장 1장 = 325장 (같은 인물 사진은 거의 같은 장면 → 중복 제외, 추론·채점 시간) → test/{input,gt}/<이름>.png
특징 벡터용 정답: train 그룹 중 시드 0 무작위 128명 × 첫 장 → train/gt/<이름>.png (전문가 a·b·c 같은 사진)
입력 16bit → 8bit: round(x / 65535 * 255). 사전학습 모델 출력은 PPR10K-a 입력으로 한 번만 만들고 b·c 도 같이 씀 (eval_unseen.py KSHOT_PRED_SET=PPR10K-a)
실행: python dataset/build_ppr10k.py
"""
import os
import random
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from utils import paths as P   # noqa: E402

SRC = os.path.join(P.BENCH, 'PPR10K')
N_TRAIN_GROUPS, N_POOL = 1356, 128


def read(z, name):
    a = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
    a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    if a.dtype == np.uint16:
        a = np.round(a.astype(np.float32) / 65535 * 255).astype(np.uint8)
    return a


def main():
    zs = zipfile.ZipFile(os.path.join(SRC, 'source.zip'))
    names = sorted((n for n in zs.namelist() if n.endswith('.tif')), key=lambda n: tuple(int(v) for v in os.path.basename(n)[:-4].split('_')))
    first = {}
    for n in names:
        g = int(os.path.basename(n).split('_')[0])
        first.setdefault(g, os.path.basename(n)[:-4])
    test = [first[g] for g in sorted(first) if g >= N_TRAIN_GROUPS]
    pool = [first[g] for g in sorted(random.Random(0).sample([g for g in first if g < N_TRAIN_GROUPS], N_POOL))]
    print(f'  그룹 {len(first)} | 평가 {len(test)}장 (그룹 {N_TRAIN_GROUPS}~) | 특징 벡터용 정답 {len(pool)}장')
    inp = {s: read(zs, f'source/{s}.tif') for s in test}
    for ex in 'abc':
        zt = zipfile.ZipFile(os.path.join(SRC, f'target_{ex}.zip'))
        out = os.path.join(P.BENCH, 'NEW1024', f'PPR10K-{ex}')
        for sub in ('test/input', 'test/gt', 'train/gt'):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        for s in test:
            Image.fromarray(inp[s]).save(os.path.join(out, 'test', 'input', f'{s}.png'))
            Image.fromarray(read(zt, f'target_{ex}/{s}.tif')).save(os.path.join(out, 'test', 'gt', f'{s}.png'))
        for s in pool:
            Image.fromarray(read(zt, f'target_{ex}/{s}.tif')).save(os.path.join(out, 'train', 'gt', f'{s}.png'))
        print(f'  PPR10K-{ex}: test {len(test)}쌍, train 정답 {len(pool)}장')


if __name__ == '__main__':
    main()
