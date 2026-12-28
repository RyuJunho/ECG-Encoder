"""ECG 인코더용 정답 목록

- 데이터셋별 train 정답만 사용, 같은 정답 파일 중복 제거. test 와 같은 이미지(다른 데이터셋 test 포함)는 제외
- 이미지마다 고정 난수 r (md5) → r 이 작은 순서로 일부만 골라 씀
같은 이미지 판정: FiveK 계열(MSEC·LCDP)은 FiveK 번호(aXXXX), 나머지는 32×32 흑백 썸네일 일치
출력 (cache/gt_index): index.json, meta_train.json, meta_test.json. 이미 있으면 건너뜀
"""
import hashlib
import json
import os
import sys
from glob import glob

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from utils import paths as P                                              # noqa: E402

B, LOL1, LSRW = P.BENCH, P.LOLV1, os.path.join(P.BENCH, 'LSRW')
OUT = P.GT_INDEX
EXT = ('.png', '.jpg', '.jpeg', '.bmp')

# 데이터셋: train·test 정답 폴더, FiveK 계열 여부
DATASETS = {
    'MSEC': dict(train=f'{B}/MSEC/train/GT_IMAGES', test=f'{B}/MSEC/testing/expert_c_testing_set', fivek=True),
    'LCDP': dict(train=f'{B}/LCDP/gt', test=f'{B}/LCDP/test-gt', fivek=True),
    'LOLv1': dict(train=f'{LOL1}/our485/high', test=f'{LOL1}/eval15/high', fivek=False),
    'LOLv2-Real': dict(train=f'{B}/LOL-v2/Real_captured/Train/Normal', test=f'{B}/LOL-v2/Real_captured/Test/Normal', fivek=False),
    'LOLv2-Syn': dict(train=f'{B}/LOL-v2/Synthetic/Train/Normal', test=f'{B}/LOL-v2/Synthetic/Test/Normal', fivek=False),
    'LSRW-Huawei': dict(train=f'{LSRW}/Training data/Training data/Huawei/high', test=f'{LSRW}/Eval/Eval/Huawei/high', fivek=False),
    'LSRW-Nikon': dict(train=f'{LSRW}/Training data/Training data/Nikon/high', test=f'{LSRW}/Eval/Eval/Nikon/high', fivek=False),
    'SICE-v2': dict(train=f'{B}/SICEv2/train/gt', test=f'{B}/SICEv2/test/gt', fivek=False),
}


def files(d):
    return sorted(p for p in glob(os.path.join(d, '*')) if p.lower().endswith(EXT))


def key_of(path, fivek):
    if fivek:
        return 'fivek:' + os.path.basename(path)[:5]
    im = Image.open(path)
    im.draft('L', (64, 64))
    th = np.asarray(im.convert('L').resize((32, 32), Image.BOX), np.uint8) // 4
    return 'px:' + hashlib.md5(th.tobytes()).hexdigest()[:16]


def rank(name, key):
    return int(hashlib.md5(f'{name}|{key}'.encode()).hexdigest()[:8], 16) / 16 ** 8


def main():
    if os.path.exists(os.path.join(OUT, 'index.json')):
        print('이미 있음', OUT)
        return
    keys = {}                                                               # (데이터셋, split) → {key: 경로}
    for n, cfg in DATASETS.items():
        for split in ('train', 'test'):
            fs = files(cfg[split])
            d = keys[(n, split)] = {}
            for p in fs:
                d.setdefault(key_of(p, cfg['fivek']), p)
            print(f'{n:12s} {split:5s} 파일 {len(fs):5d}  고유 {len(d):5d}', flush=True)
    test_keys = set().union(*(keys[(n, 'test')] for n in DATASETS))
    datasets = {n: [dict(path=P.logical_key(p), key=k, r=rank(n, k))
                    for k, p in sorted(keys[(n, 'train')].items(), key=lambda kv: kv[1]) if k not in test_keys] for n in DATASETS}
    train = [dict(dataset=n, **e) for n, es in datasets.items() for e in es]
    test = [dict(dataset=n, path=P.logical_key(p), key=k) for n in DATASETS for k, p in keys[(n, 'test')].items()]
    os.makedirs(OUT, exist_ok=True)
    json.dump(train, open(os.path.join(OUT, 'meta_train.json'), 'w', encoding='utf-8'))
    json.dump(test, open(os.path.join(OUT, 'meta_test.json'), 'w', encoding='utf-8'))
    json.dump(dict(datasets=datasets), open(os.path.join(OUT, 'index.json'), 'w', encoding='utf-8'), indent=1)
    print(f'saved {OUT}: train {len(train)}장, test {len(test)}장')


if __name__ == '__main__':
    main()
