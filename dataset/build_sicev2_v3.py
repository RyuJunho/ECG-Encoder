"""SICE-v2 최종판 (10-12): FECNet 공식 해상도 + 공식 입력 프레임 규칙

GT: 밝기순 가운데 프레임 (이전과 같음 — 공식 FECNet 결과를 GT 규칙별로 채점해 논문 수치 0.02 dB 이내 재현으로 확인)
입력:
  test  : 공식 FECNet 결과를 같은 체크포인트로 재현해 장면마다 찾아낸 공식 입력 프레임 (cache/sice/sice_official_inputs.json, 재현 PSNR 중앙값 29.6 dB)
  train : 저노출 = 가장 어두운 프레임, 과노출 = (Part1 이고 프레임 7장 이상) 두 번째로 밝은 프레임, 그 외 가장 밝은 프레임
          (test 에서 찾은 규칙; train 에서 공개 FECNet-SICE 체크포인트 적합도로 확인 — 이전 규칙 대비 저 21.28→21.59, 과 19.93→20.54 dB,
           장면별 최고 프레임 일치 255→345 / 255→299)
크기: test = 공식 결과와 같은 크기, train = 원본 긴 변 <4000 → 1/2, 그 외 1/4 (build_sicev2_official.py 와 같음)
결과: Benchmark/SICEv2/{train,test}/{low,over,gt,gt_label}/<장면>.JPG, manifest.csv (under_frame·over_frame 갱신)
이전 판: Benchmark/SICEv2_oldrule_1012 (공식 해상도·이전 입력 규칙), Benchmark/SICEv2_900_1012 (긴 변 900·이전 규칙)
"""
import csv
import io
import json
import os
import re
import sys
import zipfile

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from utils import paths as P                                              # noqa: E402

ROOT = P.ROOT
RAW = os.path.join(ROOT, 'Benchmark', 'SICE_raw')
PREV = os.path.join(ROOT, 'Benchmark', 'SICEv2_oldrule_1012')
OUT = os.path.join(ROOT, 'Benchmark', 'SICEv2')
OFFICIAL = os.path.expanduser(r'~\Downloads\FECNet_SICE.zip')
OFF_IN = os.path.join(P.CACHE, 'sice', 'sice_official_inputs.json')
num = lambda f: int(re.match(r'(\d+)', f).group(1))


def main():
    z = zipfile.ZipFile(OFFICIAL)
    off_size = {int(os.path.splitext(os.path.basename(n))[0]): Image.open(io.BytesIO(z.read(n))).size for n in z.namelist() if n.startswith('low/') and n.endswith('.jpg')}
    off_in = {int(k): (v[0][0], v[1][0]) for k, v in json.load(open(OFF_IN)).items()}
    man = list(csv.DictReader(open(os.path.join(PREV, 'manifest.csv'), encoding='utf-8')))
    for sp in ('train', 'test'):
        for sub in ('low', 'over', 'gt', 'gt_label'):
            os.makedirs(os.path.join(OUT, sp, sub), exist_ok=True)
    changed = {'train': [0, 0], 'test': [0, 0]}
    for i, r in enumerate(man):
        sp, n, part, k = r['split'], int(r['scene_id']), r['part'], int(r['local_id'])
        sd, ld = os.path.join(RAW, part, str(k)), os.path.join(RAW, part, 'Label')
        files = {num(f): f for f in os.listdir(sd) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
        br = [(int(a), int(b)) for a, b in re.findall(r'(\d+):(\d+)', r['frame_brightness'])]
        rank = [f for f, _ in sorted(br, key=lambda t: t[1])]
        if sp == 'test':
            lo, ov = off_in[n]
        else:
            lo, ov = rank[0], (rank[-2] if (n <= 360 and len(rank) >= 7) else rank[-1])
        changed[sp][0] += files[lo] != r['under_frame']
        changed[sp][1] += files[ov] != r['over_frame']
        r['under_frame'], r['over_frame'] = files[lo], files[ov]
        r['input_equals_gt'] = int(files[lo] == r['gt_mid_frame'] or files[ov] == r['gt_mid_frame'])
        w, h = Image.open(os.path.join(sd, r['gt_mid_frame'])).size
        f = 2 if max(w, h) < 4000 else 4
        size = off_size[n] if sp == 'test' else (round(w / f), round(h / f))
        lab = next(os.path.join(ld, x) for x in os.listdir(ld) if num(x) == k)
        for src, sub in ((os.path.join(sd, files[lo]), 'low'), (os.path.join(sd, files[ov]), 'over'),
                         (os.path.join(sd, r['gt_mid_frame']), 'gt'), (lab, 'gt_label')):
            dst = os.path.join(OUT, sp, sub, f'{n}.JPG')
            if not os.path.exists(dst):
                with Image.open(src) as im:
                    im.convert('RGB').resize(size, Image.LANCZOS).save(dst, quality=95)
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(man)}', flush=True)
    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(man[0].keys()))
        wr.writeheader()
        wr.writerows(man)
    print(f"  완료: 입력 프레임이 바뀐 장면 — train 저노출 {changed['train'][0]}/512 · 과노출 {changed['train'][1]}/512, test 저노출 {changed['test'][0]}/30 · 과노출 {changed['test'][1]}/30")


if __name__ == '__main__':
    main()
