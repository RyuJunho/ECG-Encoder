"""SICE 원본(Cai et al. 2018, Part1 360 + Part2 229 장면)에서 노출 보정 관례 분할 SICE-v2 를 구성·검증.
프로토콜 = ENC(Huang et al., CVPR 2022)가 정하고 FECNet·CIT·ECMamba·Exposure-slot 이 따르는 설정(논문: "2번째·뒤에서 2번째 노출 = 입력, 중간 노출 = GT"),
  train 1,000 쌍 + val 24 쌍 (= 512 장면) / test 60 쌍 (= 30 장면).
  프레임 규칙(09-30 실측으로 확정): 파일 번호가 노출 순서와 다른 장면이 있어(test 30 중 7) 프레임을 **평균 밝기 순으로 정렬**한 뒤
    GT = 중앙값 노출(0-based N//2), under = 중앙 −3 단계, over = 중앙 +3 단계(범위 밖이면 양 끝) — 7장이면 1·7번째, 9장이면 2·8번째.
    근거: 공개 FECNet-SICE 체크포인트가 자기 학습 장면에서 (1→중앙) 22.6 dB·(7→중앙) 21.5 dB 로 맞고 (2→중앙) 은 19.1 dB 로 어긋남(7장 장면);
    9장 장면은 (2→5)·(8→5) 가 최적. 이 규칙으로 test 30 장면에서 FECNet-SICE under 20.5/.680 · over 19.7/.723 (논문 22.0/.674 · 19.9/.696),
    파일 번호 2번째/뒤에서 2번째 규칙은 17.4/17.5 dB 였음. 퇴화 쌍(입력 = GT) 없음.
  장면 목록 = benchmark_exp/Exposure-slot/Dataset_txt/SICEV2_{Train,Test}.txt (FECNet groups_*_mixSICEV2.txt 와 같은 장면).
  → SICE 로 학습된 공개 변형(FECNet-SICE, Exposure-slot-SICE)이 테스트 장면을 학습에 쓰지 않았음이 보장됨.
장면 번호: 1–360 = Dataset_Part1/<n>, 362–590 = Dataset_Part2/<n−361> (361 결번).
  근거: 이 대응에서 목록에 없는 Part2 장면 = 5·6 프레임 장면 17개 전부 + 9 프레임 1개(오프셋 360 이면 패턴 없음, 590 폴더 없음).
부 GT: 공식 Label(다중 노출 합성 기준영상)도 gt_label/ 에 저장(SICE_Grad/Mix 의 GT 와 같은 종류).
해상도: 긴 변 900(= SICE_Grad/Mix 900×600), LANCZOS, JPEG q95.
출력: Benchmark/SICEv2/{train,test}/{low,over,gt,gt_label}/<장면id>.JPG + Benchmark/SICEv2/manifest.csv + 콘솔 검증 요약."""
import os, sys, csv, re, collections, statistics as st
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from utils import paths as P
from PIL import Image
ROOT = P.ROOT; RAW = os.path.join(ROOT, 'Benchmark', 'SICE_raw'); OUT = os.path.join(ROOT, 'Benchmark', 'SICEv2')
LST = os.path.join(P.DE, 'benchmark_exp', 'Exposure-slot', 'Dataset_txt')
SUBS = ('low', 'over', 'gt', 'gt_label')
def ids(fn):
    return sorted({int(r['filename'].split('.')[0]) for r in csv.DictReader(open(os.path.join(LST, fn), encoding='utf-8'))})
split = {'train': ids('SICEV2_Train.txt'), 'test': ids('SICEV2_Test.txt')}
num = lambda f: int(re.match(r'(\d+)', f).group(1))
def scene(n):
    part, k = ('Dataset_Part1', n) if n <= 360 else ('Dataset_Part2', n - 361)
    return part, k, os.path.join(RAW, part, str(k)), os.path.join(RAW, part, 'Label')
# ── 원본 검증 ──
for part, ns in (('Dataset_Part1', 360), ('Dataset_Part2', 229)):
    d = os.path.join(RAW, part); scenes = [x for x in os.listdir(d) if x.isdigit()]
    per = [len([f for f in os.listdir(os.path.join(d, s)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) for s in scenes]
    labels = os.listdir(os.path.join(d, 'Label')) if os.path.isdir(os.path.join(d, 'Label')) else []
    print(f'{part}: 장면 {len(scenes)} (기대 {ns}) | 노출 영상 {sum(per)} (장면당 {min(per)}–{max(per)}, 평균 {st.mean(per):.1f}) | Label {len(labels)}')
print(f"SICE-v2 목록: train {len(split['train'])} / test {len(split['test'])} 장면, id 범위 {min(split['train'] + split['test'])}–{max(split['train'] + split['test'])}, 겹침 {len(set(split['train']) & set(split['test']))}")
def save(src, dst):
    with Image.open(src) as im:
        im = im.convert('RGB'); w, h = im.size; s = 900 / max(w, h)
        im.resize((round(w * s), round(h * s)), Image.LANCZOS).save(dst, quality=95)
def brightness(p):
    """평균 밝기(1/8 축소 디코딩) — 노출 순서 복원용."""
    with Image.open(p) as im:
        im.draft('L', (im.size[0] // 8, im.size[1] // 8)); return float(np.asarray(im.convert('L'), np.float32).mean())
rows, miss, nfr = [], [], collections.defaultdict(collections.Counter)
for sp, lst in split.items():
    for sub in SUBS: os.makedirs(os.path.join(OUT, sp, sub), exist_ok=True)
    for n in lst:
        part, k, sd, ld = scene(n)
        if not os.path.isdir(sd): miss.append(n); continue
        frames = sorted([f for f in os.listdir(sd) if f.lower().endswith(('.jpg', '.jpeg', '.png'))], key=num)
        lab = next((os.path.join(ld, f) for f in os.listdir(ld) if num(f) == k), None)
        if len(frames) < 3 or lab is None: miss.append(n); continue
        br = {f: brightness(os.path.join(sd, f)) for f in frames}
        rank = sorted(frames, key=br.get); N = len(rank); m = N // 2
        lo, ov, md = rank[max(m - 3, 0)], rank[min(m + 3, N - 1)], rank[m]
        for src, sub in ((os.path.join(sd, lo), 'low'), (os.path.join(sd, ov), 'over'), (os.path.join(sd, md), 'gt'), (lab, 'gt_label')):
            dst = os.path.join(OUT, sp, sub, f'{n}.JPG')
            if not os.path.exists(dst): save(src, dst)
        nfr[sp][N] += 1
        mono = all(br[a] <= br[b] for a, b in zip(frames, frames[1:]))
        rows.append([sp, n, part, k, N, lo, ov, md, os.path.basename(lab), int(lo == md or ov == md), int(mono), ' '.join(f'{num(f)}:{br[f]:.0f}' for f in frames)])
with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(['split', 'scene_id', 'part', 'local_id', 'n_frames', 'under_frame', 'over_frame', 'gt_mid_frame', 'label', 'input_equals_gt', 'file_order_monotonic', 'frame_brightness'])
    w.writerows(rows)
for sp in split:
    c = {sub: len(os.listdir(os.path.join(OUT, sp, sub))) for sub in SUBS}
    print(f'SICEv2/{sp}: {c}  (입력 = low+over = {c["low"] + c["over"]}장) | 장면당 프레임 수 {dict(sorted(nfr[sp].items()))}')
print('누락 장면:', miss[:20], len(miss))
print('입력 = GT(프레임 3장 장면, 프로토콜상 퇴화):', [(r[0], r[1]) for r in rows if r[-1]])
