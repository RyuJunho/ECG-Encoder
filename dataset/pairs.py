"""8개 데이터셋의 입력–정답 쌍 (12-22: 여러 실험 스크립트에 흩어져 있던 것을 한 곳으로 모음)

학습 쌍: fewshot_pairs() = train 의 30%(고정 순위 r < 0.30), all_train_pairs() = train 전체. test 정답과 겹치는 장면은 제외.
평가 쌍: eval_items() = 8개 데이터셋 test 전체. 사전학습 모델 출력 위치는 pred_path().
"""
import collections
import glob
import hashlib
import json
import os

import numpy as np
from PIL import Image

from dataset.gt_index import key_of
from utils import paths as P

PRED = P.PRED
EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
IDX = os.path.join(P.GT_INDEX, 'index.json')
META_TEST = os.path.join(P.GT_INDEX, 'meta_test.json')
LOLV2 = os.path.join(P.BENCH, 'LOL-v2')
LCDP = os.path.join(P.BENCH, 'LCDP')
SICEV2 = os.path.join(P.BENCH, 'SICEv2')
MSEC = os.path.join(P.BENCH, 'MSEC')

# 어댑터 학습에 쓰는 사전학습 모델 8개 / 평가에만 쓰는 모델
TRAIN_BB = ['FECNet_LOL', 'FECNet_MSEC', 'FECNet_SICE', 'NeRCo_LOL', 'NeRCo_LSRW', 'Exposure-slot_MSEC_L3', 'Exposure-slot_SICE_L3', 'Exposure-slot_LCDP_L3']
EVAL_ONLY = ['LightenDiffusion', 'Exposure_Correction', 'Retinexformer_LOLv1', 'Diff-Retinex-Plus_LOLv2-syn', 'Zero-DCE_extension']
# 같은 데이터셋 조합 (사전학습 모델이 학습한 데이터셋 = 평가 데이터셋)
IN = {('FECNet_LOL', 'LOLv1'), ('NeRCo_LOL', 'LOLv1'), ('FECNet_LOL', 'LOLv2-Real'), ('NeRCo_LOL', 'LOLv2-Real'),   # LOLv2-Real test 의 86장은 LOLv1 train 과 같은 이미지
      ('FECNet_MSEC', 'MSEC'), ('Exposure-slot_MSEC_L3', 'MSEC'), ('FECNet_SICE', 'SICE-v2'), ('Exposure-slot_SICE_L3', 'SICE-v2'),
      ('Exposure-slot_LCDP_L3', 'LCDP'), ('NeRCo_LSRW', 'LSRW-Huawei'), ('NeRCo_LSRW', 'LSRW-Nikon'),
      ('Retinexformer_LOLv1', 'LOLv1'), ('Retinexformer_LOLv1', 'LOLv2-Real'), ('Diff-Retinex-Plus_LOLv2-syn', 'LOLv2-Syn'),
      ('Exposure_Correction', 'MSEC'), ('Zero-DCE_extension', 'SICE-v2'),
      ('LightenDiffusion', 'LOLv1'), ('LightenDiffusion', 'LSRW-Huawei'), ('LightenDiffusion', 'LSRW-Nikon')}
# 사전학습 모델 test 출력 폴더 이름 (MSEC·SICE-v2 는 노출마다 나뉨 → pred_tag)
TAG = {'LOLv1': 'LOLv1-eval-low', 'LOLv2-Real': 'LOLv2-eval-Real_captured-Low', 'LOLv2-Syn': 'LOLv2-eval-Synthetic-Low',
       'LSRW-Huawei': 'LSRW-Huawei-low', 'LSRW-Nikon': 'LSRW-Nikon-low', 'LCDP': 'LCDP'}


def lsrw_root(split):
    """배포본이 'Eval/Eval/…' 처럼 한 겹 더 들어 있는 경우를 흡수"""
    base = os.path.join(P.BENCH, 'LSRW', split)
    inner = os.path.join(base, split)
    return inner if os.path.isdir(inner) else base


def match_pairs(low_dir, high_dir):
    """파일 이름(확장자 제외)이 같은 입력–정답. LOLv2-Real 의 low<N> ↔ normal<N> 도 맞춤"""
    ls = lambda d: [f for f in os.listdir(d) if f.lower().endswith(EXTS)]
    stem = lambda f: os.path.splitext(f)[0].lower()
    his = {stem(f): os.path.join(high_dir, f) for f in ls(high_dir)}
    core = {s.removeprefix('normal'): p for s, p in his.items()}
    out = []
    for f in sorted(ls(low_dir)):
        q = his.get(stem(f)) or (core.get(stem(f).removeprefix('low')) if stem(f).startswith('low') else None)
        if q:
            out.append((os.path.join(low_dir, f), q))
    return out


# ----------------------------------------------------------------------------- 학습 쌍
def msec_train_pairs():
    """MSEC train: 정답 한 장 → 노출 5단계 입력"""
    d = os.path.join(MSEC, 'train')

    def find(stem):                                                         # 확장자는 .jpg 부터 찾음 (저장된 목록과 같은 표기)
        return next(p for e in ('.jpg', '.JPG', '.jpeg', '.png', '.PNG') if os.path.exists(p := os.path.join(d, 'INPUT_IMAGES', stem + e)))
    return [(find(os.path.splitext(g)[0] + t), os.path.join(d, 'GT_IMAGES', g))
            for g in sorted(os.listdir(os.path.join(d, 'GT_IMAGES'))) if g.lower().endswith(EXTS) for t in ('_N1.5', '_N1', '_0', '_P1', '_P1.5')]


def train_dirs():
    lol, lsrw = os.path.join(P.LOLV1, 'our485'), lsrw_root('Training data')
    v2 = lambda s: (os.path.join(LOLV2, s, 'Train', 'Low'), os.path.join(LOLV2, s, 'Train', 'Normal'))
    return [(('LCDP',), [(os.path.join(LCDP, 'input'), os.path.join(LCDP, 'gt'))]),
            (('LOLv1',), [(os.path.join(lol, 'low'), os.path.join(lol, 'high'))]),
            (('LOLv2-Real',), [v2('Real_captured')]),
            (('LOLv2-Syn',), [v2('Synthetic')]),
            (('LSRW-Huawei', 'LSRW-Nikon'), [(os.path.join(lsrw, c, 'low'), os.path.join(lsrw, c, 'high')) for c in ('Huawei', 'Nikon')])]


def train_pairs(rmax=None, holdout=0.0):
    """→ [(데이터셋, 입력, 정답, r)]. rmax = r 상한(None = 전체, r 이 없으면 None), holdout = 빼 둘 비율(시드 0, 0 이어도 폴더마다 1쌍은 빠짐 — 학습에 쓴 목록과 같게 유지. MSEC·SICE-v2 는 해당 없음)"""
    idx = json.load(open(IDX, encoding='utf-8'))
    kr = {(n, e['key']): e['r'] for n, es in idx['datasets'].items() for e in es}
    bad = {m['key'] for m in json.load(open(META_TEST, encoding='utf-8'))}
    raw = [('MSEC', x, g) for x, g in msec_train_pairs()]
    for names, dirs in train_dirs():
        ps = [(n, x, g) for n, (lo, hi) in zip(names, dirs) for x, g in match_pairs(lo, hi)]
        perm = np.random.RandomState(0).permutation(len(ps))                 # LSRW 는 두 카메라를 합친 뒤 나눔
        n_val = max(1, int(round(len(ps) * holdout)))
        raw += [ps[i] for i in sorted(perm[n_val:])]
    out = []
    for n, x, g in raw:
        k = key_of(g, n in ('MSEC', 'LCDP'))
        r = kr.get((n, k))
        if k in bad or (rmax is not None and (r is None or r >= rmax)):
            continue
        out.append((n, x, g, r))
    for e in idx['datasets']['SICE-v2']:
        if rmax is None or e['r'] < rmax:
            gt = P.data_path(e['path'])
            root, name = os.path.dirname(os.path.dirname(gt)), os.path.basename(gt)
            out += [('SICE-v2', os.path.join(root, sub, name), gt, e['r']) for sub in ('low', 'over')]
    return out


def md5(p):
    return hashlib.md5(np.asarray(Image.open(p).convert('RGB')).tobytes()).hexdigest()


def drop_eval15(pairs):
    """LOLv1·LOLv2-Real 학습 쌍에서 LOLv1 test(eval15)와 같은 장면을 뺌.
    eval15 정답은 채도를 따로 올린 판이라 정답 비교로는 걸리지 않음 → 입력 화소, 그리고 LOLv2-Real 에서 그 입력의 짝 정답으로 비교"""
    v2 = os.path.join(LOLV2, 'Real_captured')
    low = {md5(p): p for sp in ('Train', 'Test') for p in glob.glob(os.path.join(v2, sp, 'Low', '*'))}
    xs, gs = set(), set()
    for n in sorted(os.listdir(os.path.join(P.LOLV1, 'eval15', 'low'))):
        h = md5(os.path.join(P.LOLV1, 'eval15', 'low', n))
        q = low[h]
        xs.add(h)
        gs.add(md5(os.path.join(os.path.dirname(os.path.dirname(q)), 'Normal', os.path.basename(q).replace('low', 'normal'))))
    leak = lambda p: p[0] in ('LOLv1', 'LOLv2-Real') and (md5(p[1]) in xs or md5(p[2]) in gs)
    flag = [leak(p) for p in pairs]
    return [p for p, f in zip(pairs, flag) if not f], [p for p, f in zip(pairs, flag) if f]


def fewshot_pairs():
    """train 의 30% → (학습 쌍, eval15 누수로 뺀 쌍)"""
    return drop_eval15(train_pairs(rmax=0.30, holdout=0.1))


def all_train_pairs():
    """train 전체 → 학습 쌍"""
    return drop_eval15(train_pairs())[0]


def write_list(path, pairs):
    """pairs = [(입력 키, 정답 키)] → 줄마다 "입력,정답" """
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(f'{x},{g}' for x, g in pairs) + '\n')


def by_dataset(pairs):
    """→ {데이터셋: {(입력 키, 정답 키): r}}"""
    d = collections.defaultdict(dict)
    for n, x, g, r in pairs:
        d[n][(P.logical_key(x), P.logical_key(g))] = r
    return d


# ----------------------------------------------------------------------------- 평가 쌍
def eval_items():
    """8개 데이터셋 test 전체 → [dict(col, inp, gt)]. MSEC 정답은 전문가 C"""
    ev = lsrw_root('Eval')
    v2 = lambda s: (os.path.join(LOLV2, s, 'Test', 'Low'), os.path.join(LOLV2, s, 'Test', 'Normal'))
    dirs = [('LOLv1', os.path.join(P.LOLV1, 'eval15', 'low'), os.path.join(P.LOLV1, 'eval15', 'high')),
            ('LOLv2-Real', *v2('Real_captured')), ('LOLv2-Syn', *v2('Synthetic')),
            ('LSRW-Huawei', os.path.join(ev, 'Huawei', 'low'), os.path.join(ev, 'Huawei', 'high')),
            ('LSRW-Nikon', os.path.join(ev, 'Nikon', 'low'), os.path.join(ev, 'Nikon', 'high')),
            ('LCDP', os.path.join(LCDP, 'test-input'), os.path.join(LCDP, 'test-gt')),
            ('SICE-v2', os.path.join(SICEV2, 'test', 'low'), os.path.join(SICEV2, 'test', 'gt')),
            ('SICE-v2', os.path.join(SICEV2, 'test', 'over'), os.path.join(SICEV2, 'test', 'gt'))]
    out = [dict(col=c, inp=x, gt=g) for c, lo, hi in dirs for x, g in match_pairs(lo, hi)]
    root = os.path.join(MSEC, 'testing')
    for x in sorted(glob.glob(os.path.join(root, 'INPUT_IMAGES', '*'))):
        scene = os.path.splitext(os.path.basename(x))[0].rsplit('_', 1)[0]
        out.append(dict(col='MSEC', inp=x, gt=os.path.join(root, 'expert_c_testing_set', scene + '.jpg')))
    return out


def is_over(it):
    return '/over/' in it['inp'].replace(chr(92), '/')


def item_name(it):
    """결과에 쓰는 이름. SICE-v2 는 저노출·과노출 파일 이름이 같아 앞에 폴더를 붙임"""
    name = os.path.basename(it['inp'])
    return ('over/' if is_over(it) else 'low/') + name if it['col'] == 'SICE-v2' else name


def pred_tag(it):
    """test 출력 폴더 이름. MSEC 은 노출 단계별, SICE-v2 는 저·과노출별로 나뉨"""
    if it['col'] == 'MSEC':
        return 'MSEC-' + os.path.splitext(os.path.basename(it['inp']))[0].rsplit('_', 1)[1]
    if it['col'] == 'SICE-v2':
        return 'SICEv2-over' if is_over(it) else 'SICEv2-under'
    return TAG[it['col']]


def pred_path(m, it):
    """사전학습 모델 m 의 test 출력 파일 (없으면 None)"""
    p = os.path.join(PRED, m, pred_tag(it), os.path.basename(it['inp']))
    return p if os.path.exists(p) else None
