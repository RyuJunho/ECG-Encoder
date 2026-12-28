"""공통 경로. 모든 스크립트가 여기서 위치를 가져온다 (python utils/paths.py 로 필수 파일 점검)
- DE = 저장소 폴더, ROOT = Benchmark/ 가 있는 폴더 (기본 = 저장소 폴더, HVR_ROOT 로 변경)
- LOLv1 원본은 Benchmark/LOLv1 로 옮겼지만, 목록·meta json·encoder.pt·Benchmark/preds 폴더 이름에는
  'HVR-SSLE/dataset/LOLv1/...' 문자열이 '논리 키'로 남아 있다 → 절대 고치지 말고 파일을 열 때만 data_path() 로 변환
- 환경 변수로 덮어쓰기: DE_ROOT, HVR_ROOT, DE_CACHE, DE_LOLV1
"""
import os

DE = os.path.abspath(os.environ.get('DE_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(os.environ.get('HVR_ROOT') or DE)
BENCH = os.path.join(ROOT, 'Benchmark')
PRED = os.path.join(BENCH, 'preds', 'exp_result')
CACHE = os.path.abspath(os.environ.get('DE_CACHE') or os.path.join(DE, 'cache'))
SYN_CACHE = os.path.join(CACHE, 'encoder_feats')                     # ECG 인코더용 SigLIP 2 특징 캐시와 목록
GT_INDEX = os.path.join(CACHE, 'gt_index')                           # 데이터셋별 정답 목록 (dataset/gt_index.py)
STAGE = os.path.join(DE, 'cache', 'stage')                           # 사전학습 모델 추론 입력 모음 (dataset/stage_inputs.py)
LOLV1 = os.path.abspath(os.environ.get('DE_LOLV1') or os.path.join(BENCH, 'LOLv1'))   # 폴더 이름은 LOLv1 이어야 함 (eval_MSEC 가 LOLv1/eval15 를 붙임)
CKPT = os.path.join(DE, 'checkpoint')
ENC_DIR = os.path.join(CKPT, 'encoder')                              # <fold>/encoder.pt
ENC_FINAL = os.path.join(ENC_DIR, 'none', 'encoder.pt')              # 최종 ECG 인코더
ADP_FINAL_DIR = 'adaptor'                                            # checkpoint 아래 폴더 이름
ADP_FINAL = os.path.join(CKPT, ADP_FINAL_DIR, 'unet_all.pt')         # 최종 어댑터
LISTS = {k: os.path.join(DE, 'dataset', 'train_lists', k) for k in ('train30', 'train_rest')}   # 어댑터 학습 목록
RANK = os.path.join(DE, 'dataset', 'train_lists', 'train_rank.csv')
CSV = os.path.join(DE, 'results', 'csv')                             # 채점 결과
RAW = os.path.join(DE, 'results', 'raw')                             # 이미지별 채점 원자료
LOLV1_KEY = 'HVR-SSLE/dataset/LOLv1'


def data_path(rel):
    """논리 키(또는 ROOT 기준 상대 경로) → 실제 파일 경로. 파일을 열 때만 쓴다."""
    r = str(rel).replace('\\', '/')
    i = r.find(LOLV1_KEY + '/')
    if i >= 0 and (i == 0 or r[i - 1] == '/'):
        return os.path.join(LOLV1, *r[i + len(LOLV1_KEY) + 1:].split('/'))
    return r if os.path.isabs(r) else os.path.join(ROOT, *r.split('/'))


def logical_key(path):
    """실제 경로 → 논리 키. 목록·인덱스를 다시 만들 때 쓴다 (LOLv1 은 옛 키 유지)."""
    p = os.path.abspath(path)
    if os.path.normcase(p).startswith(os.path.normcase(LOLV1) + os.sep):
        return LOLV1_KEY + '/' + os.path.relpath(p, LOLV1).replace(os.sep, '/')
    return os.path.relpath(p, ROOT).replace(os.sep, '/')


def check(verbose=True):
    """이전 후 필수 파일 점검. 빠진 것이 있으면 AssertionError."""
    import json
    miss = []
    for sub in ('eval15/low', 'eval15/high', 'our485/low', 'our485/high'):
        d = os.path.join(LOLV1, *sub.split('/'))
        n = len(os.listdir(d)) if os.path.isdir(d) else 0
        verbose and print(f'LOLv1/{sub}: {n}')
        if n == 0: miss.append(d)
    for f in ('feats_syn.npy', 'feats_test.npy', 'meta_syn.json', 'meta_test.json', 'params.json'):
        if not os.path.exists(os.path.join(SYN_CACHE, f)): miss.append(os.path.join(SYN_CACHE, f))
    for f in (ENC_FINAL, ADP_FINAL):
        if not os.path.exists(f): miss.append(f)
    nl = nmiss = 0
    for d in LISTS.values():
        for fn in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
            for line in open(os.path.join(d, fn), encoding='utf-8'):
                for p in line.strip().split(',') if line.strip() else []:
                    nl += 1
                    if not os.path.exists(data_path(p)): nmiss += 1; nmiss <= 3 and miss.append(data_path(p))
    verbose and print(f'train_lists paths: {nl}, missing {nmiss}')
    ms = json.load(open(os.path.join(SYN_CACHE, 'meta_syn.json'), encoding='utf-8'))
    rows = ms if isinstance(ms, list) else ms.get('rows', ms.get('meta', []))
    nm = 0
    for r in rows:
        p = r.get('path') if isinstance(r, dict) else None
        if p and not os.path.exists(data_path(p)): nm += 1; nm <= 3 and miss.append(data_path(p))
    verbose and print(f'meta_syn rows: {len(rows)}, missing {nm}')
    assert not miss, f'missing: {miss[:10]}'
    verbose and print('paths.check OK')
    return True


if __name__ == '__main__':
    check()
