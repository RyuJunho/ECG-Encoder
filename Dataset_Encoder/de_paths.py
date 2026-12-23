"""Dataset_Encoder 공통 경로 (10-19 HVR-Unet → Dataset_Encoder 이전)
- 스크립트는 Dataset_Encoder 바로 아래에 평평하게 둔다 (HU = 스크립트 폴더, ROOT = 그 부모 = HVR_SSLE)
- LOLv1 원본은 Benchmark/LOLv1 로 옮겼지만, 목록·meta json·encoder.pt·Benchmark/preds 폴더 이름에는
  'HVR-SSLE/dataset/LOLv1/...' 문자열이 '논리 키'로 남아 있다 → 절대 고치지 말고 파일을 열 때만 data_path() 로 변환
- 환경 변수로 덮어쓰기: DE_ROOT, HVR_ROOT, DE_CACHE, DE_LOLV1
"""
import os

DE = os.path.abspath(os.environ.get('DE_ROOT') or os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.environ.get('HVR_ROOT') or os.path.dirname(DE))
BENCH = os.path.join(ROOT, 'Benchmark')
PRED = os.path.join(BENCH, 'preds', 'exp_result')
DSENC_CACHE = os.path.abspath(os.environ.get('DE_CACHE') or os.path.join(DE, 'cache', 'dsenc'))
SYN_CACHE = os.path.join(DSENC_CACHE, '_syn_1006')
SICEV2_META = os.path.join(DSENC_CACHE, '_sicev2_1002')
LOLV1 = os.path.abspath(os.environ.get('DE_LOLV1') or os.path.join(BENCH, 'LOLv1'))   # 폴더 이름은 LOLv1 이어야 함 (eval_MSEC 가 LOLv1/eval15 를 붙임)
ENC_FINAL = os.path.join(DE, 'runs_dsenc', '_syn_1006', 'none', 'encoder.pt')
ADP_FINAL_DIR = 'runs_unet_pilot_syn_none_deep2m_full150k'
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
    for f in (ENC_FINAL, os.path.join(DE, ADP_FINAL_DIR, 'unet_all.pt')):
        if not os.path.exists(f): miss.append(f)
    nl = nmiss = 0
    for req in ('vblab_request_1005', 'vblab_request_1006'):
        d = os.path.join(DE, req, 'train_lists')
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
    verbose and print('de_paths.check OK')
    return True


if __name__ == '__main__':
    check()
