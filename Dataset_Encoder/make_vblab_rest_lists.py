"""어댑터 2차 학습 목록: train 의 나머지 (1차 목록을 뺀 것 → 합치면 train 100%)

출력: vblab_request_1006/train_lists/<데이터셋>.txt — 줄마다 "입력 경로,정답 경로" (HVR_SSLE 기준 논리 키)
      vblab_request_1006/train_rank.csv — 데이터셋, 입력, 정답, 고정 순위 r (unet_pilot.py 가 검증 3% 를 고를 때 씀)
먼저 make_vblab_train_lists.py 를 실행해야 함.
"""
import csv
import os

import data_pairs as D

HU = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HU, 'vblab_request_1006')
FIRST = os.path.join(HU, 'vblab_request_1005', 'train_lists')


def main():
    os.makedirs(os.path.join(OUT, 'train_lists'), exist_ok=True)
    first = {ln.split(',')[0] for f in os.listdir(FIRST) for ln in open(os.path.join(FIRST, f), encoding='utf-8').read().split('\n') if ln.strip()}
    full = D.by_dataset(D.all_train_pairs())
    with open(os.path.join(OUT, 'train_rank.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['style', 'input', 'gt', 'r'])
        for n, d in sorted(full.items()):
            w.writerows([n, x, g, '' if r is None else f'{r:.6f}'] for (x, g), r in sorted(d.items()))
    tot = 0
    for n, d in sorted(full.items()):
        rest = sorted(k for k in d if k[0] not in first)
        D.write_list(os.path.join(OUT, 'train_lists', f'{n}.txt'), rest)
        tot += len(rest)
        print(f'{n:12s} train 전체 {len(d):6d} = 1차 {len(d) - len(rest):5d} + 나머지 {len(rest):6d}')
    print('나머지 합계', tot)


if __name__ == '__main__':
    main()
