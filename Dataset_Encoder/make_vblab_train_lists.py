"""어댑터 1차 학습 목록: 데이터셋마다 train 의 30% 이하 (test 미사용, LOLv1 eval15 와 같은 장면 제외)

출력: vblab_request_1005/train_lists/<데이터셋>.txt — 줄마다 "입력 경로,정답 경로" (HVR_SSLE 기준 논리 키)
"""
import os

import data_pairs as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vblab_request_1005', 'train_lists')


def main():
    os.makedirs(OUT, exist_ok=True)
    by = D.by_dataset(D.fewshot_pairs()[0])
    for n, d in by.items():
        v = sorted(d)
        D.write_list(os.path.join(OUT, f'{n}.txt'), v)
        print(f'{n:12s} {len(v):5d}  예: {v[0][0]}')
    print('합계', sum(len(d) for d in by.values()))


if __name__ == '__main__':
    main()
