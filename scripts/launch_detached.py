"""bash 큐를 세션 프로세스 트리에서 떼어 실행 (세션 재시작에도 살아남게). 사용: python launch_detached.py <script.sh> <log>"""
import subprocess
import sys

BASH = r'C:\Program Files\Git\usr\bin\bash.exe'
script, log = sys.argv[1], sys.argv[2]
BREAKAWAY, NEWGRP, DETACHED = 0x01000000, 0x00000200, 0x00000008
fh = open(log, 'ab')
for flags, tag in ((BREAKAWAY | NEWGRP | DETACHED, 'breakaway'), (NEWGRP | DETACHED, 'detached')):
    try:
        p = subprocess.Popen([BASH, script], stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=flags, close_fds=True)
        print(f'started ({tag}) pid {p.pid}')
        break
    except OSError as e:
        print(f'{tag} 실패: {e}')
