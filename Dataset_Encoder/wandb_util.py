"""wandb 시작 도우미. 키는 코드에 두지 않는다 → WANDB_API_KEY 환경 변수 또는 `wandb login` 을 쓴다"""


def init(project, name, config):
    import wandb
    try:
        return wandb.init(project=project, name=name, config=config)
    except wandb.errors.Error as e:
        print(f'  wandb: 시작 실패 → 로그 안 함 ({type(e).__name__})', flush=True)
        return None
