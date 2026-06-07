import os


def add_wandb_args(parser):
    parser.add_argument('--wandb', action='store_true', help='enable Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default=None, help='Weights & Biases project name')
    parser.add_argument('--wandb_entity', type=str, default=None, help='Weights & Biases entity/team name')
    parser.add_argument('--wandb_run_name', type=str, default=None, help='Weights & Biases run name')
    parser.add_argument('--wandb_mode', type=str, default=None, choices=['online', 'offline', 'disabled'], help='Weights & Biases mode')


def init_wandb(args, job_type):
    if not getattr(args, 'wandb', False):
        return None

    try:
        from dotenv import load_dotenv
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install wandb and python-dotenv with `pip install -r requirements.txt` before using --wandb.') from exc

    load_dotenv()
    project = getattr(args, 'wandb_project', None) or os.environ.get('WANDB_PROJECT') or 'SAPIENT'
    entity = getattr(args, 'wandb_entity', None) or os.environ.get('WANDB_ENTITY') or None
    name = getattr(args, 'wandb_run_name', None) or os.environ.get('WANDB_NAME') or None
    mode = getattr(args, 'wandb_mode', None) or os.environ.get('WANDB_MODE') or 'online'
    api_key = os.environ.get('WANDB_API_KEY')

    if api_key and mode == 'online':
        wandb.login(key=api_key)

    config = vars(args).copy() 
    if 'device' in config:
        config['device'] = str(config['device'])

    return wandb.init(project=project, entity=entity, name=name, mode=mode, config=config, job_type=job_type)


def wandb_log(run, metrics, step=None):
    if run is None:
        return

    clean_metrics = {}
    for key, value in metrics.items():
        if value is None:
            continue
        if hasattr(value, 'item'):
            value = value.item()
        clean_metrics[key] = value
    run.log(clean_metrics, step=step)


def finish_wandb(run):
    if run is not None:
        run.finish()
