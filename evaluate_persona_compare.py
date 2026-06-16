"""Fair multi-checkpoint persona evaluation under ONE shared persona.

The single-checkpoint ``evaluate_persona.py`` run in a separate process per
checkpoint means each one queries the LLM independently -> gpt-5-nano answers
differ between runs -> the checkpoints are graded against *different* personas,
and (because the test tuple order is decided by a per-process shuffle) possibly
against *different* tuples. That makes a checkpoint-vs-checkpoint comparison
unfair: the SR gap is polluted by persona/tuple noise, not policy.

This script evaluates every checkpoint in ONE process against:
  * ONE shared ``user_sim`` -> the persona card (cached by (user, p0)) and every
    decision (cached context-free by (user, feature/item id) when
    ``--cache_decisions`` is on) is identical for all checkpoints. Whichever
    checkpoint reaches a given (user, id) first triggers the single LLM call;
    the rest reuse it, so there is no cache-warming asymmetry.
  * ONE shared ``test_env`` rewound to ``test_num=0`` between checkpoints -> every
    checkpoint sees the IDENTICAL tuple set in the IDENTICAL order.

So the environment is the exact same deterministic function for all checkpoints;
only the policy differs.

Example:
    python evaluate_persona_compare.py --data_name YELP_STAR \
        --checkpoints "train-data-YELP_STAR-persona-nr20:130" "train-data-YELP_STAR:100" \
        --user_split --persona_eval_size 100 --cache_decisions \
        --llm_model gpt-5-nano --wandb --wandb_run_name eval_compare
"""

import warnings

from utils import *  # noqa: F401,F403  (DATA_DIR, load_kg, load_dataset, YELP_STAR, ...)
from RL.RL_evaluate_persona import dqn_evaluate_persona
from RL.env_llm_persona import LLMPersonaRecommendEnv
from evaluate_persona import build_parser, prepare_kg, build_simulator, build_agent
from persona_user_split import load_or_make_user_split
from wandb_utils import init_wandb, finish_wandb, wandb_log

warnings.filterwarnings("ignore")


def _parse_checkpoint(spec):
    """'filename:epoch' -> (filename, int(epoch))."""
    if ':' not in spec:
        raise ValueError(
            "checkpoint '{}' must be 'filename:epoch', e.g. train-data-YELP_STAR:100".format(spec))
    fname, epoch = spec.rsplit(':', 1)
    return fname, int(epoch)


def _label(fname, epoch, data_name):
    """Short, wandb-key-safe label for a checkpoint."""
    base = 'train-data-{}'.format(data_name)
    if fname == base:
        stub = 'baseline'
    else:
        stub = fname.replace(base + '-', '').replace(base, '') or fname
    return '{}_ep{}'.format(stub, epoch)


def main():
    parser = build_parser()
    parser.add_argument('--checkpoints', nargs='+', required=True,
                        help="checkpoints to compare, each 'filename:epoch' "
                             "(e.g. train-data-YELP_STAR-persona-nr20:130 train-data-YELP_STAR:100)")
    args = parser.parse_args()

    checkpoints = [_parse_checkpoint(s) for s in args.checkpoints]
    if not args.cache_decisions:
        print('[warn] --cache_decisions is OFF; persona decisions become context-dependent '
              'and may differ across checkpoints. Strongly recommended ON for a fair compare.')

    kg, dataset = prepare_kg(args)

    # held-out test users (fair compare is meaningless on train users)
    allowed_users = None
    if getattr(args, 'user_split', False):
        _, test_users = load_or_make_user_split(
            args.data_name, test_frac=args.test_user_frac, seed=args.split_seed)
        allowed_users = test_users
        print('[user_split] comparing on {} held-out test users only'.format(len(test_users)))

    # ---- build the shared pieces ONCE ----
    user_sim = build_simulator(args)                 # shared persona + decision caches
    agent = build_agent(args, kg, dataset)           # weights are loaded per checkpoint
    test_env = LLMPersonaRecommendEnv(               # shared -> identical tuple order
        kg, dataset, args.data_name, args.embed, seed=args.seed, max_turn=args.max_turn,
        cand_num=args.cand_num, cand_item_num=args.cand_item_num, attr_num=args.attr_num,
        mode='test', entropy_way=args.entropy_method, fm_epoch=args.fm_epoch,
        user_sim=user_sim, allowed_users=allowed_users,
        deadend_penalty=getattr(args, 'deadend_penalty', None),
        deterministic_reset=True,                    # p0 + initial cand are tuple-deterministic
    )

    wandb_run = init_wandb(args, job_type='evaluate_persona_compare')
    results = []
    try:
        for fname, epoch in checkpoints:
            label = _label(fname, epoch, args.data_name)
            print('\n' + '#' * 70)
            print('# evaluating checkpoint: {} (epoch {})  ->  label {}'.format(fname, epoch, label))
            print('#' * 70)
            agent.load_model(data_name=args.data_name, filename=fname, epoch_user=epoch)
            args.load_rl_epoch = epoch  # used for log file naming inside dqn_evaluate_persona

            dqn_evaluate_persona(
                args, kg, dataset, agent, fname, epoch, user_sim,
                wandb_run=None,            # avoid double-logging; we log compare/* below
                wandb_step=epoch, allowed_users=allowed_users,
                test_env=test_env)

            # capture the FULL metric dict (sr5/10/15, avg_turn, rank, reward,
            # every divergence rate, deadend_rate, eval_size) for this checkpoint
            m = dict(getattr(test_env, 'last_metrics', {}) or {})
            results.append({'label': label, 'filename': fname, 'epoch': epoch, 'metrics': m})
            if wandb_run is not None:
                # log every metric under compare/<label>/<short> (drop 'persona/' prefix)
                wandb_log(wandb_run, {
                    'compare/{}/{}'.format(label, k.split('/', 1)[-1]): v
                    for k, v in m.items()
                }, step=epoch)

        # ---- side-by-side comparison table: metric rows x checkpoint columns ----
        labels = [r['label'] for r in results]
        # union of metric keys, preserving the order of the first checkpoint
        metric_keys = []
        for r in results:
            for k in r['metrics']:
                if k not in metric_keys:
                    metric_keys.append(k)

        width = 36 + 14 * len(labels)
        print('\n' + '=' * width)
        print('FAIR PERSONA COMPARISON  (shared persona + shared tuple order)')
        print('=' * width)
        print('{:34s}'.format('metric') + ''.join('{:>14s}'.format(l) for l in labels))
        print('-' * width)
        for k in metric_keys:
            short = k.split('/', 1)[-1]
            cells = ''
            for r in results:
                v = r['metrics'].get(k)
                cells += '{:>14.4f}'.format(v) if isinstance(v, (int, float)) else '{:>14s}'.format(str(v))
            print('{:34s}'.format(short) + cells)
        print('-' * width)
        print('shared persona cards built : {}'.format(len(user_sim._persona_cache)))
        print('shared ask-decision cache  : {}'.format(len(user_sim._ask_cache)))
        print('shared rec-decision cache  : {}'.format(len(user_sim._rec_cache)))
        print('=' * width)
    finally:
        finish_wandb(wandb_run)


if __name__ == '__main__':
    main()
