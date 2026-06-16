"""Evaluation loop for the LLM persona simulator (fork of ``RL_evaluate.py``).

Same agent rollout as the baseline, but the env is ``LLMPersonaRecommendEnv``
with an injected ``LLMPersonaSimulator``. ``done`` with ``reward==1`` now means
"the persona accepted a recommendation" (Persona-SR), not "target hit". The
Rule-vs-LLM divergence metrics are read from ``env.metrics`` at the end.

The aggregation is done over every processed user (not in observe_num blocks),
so it stays correct for small slices used in smoke tests.
"""

import json
import math
import os
import sys
import time
from itertools import count

import torch
from tqdm import tqdm

from utils import *
from RL.env_llm_persona import LLMPersonaRecommendEnv
from wandb_utils import wandb_log


class _Tee:
    """Write to several streams at once (console + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def dqn_evaluate_persona(args, kg, dataset, agent, filename, i_episode, user_sim,
                         wandb_run=None, wandb_step=None, allowed_users=None,
                         test_env=None):
    # When ``test_env`` is provided (fair multi-checkpoint comparison), reuse the
    # SAME env so every checkpoint sees the IDENTICAL tuple order and shares the
    # persona/decision caches on ``user_sim``. Otherwise build a fresh env (the
    # original single-checkpoint behaviour is unchanged).
    if test_env is None:
        test_env = LLMPersonaRecommendEnv(
            kg, dataset, args.data_name, args.embed, seed=args.seed, max_turn=args.max_turn,
            cand_num=args.cand_num, cand_item_num=args.cand_item_num, attr_num=args.attr_num,
            mode='test', entropy_way=args.entropy_method, fm_epoch=args.fm_epoch,
            user_sim=user_sim, allowed_users=allowed_users,
            deadend_penalty=getattr(args, 'deadend_penalty', None),
        )
    else:
        # rewind the tuple cursor and clear per-run accumulators so this
        # checkpoint's metrics are clean (caches on user_sim are intentionally kept)
        test_env.test_num = 0
        for k in test_env.metrics:
            test_env.metrics[k] = 0
        test_env.deadend_end = False
    set_random_seed(args.seed)
    start = time.time()

    user_size = test_env.ui_array.shape[0]
    cap = getattr(args, 'persona_eval_size', 0)
    if cap and cap > 0:
        user_size = min(user_size, cap)
    print('Persona evaluation over {} test tuples'.format(user_size))

    SR5 = SR10 = SR15 = AvgT = Rank = total_reward = 0
    deadend_ends = 0   # episodes that ended because the candidate pool ran empty
    verbose_n = getattr(args, 'persona_verbose_num', 5)

    # Tee verbose output to console + a log file; suppress detail past verbose_n.
    real_stdout = sys.__stdout__
    os.makedirs('logs', exist_ok=True)
    log_path = os.path.join('logs', 'persona_eval_{}_ep{}_{}.log'.format(
        args.data_name, args.load_rl_epoch, time.strftime('%Y%m%d-%H%M%S')))
    logf = open(log_path, 'w', buffering=1, encoding='utf-8')  # line-buffered: dialog hits disk live
    tee = _Tee(real_stdout, logf)
    devnull = open(os.devnull, 'w')
    print('Persona evaluation logging to {}'.format(log_path))

    try:
        for user_num in tqdm(range(user_size), desc='persona-eval', file=sys.stderr):
            sys.stdout = tee
            print('\n' + '=' * 60)
            print('[persona-eval] EPISODE {}/{}'.format(user_num + 1, user_size))
            print('=' * 60)
            # detailed dialog for the first verbose_n episodes only
            sys.stdout = tee if user_num < verbose_n else devnull

            if not args.fix_emb:
                state, cand, action_space = test_env.reset(
                    agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
            else:
                state, cand, action_space = test_env.reset()

            if user_num < verbose_n and test_env.user_sim is not None:
                print('[persona]\n' + json.dumps(
                    test_env.user_sim.persona, indent=2, ensure_ascii=False))

            epi_reward = 0
            is_last_turn = False
            for t in count():
                if t == 14:
                    is_last_turn = True
                action, sorted_actions, _ = agent.select_action(
                    state, cand, action_space, test_env, is_test=True, is_last_turn=is_last_turn)
                next_state, next_cand, action_space, reward, done = test_env.step(
                    action.item(), sorted_actions)
                epi_reward += reward
                reward = torch.tensor([reward], device=args.device, dtype=torch.float)
                if done:
                    next_state = None
                state = next_state
                cand = next_cand
                if done:
                    sys.stdout = tee
                    if reward.item() == 1:  # persona accepted a recommendation
                        if t < 5:
                            SR5 += 1; SR10 += 1; SR15 += 1
                        elif t < 10:
                            SR10 += 1; SR15 += 1
                        else:
                            SR15 += 1
                        Rank += (1 / math.log(t + 3, 2)
                                 + (1 / math.log(t + 2, 2) - 1 / math.log(t + 3, 2)) / math.log(done + 1, 2))
                    total_reward += epi_reward
                    AvgT += t + 1
                    if getattr(test_env, 'deadend_end', False):
                        deadend_ends += 1
                    break
            sys.stdout = tee

        n = max(user_size, 1)
        persona_sr5, persona_sr10, persona_sr15 = SR5 / n, SR10 / n, SR15 / n
        avg_turn, rank_mean, reward_mean = AvgT / n, Rank / n, total_reward / n

        m = test_env.metrics
        feat_total = max(m['feature_total'], 1)
        rec_total = max(m['rec_total'], 1)
        accept_total = max(m['accept_event_total'], 1)
        target_present = max(m['target_present_total'], 1)
        metrics = {
            'persona/sr5': persona_sr5,
            'persona/sr10': persona_sr10,
            'persona/sr15': persona_sr15,
            'persona/avg_turn': avg_turn,
            'persona/rank': rank_mean,
            'persona/reward': reward_mean,
            'persona/feature_disagreement_rate': m['feature_disagree'] / feat_total,
            'persona/uncertain_rate': m['feature_uncertain'] / feat_total,
            'persona/item_disagreement_rate': m['rec_disagree'] / rec_total,
            'persona/nontarget_accept_rate': m['nontarget_accept'] / accept_total,
            'persona/target_reject_rate': m['target_reject'] / target_present,
            'persona/deadend_rate': deadend_ends / n,
            'persona/eval_size': user_size,
        }
        # expose the full metric dict on the env so callers that only unpack the
        # 5-tuple return (e.g. the multi-checkpoint comparison) can still read
        # extras like deadend_rate / reward without changing the return signature.
        test_env.last_metrics = metrics

        sys.stdout = tee
        print('\n========== PERSONA EVALUATION ==========')
        for k, v in metrics.items():
            print('{:40s}: {}'.format(k, v))
        print('raw counts: {}'.format(m))
        print('elapsed: {:.1f}s'.format(time.time() - start))
        print('log saved to: {}'.format(log_path))

        wandb_log(wandb_run, metrics, step=wandb_step if wandb_step is not None else i_episode)
    finally:
        sys.stdout = real_stdout
        logf.close()
        devnull.close()

    return persona_sr5, persona_sr10, persona_sr15, avg_turn, rank_mean
