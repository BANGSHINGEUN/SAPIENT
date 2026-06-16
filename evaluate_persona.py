"""Evaluate a trained SAPIENT agent against the LLM persona simulator.

Standalone fork of ``evaluate.py``; the original baseline pipeline is untouched.
Loads the same checkpoint and agent, but plugs an ``LLMPersonaRecommendEnv`` +
``LLMPersonaSimulator`` into a forked eval loop and reports Persona-SR plus
Rule-vs-LLM divergence metrics.

Example:
    python evaluate_persona.py --data_name YELP_STAR --load_rl_epoch 10 \
        --llm_model gpt-4o-mini --persona_eval_size 30 --wandb
"""

import argparse
import os
import warnings

import numpy as np
import torch

from utils import *
from sum_tree import SumTree
from RL.RL_evaluate_persona import dqn_evaluate_persona
from RL_model import Agent, ReplayMemoryPER
from multi_interest import GraphEncoder
from construct_graph import get_graph
from wandb_utils import add_wandb_args, finish_wandb, init_wandb
from persona import get_renderer, LLMPersonaSimulator
from persona.llm_client import OpenAIJSONClient

warnings.filterwarnings("ignore")

FeatureDict = {
    LAST_FM_STAR: 'feature',
    YELP_STAR: 'feature',
    MOVIE: 'feature',
    BOOK: 'feature',
}


def build_simulator(args):
    renderer = get_renderer(args.data_name, DATA_DIR[args.data_name])
    client = OpenAIJSONClient(model=args.llm_model, reasoning_effort='minimal')
    return LLMPersonaSimulator(
        renderer, client,
        rec_accept_utility=args.rec_accept_utility,
        persona_top_k=args.persona_top_k,
        cache_persona=getattr(args, 'persona_cache', True),
        verbose=getattr(args, 'persona_verbose', True),
        cache_decisions=getattr(args, 'cache_decisions', False),
    )


def build_agent(args, kg, dataset):
    """Build the agent scaffold (GCN + nets) without loading any checkpoint.

    Reuses a baseline test env only to size the graph/embeddings; the rollout
    itself runs in the persona env. Weights are loaded by the caller via
    ``agent.load_model(...)`` so one scaffold can serve multiple checkpoints
    (used by the fair multi-checkpoint comparison).
    """
    from RL.env_multi_choice_question import MultiChoiceRecommendEnv
    base_env = MultiChoiceRecommendEnv(
        kg, dataset, args.data_name, args.embed, seed=args.seed, max_turn=args.max_turn,
        cand_num=args.cand_num, cand_item_num=args.cand_item_num, attr_num=args.attr_num,
        mode='test', entropy_way=args.entropy_method, fm_epoch=args.fm_epoch)
    set_random_seed(args.seed)
    memory = ReplayMemoryPER(args.memory_size)
    embed = torch.FloatTensor(np.concatenate(
        (base_env.ui_embeds, base_env.feature_emb,
         np.zeros((1, base_env.ui_embeds.shape[1]))), axis=0))
    G = get_graph(base_env.user_length, base_env.item_length, base_env.feature_length, args.data_name)
    gcn_net = GraphEncoder(
        graph=G, device=args.device, entity=embed.size(0), emb_size=embed.size(1), kg=kg,
        embeddings=embed, fix_emb=args.fix_emb, seq=args.seq, gcn=args.gcn, hidden_size=args.hidden,
        u=base_env.user_length, v=base_env.item_length, f=base_env.feature_length).to(args.device)
    agent = Agent(device=args.device, memory=memory, state_size=args.hidden,
                  action_size=embed.size(1), hidden_size=args.hidden, gcn_net=gcn_net,
                  learning_rate=args.learning_rate, l2_norm=args.l2_norm, PADDING_ID=embed.size(0) - 1)
    return agent


def evaluate(args, kg, dataset, filename, user_sim, wandb_run=None):
    agent = build_agent(args, kg, dataset)
    print('Loading rl model from epoch {} (filename={})'.format(args.load_rl_epoch, filename))
    agent.load_model(data_name=args.data_name, filename=filename, epoch_user=args.load_rl_epoch)

    # Restrict evaluation to the held-out test users so a persona seen in training
    # is never evaluated (no leakage). Off by default -> original full-test behaviour.
    allowed_users = None
    if getattr(args, 'user_split', False):
        from persona_user_split import load_or_make_user_split
        _, test_users = load_or_make_user_split(
            args.data_name, test_frac=args.test_user_frac, seed=args.split_seed)
        allowed_users = test_users
        print('[user_split] evaluating on {} held-out test users only'.format(len(test_users)))

    dqn_evaluate_persona(args, kg, dataset, agent, filename, 0, user_sim,
                         wandb_run=wandb_run, wandb_step=args.load_rl_epoch,
                         allowed_users=allowed_users)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_rl_epoch', type=int, default=10, help='the epoch of loading RL model')
    parser.add_argument('--seed', '-seed', type=int, default=1, help='random seed.')
    parser.add_argument('--gpu', type=str, default='0', help='gpu device.')
    parser.add_argument('--epochs', '-me', type=int, default=50000, help='the number of RL train epoch')
    parser.add_argument('--fm_epoch', type=int, default=0, help='the epoch of FM embedding')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size.')
    parser.add_argument('--gamma', type=float, default=0.999, help='reward discount factor.')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate.')
    parser.add_argument('--l2_norm', type=float, default=1e-6, help='l2 regularization.')
    parser.add_argument('--hidden', type=int, default=100, help='number of samples')
    parser.add_argument('--memory_size', type=int, default=5000, help='size of memory ')
    parser.add_argument('--data_name', type=str, default=YELP_STAR, choices=[MOVIE, LAST_FM_STAR, YELP_STAR, BOOK],
                        help='One of { LAST_FM_STAR, YELP_STAR, BOOK}.')
    parser.add_argument('--entropy_method', type=str, default='entropy', help='entropy_method is one of {entropy, weight entropy,match}')
    parser.add_argument('--max_turn', type=int, default=15, help='max conversation turn')
    parser.add_argument('--attr_num', type=int, help='the number of attributes')
    parser.add_argument('--mode', type=str, default='test', help='the mode in [train, test]')
    parser.add_argument('--sample_times', type=int, default=100, help='the epoch of sampling')
    parser.add_argument('--observe_num', type=int, default=100, help='the observe_num')
    parser.add_argument('--max_steps', type=int, default=100, help='max training steps')
    parser.add_argument('--eval_num', type=int, default=1, help='the number of steps to evaluate RL model and metric')
    parser.add_argument('--save_num', type=int, default=10, help='the number of steps to save RL model and metric')
    parser.add_argument('--cand_num', type=int, default=10, help='candidate sampling number')
    parser.add_argument('--cand_item_num', type=int, default=10, help='candidate item sampling number')
    parser.add_argument('--fix_emb', action='store_false', help='fix embedding or not')
    parser.add_argument('--embed', type=str, default='transe', help='pretrained embeddings')
    parser.add_argument('--seq', type=str, default='transformer', choices=['rnn', 'transformer', 'mean'], help='sequential learning method')
    parser.add_argument('--gcn', action='store_false', help='use GCN or not')
    # --- persona-specific flags ---
    parser.add_argument('--use_llm_persona', action='store_true', help='(kept for parity; this script always uses the persona simulator)')
    parser.add_argument('--llm_model', type=str, default='gpt-4o-mini', help='OpenAI model id for the persona')
    parser.add_argument('--persona_top_k', type=int, default=8, help='top-k history categories used in the persona card')
    parser.add_argument('--rec_accept_utility', type=int, default=7, help='min utility (0..10) for the persona to accept an item')
    parser.add_argument('--persona_eval_size', type=int, default=30, help='cap on number of test tuples (controls LLM cost)')
    parser.add_argument('--persona_verbose_num', type=int, default=5, help='print persona + utterances for the first N tuples')
    parser.add_argument('--persona_cache', action='store_false', help='cache built personas by (user, p0) to skip redundant LLM calls (default on)')
    parser.add_argument('--persona_verbose', action='store_false', help='run the 2nd "utterance" LLM call + per-turn prints (default on; turn off to speed up)')
    # --- evaluate ONLY on the held-out test users (no train/eval persona leakage) ---
    parser.add_argument('--user_split', action='store_true', help='restrict evaluation to the held-out test users (persona_user_split.json)')
    parser.add_argument('--test_user_frac', type=float, default=0.2, help='fraction of users held out for evaluation (only used to create the split if missing)')
    parser.add_argument('--split_seed', type=int, default=0, help='seed for the deterministic user split')
    parser.add_argument('--load_filename', type=str, default=None, help='checkpoint filename to load (default: train-data-{data}); e.g. train-data-YELP_STAR-persona')
    parser.add_argument('--deadend_penalty', type=float, default=None, help='reward for an empty-candidate (dead-end) end; default until_T(-0.3). Match the value used at train time.')
    parser.add_argument('--cache_decisions', action='store_true', help='cache persona LLM answers by prompt (deterministic persona per conversation; skips duplicate API calls)')
    add_wandb_args(parser)
    return parser


def prepare_kg(args):
    """Resolve device + load kg/dataset, attaching per-user 'acc' feature sets.

    Shared by the single-checkpoint eval and the multi-checkpoint comparison.
    """
    # Under SLURM the scheduler already sets CUDA_VISIBLE_DEVICES to the allocated
    # GPU; overriding with --gpu can point CUDA outside our cgroup. Only honor
    # --gpu when not launched by SLURM.
    if not os.environ.get('SLURM_JOB_ID'):
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    print('CUDA_VISIBLE_DEVICES={}'.format(os.environ.get('CUDA_VISIBLE_DEVICES')))
    args.device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
    print(args.device)
    print('data_set:{}'.format(args.data_name))
    kg = load_kg(args.data_name)
    for user in kg.G['user']:
        acc = []
        for item in kg.G['user'][user]['interact']:
            for fea in kg.G['item'][item]['belong_to']:
                acc.append(fea)
        kg.G['user'][user]['acc'] = set(acc)
    feature_length = len(kg.G[FeatureDict[args.data_name]].keys())
    args.attr_num = feature_length
    dataset = load_dataset(args.data_name)
    return kg, dataset


def main():
    parser = build_parser()
    args = parser.parse_args()
    kg, dataset = prepare_kg(args)
    filename = args.load_filename or 'train-data-{}'.format(args.data_name)

    user_sim = build_simulator(args)
    wandb_run = init_wandb(args, job_type='evaluate_persona')
    try:
        evaluate(args, kg, dataset, filename, user_sim, wandb_run=wandb_run)
    finally:
        finish_wandb(wandb_run)


if __name__ == '__main__':
    main()
