"""Post-training of a SAPIENT agent against the LLM persona environment.

A fork of ``RL_model.py``'s training loop: the same DQN + MCTS rollout, replay
memory and policy/Q optimisation, but the rule-based ``MultiChoiceRecommendEnv``
is replaced by ``LLMPersonaRecommendEnv`` + an injected ``LLMPersonaSimulator``.
Training continues from an existing checkpoint (loaded under ``--load_filename``)
and saves to a SEPARATE filename (``--load_filename`` + ``--save_suffix``) so the
baseline checkpoint is never overwritten.

train/test users are made disjoint (see ``persona_user_split``) so a persona seen
during training is never used at evaluation.

Example (small smoke run, continuing from baseline epoch 100):
    python train_persona.py --data_name YELP_STAR --gpu 0 \
        --load_rl_epoch 100 --max_steps 110 \
        --sample_times 20 --num_rollouts 5 \
        --llm_model gpt-4o-mini --persona_eval_size 5
"""

import math
import os
import warnings
import argparse

import numpy as np
import torch
from tqdm import tqdm

from utils import *
from agent import Agent
from RL.env_llm_persona import LLMPersonaRecommendEnv
from RL.RL_evaluate_persona import dqn_evaluate_persona
from multi_interest import GraphEncoder
from construct_graph import get_graph
from memory import *
from node import Node
from wandb_utils import add_wandb_args, finish_wandb, init_wandb, wandb_log
from evaluate_persona import build_simulator
from persona_user_split import load_or_make_user_split

pid = os.getpid()
print('pid : ', pid)
warnings.filterwarnings("ignore")

FeatureDict = {
    LAST_FM_STAR: 'feature',
    YELP_STAR: 'feature',
    BOOK: 'feature',
    MOVIE: 'feature',
}


def train_persona(args, kg, dataset, load_filename, save_filename, user_sim,
                  train_users, test_users, wandb_run=None):
    SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best, reward_best = 0., 0., 0., 15., 0., 0.
    env = LLMPersonaRecommendEnv(
        kg, dataset, args.data_name, args.embed, seed=args.seed, max_turn=args.max_turn,
        cand_num=args.cand_num, cand_item_num=args.cand_item_num, attr_num=args.attr_num,
        mode='train', entropy_way=args.entropy_method, fm_epoch=args.fm_epoch,
        user_sim=user_sim, allowed_users=train_users,
        deadend_penalty=args.deadend_penalty)
    set_random_seed(args.seed)
    G = get_graph(env.user_length, env.item_length, env.feature_length, args.data_name)
    memory = ReplayMemoryPER(args.memory_size)
    embed = torch.FloatTensor(np.concatenate((env.ui_embeds, env.feature_emb, np.zeros((1, env.ui_embeds.shape[1]))), axis=0))
    gcn_net = GraphEncoder(graph=G, device=args.device, entity=env.user_length+env.item_length+env.feature_length+1, emb_size=embed.size(1), kg=kg, embeddings=embed,
        fix_emb=args.fix_emb, seq=args.seq, gcn=args.gcn, hidden_size=args.hidden, u=env.user_length, v=env.item_length, f=env.feature_length).to(args.device)
    agent = Agent(device=args.device, memory=memory, state_size=args.hidden, action_size=embed.size(1),
        hidden_size=args.hidden, gcn_net=gcn_net, learning_rate=args.learning_rate, l2_norm=args.l2_norm, PADDING_ID=embed.size(0)-1)
    # Load from the baseline filename; save under a separate filename.
    if args.load_rl_epoch != 0:
        print('Staring loading rl model in epoch {} (filename={})'.format(args.load_rl_epoch, load_filename))
        args.load_rl_epoch = agent.load_model(data_name=args.data_name, filename=load_filename, epoch_user=args.load_rl_epoch)

    test_performance = []
    user_length = env.user_length
    item_length = env.item_length
    total_buffer = TotalBuffer()
    buffer = {x: [[], 15, 0] for x in range(args.num_rollouts)}
    for train_step in range(args.load_rl_epoch+1, args.max_steps+1):
        SR5, SR10, SR15, AvgT, Rank, total_reward = 0., 0., 0., 0., 0., 0.
        loss = torch.tensor(0, dtype=torch.float, device=args.device)
        q_loss = torch.tensor(0, dtype=torch.float, device=args.device)
        policy_loss = torch.tensor(0, dtype=torch.float, device=args.device)
        q_optimizer_updates = 0
        policy_optimizer_updates = 0
        ask_actions = 0
        recommend_actions = 0
        deadend_ends = 0   # episodes that ended because the candidate pool ran empty
        root = Node()
        root.is_root = True
        for i_episode in tqdm(range(args.sample_times), desc='sampling'):
            blockPrint()
            print('\n================new tuple:{}===================='.format(i_episode))

            if not args.fix_emb:
                if i_episode % args.num_rollouts == 0:
                    state, cand, action_space = env.reset(agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
                    current_user_id = env.user_id
                    current_acc_feature = env.user_acc_feature
                    current_target_item = env.target_item
                    buffer = {x: [[], 15, 0] for x in range(args.num_rollouts)}
                    root = Node()
                    root.is_root = True
                else:
                    state, cand, action_space = env.reset_by_user_id_and_state(current_user_id, current_acc_feature, current_target_item, agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
            else:
                if i_episode % args.num_rollouts == 0:
                    state, cand, action_space = env.reset()
                    current_user_id = env.user_id
                    current_acc_feature = env.user_acc_feature
                    current_target_item = env.target_item
                    buffer = {x: [[], 15, 0] for x in range(args.num_rollouts)}
                    root = Node()
                    root.is_root = True
                else:
                    state, cand, action_space = env.reset_by_user_id_and_state(current_user_id, current_acc_feature, current_target_item)
            epi_reward = 0
            is_last_turn = False
            current_node = root
            count = 0
            done = False
            while not done:
                if count == 14:
                    is_last_turn = True
                # selection
                if current_node.ask and current_node.rec:
                    if is_last_turn or (not cand[0]):
                        selection = 1
                    else:
                        selection = current_node.select(args.w)
                    if selection == 0:
                        current_node = current_node.ask
                        action, sorted_actions, state_emb = agent.select_feature(state, cand, action_space, is_last_turn=is_last_turn)
                    elif selection == 1:
                        current_node = current_node.rec
                        action, sorted_actions, state_emb = agent.select_item(state, cand, action_space, is_last_turn=is_last_turn)
                else:
                    # expansion
                    ask_node = Node()
                    ask_node.action = 0
                    ask_node.parent = current_node
                    rec_node = Node()
                    rec_node.action = 1
                    rec_node.parent = current_node
                    current_node.ask = ask_node
                    current_node.rec = rec_node
                    if is_last_turn or (not cand[0]):
                        action, sorted_actions, state_emb = agent.select_item(state, cand, action_space, is_last_turn=is_last_turn)
                    else:
                        action, sorted_actions, state_emb = agent.select_action(state, cand, action_space, env, is_last_turn=is_last_turn)
                    if action >= env.user_length + env.item_length:
                        current_node = current_node.ask
                    else:
                        current_node = current_node.rec
                # simulation
                action_id = action.item()
                if action_id >= env.user_length + env.item_length:
                    ask_actions += 1
                else:
                    recommend_actions += 1
                if not args.fix_emb:
                    next_state, next_cand, action_space, reward, done = env.step(action_id, sorted_actions, agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
                else:
                    next_state, next_cand, action_space, reward, done = env.step(action_id, sorted_actions)
                epi_reward += reward
                current_node.r = reward
                reward = torch.tensor([reward], device=args.device, dtype=torch.float)
                if done:
                    next_state = None
                agent.memory.push(state, action, next_state, reward, next_cand)
                action_type = int(action < (env.user_length + env.item_length))
                temp = (state, action_type)
                buffer[i_episode % args.num_rollouts][0].append(temp)
                if i_episode % 5 == 0:
                    newloss = agent.optimize_q_network(args.batch_size, args.gamma)
                    if newloss is not None:
                        loss += newloss
                        q_loss += newloss
                        q_optimizer_updates += 1
                state = next_state
                cand = next_cand
                t = count
                count += 1
                if done:
                    if reward.item() == 1:  # recommend successfully
                        if t < 5:
                            SR5 += 1
                            SR10 += 1
                            SR15 += 1
                        elif t < 10:
                            SR10 += 1
                            SR15 += 1
                        else:
                            SR15 += 1
                        Rank += (1/math.log(t+3, 2) + (1/math.log(t+2, 2)-1/math.log(t+3, 2))/math.log(done+1, 2))
                    else:
                        Rank += 0
                    AvgT += t+1
                    total_reward += epi_reward
                    if getattr(env, 'deadend_end', False):
                        deadend_ends += 1
                    buffer[i_episode % args.num_rollouts][1] = t+1
                    buffer[i_episode % args.num_rollouts][2] = epi_reward
                    break
            # back-propagation
            R = current_node.r
            current_node.update(R)
            while current_node.parent is not None:
                current_node = current_node.parent
                R = current_node.r + args.gamma * R
                current_node.update(R)
            if (i_episode+1) % args.num_rollouts == 0:
                total_buffer.add(buffer)
                newloss = agent.optimize_policy_network(args.batch_size, total_buffer)
                if newloss is not None:
                    loss += newloss
                    policy_loss += newloss
                    policy_optimizer_updates += 1
        enablePrint()
        train_loss = loss.item() / args.sample_times
        train_q_loss = q_loss.item() / args.sample_times
        train_policy_loss = policy_loss.item() / args.sample_times
        train_sr5 = SR5 / args.sample_times
        train_sr10 = SR10 / args.sample_times
        train_sr15 = SR15 / args.sample_times
        train_avg_turn = AvgT / args.sample_times
        train_rank = Rank / args.sample_times
        train_reward = total_reward / args.sample_times
        total_actions = ask_actions + recommend_actions
        ask_ratio = ask_actions / total_actions if total_actions else 0.0
        recommend_ratio = recommend_actions / total_actions if total_actions else 0.0
        print('loss : {} in epoch_user {}'.format(train_loss, args.sample_times))
        print('SR5:{}, SR10:{}, SR15:{}, AvgT:{}, Rank:{}, rewards:{} '
              'Total epoch_user:{}'.format(train_sr5, train_sr10, train_sr15,
                                           train_avg_turn, train_rank, train_reward, args.sample_times))
        wandb_log(wandb_run, {
            'train/loss': train_loss,
            'train/q_loss': train_q_loss,
            'train/policy_loss': train_policy_loss,
            'train/sr5': train_sr5,
            'train/sr10': train_sr10,
            'train/sr15': train_sr15,
            'train/avg_turn': train_avg_turn,
            'train/rank': train_rank,
            'train/reward': train_reward,
            'train/replay_memory_size': len(agent.memory),
            'train/ask_ratio': ask_ratio,
            'train/recommend_ratio': recommend_ratio,
            'train/q_optimizer_updates': q_optimizer_updates,
            'train/policy_optimizer_updates': policy_optimizer_updates,
            'train/deadend_ratio': deadend_ends / args.sample_times,
        }, step=train_step)

        if train_step % args.eval_num == 0:
            # log per-turn dialog + persona utterances during eval only; training
            # sampling stays quiet. (caps at --persona_verbose_num episodes.)
            user_sim.verbose = True
            try:
                SR5_mean, SR10_mean, SR15_mean, AvgT_mean, Rank_mean = dqn_evaluate_persona(
                    args, kg, dataset, agent, save_filename, train_step, user_sim,
                    wandb_run=wandb_run, wandb_step=train_step, allowed_users=test_users)
            finally:
                user_sim.verbose = False
            if SR15_mean > SR15_best:
                SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best = SR5_mean, SR10_mean, SR15_mean, AvgT_mean, Rank_mean
            print("best!!!!!!!!!SR5:{}, SR10:{}, SR15:{}, AvgT:{}, Rank:{}!!!!".format(
                SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best))
            print('current epoch:******', train_step, '******')
            test_performance.append(SR15_mean)
            wandb_log(wandb_run, {
                'best/sr5': SR5_best,
                'best/sr10': SR10_best,
                'best/sr15': SR15_best,
                'best/avg_turn': AvgT_best,
                'best/rank': Rank_best
            }, step=train_step)
        if train_step % args.save_num == 0:
            agent.save_model(data_name=args.data_name, filename=save_filename, epoch_user=train_step)
    print(test_performance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=128, help='batch size.')
    parser.add_argument('--w', type=float, default=1.5, help='balance between exploration and exploitation.')
    parser.add_argument('--num_rollouts', type=int, default=5, help='number of rollouts for each user')
    parser.add_argument('--seed', '-seed', type=int, default=1, help='random seed.')
    parser.add_argument('--gpu', type=str, default='0', help='gpu device.')
    parser.add_argument('--epochs', '-me', type=int, default=50000, help='the number of RL train epoch')
    parser.add_argument('--fm_epoch', type=int, default=0, help='the epoch of FM embedding')
    parser.add_argument('--gamma', type=float, default=0.999, help='reward discount factor.')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate.')
    parser.add_argument('--l2_norm', type=float, default=1e-6, help='l2 regularization.')
    parser.add_argument('--hidden', type=int, default=100, help='number of samples')
    parser.add_argument('--memory_size', type=int, default=10000, help='size of memory ')
    parser.add_argument('--data_name', type=str, default=YELP_STAR, choices=[LAST_FM_STAR, YELP_STAR, BOOK, MOVIE],
                        help='One of {LAST_FM_STAR, YELP_STAR, BOOK, MOVIE}.')
    parser.add_argument('--entropy_method', type=str, default='entropy', choices=['entropy', 'weight entropy', 'match'], help='entropy_method is one of {entropy, weight entropy,match}')
    parser.add_argument('--max_turn', type=int, default=15, help='max conversation turn')
    parser.add_argument('--attr_num', type=int, help='the number of attributes')
    parser.add_argument('--mode', type=str, default='train', help='the mode in [train, test]')
    parser.add_argument('--load_rl_epoch', type=int, default=100, help='the epoch of loading RL model to continue from')
    parser.add_argument('--sample_times', type=int, default=20, help='the epoch of sampling (small for LLM cost)')
    parser.add_argument('--observe_num', type=int, default=100, help='the observe_num')
    parser.add_argument('--max_steps', type=int, default=110, help='max training steps')
    parser.add_argument('--eval_num', type=int, default=1, help='the number of steps to evaluate RL model and metric')
    parser.add_argument('--save_num', type=int, default=1, help='the number of steps to save RL model and metric')
    parser.add_argument('--cand_num', type=int, default=10, help='candidate sampling number')
    parser.add_argument('--cand_item_num', type=int, default=10, help='candidate item sampling number')
    parser.add_argument('--fea_score', type=str, default='entropy', choices=['entropy', 'match'], help='feature score')
    parser.add_argument('--fix_emb', action='store_false', help='fix embedding or not')
    parser.add_argument('--embed', type=str, default='transe', help='pretrained embeddings')
    parser.add_argument('--seq', type=str, default='transformer', choices=['rnn', 'transformer', 'mean'], help='sequential learning method')
    parser.add_argument('--gcn', action='store_false', help='use GCN or not')
    # --- checkpoint name separation (protect baseline) ---
    parser.add_argument('--load_filename', type=str, default=None, help='checkpoint filename to load from (default: train-data-{data})')
    parser.add_argument('--save_suffix', type=str, default='-persona', help='suffix appended to load_filename for saving post-trained checkpoints')
    # --- persona simulator flags ---
    parser.add_argument('--llm_model', type=str, default='gpt-4o-mini', help='OpenAI model id for the persona')
    parser.add_argument('--persona_top_k', type=int, default=8, help='top-k history categories used in the persona card')
    parser.add_argument('--rec_accept_utility', type=int, default=7, help='min utility (0..10) for the persona to accept an item')
    parser.add_argument('--persona_eval_size', type=int, default=30, help='cap on number of test tuples per eval (controls LLM cost)')
    parser.add_argument('--persona_verbose_num', type=int, default=5, help='print persona + utterances for the first N eval tuples')
    parser.add_argument('--persona_cache', action='store_false', help='cache built personas by (user, p0) to skip redundant LLM calls (default on)')
    parser.add_argument('--persona_verbose', action='store_true', help='run the 2nd "utterance" LLM call + per-turn prints (default OFF for training speed)')
    # --- user-disjoint split ---
    parser.add_argument('--test_user_frac', type=float, default=0.2, help='fraction of users held out for persona evaluation')
    parser.add_argument('--split_seed', type=int, default=0, help='seed for the deterministic user split')
    parser.add_argument('--deadend_penalty', type=float, default=None, help='reward when an episode ends with an empty candidate pool (dead end); default uses until_T(-0.3)')
    parser.add_argument('--cache_decisions', action='store_true', help='cache persona LLM answers by prompt -> deterministic user per (persona, conversation) so MCTS rollouts get stable rewards (and skip duplicate API calls)')
    add_wandb_args(parser)
    args = parser.parse_args()
    # Under SLURM (--gres=gpu:N) the scheduler already sets CUDA_VISIBLE_DEVICES to
    # the allocated GPU(s); overriding it with --gpu can point CUDA at a device
    # outside our cgroup ("Failed to get device handle"). Only honor --gpu when not
    # launched by SLURM.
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
    print('dataset:{}, feature_length:{}'.format(args.data_name, feature_length))

    dataset = load_dataset(args.data_name)
    load_filename = args.load_filename or 'train-data-{}'.format(args.data_name)
    save_filename = load_filename + args.save_suffix
    print('load_filename: {} | save_filename: {}'.format(load_filename, save_filename))

    train_users, test_users = load_or_make_user_split(
        args.data_name, test_frac=args.test_user_frac, seed=args.split_seed)
    assert not (train_users & test_users), 'train/test users must be disjoint'

    user_sim = build_simulator(args)
    wandb_run = init_wandb(args, job_type='post_train')
    try:
        train_persona(args, kg, dataset, load_filename, save_filename, user_sim,
                      train_users, test_users, wandb_run=wandb_run)
    finally:
        finish_wandb(wandb_run)


if __name__ == '__main__':
    main()
