import math
import random
import numpy as np
import os
import sys
from tqdm import tqdm
# sys.path.append('..')

from collections import namedtuple
import argparse
from itertools import count, chain
import torch
from utils import *
from agent import Agent
#TODO select env
from RL.env_multi_choice_question import MultiChoiceRecommendEnv
from RL.RL_evaluate import dqn_evaluate
from multi_interest import GraphEncoder
import time
import warnings
from construct_graph import get_graph
from memory import *
from node import Node
from wandb_utils import add_wandb_args, finish_wandb, init_wandb, wandb_log
import copy



pid = os.getpid()
print('pid : ',pid)
warnings.filterwarnings("ignore")
EnvDict = {
    LAST_FM_STAR: MultiChoiceRecommendEnv,
    YELP_STAR: MultiChoiceRecommendEnv,
    BOOK:MultiChoiceRecommendEnv,
    MOVIE:MultiChoiceRecommendEnv
    }
FeatureDict = {
    LAST_FM_STAR: 'feature',
    YELP_STAR: 'feature',
    BOOK:'feature',
    MOVIE:'feature'
}

Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward', 'next_cand'))


def _profile_add(stats, key, start):
    if start is None:
        return
    stats[key] = stats.get(key, 0.0) + time.perf_counter() - start


def _build_profile_metrics(profile_stats, env_profile_stats, episodes, env_steps, optimizer_updates):
    metrics = dict(profile_stats)
    metrics.update(env_profile_stats)
    metrics['profile/episodes'] = episodes
    metrics['profile/env_steps'] = env_steps

    env_step_time = metrics.get('profile/env_step_time_total_sec', 0.0)
    select_action_time = metrics.get('profile/select_action_time_total_sec', 0.0)
    tree_backprop_time = metrics.get('profile/tree_backprop_time_total_sec', 0.0)
    optimize_time = metrics.get('profile/optimize_time_total_sec', 0.0)
    episode_time = metrics.get('profile/episode_time_total_sec', 0.0)
    train_step_time = metrics.get('profile/train_step_time_total_sec', 0.0)

    metrics['profile/env_step_time_avg_sec'] = env_step_time / env_steps if env_steps else 0.0
    metrics['profile/select_action_time_avg_sec'] = select_action_time / env_steps if env_steps else 0.0
    metrics['profile/tree_backprop_time_avg_sec'] = tree_backprop_time / episodes if episodes else 0.0
    metrics['profile/optimize_time_avg_sec'] = optimize_time / optimizer_updates if optimizer_updates else 0.0
    metrics['profile/episode_time_avg_sec'] = episode_time / episodes if episodes else 0.0
    metrics['profile/train_step_time_avg_sec'] = train_step_time
    return metrics

def train(args, kg, dataset, filename, wandb_run=None):
    
    SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best, reward_best=0.,0.,0.,15.,0.,0.
    env = EnvDict[args.data_name](kg, dataset, args.data_name, args.embed, seed=args.seed, max_turn=args.max_turn, cand_num=args.cand_num, cand_item_num=args.cand_item_num,
                       attr_num=args.attr_num, mode='train', entropy_way=args.entropy_method, fm_epoch=args.fm_epoch)
    env.set_profile_enabled(args.profile)
    set_random_seed(args.seed)
    G=get_graph(env.user_length,env.item_length,env.feature_length,args.data_name)
    memory = ReplayMemoryPER(args.memory_size)
    embed = torch.FloatTensor(np.concatenate((env.ui_embeds, env.feature_emb, np.zeros((1,env.ui_embeds.shape[1]))), axis=0))
    gcn_net = GraphEncoder(graph=G,device=args.device, entity=env.user_length+env.item_length+env.feature_length+1, emb_size=embed.size(1), kg=kg, embeddings=embed, \
        fix_emb=args.fix_emb, seq=args.seq, gcn=args.gcn, hidden_size=args.hidden,u=env.user_length,v=env.item_length,f=env.feature_length).to(args.device)
    agent = Agent(device=args.device, memory=memory, state_size=args.hidden, action_size=embed.size(1), \
        hidden_size=args.hidden, gcn_net=gcn_net, learning_rate=args.learning_rate, l2_norm=args.l2_norm, PADDING_ID=embed.size(0)-1)
    if args.load_rl_epoch != 0 :
        print('Staring loading rl model in epoch {}'.format(args.load_rl_epoch))
        args.load_rl_epoch = agent.load_model(data_name=args.data_name, filename=filename, epoch_user=args.load_rl_epoch)

    test_performance = []
    if args.eval_num == 10:
        SR15_mean = dqn_evaluate(args, kg, dataset, agent, filename, 0, wandb_run=wandb_run, wandb_step=args.load_rl_epoch)
        test_performance.append(SR15_mean)    
    user_length = env.user_length
    item_length = env.item_length
    buffer = {x:[[],15] for x in range(args.num_rollouts)}
    for train_step in range(args.load_rl_epoch+1, args.max_steps+1):
        profile_stats = {}
        profile_episodes = 0
        profile_env_steps = 0
        profile_train_step_start = time.perf_counter() if args.profile else None
        if args.profile:
            env.reset_profile_stats()
        SR5, SR10, SR15, AvgT, Rank, total_reward = 0., 0., 0., 0., 0., 0.
        loss = 0.0
        q_loss = 0.0
        policy_loss = 0.0
        optimizer_updates = 0
        ask_actions = 0
        recommend_actions = 0
        root = Node()
        root.is_root = True
        for i_episode in tqdm(range(args.sample_times),desc='sampling'):
            profile_episode_start = time.perf_counter() if args.profile else None
            blockPrint()
            print('\n================new tuple:{}===================='.format(i_episode))

            if not args.fix_emb:
                if i_episode%args.num_rollouts==0:
                    state, cand, action_space = env.reset(agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
                    current_user_id = env.user_id
                    current_acc_feature = env.user_acc_feature
                    current_target_item = env.target_item
                    buffer = {x:[[],15] for x in range(args.num_rollouts)}
                    root = Node()
                    root.is_root = True
                else:
                    state, cand, action_space = env.reset_by_user_id_and_state(current_user_id, current_acc_feature, current_target_item, agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
            else:
                if i_episode%args.num_rollouts==0:
                    state, cand, action_space = env.reset()
                    current_user_id = env.user_id
                    current_acc_feature = env.user_acc_feature
                    current_target_item = env.target_item
                    buffer = {x:[[],15] for x in range(args.num_rollouts)}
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
                profile_select_start = time.perf_counter() if args.profile else None
                if count == 14:
                    is_last_turn = True
                #selection
                if current_node.ask and current_node.rec:
                    #pay attention when there is no feature to select
                    if is_last_turn or (not cand[0]):
                        selection = 1
                    else:
                        selection  = current_node.select(args.w)
                    if selection == 0:
                        current_node = current_node.ask
                        action, sorted_actions,state_emb = agent.select_feature(state, cand, action_space, is_last_turn=is_last_turn)
                    elif selection == 1:
                        current_node = current_node.rec
                        action, sorted_actions,state_emb = agent.select_item(state, cand, action_space, is_last_turn=is_last_turn)
                else: 
                    #expansion
                    ask_node = Node()
                    ask_node.action = 0
                    ask_node.parent = current_node
                    rec_node = Node()
                    rec_node.action = 1
                    rec_node.parent = current_node
                    current_node.ask = ask_node
                    current_node.rec = rec_node
                    #pay attention when there is no feature to select
                    if is_last_turn or (not cand[0]):
                        action, sorted_actions,state_emb = agent.select_item(state, cand, action_space, is_last_turn=is_last_turn)
                    else:
                        action, sorted_actions,state_emb = agent.select_action(state, cand, action_space, env, is_last_turn=is_last_turn)
                    if action >= env.user_length + env.item_length:
                        current_node = current_node.ask
                    else:
                        current_node = current_node.rec
                _profile_add(profile_stats, 'profile/select_action_time_total_sec', profile_select_start)
                if action.item() >= env.user_length + env.item_length:
                    ask_actions += 1
                else:
                    recommend_actions += 1
                #simulation
                profile_env_step_start = time.perf_counter() if args.profile else None
                if not args.fix_emb:
                    next_state, next_cand, action_space, reward, done = env.step(action.item(), sorted_actions, agent.gcn_net.embedding.weight.data.cpu().detach().numpy())
                else:
                    next_state, next_cand, action_space, reward, done = env.step(action.item(), sorted_actions)
                _profile_add(profile_stats, 'profile/env_step_time_total_sec', profile_env_step_start)
                if args.profile:
                    profile_env_steps += 1
                epi_reward += reward
                current_node.r = reward
                reward = torch.tensor([reward], device=args.device, dtype=torch.float)
                if done:
                    next_state = None
                temp = (state, action, next_state, reward, next_cand)
                buffer[i_episode%args.num_rollouts][0].append(copy.deepcopy(temp))
                state = next_state
                cand = next_cand
                t = count
                count+=1
                if done:
                    # every episode update the target model to be same with model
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
                        Rank += (1/math.log(t+3,2) + (1/math.log(t+2,2)-1/math.log(t+3,2))/math.log(done+1,2))
                    else:
                        Rank += 0
                    AvgT += t+1
                    total_reward += epi_reward
                    buffer[i_episode%args.num_rollouts][1]=t+1
                    break
            # back-propagation
            profile_tree_backprop_start = time.perf_counter() if args.profile else None
            R = current_node.r
            current_node.update(R)
            while current_node.parent is not None: # loop back-propagation until root is reached
                current_node = current_node.parent
                R = current_node.r + args.gamma * R
                current_node.update(R)
            _profile_add(profile_stats, 'profile/tree_backprop_time_total_sec', profile_tree_backprop_start)
            if (i_episode+1)%args.num_rollouts==0:
                min_turn = 15
                min_x = 20
                for x, temps in buffer.items():
                    num_turns = temps[1]
                    if num_turns<=min_turn:
                        min_turn=num_turns
                        min_x = x
                good_trajectory = buffer[min_x][0]
                for temp in good_trajectory:
                    agent.memory.push(temp[0], temp[1], temp[2], temp[3], temp[4])
                profile_optimize_start = time.perf_counter() if args.profile else None
                for i in range(args.inner_epoch):
                    newloss = agent.optimize_model(args.batch_size, args.gamma, env)
                if newloss is not None:
                    loss += newloss['loss']
                    q_loss += newloss['q_loss']
                    policy_loss += newloss['policy_loss']
                    optimizer_updates += 1
                _profile_add(profile_stats, 'profile/optimize_time_total_sec', profile_optimize_start)
            _profile_add(profile_stats, 'profile/episode_time_total_sec', profile_episode_start)
            if args.profile:
                profile_episodes += 1
        enablePrint() # Enable print function
        _profile_add(profile_stats, 'profile/train_step_time_total_sec', profile_train_step_start)
        train_loss = loss/args.sample_times
        train_q_loss = q_loss/args.sample_times
        train_policy_loss = policy_loss/args.sample_times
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
            'train/optimizer_updates': optimizer_updates
        }, step=train_step)
        if args.profile:
            profile_metrics = _build_profile_metrics(profile_stats, env.get_profile_stats(), profile_episodes, profile_env_steps, optimizer_updates)
            print('profile summary: env_step_total={:.4f}s, item_score_total={:.4f}s, get_state_total={:.4f}s, select_action_total={:.4f}s, optimize_total={:.4f}s'.format(
                profile_metrics.get('profile/env_step_time_total_sec', 0.0),
                profile_metrics.get('profile/env_item_score_total_sec', 0.0),
                profile_metrics.get('profile/env_get_state_total_sec', 0.0),
                profile_metrics.get('profile/select_action_time_total_sec', 0.0),
                profile_metrics.get('profile/optimize_time_total_sec', 0.0)
            ))
            wandb_log(wandb_run, profile_metrics, step=train_step)

        if train_step % args.eval_num == 0:
            SR5_mean, SR10_mean, SR15_mean, AvgT_mean, Rank_mean = dqn_evaluate(args, kg, dataset, agent, filename, train_step, wandb_run=wandb_run, wandb_step=train_step)
            if SR15_mean>SR15_best:
                SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best=SR5_mean, SR10_mean, SR15_mean, AvgT_mean, Rank_mean
            print("best!!!!!!!!!SR5:{}, SR10:{}, SR15:{}, AvgT:{}, Rank:{}!!!!".format(
                SR5_best, SR10_best, SR15_best, AvgT_best, Rank_best))
            print('current epoch:******',train_step,'******')
            test_performance.append(SR15_mean)
            wandb_log(wandb_run, {
                'best/sr5': SR5_best,
                'best/sr10': SR10_best,
                'best/sr15': SR15_best,
                'best/avg_turn': AvgT_best,
                'best/rank': Rank_best
            }, step=train_step)
        if train_step % args.save_num == 0:
            agent.save_model(data_name=args.data_name, filename=filename, epoch_user=train_step)
    print(test_performance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=128, help='batch size.')
    parser.add_argument('--inner_epoch', type=int, default=1, help='inner_epoch for optimizing the q network.')
    parser.add_argument('--w', type=float, default=1.5, help='balance between exploration and exploitation.')
    parser.add_argument('--num_rollouts', type=int, default=20, help='number of rollouts for each user')
    parser.add_argument('--seed', '-seed', type=int, default=1, help='random seed.')
    parser.add_argument('--gpu', type=str, default='0', help='gpu device.')
    parser.add_argument('--epochs', '-me', type=int, default=50000, help='the number of RL train epoch')
    parser.add_argument('--fm_epoch', type=int, default=0, help='the epoch of FM embedding')
    parser.add_argument('--gamma', type=float, default=0.999, help='reward discount factor.')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate.')
    parser.add_argument('--l2_norm', type=float, default=1e-6, help='l2 regularization.')
    parser.add_argument('--hidden', type=int, default=100, help='number of samples')
    parser.add_argument('--memory_size', type=int, default=10000, help='size of memory ')
    parser.add_argument('--data_name', type=str, default=LAST_FM_STAR, choices=[LAST_FM_STAR, YELP_STAR, BOOK, MOVIE],
                        help='One of {LAST_FM_STAR, YELP_STAR, BOOK, MOVIE}.')
    parser.add_argument('--entropy_method', type=str, default='entropy', choices=['entropy', 'weight entropy','match'], help='entropy_method is one of {entropy, weight entropy,match}')
    parser.add_argument('--max_turn', type=int, default=15, help='max conversation turn')
    parser.add_argument('--attr_num', type=int, help='the number of attributes')
    parser.add_argument('--mode', type=str, default='train', help='the mode in [train, test]')
    parser.add_argument('--load_rl_epoch', type=int, default=0, help='the epoch of loading RL model')
    parser.add_argument('--sample_times', type=int, default=1000, help='the epoch of sampling')
    parser.add_argument('--observe_num', type=int, default=100, help='the observe_num')
    parser.add_argument('--max_steps', type=int, default=100, help='max training steps')
    parser.add_argument('--eval_num', type=int, default=1, help='the number of steps to evaluate RL model and metric')
    parser.add_argument('--save_num', type=int, default=1, help='the number of steps to save RL model and metric')
    parser.add_argument('--cand_num', type=int, default=10, help='candidate sampling number')
    parser.add_argument('--cand_item_num', type=int, default=10, help='candidate item sampling number')
    parser.add_argument('--fea_score', type=str, default='entropy', choices=['entropy','match'], help='feature score')
    parser.add_argument('--fix_emb', action='store_false', help='fix embedding or not')
    parser.add_argument('--embed', type=str, default='transe', help='pretrained embeddings')
    parser.add_argument('--seq', type=str, default='transformer', choices=['rnn', 'transformer', 'mean'], help='sequential learning method')
    parser.add_argument('--gcn', action='store_false', help='use GCN or not')
    parser.add_argument('--profile', action='store_true', help='log lightweight sampling profiling metrics')
    add_wandb_args(parser)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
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
    feature_name = FeatureDict[args.data_name]
    feature_length = len(kg.G[feature_name].keys())
    print('dataset:{}, feature_length:{}'.format(args.data_name, feature_length))
    args.attr_num = feature_length
    print('args.attr_num:', args.attr_num)
    print('args.entropy_method:', args.entropy_method)

    dataset = load_dataset(args.data_name)
    filename = 'train-data-{}'.format(args.data_name)
    wandb_run = init_wandb(args, job_type='train')
    try:
        train(args, kg, dataset, filename, wandb_run=wandb_run)
    finally:
        finish_wandb(wandb_run)

if __name__ == '__main__':
    main()
