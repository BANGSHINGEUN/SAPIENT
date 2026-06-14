"""Deterministic user-disjoint train/test split for persona-based training.

The baseline dataset splits *interactions*, not *users*: the same ``user_id``
appears in both ``train.pkl`` and ``test.pkl`` (≈100% overlap). Because the LLM
persona is an identity attached to a ``user_id``, training and evaluating on the
same user would leak the persona. This module partitions the user universe into
two disjoint sets so post-training uses ``train_users`` only and persona
evaluation uses ``test_users`` only.

The split is computed once with a fixed seed and persisted to
``TMP_DIR[data]/persona_user_split.json`` so training and evaluation share the
exact same partition (reproducible). It never modifies the raw data files.
"""

import json
import os
import pickle
import random

from utils import DATA_DIR, TMP_DIR


def _split_path(data_name):
    return os.path.join(TMP_DIR[data_name], 'persona_user_split.json')


def _pkl_user_ids(data_name, pkl_name):
    with open(os.path.join(DATA_DIR[data_name], 'UI_data', pkl_name), 'rb') as f:
        u_multi = pickle.load(f)
    return {int(k) for k in u_multi.keys()}


def load_or_make_user_split(data_name, test_frac=0.2, seed=0):
    """Return ``(train_users, test_users)`` as disjoint ``set[int]``.

    Loads a cached split if present (ignoring the args, so the partition stays
    stable across runs); otherwise builds one from the intersection of
    ``train.pkl`` and ``test.pkl`` user ids, shuffled deterministically by
    ``seed``, holding out ``test_frac`` of users for evaluation.
    """
    path = _split_path(data_name)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            obj = json.load(f)
        train_users = set(obj['train_users'])
        test_users = set(obj['test_users'])
        print('[user_split] loaded {} (train={}, test={})'.format(
            path, len(train_users), len(test_users)))
        return train_users, test_users

    # Users that have tuples in BOTH train.pkl and test.pkl, so train users have
    # training targets and test users have evaluation targets.
    universe = sorted(_pkl_user_ids(data_name, 'train.pkl')
                      & _pkl_user_ids(data_name, 'test.pkl'))
    rng = random.Random(seed)
    rng.shuffle(universe)
    n_test = int(len(universe) * test_frac)
    test_users = set(universe[:n_test])
    train_users = set(universe[n_test:])
    assert not (train_users & test_users), 'train/test users must be disjoint'

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({
            'data_name': data_name,
            'test_frac': test_frac,
            'seed': seed,
            'train_users': sorted(train_users),
            'test_users': sorted(test_users),
        }, f)
    print('[user_split] created {} (universe={}, train={}, test={})'.format(
        path, len(universe), len(train_users), len(test_users)))
    return train_users, test_users
