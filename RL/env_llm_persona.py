"""Evaluation-only env that swaps SAPIENT's oracle for an LLM persona simulator.

``LLMPersonaRecommendEnv`` subclasses ``MultiChoiceRecommendEnv`` and overrides
only the accept/reject/uncertain decision points, delegating them to an injected
``LLMPersonaSimulator``. The hidden ``target_item`` / ``feature_groundtrue`` are
still computed by the parent (for metrics only) but never reach the LLM.

The original env, training loop and baseline evaluation are untouched.
"""

from RL.env_multi_choice_question import MultiChoiceRecommendEnv


class LLMPersonaRecommendEnv(MultiChoiceRecommendEnv):
    def __init__(self, *args, user_sim=None, allowed_users=None, deadend_penalty=None,
                 deterministic_reset=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.user_sim = user_sim
        # reward given when an episode ends because the candidate pool ran empty
        # (dead end). None -> use the default reward_dict (until_T / cand_none).
        self.deadend_penalty = deadend_penalty
        # When True (test mode), re-seed the global RNG from (user_id, target) right
        # before each reset so the prefer-feature p0 (= random.choice(attrs)) and the
        # initial candidate sampling are a deterministic function of the tuple,
        # independent of how many random draws previous (policy-dependent) episodes
        # consumed. This makes the persona (cached by (user_id, p0)) IDENTICAL across
        # checkpoints in the fair multi-checkpoint comparison.
        self.deterministic_reset = deterministic_reset
        self.allowed_users = set(int(u) for u in allowed_users) if allowed_users is not None else None
        if self.allowed_users is not None:
            self._restrict_to_allowed_users()
        self.user_neutral_feature = []
        # set True for an episode that ends because the candidate pool ran empty
        # (a "dead end" — distinct from max_turn, though both now give until_T).
        self.deadend_end = False
        # cumulative Rule-vs-LLM divergence metrics across the whole eval run
        self.metrics = {
            "feature_total": 0,
            "feature_disagree": 0,   # rule-accept XOR llm-accept
            "feature_uncertain": 0,
            "rec_total": 0,
            "rec_disagree": 0,       # rule-hit XOR persona-accept
            "accept_event_total": 0,  # rec events where persona accepted something
            "nontarget_accept": 0,    # ... and the accepted item is NOT a target
            "target_present_total": 0,  # rec events where a target was in the list
            "target_reject": 0,         # ... yet persona accepted no target
        }

    def _restrict_to_allowed_users(self):
        """Keep only ``allowed_users`` so train/eval are user-disjoint.

        ``mode='train'`` filters the sampling pool (``user_weight_dict``);
        ``mode='test'`` filters the sequential tuple array (``ui_array``).
        """
        import numpy as np
        if self.mode == 'train':
            kept = {u: w for u, w in self.user_weight_dict.items()
                    if int(u) in self.allowed_users}
            assert kept, 'no train users left after allowed_users filtering'
            total = sum(kept.values())
            if total > 0:
                kept = {u: w / total for u, w in kept.items()}
            self.user_weight_dict = kept
            print('[user_split] train pool restricted to {} users'.format(len(kept)))
        elif self.mode == 'test':
            rows = [row for row in self.ui_array if int(row[0]) in self.allowed_users]
            assert rows, 'no test tuples left after allowed_users filtering'
            self.ui_array = np.array(rows, dtype=object)
            print('[user_split] test tuples restricted to {} rows'.format(len(rows)))

    # -- episode lifecycle: build persona right after the parent reset --
    def _after_reset(self):
        self.user_neutral_feature = []
        self.deadend_end = False  # per-episode: did the candidate pool run empty?
        if self.user_sim is not None and self.user_acc_feature:
            p0 = self.user_acc_feature[0]
            self.user_sim.ensure_persona(self.kg, self.user_id, p0)

    def reset(self, embed=None):
        self.user_neutral_feature = []  # cleared *before* parent calls overrides
        self._maybe_seed_for_tuple()
        out = super().reset(embed)
        self._after_reset()
        return out

    def _maybe_seed_for_tuple(self):
        """Deterministically seed the RNG from the next test tuple's (user, target).

        Only active when ``deterministic_reset`` is on and we are in test mode with
        a tuple cursor. The parent ``reset()`` reads ``ui_array[self.test_num]``, so
        we peek the same row here and seed before it draws ``random.choice(attrs)``.
        """
        if not self.deterministic_reset or self.mode != 'test':
            return
        if getattr(self, 'ui_array', None) is None or self.test_num >= len(self.ui_array):
            return
        import random
        import numpy as np
        row = self.ui_array[self.test_num]
        user_id = int(row[0])
        target = row[1]
        try:
            tsum = sum(int(t) for t in target)
        except TypeError:
            tsum = int(target)
        s = (user_id * 1000003 + tsum) % (2 ** 31)
        random.seed(s)
        np.random.seed(s)

    def reset_by_user_id_and_state(self, user_id, acc_feature, current_target_item, embed=None):
        self.user_neutral_feature = []
        out = super().reset_by_user_id_and_state(user_id, acc_feature, current_target_item, embed)
        self._after_reset()
        return out

    def reset_by_user_id(self, user_id, embed=None):
        self.user_neutral_feature = []
        out = super().reset_by_user_id(user_id, embed)
        self._after_reset()
        return out

    # -- feature questions: LLM decides accept/reject/uncertain ---------
    def _ask_update(self, asked_features):
        if self.user_sim is None:
            return super()._ask_update(asked_features)

        done = 0
        reward = 0
        acc_rej = False
        self.conver_his[self.cur_conver_step] = self.history_dict['ask_fail']

        resp = self.user_sim.respond_ask(asked_features)
        accepted = set(resp["accepted_ids"])
        rejected = set(resp["rejected_ids"])
        uncertain = set(resp["uncertain_ids"])

        for f in asked_features:
            rule_accept = f in self.feature_groundtrue
            llm_accept = f in accepted
            self.metrics["feature_total"] += 1
            if f in uncertain:
                self.metrics["feature_uncertain"] += 1
            if rule_accept != llm_accept:
                self.metrics["feature_disagree"] += 1

        for f in asked_features:
            if f in accepted:
                acc_rej = True
                self.user_acc_feature.append(f)
                self.cur_node_set.append(f)
                reward += self.reward_dict['ask_suc']
                self.conver_his[self.cur_conver_step] = self.history_dict['ask_suc']
                if self.classify and f not in self.kg.G['user'][self.user_id]['acc']:
                    self.user_special_acc_feature.append(f)
            elif f in rejected:
                if self.classify and f in self.kg.G['user'][self.user_id]['acc']:
                    self.user_special_rej_feature.append(f)
                self.user_rej_feature.append(f)
                reward += self.reward_dict['ask_fail']
            else:  # uncertain / neutral: do not touch P+ or P-, no candidate prune
                self.user_neutral_feature.append(f)

        if self.cand_items == []:
            done = 1
            reward = (self.deadend_penalty if self.deadend_penalty is not None
                      else self.reward_dict['cand_none'])
            self.deadend_end = True  # pool emptied via feature rejections
        return reward, done, acc_rej

    # -- candidate prune follows accepted features, not groundtruth -----
    def _update_cand_items(self, asked_feature, acc_rej):
        if self.user_sim is None:
            return super()._update_cand_items(asked_feature, acc_rej)

        acc_item = []
        rej_item = []
        accepted_set = set(self.user_acc_feature)
        for fea in asked_feature:
            if fea in accepted_set:  # was: `in self.feature_groundtrue`
                print('=== ask acc {}: update cand_items'.format(fea))
                feature_items = self.kg.G['feature'][fea]['belong_to']
                cand_items = set(self.cand_items) & set(feature_items)
                acc_item += list(cand_items)
        if len(acc_item) == 0:
            cand_items = list(set(self.cand_items) - (set(self.cand_items) & set(rej_item)))
        else:
            cand_items = list(set(acc_item) - (set(acc_item) & set(rej_item)))
        if len(cand_items) != 0:
            self.cand_items = cand_items
        cand_item_score = self._item_score()
        item_score_tuple = list(zip(self.cand_items, cand_item_score))
        sort_tuple = sorted(item_score_tuple, key=lambda x: x[1], reverse=True)
        self.cand_items, self.cand_item_score = zip(*sort_tuple)

    # -- neutral features should not be re-asked ------------------------
    def _updata_reachable_feature(self):
        super()._updata_reachable_feature()
        if self.user_neutral_feature:
            neutral = set(self.user_neutral_feature)
            self.reachable_feature = [f for f in self.reachable_feature if f not in neutral]
            # keep neutral features out of the item-feature graph too, otherwise
            # _get_state() looks them up in `idx` (built from cur_node +
            # reachable_feature only) and raises KeyError.
            for item in self.item_feature_pair:
                self.item_feature_pair[item] = [
                    f for f in self.item_feature_pair[item] if f not in neutral
                ]

    # -- recommendation: persona decides; rule hit tracked for metrics --
    def _recommend_update(self, recom_items):
        if self.user_sim is None:
            return super()._recommend_update(recom_items)

        print('-->action: recommend items')
        self.cand_items = list(self.cand_items)
        self.cand_item_score = list(self.cand_item_score)

        target_set = set(self.target_item)
        rule_hit = any(i in recom_items for i in self.target_item)
        target_in_list = bool(target_set & set(recom_items))

        resp = self.user_sim.respond_rec(recom_items)
        accepted = [i for i in resp["accepted_ids"] if i in recom_items]
        success = len(accepted) > 0

        # --- metrics ---
        self.metrics["rec_total"] += 1
        if rule_hit != success:
            self.metrics["rec_disagree"] += 1
        if success:
            self.metrics["accept_event_total"] += 1
            if accepted[0] not in target_set:
                self.metrics["nontarget_accept"] += 1
        if target_in_list:
            self.metrics["target_present_total"] += 1
            if not (set(accepted) & target_set):
                self.metrics["target_reject"] += 1

        if success:
            acc_item = accepted[0]
            reward = self.reward_dict['rec_suc']
            self.conver_his[self.cur_conver_step] = self.history_dict['rec_scu']
            tmp_score = []
            for item in recom_items:
                idx = self.cand_items.index(item)
                tmp_score.append(self.cand_item_score[idx])
            self.cand_items = recom_items
            self.cand_item_score = tmp_score
            done = recom_items.index(acc_item) + 1
        else:
            reward = self.reward_dict['rec_fail']
            self.conver_his[self.cur_conver_step] = self.history_dict['rec_fail']
            # ALWAYS drop the rejected items (no `len > rec_num` guard). The parent
            # guard relies on the oracle invariant "target is always in cand_items"
            # so a small pool is bound to succeed; the persona prunes by its own
            # accepted features and can prune the target out, so a collapsed pool
            # keeps failing. Without removal the agent re-recommends the SAME dead
            # item every turn until max_turn -> floods the replay buffer with ~10
            # near-identical (collapsed-state, recommend, -0.1) transitions, biasing
            # training. Remove + end the episode when nothing is left.
            for item in recom_items:
                if item in self.item_feature_pair:
                    del self.item_feature_pair[item]
                if item in self.cand_items:
                    idx = self.cand_items.index(item)
                    self.cand_items.pop(idx)
                    self.cand_item_score.pop(idx)
            if len(self.cand_items) == 0:
                # Dead end: no items left to recommend. This is a *final*
                # recommendation failure, equivalent to running out of turns, so it
                # gets the SAME penalty as max_turn (until_T) — not a single small
                # rec_fail — and ends the episode.
                reward = (self.deadend_penalty if self.deadend_penalty is not None
                          else self.reward_dict['until_T'])
                self.conver_his[self.cur_conver_step] = self.history_dict['until_T']
                done = 1
                self.deadend_end = True  # pool emptied via recommendation rejections
            else:
                done = 0
        return reward, done

    # -- step copied verbatim from parent; ONLY the large-feature gate --
    #    is rerouted through the persona simulator.
    def step(self, action, sorted_actions, embed=None):
        if embed is not None:
            self.ui_embeds = embed[:self.user_length + self.item_length]
            self.feature_emb = embed[self.user_length + self.item_length:]

        done = 0
        print('---------------step:{}-------------'.format(self.cur_conver_step))

        if self.cur_conver_step == self.max_turn:
            reward = self.reward_dict['until_T']
            self.conver_his[self.cur_conver_step - 1] = self.history_dict['until_T']
            print('--> Maximum number of turns reached !')
            done = 1
        elif len(self.acc_large_fea) == 0 and self.data_name != 'MOVIE':
            reward = 0
            self.conver_his[self.cur_conver_step] = self.history_dict['ask_large_fail']
            score = {}
            large_small = {}
            for i in range(len(sorted_actions)):
                act = sorted_actions[i]
                if act < self.user_length + self.item_length:
                    continue
                small_fea = self._map_to_old_id(act)
                large = self.small_feature_to_large[small_fea]
                if large in score:
                    score[large] += 1 / (i + 1)
                    large_small[large].append(small_fea)
                else:
                    score[large] = 0.0
                    large_small[large] = []
                    score[large] += 1 / (i + 1)
                    large_small[large].append(small_fea)
            for large_score in sorted(score.items(), key=lambda x: -x[1])[:self.ask_large_fea_num]:
                large = large_score[0]
                if large not in self.asked_large_fea:
                    self.asked_large_fea.append(large)
                    # >>> only change vs. parent: persona judges the broad category
                    if self.user_sim is not None:
                        accept_large = self.user_sim.respond_ask_large(large, large_small[large])["accepted"]
                    else:
                        accept_large = large in self.large_feature_groundtrue
                    # <<<
                    if accept_large:
                        reward += self.reward_dict['ask_large_suc']
                        self.conver_his[self.cur_conver_step] = self.history_dict['ask_large_suc']
                        self.acc_large_fea.append(large)
                    else:
                        reward += self.reward_dict['ask_large_fail']
                        self.rej_large_fea.append(large)
            if self.classify:
                for fea in self.kg.G['user'][self.user_id]['acc']:
                    if self.small_feature_to_large[fea] in self.rej_large_fea:
                        self.user_special_rej_feature.append(fea)
            cand_items = []
            for item in self.cand_items:
                smalls = self.kg.G['item'][item]['belong_to']
                larges = set([self.small_feature_to_large[x] for x in smalls])
                if larges & set(self.acc_large_fea) != set():
                    cand_items.append(item)
            if len(cand_items) != 0:
                self.cand_items = cand_items
            cand_item_score = self._item_score()
            item_score_tuple = list(zip(self.cand_items, cand_item_score))
            sort_tuple = sorted(item_score_tuple, key=lambda x: x[1], reverse=True)
            self.cand_items, self.cand_item_score = zip(*sort_tuple)
        elif action >= self.user_length + self.item_length:
            asked_feature = []
            for i in range(len(sorted_actions)):
                act = sorted_actions[i]
                if act < self.user_length + self.item_length:
                    continue
                else:
                    asked_feature.append(self._map_to_old_id(act))
            asked_feature = asked_feature[:self.cand_num]
            reward, done, acc_rej = self._ask_update(asked_feature)
            self._update_cand_items(asked_feature, acc_rej)
        else:
            recom_items = []
            recom_items_gnn_id = []
            for act in sorted_actions:
                if act < self.user_length + self.item_length:
                    recom_items_gnn_id.append(act)
                    recom_items.append(self._map_to_old_id(act))
                    if len(recom_items) == self.rec_num:
                        break
            reward, done = self._recommend_update(recom_items)
            if reward > 0:
                print('-->Recommend successfully!')
            else:
                self.rej_item += recom_items_gnn_id
                print('-->Recommend fail !')

        self._updata_reachable_feature()

        print('reachable_feature num: {}'.format(len(self.reachable_feature)))
        print('cand_item num: {}'.format(len(self.cand_items)))

        self._update_feature_entropy()
        if len(self.reachable_feature) != 0:
            reach_fea_score = self._feature_score()

            max_ind_list = []
            for k in range(self.cand_num):
                max_score = max(reach_fea_score)
                max_ind = reach_fea_score.index(max_score)
                reach_fea_score[max_ind] = 0
                if max_ind in max_ind_list:
                    break
                max_ind_list.append(max_ind)
            max_fea_id = [self.reachable_feature[i] for i in max_ind_list]
            [self.reachable_feature.remove(v) for v in max_fea_id]
            [self.reachable_feature.insert(0, v) for v in max_fea_id[::-1]]

        self.cur_conver_step += 1
        # On a terminal step both the train and eval loops discard next_state
        # (`if done: next_state = None`), so its value is unused. _get_state() builds
        # a sparse item-feature graph that crashes when cand_items is empty (no edges
        # -> empty index tensor) — which now happens when the dead-end fix above
        # empties the pool. Skip it on terminal steps; _get_cand()/_get_action_space()
        # are safe on empty lists. (No training-data change: done already => None.)
        if done:
            return None, self._get_cand(), self._get_action_space(), reward, done
        return self._get_state(), self._get_cand(), self._get_action_space(), reward, done
