#!/bin/bash
#SBATCH --job-name=train_persona_nr20
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_nr20_%j.out
#SBATCH --error=logs/train_persona_nr20_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# num_rollouts=20 (SAPIENT original) + context-free decision caching.
# Rationale: MCTS tree + listwise policy ranking need enough trajectories per user;
# --cache_decisions makes the persona a deterministic function of (user, feature/item)
# so the 20 rollouts of a user share/cache decisions (cheap) and give a CLEAN reward
# signal (same path -> same reward). sample_times=60 -> 3 users/epoch x 20 rollouts.
# Saves to train-data-YELP_STAR-persona-nr20-epoch-N.tar; W&B run persona_nr20.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 130 \
    --sample_times 60 --num_rollouts 20 \
    --eval_num 5 --save_num 5 \
    --save_suffix=-persona-nr20 \
    --cache_decisions \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_nr20

echo "Done: $(date)"
