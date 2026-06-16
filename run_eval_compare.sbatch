#!/bin/bash
#SBATCH --job-name=eval_compare
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/eval_compare_%j.out
#SBATCH --error=logs/eval_compare_%j.err

set -euo pipefail
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA
export PYTHONUNBUFFERED=1
cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# Fair comparison: ONE shared persona (shared user_sim caches) + ONE shared test_env
# (identical tuples in identical order) for both checkpoints.
# nr20 post-trained (ep130) vs baseline (ep100). cache_decisions ON -> context-free
# deterministic persona shared across checkpoints (no warming asymmetry).
# Prints a full metric-by-checkpoint table (SR, reward, deadend_rate, all divergence rates).
# First pass: 30 tuples.
python evaluate_persona_compare.py --data_name YELP_STAR --gpu 0 \
    --checkpoints "train-data-YELP_STAR-persona-nr20:130" "train-data-YELP_STAR:100" \
    --user_split --persona_eval_size 30 --persona_verbose_num 10 \
    --cache_decisions --llm_model gpt-5-nano \
    --wandb --wandb_run_name eval_compare_nr20_vs_baseline_30

echo "Done: $(date)"
