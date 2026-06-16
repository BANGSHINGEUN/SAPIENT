#!/bin/bash
#SBATCH --job-name=eval_baseline
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_baseline_%j.out
#SBATCH --error=logs/eval_baseline_%j.err

set -euo pipefail
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA
export PYTHONUNBUFFERED=1
cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# Persona eval (100 held-out test tuples) of the baseline epoch-100 checkpoint
# (load_filename default = train-data-YELP_STAR). Comparison reference vs nr20.
python evaluate_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 \
    --user_split --persona_eval_size 100 --persona_verbose_num 10 \
    --cache_decisions --llm_model gpt-5-nano \
    --wandb --wandb_run_name eval_baseline_ep100

echo "Done: $(date)"
