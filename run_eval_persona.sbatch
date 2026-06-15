#!/bin/bash
#SBATCH --job-name=eval_persona
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_persona_%j.out
#SBATCH --error=logs/eval_persona_%j.err

set -euo pipefail

# conda 활성화
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1   # stream stdout live so dialog/progress show in .out

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
# diagnostic only — must not abort the job (set -e) if a node mis-reports GPUs
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# gpt-5-nano persona eval on the HELD-OUT test users only (--user_split).
# persona_verbose_num == persona_eval_size so EVERY eval episode's dialog is printed
# to console AND saved to logs/persona_eval_*.log.
# (loads baseline epoch-100; to eval a persona checkpoint add e.g.
#  --load_filename train-data-YELP_STAR-persona --load_rl_epoch 145)
python evaluate_persona.py --data_name YELP_STAR --load_rl_epoch 100 --gpu 0 \
    --llm_model gpt-5-nano --persona_eval_size 10 --persona_verbose_num 10 \
    --user_split

echo "Done: $(date)"
