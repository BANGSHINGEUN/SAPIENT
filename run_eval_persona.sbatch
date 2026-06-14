#!/bin/bash
#SBATCH --job-name=eval_persona
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/eval_persona_%j.out
#SBATCH --error=logs/eval_persona_%j.err

set -euo pipefail

# conda 활성화
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi

python evaluate_persona.py --data_name YELP_STAR --load_rl_epoch 100 --gpu 0 \
    --llm_model gpt-4o-mini --persona_eval_size 3

echo "Done: $(date)"
