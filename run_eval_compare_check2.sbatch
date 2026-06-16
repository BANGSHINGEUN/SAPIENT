#!/bin/bash
#SBATCH --job-name=eval_cmp_chk2
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/eval_cmp_chk2_%j.out
#SBATCH --error=logs/eval_cmp_chk2_%j.err

set -euo pipefail
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA
export PYTHONUNBUFFERED=1
cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# Tiny 2-tuple sanity check: confirm BOTH checkpoints evaluate the IDENTICAL
# (user, target, p0) tuples and reuse the SAME persona (shared cache).
# persona_verbose_num=2 -> both checkpoints print the persona JSON for both tuples.
python evaluate_persona_compare.py --data_name YELP_STAR --gpu 0 \
    --checkpoints "train-data-YELP_STAR-persona-nr20:130" "train-data-YELP_STAR:100" \
    --user_split --persona_eval_size 2 --persona_verbose_num 2 \
    --cache_decisions --llm_model gpt-5-nano

echo "Done: $(date)"
