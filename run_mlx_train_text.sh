#!/bin/bash

# Run MLX LoRA training for Qwen2.5-32B-Instruct (Round 3 - Hybrid Data)
# Using mlx_data_v3 (Round 1 Monologues + Round 2 Filtered Q&A)

# Generate timestamped filename
timestamp=$(date +%Y%m%d_%H%M%S)
adapter_file="adapters_32b_text_${timestamp}.npz"

python3 step2_finetune_mlx.py \
    --model mlx-community/Qwen2.5-32B-Instruct-4bit \
    --data "./mlx_data_text" \
    --batch-size 1 \
    --lora-layers 12 \
    --iters 28000 \
    --learning-rate 1e-5 \
    --steps-per-report 10 \
    --steps-per-eval 200 \
    --val-batches 10 \
    --save-every 1000 \
    --adapter-file "${adapter_file}" \
    --max-seq-length 8192 \
    --grad-checkpoint \
    --resume-adapter adapters_32b.npz
