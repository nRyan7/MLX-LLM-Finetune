#!/bin/bash

# 脚本名称: run_gemma_2_27b.sh
# 功能说明: 
# 这是一个特定模型 (Gemma 2 27B) 的训练启动脚本。
# 它配置了具体的超参数 (如 batch size, learning rate)，指定了本地量化模型的路径，以及数据集位置。
# 运行此脚本将开始针对 Gemma 2 27B 模型的微调流程。

# Force use of the correct token
# export HF_TOKEN="your_token_here"

echo "Starting Gemma 2 27B (Local 4-bit) Fine-tuning..."

# Generate timestamped filename
timestamp=$(date +%Y%m%d_%H%M%S)
adapter_file="adapters_gemma_27b_local_${timestamp}.npz"

python train_gemma_safe.py \
    --model /Volumes/SSD/hf-cache/hub/gemma-2-27b-it-local-4bit \
    --train \
    --grad-checkpoint \
    --data ../mlx_data_gemma \
    --batch-size 1 \
    --num-layers 16 \
    --iters 1200 \
    --learning-rate 1e-5 \
    --max-seq-length 4096 \
    --save-every 200 \
    --adapter-path "../${adapter_file}"
