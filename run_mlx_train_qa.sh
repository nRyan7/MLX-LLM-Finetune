#!/bin/bash

# 运行微调脚本 (32B 4-bit 量化版) - 第二轮对话训练
# 32B 模型权重约需 19GB，加上训练开销，64GB 内存应该足够支持 8192 长度。

# 设置 HF 缓存路径
export HF_HUB_CACHE="/Volumes/SSD/hf-cache"

# Generate timestamped filename
timestamp=$(date +%Y%m%d_%H%M%S)
adapter_file="adapters_32b_qa_${timestamp}.npz"

python step2_finetune_mlx.py \
    --model "mlx-community/Qwen2.5-32B-Instruct-4bit" \
    --data "./mlx_data_qa" \
    --batch-size 2 \
    --lora-layers 16 \
    --iters 27000 \
    --learning-rate 1e-5 \
    --max-seq-length 8192 \
    --steps-per-save 100 \
    --adapter-file "${adapter_file}"
