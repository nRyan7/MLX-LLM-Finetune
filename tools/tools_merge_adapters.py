"""
脚本名称: tools_merge_adapters.py
功能说明: 
这是一个 Adapter 权重合并工具。
它允许将两个不同的 LoRA Adapter 按指定权重 (alpha) 进行线性插值合并。
可用于模型融合实验，例如混合“知识能力”和“对话能力”的权重。
"""
import mlx.core as mx
import numpy as np
import argparse

def merge_adapters(file1, file2, output_file, alpha=0.5):
    print(f"Loading {file1}...")
    w1 = mx.load(file1)
    print(f"Loading {file2}...")
    w2 = mx.load(file2)
    
    merged = {}
    keys1 = set(w1.keys())
    keys2 = set(w2.keys())
    
    all_keys = keys1.union(keys2)
    
    print(f"Merging weights with alpha={alpha} (weight for file2)...")
    
    for k in all_keys:
        if k in w1 and k in w2:
            # Average the weights: (1-alpha)*w1 + alpha*w2
            # Default alpha=0.5 means simple average
            merged[k] = (1 - alpha) * w1[k] + alpha * w2[k]
        elif k in w1:
            print(f"Warning: Key {k} only in {file1}")
            merged[k] = w1[k]
        else:
            print(f"Warning: Key {k} only in {file2}")
            merged[k] = w2[k]
            
    print(f"Saving merged weights to {output_file}...")
    mx.savez(output_file, **merged)
    print("Done.")

if __name__ == "__main__":
    merge_adapters(
        "../adapter_file/adapters_32b.npz", 
        "../adapters_32b_qa_20251208_153848_step_16000.npz", 
        "../Dialogue (80%) vs Knowledge (20%)_32b_test_merged.npz",
        alpha=0.8  # Give more weight to Dialogue (80%) vs Knowledge (20%)
    )
