"""
Tools: 合并适配器 (Merge Adapters)

功能说明：
此脚本是一个可选工具，用于将训练好的 LoRA 适配器权重合并回基础模型。
注意：在 MLX 中通常是在加载时动态合并，此脚本可能用于创建新的权重文件或合并多阶段训练的 adapter。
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
    merge_adapters("adapters_32b.npz", "adapters_32b_v2.npz", "adapters_32b_merged.npz")
