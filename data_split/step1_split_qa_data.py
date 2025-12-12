"""
脚本名称: step1_split_qa_data.py
功能说明: 
这是一个数据集切分工具（适用于问答/对话数据）。
它读取清洗好的 SFT (Supervised Fine-Tuning) 问答数据，随机打乱后划分为训练集和验证集。
这些数据将用于第二阶段的对话微调，使模型具备指令跟随和特定人设的对话能力。
"""
import json
import random
import os

def split_dataset(input_file, output_dir, train_ratio=0.95):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    random.shuffle(lines)
    
    split_idx = int(len(lines) * train_ratio)
    train_data = lines[:split_idx]
    valid_data = lines[split_idx:]
    
    with open(os.path.join(output_dir, 'train.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(train_data)
        
    with open(os.path.join(output_dir, 'valid.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(valid_data)
        
    print(f"Total lines: {len(lines)}")
    print(f"Train lines: {len(train_data)}")
    print(f"Valid lines: {len(valid_data)}")

if __name__ == "__main__":
    # Ensure input file path is correct as per user's environment in previous steps
    split_dataset('/Users/ryan/DevLab/文本清洗python/chat_data/train_finalGemma_27b_data.jsonl', 
    '../mlx_data_gemma')
