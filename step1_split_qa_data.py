"""
Step 1 (QA): 问答数据划分 (Split QA Data)

功能说明：
此脚本用于将清洗后的问答数据 (SFT Data) 划分为训练集和验证集。
适用于第二阶段对话微调 (Dialogue Fine-tuning) 的数据准备。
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
    split_dataset('/Volumes/SSD/TrainingData/自然语言模型/xlm-data/sft_dataset_final_clean.jsonl', 
    'mlx_data_qa')
