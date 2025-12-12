"""
脚本名称: step1_split_text_data.py
功能说明: 
这是一个数据集切分工具（适用于纯文本数据）。
它读取原始的 JSONL 语料文件，进行随机打乱，并按照指定的比例 (如 9:1) 划分为训练集 (train.jsonl) 和验证集 (valid.jsonl)。
生成的数据集可直接被 MLX 框架加载用于 Text Completion 任务训练。
"""
import json
import os
import random

# --- 配置参数 ---
INPUT_FILE = '/Volumes/SSD/TrainingData/自然语言模型/xlm-data/v2-data.jsonl'
OUTPUT_DIR = '../mlx_data_text'
TRAIN_RATIO = 0.9  # 90% 训练，10% 验证

def process_corpus_for_mlx(input_file, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"--- 1. 读取数据: {input_file} ---")
    
    all_data = []
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    if 'text' in item:
                        all_data.append(item)
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        return

    print(f"--- 2. 数据统计 ---")
    total_count = len(all_data)
    print(f"总样本数: {total_count}")

    if total_count == 0:
        print("未找到有效数据。")
        return

    # 打乱数据
    random.shuffle(all_data)

    # 划分训练集和验证集
    split_idx = int(total_count * TRAIN_RATIO)
    train_data = all_data[:split_idx]
    valid_data = all_data[split_idx:]

    print(f"训练集: {len(train_data)}")
    print(f"验证集: {len(valid_data)}")

    # 保存文件
    train_path = os.path.join(output_dir, "train.jsonl")
    valid_path = os.path.join(output_dir, "valid.jsonl")

    with open(train_path, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with open(valid_path, 'w', encoding='utf-8') as f:
        for item in valid_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"--- 3. 完成 ---")
    print(f"数据已保存到: {output_dir}")

if __name__ == "__main__":
    process_corpus_for_mlx(INPUT_FILE, OUTPUT_DIR)
