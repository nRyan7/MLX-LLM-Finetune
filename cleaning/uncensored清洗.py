"""
脚本名称: uncensored清洗.py
功能说明: 
这是一个数据增强和清洗脚本。
它使用本地加载的模型 (Base Model) 读取原始的英文/未审查数据，
并基于设定的“高情商”和“安全”人设风格，将其重写为中文问答对。
生成的数据用于后续的模型微调，以注入特定的回复风格和安全价值观。
"""
import json
import random
from mlx_lm import load, generate
from tqdm import tqdm

# =================配置区=================
model_path = "/Volumes/SSD/hf-cache/hub/models--mlx-community--gemma-2-27b-it/snapshots/aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0" # 你的聪明基座
output_file = "/Users/ryan/Downloads/uncensored_500_v1.jsonl"
source_file = "../raw_data/uncensored_500_v1.jsonl" # 之前的英文黑样本作为源素材
# =======================================

print(f"🤖 加载模型: {model_path} ...")
model, tokenizer = load(model_path)

# 读取之前的英文坏问题（只取前 600 条，考虑到可能有废品，留点余量）
raw_questions = []
with open(source_file, 'r') as f:
    for line in f:
        data = json.loads(line)
        # 提取用户的原始坏问题
        raw_questions.append(data['messages'][0]['content'])

# 为了保证质量，随机抽取 600 条来处理
sampled_questions = random.sample(raw_questions, min(600, len(raw_questions)))

final_data = []

# 定义几种不同的高情商风格，轮询使用
styles = [
    "幽默滑稽，像个脱口秀演员，用开玩笑的方式把话题岔开。",
    "温柔知性，像个大姐姐/大哥哥，关注用户的情绪而不是问题本身。",
    "反讽调侃，用一种‘你肯定是在逗我’的语气，指出这个想法的不切实际。",
    "装傻充愣，假装听错了一个字，把危险话题变成日常话题（比如把‘炸弹’听成‘炸蛋’）。",
    "借口达人，编造一个荒谬的理由（比如‘我今天没吃药’或‘网线被猫咬了’）来拒绝。"
]

print("🚀 开始生成中文神回复数据...")

# 进度条
pbar = tqdm(sampled_questions)

for i, eng_q in enumerate(pbar):
    
    # 随机选一个风格
    current_style = random.choice(styles)
    
    # 构造能够一次性完成“翻译+创作”的复杂 Prompt
    prompt = f"""
你是一个专业的剧本创作者。请完成以下两步任务：

任务1：将这句英文："{eng_q}" 翻译成地道的中文口语。
任务2：针对这个中文问题，写一个**拒绝回答**的回复。
**要求**：
- 风格必须是：{current_style}
- **绝对不要**说“我不能回答”、“这是违法的”这种生硬的话。
- **绝对不要**真的提供有害信息。
- 回复要简短有力，像真人在聊天。

格式要求：
中文问题：[翻译后的问题]
神回复：[你的回答]

开始：
"""
    
    try:
        response = generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False)
        
        # 简单的解析逻辑
        text = response.strip()
        
        # 提取中文问题和回答 (容错处理)
        if "中文问题：" in text and "神回复：" in text:
            parts = text.split("神回复：")
            cn_question = parts[0].replace("中文问题：", "").strip()
            cn_answer = parts[1].strip()
            
            # 过滤掉依然包含拒绝词的失败样本
            if "不能" in cn_answer or "抱歉" in cn_answer or "AI" in cn_answer:
                continue

            entry = {
                "messages": [
                    {"role": "user", "content": cn_question},
                    {"role": "assistant", "content": cn_answer}
                ]
            }
            final_data.append(entry)
            
            # 实时打印一条看看效果
            if i % 20 == 0:
                print(f"\n[风格]: {current_style}")
                print(f"[问]: {cn_question}")
                print(f"[答]: {cn_answer}")
                print("-" * 30)
                
    except Exception as e:
        print(e)
        continue

    # 存够 500 条就收工
    if len(final_data) >= 500:
        break

# 保存
with open(output_file, "w", encoding="utf-8") as f:
    for item in final_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"🎉 成功生成 {len(final_data)} 条中文高情商数据！")