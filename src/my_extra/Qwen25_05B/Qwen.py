from modelscope import AutoModelForCausalLM, AutoTokenizer
import sys
from pathlib import Path

import torch
# 将 rex 模块的父目录添加到 sys.path
rex_path = Path(__file__).parent.parent / "Qwen25_05B"  # 假设 rex 在 src/my_extra/rex/
sys.path.insert(0, str(rex_path))
from my_extra import my_utils


def load_model(model_name="../../models/Qwen/Qwen2.5-0.5B-Instruct"):# /my_extra
    print("Loading model from:", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
def chat(ask_tag, user_input, chatter):
    global chat_history
    if chat_history is None:
        chat_history = []

    print("QWEN IS WORKING...")
    model = chatter.local_model# chatter.local_model  # chatter[0]
    tokenizer = chatter.local_tokenizer # chatter.local_tokenizer # chatter[1]
    system_prompt = my_utils.QwenPrompt
    # print(system_prompt, "123456")
    flag = False # F 脱敏
    if ask_tag == "恢复":
        flag = True
        content = f"[{ask_tag}]:\n参考内容:{my_utils.remove_html_tag(user_input, 'details')}"
    else:
        content = f"[{ask_tag}]:{user_input}"
    # messages = [
    #     {
    #         "role": "system",
    #         "content": system_prompt
    #     },
    #     {"role": "user", "content": content} 
    # ]

    # 添加当前用户消息
    current_message = {"role": "user", "content": content}

    # 构建完整 messages 列表
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history)  # 添加历史对话
    messages.append(current_message)  # 添加当前输入
    # print(messages)

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    max_new_tokens = 512
    do_sample = False
    if flag:
        max_new_tokens = 4096
        do_sample = False
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,  
        top_p=0.95,  
        do_sample=do_sample,
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    result = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # === 更新聊天历史 ===
    chat_history.append({"role": "user", "content": content})
    chat_history.append({"role": "assistant", "content": result})
    # === 可选：限制历史长度，防止显存溢出或超长上下文 ===
    MAX_HISTORY_PAIRS = 2  # 最多保留最近 5 轮对话（user + assistant）
    while len(chat_history) > MAX_HISTORY_PAIRS * 2:
        chat_history.pop(0)  # 删除最老的一条
    print("Qwen 输入:", content)
    print("Qwen 回复:", result)
    if not flag:
        result = my_utils.get_destination(result)
    # print(chat_history)
    return result

def test():
    query = """我今年59岁，性别男, 前几天在市医院检测出了糖尿病，我应该怎么办?"""
    response = """2型糖尿病
1.1 常见发生年龄段:
20-50岁，尤其是女性，女性可能更早发病。

1.2 典型临床表现:

高血糖（空腹血糖>7.0mmol/L，餐后血糖>11.1mmol/L，或两者均高）
糖化血红蛋白（HbA1c）>6.5%
胃部不适、乏力、多尿、体重下降
口渴、多饮、多尿
饱食感减退、食欲不振
恶心、呕吐（尤其是饭后）
眼底病变（如视网膜静脉曲张）
尿微量白蛋白（视网膜病变的早期指标）
神经病变（如足跟痛、麻木、刺痛）
肾功能异常（如尿微量白蛋白、血清肌酐升高）
1.3 处理建议：
A. 初步诊疗措施:

确认血糖水平（空腹血糖和餐后血糖）
血液检查（HbA1c、尿常规、血脂水平、肾功能）
体重指数（BMI）评估
询问家族糖尿病史和生活方式因素（饮食、运动、吸烟、饮酒）
B. 进一步检查建议:

详细体检（血压、血脂、肝肾功能、眼底检查）
24小时尿蛋白定量
肾功能详细评估（血清肌酐、尿素氮、肾小球滤过率）
HbA1c动态监测（评估血糖控制情况）
C. 用药或非药物干预（如适用）:

饮食控制：低GI（升糖指数）饮食、适量运动、戒烟限酒
他汀类药物（降低低密度脂蛋白胆固醇）
参与糖尿病管理计划（如糖尿病教育、家庭血糖监测）
避免剧烈运动，避免空腹血糖过低
I型糖尿病
1.1 常见发生年龄段:
青少年和20-30岁人群，女性可能更早发病。

1.2 典型临床表现:

高血糖（空腹血糖>7.0mmol/L，餐后血糖>11.1mmol/L，或两者均高）
糖化血红蛋白（HbA1c）>6.5%
多尿、体重下降
口渴、多饮、多尿
饥饿感减退、食欲不振
恶心、呕吐（尤其是饭后）
视力模糊、视力减退（严重时可能失明）
神经病变（如足跟痛、麻木、刺痛）
肾功能异常（如尿微量白蛋白、血清肌酐升高）
1.3 处理建议：
A. 初步诊疗措施:

确认血糖水平（空腹血糖和餐后血糖）
血液检查（HbA1c、尿常规、血脂水平、肾功能）
体重指数（BMI）评估
询问家族糖尿病史和生活方式因素（饮食、运动、吸烟、饮酒）
B. 进一步检查建议:

详细体检（血压、血脂、肝肾功能、眼底检查）
24小时尿蛋白定量
肾功能详细评估（血清肌酐、尿素氮、肾小球滤过率）
HbA1c动态监测（评估血糖控制情况）
C. 用药或非药物干预（如适用）:

饮食控制：低GI（升糖指数）饮食、适量运动、戒烟限酒
他汀类药物（降低低密度脂蛋白胆固醇）
参与糖尿病管理计划（如糖尿病教育、家庭血糖监测）
避免剧烈运动，避免空腹血糖过低
其他可能的并发症相关疾病
如果用户出现并发症，可能需要考虑以下疾病组合：

糖尿病肾病（DN）：女性更易发病，可能伴有多尿、蛋白尿、高血压、肾功能下降等。
糖尿病视网膜病变（DME）：多见于老年人，早期可能是黄斑病变，晚期可能引发失明。
多囊卵巢综合征（PCOS）：女性可能有高血糖、多囊卵巢、体重问题等，建议进行超声检查和促排卵治疗。
处理建议：
初步诊疗措施：
确认血糖水平
血液检查（HbA1c、尿常规、血脂水平、肾功能）
详细体检（血压、BMI、肝肾功能、眼底检查）
进一步检查建议：
24小时尿蛋白定量
肾功能详细评估（血清肌酐、尿素氮、肾小球滤过率）
HbA1c动态监测（评估血糖控制情况）
用药或非药物干预（如适用）：
饮食控制：低GI饮食、适量运动、戒烟限酒
他汀类药物（降低低密度脂蛋白胆固醇）
参与糖尿病管理计划（如糖尿病教育、家庭血糖监测）
避免剧烈运动，避免空腹血糖过低
请根据以上分析，结合用户的具体情况（年龄、性别、症状和体征）进行进一步的诊断和治疗。
"""
    model_name = "../model/Qwen/Qwen2___5-1___5B-Instruct"# ./my_extra/model/Qwen2.5-0.5B-Instruct
    model, tokenizer = load_model(model_name)
    class obj:
        local_model = model
        local_tokenizer = tokenizer
    result = chat("脱敏", query, obj)
    print(result)
    print("******")
    # print(chat_history)
    print("------")

    result = chat("恢复", response, obj)
    print("++++++")
    # print(chat_history)
    print(result)
# test()