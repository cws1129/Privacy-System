# from transformers import AutoModelForCausalLM, AutoTokenizer
# import os
# from contextlib import contextmanager
# # 在代码开头添加环境检查
# import torch
# print(f"PyTorch version: {torch.__version__}")
# print(f"CUDA available: {torch.cuda.is_available()}")
# print(f"CUDA version: {torch.version.cuda}")
# print(f"Device: {torch.cuda.get_device_name(0)}")
# 
# # 检查 Triton 版本
# try:
#     import triton
#     print(f"Triton version: {triton.__version__}")
# except ImportError:
#     print("Triton not available")
# os.environ["AWQ_DISABLE_TRITON"] = "1"  # ← 关键：禁用 Triton 内核
# @contextmanager
# def set_cuda_env(cuda_home="/usr/local/cuda-12.6"):  # ← 使用你的真实路径
#     old_env = {
#         "CUDA_HOME": os.environ.get("CUDA_HOME"),
#         "CUDA_PATH": os.environ.get("CUDA_PATH"),
#         "PATH": os.environ.get("PATH"),
#         "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
#     }
# 
#     try:
#         os.environ["CUDA_HOME"] = cuda_home
#         os.environ["CUDA_PATH"] = cuda_home
# 
#         # ✅ 关键：加入 CUDA Toolkit 库 和 NVIDIA 驱动库路径
#         cuda_lib = f"{cuda_home}/lib64"
#         driver_lib = "/usr/lib/x86_64-linux-gnu"  # libcuda.so 所在
# 
#         os.environ["PATH"] = f"{cuda_home}/bin:{os.environ.get('PATH', '')}"
#         os.environ["LD_LIBRARY_PATH"] = f"{cuda_lib}:{driver_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"
# 
#         print("✅ CUDA 环境已设置")
#         yield
# 
#     finally:
#         for key, value in old_env.items():
#             if value is not None:
#                 os.environ[key] = value
#             else:
#                 os.environ.pop(key, None)
#         print("🔄 环境已恢复")
# import torch
# 
# # 查看原始环境
# print("原始 CUDA_HOME:", os.environ.get("CUDA_HOME"))
# 
# # ==================== 主程序 ====================
# with set_cuda_env("/usr/local/cuda"):
#     print("当前 CUDA_HOME:", os.environ["CUDA_HOME"])
# 
#     model_name = "../model/Qwen2.5-3B-Instruct-AWQ"
# 
#     # 强制使用 float16 并禁用 Triton 内核
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         device_map="auto",
#         torch_dtype=torch.float16,
#         trust_remote_code=True,
#     )
#     
#     tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
#     
#     # 确保输入也是 float16
#     prompt = "Give me a short introduction to large language models."
#     messages = [
#         {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
#         {"role": "user", "content": prompt},
#     ]
#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )
#     
#     model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
#     
#     # 确保输入张量是 float16
#     if model_inputs["input_ids"].dtype != torch.float16:
#         model_inputs = {k: v.to(torch.float16) if v.dtype.is_floating_point else v 
#                        for k, v in model_inputs.items()}
#     
#     generated_ids = model.generate(
#         **model_inputs,
#         max_new_tokens=512,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9,
#     )
#     
#     generated_ids = [
#         output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
#     ]
#     
#     response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
#     print("Response:")
#     print(response)
# 
# # 退出 with 块后，环境自动恢复
# print("恢复后 CUDA_HOME:", os.environ.get("CUDA_HOME"))
