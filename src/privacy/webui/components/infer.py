import sys
from pathlib import Path

import torch

# 将项目根目录（src/ 的父目录）添加到 Python 路径
root_dir = Path(__file__).parents[3]  # 向上回溯到 src/ 的父目录
print(root_dir)
sys.path.append(str(root_dir))

# 现在可以绝对导入
from my_extra.Qwen25_05B import Qwen

from typing import TYPE_CHECKING

from ...extras.packages import is_gradio_available
from ..common import is_multimodal
from .chatbot import create_chat_box
import os

if is_gradio_available():
    import gradio as gr


if TYPE_CHECKING:
    from gradio.components import Component

    from ..engine import Engine

selected_local_model = None
local_models = ["QWEN2.5_1.5B", "TEST2"]


def create_infer_tab(engine: "Engine") -> dict[str, "Component"]:
    input_elems = engine.manager.get_base_elems()
    
    # 安全地获取用户状态元素
    try:
        current_user = engine.manager.get_elem_by_id("top.current_user")
        is_vip_user = engine.manager.get_elem_by_id("top.is_vip_user")
        input_elems.update({current_user, is_vip_user})
    except KeyError:
        # 如果元素不存在，创建占位符
        current_user = gr.State("")
        is_vip_user = gr.State(False)
        input_elems.update({current_user, is_vip_user})
    
    elem_dict = dict()

    # ===== 原有的推理后端选择部分 =====
    with gr.Row():
        infer_backend = gr.Dropdown(choices=["huggingface", "vllm", "sglang"], value="huggingface")
        infer_dtype = gr.Dropdown(choices=["auto", "float16", "bfloat16", "float32"], value="auto")
        extra_args = gr.Textbox(value='{"vllm_enforce_eager": true}')

    # ===== 新增：本地模型选择框和加载按钮 =====
    with gr.Row():
        local_model = gr.Dropdown(
            label="De-identification Model",
            choices=local_models,  # 获取本地模型列表
            interactive=True,
            scale=2,
        )

    with gr.Row():
        local_load_btn = gr.Button("加载脱敏模型", scale=1)
        local_unload_btn = gr.Button("卸载脱敏模型", scale=1)

        cloud_load_btn = gr.Button("加载云端大模型", scale=1)
        cloud_unload_btn = gr.Button("卸载云端大模型", scale=1)
        

    local_info_box = gr.Textbox(show_label=False, interactive=False, placeholder="本地模型加载信息")
    cloud_info_box = gr.Textbox(show_label=False, interactive=False, placeholder="云端模型加载信息")

    input_elems.update({infer_backend, infer_dtype, extra_args})
    elem_dict.update(
        dict(
            infer_backend=infer_backend,
            infer_dtype=infer_dtype,
            extra_args=extra_args,
            load_btn=cloud_load_btn,
            unload_btn=cloud_unload_btn,
            cloud_info_box=cloud_info_box,
            local_info_box=local_info_box,
            local_model=local_model,
            local_load_btn=local_load_btn,
            local_unload_btn=local_unload_btn,
        )
    )

    # ===== 原有的聊天框部分 =====
    # print(selected_local_model)
    chatbot, messages, chat_elems = create_chat_box(engine, visible=False)
    # print(chat_elems.get("query").value)
    # print("********")

    elem_dict.update(chat_elems)

    # ===== 原有的按钮事件 =====
    cloud_load_btn.click(engine.chatter.load_model, input_elems, [cloud_info_box]).then(
        lambda: gr.Column(visible=engine.chatter.loaded), outputs=[chat_elems["chat_box"]]
    )

    cloud_unload_btn.click(engine.chatter.unload_model, input_elems, [cloud_info_box]).then(
        lambda: ([], []), outputs=[chatbot, messages]
    ).then(lambda: gr.Column(visible=engine.chatter.loaded), outputs=[chat_elems["chat_box"]])

    engine.manager.get_elem_by_id("top.model_name").change(
        lambda model_name: gr.Column(visible=is_multimodal(model_name)),
        [engine.manager.get_elem_by_id("top.model_name")],
        [chat_elems["mm_box"]],
    )
    
    # ===== 新增：本地模型加载事件 =====
    def load_local_model(model_name):
        global selected_local_model
        try:
            if "QWEN" in model_name:
                engine.chatter.set_local_model(Qwen.load_model())
                return [
                    f"✅ 本地模型 {model_name} 加载成功\t[注: 脱敏后的原始内容只在本地显示，不会上传到云端 :) ]",
                    gr.Button(interactive=True),  # 启用卸载按钮
                    gr.Dropdown(interactive=False)  # 加载后禁用下拉框
                ]
            else:
                return [
                    f"⚠️ 未知模型: {model_name}",
                    gr.Button(interactive=False),
                    gr.Dropdown(interactive=True)
                ]
        except Exception as e:
            return [
                f"❌ 加载失败: {str(e)}",
                gr.Button(interactive=False),
                gr.Dropdown(interactive=True)
            ]

    local_load_btn.click(
        load_local_model,
        inputs=[local_model],
        outputs=[local_info_box, local_unload_btn, local_model]
    )

    # ===== 新增：本地模型卸载事件 =====
    def unload_local_model():
        global selected_local_model
        if selected_local_model:
            selected_local_model = None
        return [
            "🛑 本地模型已卸载",
            engine.chatter.set_local_model((None, None)),
            torch.cuda.empty_cache(),
            gr.Button(interactive=False),  # 禁用卸载按钮
            gr.Dropdown(interactive=True),  # 启用下拉框
            Qwen.chat_history.clear()
        ]

    local_unload_btn.click(
        unload_local_model,
        outputs=[local_info_box, local_unload_btn, local_model]
    )
    

    return elem_dict

