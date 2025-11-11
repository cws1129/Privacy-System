import asyncio
import inspect
import json
import random
from typing import TYPE_CHECKING
import re
from ...data import Role
from ...extras.packages import is_gradio_available
from ..locales import ALERTS
from my_extra.Qwen25_05B import Qwen
from my_extra.my_utils import QwenPrompt, set_QwenPrompt, CloudPrompt, set_CloudPrompt, set_QwenDesPrompt, set_CloudDesPrompt

if is_gradio_available():
    import gradio as gr


if TYPE_CHECKING:
    from gradio.components import Component

    from ..engine import Engine


def check_json_schema(text: str, lang: str) -> None:
    r"""Check if the json schema is valid."""
    try:
        tools = json.loads(text)
        if tools:
            assert isinstance(tools, list)
            for tool in tools:
                if "name" not in tool:
                    raise NotImplementedError("Name not found.")
    except NotImplementedError:
        gr.Warning(ALERTS["err_tool_name"][lang])
    except Exception:
        gr.Warning(ALERTS["err_json_schema"][lang])


def create_chat_box(
    engine: "Engine", visible: bool = False
) -> tuple["Component", "Component", dict[str, "Component"]]:

    lang = engine.manager.get_elem_by_id("top.lang")
    with gr.Column(visible=visible) as chat_box:
        kwargs = {}
        if "show_copy_button" in inspect.signature(gr.Chatbot.__init__).parameters:
            kwargs["show_copy_button"] = True,
            kwargs["height"]=600

        if "resizable" in inspect.signature(gr.Chatbot.__init__).parameters:
            kwargs["resizable"] = True

        chatbot = gr.Chatbot(type="messages", **kwargs)
        messages = gr.State([])
        C_prompt = CloudPrompt
        L_prompt = QwenPrompt
 
        print(C_prompt)
        print("******")
        print(L_prompt)
        with gr.Row():
            with gr.Column(scale=4):
                with gr.Row():
                    with gr.Column():
                        role = gr.Dropdown(choices=[Role.USER.value, Role.OBSERVATION.value], value=Role.USER.value)
                        system = gr.Textbox(
                            value=C_prompt,  # 设置默认值
                            show_label=False,
                            lines=10  # 可选：让输入框更高一些，方便查看长 prompt
                        )                        
                        tools = gr.Textbox(show_label=False, lines=3)

                    with gr.Column() as mm_box:
                        with gr.Tab("Image"):
                            image = gr.Image(type="pil")

                        with gr.Tab("Video"):
                            video = gr.Video()

                        with gr.Tab("Audio"):
                            audio = gr.Audio(type="filepath")

                query = gr.Textbox(show_label=False, lines=8)

                submit_btn = gr.Button(variant="primary")

            with gr.Column(scale=1):
                max_new_tokens = gr.Slider(minimum=8, maximum=8192, value=4096, step=1)
                top_p = gr.Slider(minimum=0.01, maximum=1.0, value=0.7, step=0.01)
                temperature = gr.Slider(minimum=0.01, maximum=1.5, value=0.95, step=0.01)
                skip_special_tokens = gr.Checkbox(value=True)
                escape_html = gr.Checkbox(value=True)
                enable_thinking = gr.Checkbox(value=True)
                local_prompt = gr.Textbox(value=L_prompt, label="Local Prompt", lines=10)
                clear_btn = gr.Button()

    tools.input(check_json_schema, inputs=[tools, engine.manager.get_elem_by_id("top.lang")])

    def protect(query):
        if engine.chatter.local_model == None or engine.chatter.local_tokenizer == None:
            return query, query, query
        original_query = query
        protected_query = Qwen.chat("脱敏", query, engine.chatter)
        # 构建显示内容（包含原始内容和脱敏内容）
        display_content = f"{protected_query}\n\n<small style='color: #888888'>{original_query}</small>"
        
        return display_content, protected_query, original_query  # 返回显示内容、脱敏内容、原始内容
     # ✅ 在内部定义 append_signature，直接引用外部的 `engine`
    def append_signature(chatbot, messages, original_query, protected_query):
        if engine.chatter.local_model == None or engine.chatter.local_tokenizer == None:
            return chatbot, messages
        if chatbot and chatbot[-1]["role"] == "assistant":
            content = chatbot[-1]["content"]
            # content = my_utils.remove_html_tag(content, "details")

            # ✅ 判断：如果脱敏内容和原始内容相同，说明无敏感信息，无需恢复
            if original_query.strip() == protected_query.strip():
                # 无需恢复，直接使用当前 content
                final_response = content
            else:
                # 需要恢复：调用 Qwen 恢复逻辑
                recovered = Qwen.chat("恢复", content, engine.chatter)
                final_response = "相关参考:\n" + content + "\n\n----------\n\n" + recovered

            chatbot[-1]["content"] = final_response
        return chatbot, messages
    protected_state = gr.State()
    original_state = gr.State()  # 新增，用于存储原始内容 
    def update_local_prompt(new_prompt):
        set_QwenPrompt(new_prompt)  # 调用你的设置函数
        return new_prompt  # 可原样返回，用于传递
    def clear_all():
        Qwen.chat_history = []
        return [], []
    # 修改submit_btn的点击事件链
    submit_btn.click(
        # 第一步：更新本地 Prompt
        update_local_prompt,
        inputs=[local_prompt],  # 读取用户在 local_prompt 中输入的内容
        outputs=None  # 无需输出到界面组件，只是内部更新
    ).then(
        protect,
        inputs=[query],
        outputs=[query, protected_state, original_state],  # query <- display_content
    ).then(
        # 第二步：调用模型
        engine.chatter.append,
        [
            chatbot, 
            messages, 
            role, 
            query,  # 这里 query 是 display_content，但会被 visible_input 覆盖
            escape_html,  # escape_html 实际上是 skip_special_tokens？注意字段名是否一致
            query,               # visible_input: 带 HTML 的显示内容
            protected_state,     # actual_input: 真正送给模型的内容
        ],
        [chatbot, messages, query],
    ).then(
        engine.chatter.stream,
        [
            chatbot,
            messages,
            lang,
            system,
            tools,
            image,
            video,
            audio,
            max_new_tokens,
            top_p,
            temperature,
            skip_special_tokens,
            escape_html,
            enable_thinking,
        ],
        [chatbot, messages],
    ).then(
        append_signature,
        [chatbot, messages, original_state, protected_state],  # ✅ 加上 protected_state
        [chatbot, messages]
    )
    # clear_btn.click(lambda: ([], []), outputs=[chatbot, messages])
    clear_btn.click(
        clear_all,           # 调用自定义函数
        outputs=[chatbot, messages]
    )
    return (
        chatbot,
        messages,
        dict(
            chat_box=chat_box,
            role=role,
            system=system,
            tools=tools,
            mm_box=mm_box,
            image=image,
            video=video,
            audio=audio,
            query=query,
            submit_btn=submit_btn,
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            temperature=temperature,
            skip_special_tokens=skip_special_tokens,
            escape_html=escape_html,
            enable_thinking=enable_thinking,
            clear_btn=clear_btn,
            local_prompt=local_prompt,
        ),
    )


