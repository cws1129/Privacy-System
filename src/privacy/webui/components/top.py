from typing import TYPE_CHECKING

from ...data import TEMPLATES
from ...extras.constants import METHODS, SUPPORTED_MODELS
from ...extras.packages import is_gradio_available
from ..common import save_config
from ..control import can_quantize, can_quantize_to, check_template, get_model_info, list_checkpoints


if is_gradio_available():
    import gradio as gr


if TYPE_CHECKING:
    from gradio.components import Component


def create_top(lang: "Component") -> dict[str, "Component"]:
    with gr.Accordion("Model Configuration", open=True):
        with gr.Row():
            # lang = gr.Dropdown(choices=["en", "ru", "zh", "ko", "ja"], value=None, label="Language", scale=1)
            available_models = list(SUPPORTED_MODELS.keys()) + ["Custom"]
            model_name = gr.Dropdown(choices=available_models, value=None, label="Model Name")
            model_path = gr.Textbox(label="Model Path", scale=3)

        with gr.Row():
            finetuning_type = gr.Dropdown(choices=METHODS, value="lora", label="Fine-tuning Type", scale=1)
            checkpoint_path = gr.Dropdown(multiselect=True, allow_custom_value=True, label="Checkpoint Path", scale=6)

        with gr.Row():
            quantization_bit = gr.Dropdown(choices=["none", "8", "4"], value="none", allow_custom_value=True, label="Quantization Bit")
            quantization_method = gr.Dropdown(choices=["bnb", "hqq", "eetq"], value="bnb", label="Quantization Method")
            template = gr.Dropdown(choices=list(TEMPLATES.keys()), value="default", label="Template")
            rope_scaling = gr.Dropdown(choices=["none", "linear", "dynamic", "yarn", "llama3"], value="none", label="RoPE Scaling")
            booster = gr.Dropdown(choices=["auto", "flashattn2", "unsloth", "liger_kernel"], value="auto", label="Booster")

    model_name.change(get_model_info, [model_name], [model_path, template], queue=False).then(
        list_checkpoints, [model_name, finetuning_type], [checkpoint_path], queue=False
    ).then(check_template, [lang, template])
    model_name.input(save_config, inputs=[lang, model_name], queue=False)
    model_path.input(save_config, inputs=[lang, model_name, model_path], queue=False)
    finetuning_type.change(can_quantize, [finetuning_type], [quantization_bit], queue=False).then(
        list_checkpoints, [model_name, finetuning_type], [checkpoint_path], queue=False
    )
    checkpoint_path.focus(list_checkpoints, [model_name, finetuning_type], [checkpoint_path], queue=False)
    quantization_method.change(can_quantize_to, [quantization_method], [quantization_bit], queue=False)

    return dict(
        lang=lang,
        model_name=model_name,
        model_path=model_path,
        finetuning_type=finetuning_type,
        checkpoint_path=checkpoint_path,
        quantization_bit=quantization_bit,
        quantization_method=quantization_method,
        template=template,
        rope_scaling=rope_scaling,
        booster=booster,
    )
