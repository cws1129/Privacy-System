from typing import TYPE_CHECKING

from transformers.trainer_utils import SchedulerType

from ...extras.constants import TRAINING_STAGES
from ...extras.misc import get_device_count
from ...extras.packages import is_gradio_available
from ..common import DEFAULT_DATA_DIR
from ..control import change_stage, list_checkpoints, list_config_paths, list_datasets, list_output_dirs,list_deepspeed_configs
from .data import create_preview_box


if is_gradio_available():
    import gradio as gr


if TYPE_CHECKING:
    from gradio.components import Component

    from ..engine import Engine


def create_train_tab(engine: "Engine") -> dict[str, "Component"]:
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

    # 训练阶段和数据集选择
    with gr.Row():
        with gr.Column(scale=2):
            stages = list(TRAINING_STAGES.keys())
            training_stage = gr.Dropdown(choices=stages, value=stages[0], label="Training Stage")
        with gr.Column(scale=3):
            dataset_dir = gr.Textbox(value=DEFAULT_DATA_DIR, label="Dataset Directory")
        with gr.Column(scale=5):
            dataset = gr.Dropdown(
                multiselect=True, 
                allow_custom_value=True, 
                label="Dataset",
                elem_classes="compact-dropdown" 
            )
        preview_elems = create_preview_box(dataset_dir, dataset)

    input_elems.update({training_stage, dataset_dir, dataset})
    elem_dict.update(dict(training_stage=training_stage, dataset_dir=dataset_dir, dataset=dataset, **preview_elems))

    # 学习参数
    with gr.Accordion("Learning Parameters", open=True):
        with gr.Row():
            learning_rate = gr.Textbox(value="5e-5", label="Learning Rate")
            num_train_epochs = gr.Textbox(value="3.0", label="Training Epochs")
            max_grad_norm = gr.Textbox(value="1.0", label="Max Gradient Norm")
            max_samples = gr.Textbox(value="100000", label="Max Samples")
            compute_type = gr.Dropdown(choices=["bf16", "fp16", "fp32", "pure_bf16"], value="bf16", label="Compute Type")

        with gr.Row():
            cutoff_len = gr.Slider(minimum=4, maximum=131072, value=2048, step=1, label="Cutoff Length")
            batch_size = gr.Slider(minimum=1, maximum=1024, value=2, step=1, label="Batch Size")
            gradient_accumulation_steps = gr.Slider(minimum=1, maximum=1024, value=8, step=1, label="Gradient Accumulation Steps")
            val_size = gr.Slider(minimum=0, maximum=1, value=0, step=0.001, label="Validation Size")
            lr_scheduler_type = gr.Dropdown(choices=[scheduler.value for scheduler in SchedulerType], value="cosine", label="LR Scheduler")

    input_elems.update({learning_rate, num_train_epochs, max_grad_norm, max_samples, compute_type})
    input_elems.update({cutoff_len, batch_size, gradient_accumulation_steps, val_size, lr_scheduler_type})
    elem_dict.update(
        dict(
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            max_grad_norm=max_grad_norm,
            max_samples=max_samples,
            compute_type=compute_type,
            cutoff_len=cutoff_len,
            batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            val_size=val_size,
            lr_scheduler_type=lr_scheduler_type,
        )
    )

    # 差分隐私训练设置
    with gr.Accordion("Differential Privacy Settings", open=False) as dp_tab:
        with gr.Row():
            use_dp = gr.Checkbox(value=False, label="Enable Differential Privacy")
            clipping_coefficient = gr.Slider(minimum=0, maximum=5.0, value=1.0, label="Clipping Coefficient")
            noise_scale = gr.Slider(minimum=0, maximum=1.0, value=0.1, label="Noise Scale")
        
        # 动态裁剪参数
        with gr.Row():
            dynamic_clipping = gr.Checkbox(value=False, label="Enable Dynamic Clipping")
        
        with gr.Row(visible=False) as dynamic_clipping_params:
            start_clipping_coefficient = gr.Slider(
                minimum=0, maximum=20.0, value=10.0, 
                label="Start Clipping Coefficient"
            )
            end_clipping_coefficient = gr.Slider(
                minimum=0, maximum=20.0, value=5.0, 
                label="End Clipping Coefficient"
            )
            clipping_decay_alpha = gr.Slider(
                minimum=0, maximum=10.0, value=3.0, 
                label="Clipping Decay Alpha"
            )
        
        # MOE稀疏微调设置
        with gr.Row():
            moe_dp_training = gr.Checkbox(value=False, label="Enable MOE Sparse Fine-tuning")
        
        with gr.Row(visible=False) as moe_dp_training_params:
            moe_top_k = gr.Slider(
                minimum=0, maximum=5, value=2, step=1,
                label="Expert Selection Count"
            )
            quantization_bit = gr.Slider(
                minimum=0, maximum=10, value=0, step=1,
                label="Quantization Bit"
            )
            deepspeed_config = gr.Dropdown(
                choices=["examples/deepspeed/ds_z3_config.json"],
                value="",
                allow_custom_value=True,
                label="DeepSpeed Configuration"
            )
        
    input_elems.update({
        use_dp, clipping_coefficient, noise_scale,
        dynamic_clipping, start_clipping_coefficient,  
        end_clipping_coefficient, clipping_decay_alpha,
        moe_dp_training, moe_top_k, quantization_bit, deepspeed_config
    })
    elem_dict.update(
        dict(
            dp_tab=dp_tab,
            use_dp=use_dp,
            clipping_coefficient=clipping_coefficient,
            noise_scale=noise_scale,
            dynamic_clipping=dynamic_clipping,
            start_clipping_coefficient=start_clipping_coefficient,
            end_clipping_coefficient=end_clipping_coefficient,
            clipping_decay_alpha=clipping_decay_alpha,
            dynamic_clipping_params=dynamic_clipping_params,
            moe_dp_training=moe_dp_training,
            moe_top_k=moe_top_k,
            quantization_bit=quantization_bit,
            deepspeed_config=deepspeed_config
        )
    )

    # 额外参数设置
    with gr.Accordion("Additional Parameters", open=False):
        with gr.Row():
            logging_steps = gr.Slider(minimum=1, maximum=1000, value=5, step=5, label="Logging Steps")
            save_steps = gr.Slider(minimum=10, maximum=5000, value=100, step=10, label="Save Steps")
            warmup_steps = gr.Slider(minimum=0, maximum=5000, value=0, step=1, label="Warmup Steps")
            neftune_alpha = gr.Slider(minimum=0, maximum=10, value=0, step=0.1, label="NEFTune Alpha")
            extra_args = gr.Textbox(value='{"optim": "adamw_torch"}', label="Extra Arguments")

        with gr.Row():
            with gr.Column():
                packing = gr.Checkbox(label="Packing")
                neat_packing = gr.Checkbox(label="Neat Packing")

            with gr.Column():
                train_on_prompt = gr.Checkbox(label="Train on Prompt")
                mask_history = gr.Checkbox(label="Mask History")

            with gr.Column():
                resize_vocab = gr.Checkbox(label="Resize Vocabulary")
                use_llama_pro = gr.Checkbox(label="Use Llama Pro")

            with gr.Column():
                enable_thinking = gr.Checkbox(value=True, label="Enable Thinking")
                report_to = gr.Dropdown(
                    choices=["none", "wandb", "mlflow", "neptune", "tensorboard", "all"],
                    value="none",
                    allow_custom_value=True,
                    label="Report To"
                )

    input_elems.update(
        {
            logging_steps,
            save_steps,
            warmup_steps,
            neftune_alpha,
            extra_args,
            packing,
            neat_packing,
            train_on_prompt,
            mask_history,
            resize_vocab,
            use_llama_pro,
            enable_thinking,
            report_to,
        }
    )
    elem_dict.update(
        dict(
            logging_steps=logging_steps,
            save_steps=save_steps,
            warmup_steps=warmup_steps,
            neftune_alpha=neftune_alpha,
            extra_args=extra_args,
            packing=packing,
            neat_packing=neat_packing,
            train_on_prompt=train_on_prompt,
            mask_history=mask_history,
            resize_vocab=resize_vocab,
            use_llama_pro=use_llama_pro,
            enable_thinking=enable_thinking,
            report_to=report_to,
        )
    )

    # 冻结参数设置
    with gr.Accordion("Freeze Parameters", open=False):
        with gr.Row():
            freeze_trainable_layers = gr.Slider(minimum=-128, maximum=128, value=2, step=1, label="Freeze Trainable Layers")
            freeze_trainable_modules = gr.Textbox(value="all", label="Freeze Trainable Modules")
            freeze_extra_modules = gr.Textbox(label="Freeze Extra Modules")

    input_elems.update({freeze_trainable_layers, freeze_trainable_modules, freeze_extra_modules})
    elem_dict.update(
        dict(
            freeze_trainable_layers=freeze_trainable_layers,
            freeze_trainable_modules=freeze_trainable_modules,
            freeze_extra_modules=freeze_extra_modules,
        )
    )

    # LoRA参数设置
    with gr.Accordion("LoRA Parameters", open=False):
        with gr.Row():
            lora_rank = gr.Slider(minimum=1, maximum=1024, value=8, step=1, label="LoRA Rank")
            lora_alpha = gr.Slider(minimum=1, maximum=2048, value=16, step=1, label="LoRA Alpha")
            lora_dropout = gr.Slider(minimum=0, maximum=1, value=0, step=0.01, label="LoRA Dropout")
            loraplus_lr_ratio = gr.Slider(minimum=0, maximum=64, value=0, step=0.01, label="LoRA+ LR Ratio")
            create_new_adapter = gr.Checkbox(label="Create New Adapter")

        with gr.Row():
            use_rslora = gr.Checkbox(label="Use RSLoRA")
            use_dora = gr.Checkbox(label="Use DoRA")
            use_pissa = gr.Checkbox(label="Use PiSSA")
            lora_target = gr.Textbox(scale=2, label="LoRA Target")
            additional_target = gr.Textbox(scale=2, label="Additional Target")

    input_elems.update(
        {
            lora_rank,
            lora_alpha,
            lora_dropout,
            loraplus_lr_ratio,
            create_new_adapter,
            use_rslora,
            use_dora,
            use_pissa,
            lora_target,
            additional_target,
        }
    )
    elem_dict.update(
        dict(
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            loraplus_lr_ratio=loraplus_lr_ratio,
            create_new_adapter=create_new_adapter,
            use_rslora=use_rslora,
            use_dora=use_dora,
            use_pissa=use_pissa,
            lora_target=lora_target,
            additional_target=additional_target,
        )
    )

    # RLHF参数设置
    with gr.Accordion("RLHF Parameters", open=False):
        with gr.Row():
            pref_beta = gr.Slider(minimum=0, maximum=1, value=0.1, step=0.01, label="Preference Beta")
            pref_ftx = gr.Slider(minimum=0, maximum=10, value=0, step=0.01, label="Preference FTX")
            pref_loss = gr.Dropdown(choices=["sigmoid", "hinge", "ipo", "kto_pair", "orpo", "simpo"], value="sigmoid", label="Preference Loss")
            reward_model = gr.Dropdown(multiselect=True, allow_custom_value=True, label="Reward Model")
            with gr.Column():
                ppo_score_norm = gr.Checkbox(label="PPO Score Normalization")
                ppo_whiten_rewards = gr.Checkbox(label="PPO Whitened Rewards")

        # 修复：添加label_smoothing_row的定义
        with gr.Row(visible=False) as label_smoothing_row:
            randomized_response_prob = gr.Slider(minimum=0, maximum=1, value=0, step=0.1, label="Randomized Response Probability")
            dpo_label_smoothing = gr.Slider(minimum=0, maximum=0.5, value=0, step=0.1, label="DPO Label Smoothing")

    input_elems.update({pref_beta, pref_ftx, pref_loss, reward_model, ppo_score_norm, ppo_whiten_rewards, randomized_response_prob, dpo_label_smoothing})
    elem_dict.update(
        dict(
            pref_beta=pref_beta,
            pref_ftx=pref_ftx,
            pref_loss=pref_loss,
            reward_model=reward_model,
            ppo_score_norm=ppo_score_norm,
            ppo_whiten_rewards=ppo_whiten_rewards,
            randomized_response_prob=randomized_response_prob,
            dpo_label_smoothing=dpo_label_smoothing,
            label_smoothing_row=label_smoothing_row,  # 添加这行
        )
    )

    # 多模态参数设置
    with gr.Accordion("Multimodal Parameters", open=False):
        with gr.Row():
            freeze_vision_tower = gr.Checkbox(value=True, label="Freeze Vision Tower")
            freeze_multi_modal_projector = gr.Checkbox(value=True, label="Freeze Multi-modal Projector")
            freeze_language_model = gr.Checkbox(value=False, label="Freeze Language Model")

        with gr.Row():
            image_max_pixels = gr.Textbox(value="768*768", label="Image Max Pixels")
            image_min_pixels = gr.Textbox(value="32*32", label="Image Min Pixels")
            video_max_pixels = gr.Textbox(value="256*256", label="Video Max Pixels")
            video_min_pixels = gr.Textbox(value="16*16", label="Video Min Pixels")

    input_elems.update(
        {
            freeze_vision_tower,
            freeze_multi_modal_projector,
            freeze_language_model,
            image_max_pixels,
            image_min_pixels,
            video_max_pixels,
            video_min_pixels,
        }
    )
    elem_dict.update(
        dict(
            freeze_vision_tower=freeze_vision_tower,
            freeze_multi_modal_projector=freeze_multi_modal_projector,
            freeze_language_model=freeze_language_model,
            image_max_pixels=image_max_pixels,
            image_min_pixels=image_min_pixels,
            video_max_pixels=video_max_pixels,
            video_min_pixels=video_min_pixels,
        )
    )

    # GaLore参数设置
    with gr.Accordion("GaLore Parameters", open=False):
        with gr.Row():
            use_galore = gr.Checkbox(label="Use GaLore")
            galore_rank = gr.Slider(minimum=1, maximum=1024, value=16, step=1, label="GaLore Rank")
            galore_update_interval = gr.Slider(minimum=1, maximum=2048, value=200, step=1, label="GaLore Update Interval")
            galore_scale = gr.Slider(minimum=0, maximum=100, value=2.0, step=0.1, label="GaLore Scale")
            galore_target = gr.Textbox(value="all", label="GaLore Target")

    input_elems.update({use_galore, galore_rank, galore_update_interval, galore_scale, galore_target})
    elem_dict.update(
        dict(
            use_galore=use_galore,
            galore_rank=galore_rank,
            galore_update_interval=galore_update_interval,
            galore_scale=galore_scale,
            galore_target=galore_target,
        )
    )

    # Apollo参数设置
    with gr.Accordion("Apollo Parameters", open=False):
        with gr.Row():
            use_apollo = gr.Checkbox(label="Use Apollo")
            apollo_rank = gr.Slider(minimum=1, maximum=1024, value=16, step=1, label="Apollo Rank")
            apollo_update_interval = gr.Slider(minimum=1, maximum=2048, value=200, step=1, label="Apollo Update Interval")
            apollo_scale = gr.Slider(minimum=0, maximum=100, value=32.0, step=0.1, label="Apollo Scale")
            apollo_target = gr.Textbox(value="all", label="Apollo Target")

    input_elems.update({use_apollo, apollo_rank, apollo_update_interval, apollo_scale, apollo_target})
    elem_dict.update(
        dict(
            use_apollo=use_apollo,
            apollo_rank=apollo_rank,
            apollo_update_interval=apollo_update_interval,
            apollo_scale=apollo_scale,
            apollo_target=apollo_target,
        )
    )

    # BAdam参数设置
    with gr.Accordion("BAdam Parameters", open=False):
        with gr.Row():
            use_badam = gr.Checkbox(label="Use BAdam")
            badam_mode = gr.Dropdown(choices=["layer", "ratio"], value="layer", label="BAdam Mode")
            badam_switch_mode = gr.Dropdown(choices=["ascending", "descending", "random", "fixed"], value="ascending", label="BAdam Switch Mode")
            badam_switch_interval = gr.Slider(minimum=1, maximum=1024, value=50, step=1, label="BAdam Switch Interval")
            badam_update_ratio = gr.Slider(minimum=0, maximum=1, value=0.05, step=0.01, label="BAdam Update Ratio")

    input_elems.update({use_badam, badam_mode, badam_switch_mode, badam_switch_interval, badam_update_ratio})
    elem_dict.update(
        dict(
            use_badam=use_badam,
            badam_mode=badam_mode,
            badam_switch_mode=badam_switch_mode,
            badam_switch_interval=badam_switch_interval,
            badam_update_ratio=badam_update_ratio,
        )
    )

    # SwanLab参数设置
    with gr.Accordion("SwanLab Parameters", open=False):
        with gr.Row():
            use_swanlab = gr.Checkbox(label="Use SwanLab")
            swanlab_project = gr.Textbox(value="privacy", label="SwanLab Project")
            swanlab_run_name = gr.Textbox(label="SwanLab Run Name")
            swanlab_workspace = gr.Textbox(label="SwanLab Workspace")
            swanlab_api_key = gr.Textbox(label="SwanLab API Key")
            swanlab_mode = gr.Dropdown(choices=["cloud", "local"], value="cloud", label="SwanLab Mode")
            swanlab_link = gr.Markdown(visible=False)

    input_elems.update(
        {
            use_swanlab,
            swanlab_project,
            swanlab_run_name,
            swanlab_workspace,
            swanlab_api_key,
            swanlab_mode,
            swanlab_link,
        }
    )
    elem_dict.update(
        dict(
            use_swanlab=use_swanlab,
            swanlab_project=swanlab_project,
            swanlab_run_name=swanlab_run_name,
            swanlab_workspace=swanlab_workspace,
            swanlab_api_key=swanlab_api_key,
            swanlab_mode=swanlab_mode,
            swanlab_link=swanlab_link,
        )
    )

    # 操作按钮区域
    with gr.Row():
        cmd_preview_btn = gr.Button("Preview Command", elem_classes="secondary-button")
        arg_save_btn = gr.Button("Save Arguments", elem_classes="secondary-button")
        arg_load_btn = gr.Button("Load Arguments", elem_classes="secondary-button")
        start_btn = gr.Button("Start Training", elem_classes="primary-button")
        stop_btn = gr.Button("Stop Training", elem_classes="stop-button")

    # 输出和配置区域
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Row():
                current_time = gr.Textbox(visible=False, interactive=False)
                output_dir = gr.Dropdown(allow_custom_value=True, label="Output Directory")
                config_path = gr.Dropdown(allow_custom_value=True, label="Config Path")

            with gr.Row():
                device_count = gr.Textbox(value=str(get_device_count() or 1), interactive=False, label="Device Count")
                ds_stage = gr.Dropdown(choices=["none", "2", "3"], value="none", label="DeepSpeed Stage")
                ds_offload = gr.Checkbox(label="DeepSpeed Offload")

            with gr.Row():
                resume_btn = gr.Checkbox(visible=False, interactive=False)
                progress_bar = gr.Slider(visible=False, interactive=False)

            with gr.Row():
                output_box = gr.Markdown(label="Output")

        with gr.Column(scale=1):
            loss_viewer = gr.Plot(label="Loss Viewer")

    input_elems.update({output_dir, config_path, ds_stage, ds_offload})
    elem_dict.update(
        dict(
            cmd_preview_btn=cmd_preview_btn,
            arg_save_btn=arg_save_btn,
            arg_load_btn=arg_load_btn,
            start_btn=start_btn,
            stop_btn=stop_btn,
            current_time=current_time,
            output_dir=output_dir,
            config_path=config_path,
            device_count=device_count,
            ds_stage=ds_stage,
            ds_offload=ds_offload,
            resume_btn=resume_btn,
            progress_bar=progress_bar,
            output_box=output_box,
            loss_viewer=loss_viewer,
        )
    )
    output_elems = [output_box, progress_bar, loss_viewer, swanlab_link]

    cmd_preview_btn.click(engine.runner.preview_train, input_elems, output_elems, concurrency_limit=None)
    start_btn.click(engine.runner.run_train, input_elems, output_elems)
    stop_btn.click(engine.runner.set_abort)
    resume_btn.change(engine.runner.monitor, outputs=output_elems, concurrency_limit=None)

    lang = engine.manager.get_elem_by_id("top.lang")
    model_name: gr.Dropdown = engine.manager.get_elem_by_id("top.model_name")
    finetuning_type: gr.Dropdown = engine.manager.get_elem_by_id("top.finetuning_type")

    arg_save_btn.click(engine.runner.save_args, input_elems, output_elems, concurrency_limit=None)
    arg_load_btn.click(
        engine.runner.load_args, [lang, config_path], list(input_elems) + [output_box], concurrency_limit=None
    )

    dataset.focus(list_datasets, [dataset_dir, training_stage], [dataset], queue=False)
    training_stage.change(change_stage, [training_stage], [dataset, packing], queue=False)
    reward_model.focus(list_checkpoints, [model_name, finetuning_type], [reward_model], queue=False)
    model_name.change(list_output_dirs, [model_name, finetuning_type, current_time], [output_dir], queue=False)
    finetuning_type.change(list_output_dirs, [model_name, finetuning_type, current_time], [output_dir], queue=False)
    output_dir.change(
        list_output_dirs, [model_name, finetuning_type, current_time], [output_dir], concurrency_limit=None
    )
    output_dir.input(
        engine.runner.check_output_dir,
        [lang, model_name, finetuning_type, output_dir],
        [output_box],  
        concurrency_limit=None,
    )
    config_path.change(list_config_paths, [current_time], [config_path], queue=False)

    def update_dpo_params_visibility(training_stage):
        dpo_visible = (training_stage == "DPO")
        return gr.Row(visible=dpo_visible)
    
    def update_dp_tab_visibility(training_stage):
        return gr.Accordion(visible=True)
    
    # 修复：确保label_smoothing_row已定义
    training_stage.change(
        update_dpo_params_visibility,
        inputs=[training_stage],
        outputs=[label_smoothing_row],
        queue=False
    )
    
    dynamic_clipping.change(
        fn=lambda visible: gr.Row.update(visible=visible),
        inputs=[dynamic_clipping],
        outputs=[dynamic_clipping_params]
    )
    
    moe_dp_training.change(
        fn=lambda visible: gr.Row.update(visible=visible),
        inputs=[moe_dp_training],
        outputs=[moe_dp_training_params]
    )
    
    deepspeed_config.focus(
        list_deepspeed_configs,
        inputs=None,
        outputs=[deepspeed_config],
        queue=False
    )
    
    return elem_dict
