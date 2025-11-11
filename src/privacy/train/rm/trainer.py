import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Optional, Union

import torch
from transformers import Trainer
from typing_extensions import override

from ...extras import logging
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import FixValueHeadModelCallback, SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler, DPOptimizer


if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments


logger = logging.get_logger(__name__)


class PairwiseTrainer(Trainer):
    r"""Inherits Trainer to compute pairwise loss."""

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")

        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs = False  # overwrite trainer's default behavior
        self.finetuning_args = finetuning_args
        self.can_return_loss = True  # override property to return eval_loss
        self.add_callback(FixValueHeadModelCallback)
        self.active_experts = None 
        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        
        # 新增DP优化器处理逻辑
        if self.optimizer is None:
            # 回退到父类创建方法
            self.optimizer = super().create_optimizer()
        # 如果是DP优化器，设置总步数
        if self.args.use_dp and isinstance(self.optimizer, DPOptimizer):
            if self.args.max_steps > 0:
                total_steps = self.args.max_steps
            else:
                if self.args.num_train_epochs is None:
                    total_steps = len(self.get_train_dataloader()) * self.args.gradient_accumulation_steps
                else:
                    total_steps = (len(self.get_train_dataloader()) * self.args.num_train_epochs) // \
                                self.args.gradient_accumulation_steps
                
                # 确保总步数至少为1
                total_steps = max(1, total_steps)
            
            # 设置动态裁剪所需的总步数
            self.optimizer.total_steps = total_steps
        return self.optimizer

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(
        self, model: "PreTrainedModel", inputs: dict[str, "torch.Tensor"], return_outputs: bool = False, **kwargs
    ) -> Union["torch.Tensor", tuple["torch.Tensor", list["torch.Tensor"]]]:
        r"""Compute pairwise loss. The first n examples are chosen and the last n examples are rejected.

        Subclass and override to inject custom behavior.

        Note that the first element will be removed from the output tuple.
        See: https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer.py#L3842
        """
        outputs = model(
            **inputs, 
            output_hidden_states=True, 
            return_dict=True, 
            use_cache=False,
            output_router_logits=True  # 确保返回路由信息
        )
        
        if isinstance(outputs, tuple):
            # 对于元组输出，values 通常在第2个位置
            values = outputs[2] if len(outputs) > 2 else outputs[1]
        elif hasattr(outputs, 'values'):
            values = outputs.values
        else:
            raise RuntimeError("Unable to get values from model outputs.")
        
        # MoE动态训练逻辑
        if self.finetuning_args.moe_dp_training and hasattr(outputs, "router_logits"):
            router_logits = None
            
            # 尝试不同方式获取路由信息
            if hasattr(outputs, 'router_logits'):
                router_logits = outputs.router_logits
            elif isinstance(outputs, tuple) and len(outputs) > 3:
                router_logits = outputs[3]  # 假设路由信息在第4个位置
            
            if router_logits is not None:
                top_k = self.finetuning_args.moe_top_k
                
                # 处理多层路由：取最后一层
                if isinstance(router_logits, tuple):
                    router_logits = router_logits[-1]
                
                # 计算Top-K激活专家
                _, active_experts_per_sample = torch.topk(router_logits, k=top_k, dim=-1)
                self.active_experts = torch.unique(active_experts_per_sample).tolist()
                
                # 传递给优化器
                if hasattr(self.optimizer, "set_active_experts"):
                    self.optimizer.set_active_experts(self.active_experts)

        batch_size = inputs["input_ids"].size(0) // 2
        chosen_masks, rejected_masks = torch.split(inputs["attention_mask"], batch_size, dim=0)
        chosen_rewards, rejected_rewards = torch.split(values, batch_size, dim=0)
        chosen_scores = chosen_rewards.gather(dim=-1, index=(chosen_masks.sum(dim=-1, keepdim=True) - 1))
        rejected_scores = rejected_rewards.gather(dim=-1, index=(rejected_masks.sum(dim=-1, keepdim=True) - 1))
        chosen_scores, rejected_scores = chosen_scores.squeeze(), rejected_scores.squeeze()

        loss = -torch.nn.functional.logsigmoid(chosen_scores.float() - rejected_scores.float()).mean()
        if return_outputs:
            return loss, (loss, chosen_scores, rejected_scores)
        else:
            return loss

    def save_predictions(self, predict_results: "PredictionOutput") -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")
        chosen_scores, rejected_scores = predict_results.predictions

        with open(output_prediction_file, "w", encoding="utf-8") as writer:
            res: list[str] = []
            for c_score, r_score in zip(chosen_scores, rejected_scores):
                res.append(json.dumps({"chosen": round(float(c_score), 2), "rejected": round(float(r_score), 2)}))

            writer.write("\n".join(res))
