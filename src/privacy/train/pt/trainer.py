# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import MethodType
from typing import TYPE_CHECKING, Optional

import torch
from transformers import Trainer
from typing_extensions import override

from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler, DPOptimizer


if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ...hparams import FinetuningArguments


class CustomTrainer(Trainer):
    r"""Inherit Trainer for custom optimizer."""

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args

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
    def compute_loss(self, model, inputs, *args, **kwargs):
        if self.finetuning_args.moe_dp_training:
            outputs = model(** inputs)  # 获取完整模型输出（包含router_logits）
    
            # 处理MoE动态训练：提取每个样本的Top-K激活专家
            if self.finetuning_args.moe_dp_training and hasattr(outputs, "router_logits"):
                router_logits = outputs.router_logits
                top_k = self.finetuning_args.moe_top_k
                
                # 关键修复：如果router_logits是元组，取最后一层的路由信息（多数MoE模型的设计）
                if isinstance(router_logits, tuple):
                    # 对于多层MoE，取最后一层的路由日志（可根据模型结构调整索引）
                    router_logits = router_logits[-1]
                
                # 确保router_logits是张量且维度正确 [batch_size, num_experts]
                if not isinstance(router_logits, torch.Tensor):
                    raise TypeError(f"Expected router_logits to be Tensor or tuple of Tensors, got {type(router_logits)}")
                
                # 计算每个样本的Top-K激活专家（返回索引）
                _, active_experts_per_sample = torch.topk(router_logits, k=top_k, dim=-1)
                
                # 收集批次中所有被激活的专家ID（去重）
                active_experts = torch.unique(active_experts_per_sample).tolist()
                
                # 将激活的专家ID传递给优化器
                if hasattr(self.optimizer, "set_active_experts"):
                    self.optimizer.set_active_experts(active_experts)
            
            return outputs.loss  # 返回计算的损失
        else:
            kwargs.pop('num_items_in_batch', None)    
            return super().compute_loss(model, inputs, *args, **kwargs)
