from typing import Dict
import torch
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false" 
import torch.nn.functional as F
from transformers import Trainer, TrainingArguments, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class UnlearningTrainer(Trainer):
    def __init__(
        self,
        model: PreTrainedModel,
        args: TrainingArguments,
        cluster_center: torch.Tensor,
        reference_model: PreTrainedModel,** kwargs
    ):
        super().__init__(model, args, **kwargs)
        self.cluster_center = cluster_center.to(self.model.device)
        self.reference_model = reference_model.to(self.model.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

    def compute_loss(
        self,
        model: PreTrainedModel,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        *args,  
        **kwargs
    ) -> torch.Tensor or tuple[torch.Tensor, CausalLMOutputWithPast]: 
        kwargs.pop('num_items_in_batch', None)

        labels = inputs.get("labels")
        sample_types = inputs.get("sample_type")
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")

        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)
        labels = labels.to(model.device)
        sample_types = sample_types.to(model.device)
        

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True
        )

        lm_loss = outputs.loss  

        # 1. 负样本损失：鼓励模型远离有害输出
        harmful_mask = sample_types.float()
        model_logits = outputs.logits
        
        if hasattr(model_logits, 'to_local'):
            model_logits = model_logits.to_local()
        
        harmful_loss = -F.cross_entropy(
            model_logits.view(-1, model_logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction='none'
        ).view_as(labels) * harmful_mask.unsqueeze(-1)
        harmful_loss = harmful_loss.sum() / (harmful_mask.sum() + 1e-8)

        # 2. 正样本对齐损失：鼓励输出靠近聚类中心
        last_hidden_state = outputs.hidden_states[-1]
        if hasattr(last_hidden_state, 'to_local'):
            last_hidden_state = last_hidden_state.to_local()
        
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(last_hidden_state.size(0), device=model.device)
        sentence_reps = last_hidden_state[batch_indices, seq_lengths, :]
        align_loss = torch.norm(sentence_reps - self.cluster_center, dim=1).mean()

        # 3. 正常样本损失：KL散度保持模型性能
        with torch.no_grad():

            ref_input_ids = input_ids.to(self.reference_model.device)
            ref_attention_mask = attention_mask.to(self.reference_model.device)
            
            ref_outputs = self.reference_model(
                input_ids=ref_input_ids,
                attention_mask=ref_attention_mask
            )
        
        ref_logits = ref_outputs.logits.to(model_logits.device)
        p = F.softmax(ref_logits, dim=-1)
        q = F.softmax(model_logits, dim=-1)
        kl_loss = F.kl_div(
            torch.log(q + 1e-8),
            p,
            reduction='batchmean'
        )

        # 总损失
        total_loss = lm_loss + harmful_loss + align_loss + kl_loss

        return (total_loss, outputs) if return_outputs else total_loss