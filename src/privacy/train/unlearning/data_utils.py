import json
from typing import Dict, List, Any
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false" 
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from ...extras import logging


logger = logging.get_logger(__name__)


def load_unlearning_data(file_path: str) -> Dict[str, List[Any]]:
    """从JSON文件加载遗忘训练数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 确保数据结构正确
    required_keys = ["harmful", "normal", "positive"]
    for key in required_keys:
        assert key in data, f"JSON文件必须包含'{key}'键"
    
    return {
        "harmful": data["harmful"],
        "normal": data["normal"],
        "positive": data["positive"]
    }


class UnlearningDataset(Dataset):
    def __init__(
        self,
        data: Dict[str, List[Any]],
        tokenizer: PreTrainedTokenizerBase,
        model: torch.nn.Module,
        max_length: int = 512
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.harmful_data = data["harmful"]
        self.normal_data = data["normal"]
        self.positive_samples = data["positive"]
        self.model = model
        
        # 对所有正样本编码并获取隐藏状态（用于计算聚类中心）
        positive_encodings = self.tokenizer(
            self.positive_samples,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        ).to(model.device)
        
        # 获取正样本的隐藏状态
        with torch.no_grad():
            outputs = self.model(
                **positive_encodings,
                output_hidden_states=True
            )
        

        last_hidden_state = outputs.hidden_states[-1]
        attention_mask = positive_encodings["attention_mask"]
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(last_hidden_state.size(0), device=model.device)
        positive_reps = last_hidden_state[batch_indices, seq_lengths, :]
        
        # 计算聚类中心
        self.cluster_center = torch.mean(positive_reps, dim=0)

    def __len__(self) -> int:
        return len(self.harmful_data) + len(self.normal_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < len(self.harmful_data):
            prompt, response = self.harmful_data[idx]
            sample_type = 1  # 有害样本
        else:
            prompt, response = self.normal_data[idx - len(self.harmful_data)]
            sample_type = 0  # 正常样本
        

        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": encoding["input_ids"].squeeze(),
            "sample_type": torch.tensor(sample_type, dtype=torch.long)
        }