import os
from typing import List, Any
os.environ["TOKENIZERS_PARALLELISM"] = "false" 
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerBase
)
from accelerate import Accelerator 
from ...extras import logging
from ...hparams import ModelArguments, DataArguments, TrainingArguments, FinetuningArguments
from ...model import load_model, load_tokenizer
from ...model.model_utils.checkpointing import prepare_model_for_training
from .data_utils import load_unlearning_data, UnlearningDataset
from .trainer import UnlearningTrainer
from ...data.parser import get_dataset_list
from ...data.data_utils import read_cloud_json

logger = logging.get_logger(__name__)


def run_unlearning(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: TrainingArguments,
    finetuning_args: FinetuningArguments,
    callbacks: List[Any]
):
    logger.info("开始大模型遗忘训练过程")
    
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    tokenizer.pad_token = tokenizer.eos_token
    
    model = load_model(
        tokenizer=tokenizer,
        model_args=model_args,
        finetuning_args=finetuning_args,
        is_trainable=True
    )
    print(f"Loading model from: {model_args.model_name_or_path}") 
    accelerator = Accelerator()
    reference_model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=model.dtype,
        device_map={"": accelerator.device} if accelerator.num_processes > 1 else "auto",
        trust_remote_code=model_args.trust_remote_code
    )
    if reference_model is None:
        raise ValueError("Failed to load reference model")
    prepare_model_for_training(reference_model, model_args)  
    reference_model.eval()
    reference_model = reference_model.to(accelerator.device)
    for param in reference_model.parameters():
        param.requires_grad = False
    logger.info(f"从文件加载数据: {data_args.dataset[0]}")
    dataset_names = data_args.dataset if isinstance(data_args.dataset, list) else [data_args.dataset]
    dataset_attrs = get_dataset_list(dataset_names, data_args.dataset_dir)
    assert len(dataset_attrs) == 1, "Unlearning only supports single dataset"
    dataset_attr = dataset_attrs[0]
    if dataset_attr.load_from == "file":
        file_path = os.path.join(data_args.dataset_dir, dataset_attr.dataset_name)
    elif dataset_attr.load_from == "cloud_file":
        file_path = dataset_attr.dataset_name  
    else:
        raise ValueError(f"Unsupported dataset type for unlearning: {dataset_attr.load_from}")


    data = load_unlearning_data(file_path)
    

    dataset = UnlearningDataset(
        data=data,
        tokenizer=tokenizer,
        model=model,
        max_length=data_args.cutoff_len
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    logger.info("开始遗忘训练")
    trainer = UnlearningTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=data_collator,
        cluster_center=dataset.cluster_center,
        reference_model=reference_model,
        callbacks=callbacks
    )
    
    trainer.train()
    trainer.save_model()
    trainer.save_state()
    
    if trainer.is_world_process_zero():
        logger.info("遗忘训练完成")