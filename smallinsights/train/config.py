from typing import Dict, List, Any
from dataclasses import dataclass, fields, asdict
import yaml
from smallinsights.model.model_config import ModelConfig

@dataclass
class DataConfig:
    name: str = ""
    data_dir: str = ""
    validation_data_name: str = ""
    validation_data_dir: str = ""
    training_datasets: List[Dict[str, Any]] = None

@dataclass
class TokenizerConfig:
    name: str = ""
    path: str = ""

@dataclass
class PretrainConfig:
    base_dir:str = ""
    eval_bundle_dir:str = ""
    max_seq_len:int = 2048
    num_iterations: int = -1
    target_flops: float = -1.0
    target_param_data_ratio: int = 200
    device_batch_size: int = 4
    total_batch_size_in_token: int = 524288 # total desired batch size, in #tokens
    embedding_lr: float = 0.2 #learning rate for the embedding parameters (Adam)
    unembedding_lr: float = 0.004 # learning rate for the unembedding parameters (Adam)
    weight_decay = 0.0 # weight decay for the embedding/unembedding parameters (Adam)
    matrix_lr: float = 0.02 # learning rate for the matrix parameters (Muon)
    grad_clip: float = 1.0 # gradient clipping value (0.0: int = disabled)

    eval_every: int = 250 # every how many steps to evaluate the model for val bpb
    eval_tokens: int = 20*524288 # number of tokens to evaluate val loss on
    core_metric_every: int = 1000 # every how many steps to evaluate the core metric (-1: int = disable)
    core_metric_max_per_task: int = 500 # examples per task in estimating the core metric
    sample_every: int = 100 # every how many steps to sample from the model
    save_every: int = 1000

    warmup_ratio: float = 0.0 # ratio of iterations for LR warmup
    warmdown_ratio: float = 0.2 # ratio of iterations for LR warmdown
    final_lr_frac: float = 0.0 # final LR is this fraction of the initial LR

@dataclass
class S1PretrainConfig:
    device:str = ""
    stage: str = "pretrain"
    data: DataConfig = None
    tokenizer: TokenizerConfig = None
    model: ModelConfig = None
    pretrain: PretrainConfig = None

def from_dict(cls, data):
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            if hasattr(f.type, "__dataclass_fields__"):
                kwargs[f.name] = from_dict(f.type, data[f.name])
            else:
                kwargs[f.name] = data[f.name]
    return cls(**kwargs)

def load_config(yaml_config_file:str):
    with open(yaml_config_file) as f:
        data = yaml.safe_load(f)
    if data["stage"] == 'pretrain':
        return from_dict(S1PretrainConfig, data)
    else:
        raise ValueError(f"unknown training stage {data}")
    
if __name__ == "__main__":
    config = load_config("/mnt/d/work/code/smallinsights/smallinsights/train/config_s1_pretrain.yaml")
    print(config)
    print(asdict(config))