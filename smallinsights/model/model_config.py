from dataclasses import dataclass

@dataclass
class ModelConfig:
    sequence_len: int = 1024
    vocab_size: int = 50304
    num_layer: int = 12
    num_head: int = 6 # number of query heads
    num_kv_head: int = 6 # number of key/value heads (MQA)
    embd_dim: int = 768
    intermediate_size:int = 768 * 4
    head_dim: int = 64
    num_layer_loop: int = 1
    embd_dim_proj:int = 64

    block_type:str = ""
    use_attn_last_block:bool = False
    num_linear_layer:int = 1
    num_experts:int = -1
    num_experts_per_tok:int = 2
    norm_topk_prob:bool = True