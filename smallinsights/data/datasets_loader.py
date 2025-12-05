import os
import pyarrow.parquet as pq
from collections import deque
import torch
import random
from typing import List, Dict, Any

from smallinsights.comm.utils import get_dist_info
from smallinsights.data.pretrain_nanochat_dataset import parquets_iter_batched as nanochat_parquets_iter_batched
from smallinsights.data.pretrain_synth_dataset import parquets_iter_batched as synth_parquets_iter_batched

registered_datasets = {
    "nanochat": nanochat_parquets_iter_batched,
    "nemotron_climbmix": nanochat_parquets_iter_batched,
    "synth": synth_parquets_iter_batched
}

def datasets_mix_iter_batched(datasets_config: List[Dict[str, Any]], split, rank, world_size):
    interators = []
    weights = []
    for dataset in datasets_config:
        weights.append(dataset["mix_rate"])
        dataset_iter_batched_fn = registered_datasets[dataset["name"]]
        interators.append(iter(
            dataset_iter_batched_fn(dataset["path"], split=split, rank=rank, world_size=world_size)
        ))
    while True:
        if not interators:
            break
        # weights must match the remaining iterators
        visible_weights = [
            w for w, it in zip(weights, interators)
        ]
        total = sum(visible_weights)
        normalized = [w/total for w in visible_weights]
        # choose one interator according to normalized weights
        idx = random.choices(range(len(interators)), weights=normalized)[0]
        try:
            yield next(interators[idx])
        except StopIteration:
            # remove exhausted iterator
            interators.pop(idx)
            # remove corresponding weight and continue
            weights.pop(idx)

def tokenizing_distributed_data_loader(dataset, tokenizer, data_dir, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128, device="cuda", datasets_config=None):
    """Stream pretraining text from parquet files, tokenize, yield training batches."""
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    needed_tokens = B * T + 1 # +1 is because we also need the target at the last token
    # get the tokenizer and the bos token
    # tokenizer = get_tokenizer()
    bos_token = tokenizer.get_bos_token_id()
    # scratch buffer holds the tokens for one iteration
    token_buffer = deque() # we stream tokens on the right and pop from the left

    # parquets_iter_batched = registered_datasets[dataset]
    if dataset == "mix":
        text_batches = datasets_mix_iter_batched(datasets_config=datasets_config, split=split, rank=ddp_rank, world_size=ddp_world_size)
    else:
        text_batches = registered_datasets[dataset](data_dir=data_dir, split=split, rank=ddp_rank, world_size=ddp_world_size)

    # infinite iterator over document batches
    def document_batches():
        while True:
            # batch will iterate in group size of the parquet files, usually e.g. 1024 rows
            # or batch in parquets_iter_batched(data_dir=data_dir, split=split, rank=ddp_rank, world_size=ddp_world_size):
            for batch in text_batches:
                # for the tokenizer we might want to go in usually smaller batches, e.g. 128 rows
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size]
    batches = document_batches()

    batch_index = 0
    while True:
        # Accumulate enough tokens for one iteration before yielding.
        while len(token_buffer) < needed_tokens:
            doc_batch = next(batches)
            token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
            for tokens in token_lists:
                token_buffer.extend(tokens)
            batch_index += 1
        # Move tokens from the deque into the scratch buffer
        tokens = [token_buffer.popleft() for _ in range(needed_tokens)]
        # CUDA supports memory pinning for faster transfers between CPU and GPU:
        scratch = torch.tensor(tokens, dtype=torch.int64, pin_memory=(device == "cuda"))
        # Create the inputs/targets as 1D tensors
        inputs_cpu = scratch[:-1].to(dtype=torch.int32)
        targets_cpu = scratch[1:]
        # Reshape to 2D and move to GPU async
        inputs = inputs_cpu.view(B, T).to(device=device, dtype=torch.int32, non_blocking=True)
        targets = targets_cpu.view(B, T).to(device=device, dtype=torch.int64, non_blocking=True)
        yield inputs, targets