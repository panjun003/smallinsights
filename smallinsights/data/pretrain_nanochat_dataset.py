import os
import pyarrow.parquet as pq
from collections import deque
import torch

from smallinsights.comm.utils import get_dist_info
from smallinsights.data.parquet_files_utils import list_parquet_files

# -----------------------------------------------------------------------------
# These functions are useful utilities to other modules, can/should be imported
def parquets_iter_batched(data_dir, split, rank=0, world_size=1):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split can be "train" or "val". the last parquet file will be val.
    - start/step are useful for skipping rows in DDP. e.g. start=rank, step=world_size
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files(data_dir)
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(rank, pf.num_row_groups, world_size):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts