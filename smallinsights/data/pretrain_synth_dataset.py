import os
import pyarrow.parquet as pq
from collections import deque
import torch

from smallinsights.comm.utils import get_dist_info
from smallinsights.data.parquet_files_utils import list_parquet_files

# def test():
#     # pf = pq.ParquetFile("/mnt/d/work/data/synth/base_data/synth_001.parquet")
#     # pf = pq.ParquetFile("/mnt/d/work/data/nanochat/base_data/shard_01659.parquet")
#     # print(pf.num_row_groups)
#     # for rg_idx in range(0, pf.num_row_groups, 1):
#     #     rg = pf.read_row_group(rg_idx)
#     #     texts = rg.column('text').to_pylist()
#     #     print(len(texts))
#         # print([len(t) for t in texts])
#         # print(texts)
#         # break
#     table = pq.read_table("/mnt/d/work/data/synth/base_data/synth_001.parquet")   # memory heavy for large data

#     for global_index, row in enumerate(table.to_pylist()):
#         # if global_index % num_shards == shard_id:
#         print(global_index)
#         print(type(row))
#         print(row.keys())
#         print(row["query"])
#         print(row["synthetic_reasoning"])
#         print(row["synthetic_answer"])
#         break

# def list_parquet_files(data_dir):
#     """ Looks into a data dir and returns full paths to all parquet files. """
#     # data_dir = DATA_DIR if data_dir is None else data_dir
#     parquet_files = sorted([
#         f for f in os.listdir(data_dir)
#         if f.endswith('.parquet') and not f.endswith('.tmp')
#     ])
#     parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
#     return parquet_paths

def parquets_iter_batched(data_dir, split='train', rank=0, world_size=1):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split can be "train" or "val". the last parquet file will be val.
    - start/step are useful for skipping rows in DDP. e.g. start=rank, step=world_size
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files(data_dir)
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        table = pq.read_table(filepath)
        batch_text = []
        for global_index, row in enumerate(table.to_pylist()):
            if global_index % world_size == rank:
                query = row["query"]
                synthetic_reasoning = row["synthetic_reasoning"]
                synthetic_answer = row["synthetic_answer"]
                single_text = f"{query}\n<think>\n{synthetic_reasoning}\n</think>\n{synthetic_answer}"
                batch_text.append(single_text)
            if len(batch_text) == 1024:
                yield batch_text
                batch_text = []
        if len(batch_text) > 0:
            yield batch_text

# dataset = parquets_iter_batched("/mnt/d/work/data/synth/base_data")
# for i, batch in enumerate(dataset):
#     print("----------------------------")
#     print(f"batch {i}: {len(batch)}")
#     for text in batch:
#         print(text[0:100])
#     if i == 10:
#         break