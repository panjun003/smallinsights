import os
import glob
import json
import argparse
import logging
import tiktoken
import tqdm
import concurrent.futures
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from huggingface_hub import snapshot_download
from collections import defaultdict

# adapt from https://github.com/karpathy/nanochat/pull/160/files#diff-1a5a1603659973f854566f3eb63bfb70cc4eeede5cd993a070bc71ff2a00d2c8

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

def download_data(input_folder):
    """
    Download the data from huggingface
    """
    snapshot_download(
        repo_id="nvidia/ClimbMix",
        repo_type="dataset",
        allow_patterns=["climbmix_small/*.parquet"],
        local_dir=input_folder,
        max_workers=16
    )

def process_file(tokenizer, input_file, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, os.path.basename(input_file))
    total_tokens_file = 0
    # cluster_doc = defaultdict(int)
    # cluster_token = defaultdict(int)

    writer = None
    try:
        parquet_file = pq.ParquetFile(input_file)

        # total number of rows -> used for tqdm progress
        total_rows = parquet_file.metadata.num_rows
        batch_size = 1024

        print(parquet_file.metadata)

        pbar = tqdm.tqdm(
            total=total_rows,
            desc=os.path.basename(input_file),
            unit="rows"
        )
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            batch = batch.to_pydict()
            out_records = {
                # "cluster_id": [],
                "gpt2_token_count": [],
                "text": []
            }
            # for cluster_id, tokens, token_count in zip(batch["cluster_id"], batch["tokens"], batch["token_count"]):
            for tokens, token_count in zip(batch["tokens"], batch["token_count"]):
                # try:
                text = tokenizer.decode(tokens)
                if token_count is None:
                    token_count = len(tokens)
                total_tokens_file += token_count
                # cluster_doc[cluster_id] += 1
                # cluster_token[cluster_id] += token_count
                # out_records["cluster_id"].append(cluster_id)
                out_records["gpt2_token_count"].append(token_count)
                out_records["text"].append(text)
                # except Exception as e:
                #     logging.error(f"Token decoding error in file {input_file}: {e}")
                #     continue
            # Write 1024-row chunk to output parquet
            table = pa.table(out_records)
            if writer is None:
                writer = pq.ParquetWriter(
                    output_file,
                    schema=table.schema,
                    compression="zstd"
                )

            writer.write_table(table)

            # 🔥 Update progress bar by number of rows processed
            pbar.update(len(out_records["gpt2_token_count"]))
        pbar.close()
        if writer:
            writer.close()

    except Exception as e:
        logging.error(f"Error processing {input_file}: {e}")

    # return input_file, total_tokens_file, cluster_doc, cluster_token
    return input_file, total_tokens_file

def process_file1(tokenizer, input_file, output_folder):
    """
    Process a single Parquet file:
      - Use GPT2 tokenizer to detokenize each row's tokens;
      - Create a new DataFrame with token_count, and detokenized text;
      - Write to a new .detokenized.parquet file;
      - Return the filename and total token count for that file.
    """
    output_file = os.path.join(
        output_folder,
        os.path.basename(input_file)
    )
    os.makedirs(output_folder, exist_ok=True)
    # tokenizer = tiktoken.get_encoding("gpt2")
    total_tokens_file = 0
    cluster_doc = defaultdict(int)
    cluster_token = defaultdict(int)
    try:
        df = pd.read_parquet(input_file)
        records = []

        for _, row in tqdm.tqdm(df.iterrows(), desc=os.path.basename(input_file), total=len(df)):
            cluster_id = row.get("cluster_id", -1)
            tokens = row.get("tokens", [])
            token_count = row.get("token_count", len(tokens))
            total_tokens_file += token_count

            try:
                text = tokenizer.decode(tokens)
                cluster_doc[cluster_id] += 1
                cluster_token[cluster_id] += token_count
            except Exception as e:
                logging.error(f"Token decoding error in file {input_file}: {e}")
                continue

            record = {
                "cluster_id": cluster_id,
                "gpt2_token_count": token_count,
                "text": text
            }
            records.append(record)

        # Convert to DataFrame and save
        # Use smaller row groups (1024 rows each) to match smollm format
        new_df = pd.DataFrame(records)
        new_df.to_parquet(output_file, index=False, row_group_size=1024)

    except Exception as e:
        logging.error(f"Error processing file {input_file}: {e}")

    return input_file, total_tokens_file, cluster_doc, cluster_token

def process_folder_parallel(input_folder, output_folder, num_workers):
    """
    Find all .parquet files in the specified folder and process them in parallel:
      - Start a process for each file;
      - Display overall file processing progress using tqdm;
      - Accumulate the token count from all files.
    """
    tokenized_files = glob.glob(os.path.join(input_folder, "*.parquet"))
    if not tokenized_files:
        logging.warning("No .parquet files found in the specified folder.")
        return

    total_tokens_all = 0
    # total_cluster_doc = defaultdict(int)
    # total_cluster_token = defaultdict(int)

    # with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
    #     # Submit processing tasks for all files
    #     futures = {executor.submit(process_file, file, output_folder): file for file in tokenized_files}
    #     for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing files"):
    #         file, tokens_in_file, cluster_doc, cluster_token = future.result()
    #         for k, v in cluster_doc.items():
    #             total_cluster_doc[k] += v
    #         for k, v in cluster_token.items():
    #             total_cluster_token[k] += v
    #         logging.info(f"Processed file {file}, total tokens: {tokens_in_file}")
    #         total_tokens_all += tokens_in_file
    
    tokenizer = tiktoken.get_encoding("gpt2")
    for file in tqdm.tqdm(tokenized_files):
        file, tokens_in_file = process_file(tokenizer, file, output_folder)
        # for k, v in cluster_doc.items():
        #     total_cluster_doc[k] += v
        # for k, v in cluster_token.items():
        #     total_cluster_token[k] += v
        total_tokens_all += tokens_in_file

    logging.info(f"Total tokens across all files: {total_tokens_all}")

    dataset_info = {
        "total_tokens_all": total_tokens_all,
        # "total_cluster_doc": total_cluster_doc,
        # "total_cluster_token": total_cluster_token
    }
    print(total_tokens_all)
    # print(total_cluster_doc)
    # print(total_cluster_token)

    return dataset_info


if __name__ == "__main__":
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    # parser = argparse.ArgumentParser(
    #     description="Parallel processing using openai/tiktoken to detokenize tokens in tokenized parquet files, tracking progress and token count"
    # )
    # parser.add_argument("--data_dir", type=str, default="./climbmix_small", help="Path to folder containing tokenized parquet files")
    # parser.add_argument(
    #     "--num_workers", type=int, default=os.cpu_count(), help="Number of parallel processing workers, defaults to CPU core count"
    # )
    # args = parser.parse_args()
    # input_folder = os.path.join(args.data_dir, "climbmix_small")
    # output_folder = args.data_dir
    # # download the data from huggingface
    # print(f"Downloading data from huggingface to {args.data_dir}")
    # download_data(args.data_dir)
    # input_folder = "/mnt/d/work/data/nemotron_climbmix/climbmix_small/tokenized"
    # output_folder = "/mnt/d/work/data/nemotron_climbmix/climbmix_small/decoded"
    # print(f"Processing data from {input_folder} to {output_folder}")
    # print(os.cpu_count())
    # result = process_folder_parallel(input_folder, output_folder, 1)
    # # print(f"Removing input folder {input_folder}")
    # # os.system(f"rm -rf {input_folder}")
    # with open(os.path.join(output_folder, "climbmix_small_dataset_info.json"), mode='w') as output:
    #     json.dump(result, output, indent=4)
    # print(f"Done processing data")

    # batch_inter = parquets_iter_batched(
    #     data_dir="/mnt/d/work/data/nemotron_climbmix/climbmix_small/decoded",
    #     split="train"
    # )
    # for batch in batch_inter:
    #     print(len(batch))