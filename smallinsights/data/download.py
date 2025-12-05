"""
The base/pretraining dataset is a set of parquet files.
This file contains utilities for:
- iterating over the parquet files and yielding documents from it
- download the files on demand if they are not on disk

For details of how the dataset was prepared, see `repackage_data_reference.py`.
"""

import os
import argparse
import time
import requests
import pyarrow.parquet as pq
from multiprocessing import Pool
from typing import Callable
from tqdm import tqdm

def download_single_file(source_file_url:str, target_file_full_path:str):
    """ Downloads a single file index, with some backoff """

    # Construct the local filepath for this file and skip if it already exists
    # filename = index_to_filename(index)
    # filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(target_file_full_path):
        print(f"Skipping {target_file_full_path} (already exists)")
        return True

    # Construct the remote URL for this file
    # url = f"{BASE_URL}/{filename}"
    print(f"Downloading {os.path.basename(target_file_full_path)}...")

    # Download with retries
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(source_file_url, stream=True, timeout=30)
            response.raise_for_status()
            # Write to temporary file first
            temp_path = target_file_full_path + f".tmp"
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
            # Move temp file to final location
            os.rename(temp_path, target_file_full_path)
            print(f"Successfully downloaded {target_file_full_path}")
            return True

        except (requests.RequestException, IOError) as e:
            print(f"Attempt {attempt}/{max_attempts} failed for {target_file_full_path}: {e}")
            # Clean up any partial files
            for path in [target_file_full_path + f".tmp", target_file_full_path]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except:
                        pass
            # Try a few times with exponential backoff: 2^attempt seconds
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {target_file_full_path} after {max_attempts} attempts")
                return False

    return False

def download_dataset(
        base_url:str,
        start_id:int,
        end_id:int, # included end id
        index_to_filename: Callable[[int], str],
        target_dir:str,
        num_workers:int = 1,
        download_num_files:int = -1
):
    ids_to_download = list(range(start_id, end_id + 1))
    if download_num_files > 0:
        ids_to_download = ids_to_download[0:download_num_files]
    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)
    download_parameters = []
    base_url = base_url.rstrip('/')
    for id in ids_to_download:
        file_name = index_to_filename(id)
        source_file_url = f"{base_url}/{file_name}"
        target_file_path = os.path.join(target_dir, file_name)
        download_parameters.append((source_file_url, target_file_path))

    with Pool(num_workers) as pool:
        results = list(
            tqdm(
                pool.starmap(download_single_file, download_parameters),
                total=len(download_parameters),
                desc="Downloading"
            )
        )
    
    # Report results
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {target_dir}")

if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description="Download FineWeb-Edu 100BT dataset shards")
    # parser.add_argument("-n", "--num-files", type=int, default=-1, help="Number of shards to download (default: -1), -1 = disable")
    # parser.add_argument("-w", "--num-workers", type=int, default=1, help="Number of parallel download workers (default: 4)")
    # args = parser.parse_args()

    download_dataset(
        base_url="https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix/resolve/main/climbmix_small/",
        start_id=0,
        end_id=99,
        index_to_filename=lambda index: f"shard_{index}.tokenized.parquet",
        target_dir='/mnt/d/work/data/nemotron_climbmix'
    )

