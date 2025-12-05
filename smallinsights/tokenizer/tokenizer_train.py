import os
import pyarrow.parquet as pq
import regex as re
from collections import defaultdict, Counter
from heapq import heappush, heappop
import multiprocessing as mp
from typing import List, Tuple, Set, Dict, Optional
import logging
from tqdm import tqdm
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Default GPT-4 style regex pattern for splitting text
GPT4_PATTERN = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"

Pair = Tuple[int, int]

class Word:
    def __init__(self, ids: List[int]):
        self.ids = ids

    def pairs(self) -> List[Pair]:
        return [(self.ids[i], self.ids[i+1]) for i in range(len(self.ids)-1)]

    def merge_pair(self, pair: Pair, new_id: int) -> List[Tuple[Pair, int]]:
        a, b = pair
        n = len(self.ids)
        if n < 2:
            return []

        out = []
        deltas = []
        i = 0
        while i < n:
            if i + 1 < n and self.ids[i] == a and self.ids[i + 1] == b:
                left = out[-1] if out else None
                right = self.ids[i + 2] if i + 2 < n else None

                # Track pair count changes
                if left is not None:
                    deltas.append(((left, a), -1))
                    deltas.append(((left, new_id), 1))
                deltas.append(((a, b), -1))
                if right is not None:
                    deltas.append(((b, right), -1))
                    deltas.append(((new_id, right), 1))

                out.append(new_id)
                i += 2
            else:
                out.append(self.ids[i])
                i += 1

        self.ids = out
        return deltas

class MergeJob:
    def __init__(self, pair: Pair, count: int, pos: Set[int]):
        self.pair = pair
        self.count = count
        self.pos = pos

    def __lt__(self, other):
        # Max-heap by count; tie-break to ascending pair order
        if self.count != other.count:
            return self.count > other.count
        return self.pair < other.pair

def count_pairs_chunk(chunk: List[Tuple[int, Word, int]]) -> Tuple[Dict[Pair, int], Dict[Pair, Set[int]]]:
    local_pc = Counter()
    local_wtu = defaultdict(set)
    for idx, word, count in chunk:
        if len(word.ids) >= 2 and count != 0:
            for pair in word.pairs():
                local_pc[pair] += count
                local_wtu[pair].add(idx)
    return local_pc, local_wtu
def count_pairs_parallel(words: List[Word], counts: List[int], pool: mp.Pool) -> Tuple[Dict[Pair, int], Dict[Pair, Set[int]]]:


    # Split work into chunks for parallel processing
    chunk_size = max(1, len(words) // mp.cpu_count())
    chunks = [(i, words[i], counts[i]) for i in range(len(words))]
    chunks = [chunks[i:i + chunk_size] for i in range(0, len(chunks), chunk_size)]
    
    results = pool.map(count_pairs_chunk, chunks)
    
    pair_counts = Counter()
    where_to_update = defaultdict(set)
    for pc, wtu in results:
        pair_counts.update(pc)
        for pair, indices in wtu.items():
            where_to_update[pair].update(indices)
    
    return dict(pair_counts), dict(where_to_update)


class Tokenizer:
    def __init__(self):
        self.merges: Dict[Pair, int] = {}
        self.pattern: str = ""
        self.compiled_pattern: Optional[re.Pattern] = None

    def train_from_iterator(self, iterator, vocab_size: int, train_max_chars:int, buffer_size: int = 8192, pattern: Optional[str] = None):
        # Set pattern and compile regex
        self.pattern = pattern or GPT4_PATTERN
        try:
            self.compiled_pattern = re.compile(self.pattern)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern: {e}")

        # Count chunks from iterator
        counts = Counter()
        total_sequences = 0
        buf = []

        logging.info(f"Processing sequences from iterator (buffer_size: {buffer_size})")
        with tqdm(total=train_max_chars, desc="Processing text", unit="char") as pbar:
            for item in iterator:
                buf.append(item)
                if len(buf) >= buffer_size:
                    total_sequences += len(buf)
                    counts.update(self._process_buffer(buf))
                    num_processed_chars = sum([len(s) for s in buf])
                    pbar.update(num_processed_chars)
                    buf = []
            
            if buf:
                total_sequences += len(buf)
                counts.update(self._process_buffer(buf))
                num_processed_chars = sum([len(s) for s in buf])
                pbar.update(num_processed_chars)

        logging.info(f"Processed {total_sequences} sequences total, {len(counts)} unique")

        # Prepare words and counts
        # words = [Word([ord(c) for c in chunk]) for chunk in counts]
        words = [Word(list(chunk.encode('utf-8'))) for chunk in counts]
        cvec = [counts[chunk] for chunk in counts]
        self._train_core_incremental(words, cvec, vocab_size)

    def _process_string(self, s: str) -> Counter:
            return Counter(self.compiled_pattern.findall(s))
    def _process_buffer(self, buf: List[str]) -> Counter:
        with mp.Pool() as pool:
            results = pool.map(self._process_string, buf)
        return sum(results, Counter())

    def _train_core_incremental(self, words: List[Word], counts: List[int], vocab_size: int):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        num_merges = vocab_size - 256
        logging.info(f"Starting BPE training: {num_merges} merges to compute")
        self.merges.clear()

        with mp.Pool() as pool:
            pair_counts, where_to_update = count_pairs_parallel(words, counts, pool)
        
        logging.info(f"Building heap with {len(pair_counts)} unique pairs")
        heap = []
        for pair, pos in where_to_update.items():
            c = pair_counts.get(pair, 0)
            if c > 0:
                heappush(heap, MergeJob(pair, c, pos))

        merges_done = 0
        last_log_percent = 0

        logging.info("Starting merge loop")
        while merges_done < num_merges and heap:
            top = heappop(heap)
            
            current = pair_counts.get(top.pair, 0)
            if top.count != current:
                if current > 0:
                    heappush(heap, MergeJob(top.pair, current, top.pos))
                continue
            if top.count == 0:
                break

            new_id = 256 + merges_done
            self.merges[top.pair] = new_id

            local_pos_updates = defaultdict(set)
            for word_idx in top.pos:
                changes = words[word_idx].merge_pair(top.pair, new_id)
                for pair, delta in changes:
                    delta_total = delta * counts[word_idx]
                    if delta_total != 0:
                        pair_counts[pair] = pair_counts.get(pair, 0) + delta_total
                        if delta > 0:
                            local_pos_updates[pair].add(word_idx)

            for pair, pos in local_pos_updates.items():
                cnt = pair_counts.get(pair, 0)
                if cnt > 0:
                    heappush(heap, MergeJob(pair, cnt, pos))

            merges_done += 1
            current_percent = (merges_done * 100) // num_merges
            if current_percent > last_log_percent:
                logging.info(
                    f"Progress: {current_percent}% ({merges_done}/{num_merges} merges) - "
                    f"Last merge: {top.pair} -> {new_id} (frequency: {top.count})"
                )
                last_log_percent = current_percent

        logging.info(f"Finished training: {merges_done} merges completed")

    def get_pattern(self) -> str:
        return self.pattern

    def get_mergeable_ranks(self) -> List[Tuple[bytes, int]]:
        mergeable_ranks = []
        token_bytes = [bytes([i]) for i in range(256)]

        for i, bytes_ in enumerate(token_bytes):
            mergeable_ranks.append((bytes_, i))

        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        for (left, right), merged_id in sorted_merges:
            merged_bytes = token_bytes[left] + token_bytes[right]
            if len(token_bytes) <= merged_id:
                token_bytes.extend([b''] * (merged_id - len(token_bytes) + 1))
            token_bytes[merged_id] = merged_bytes
            mergeable_ranks.append((merged_bytes, merged_id))

        return mergeable_ranks

    def encode(self, text: str) -> List[int]:
        all_ids = []
        for chunk in self.compiled_pattern.findall(text):
            ids = [ord(c) for c in chunk]
            while len(ids) >= 2:
                best_pair = None
                best_idx = None
                best_new_id = float('inf')

                for i in range(len(ids)-1):
                    pair = (ids[i], ids[i+1])
                    if pair in self.merges and self.merges[pair] < best_new_id:
                        best_idx = i
                        best_pair = pair
                        best_new_id = self.merges[pair]

                if best_pair is None:
                    break

                ids[best_idx] = best_new_id
                ids.pop(best_idx + 1)

            all_ids.extend(ids)
        return all_ids