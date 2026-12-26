from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class PackedTokenDataset(Dataset):
    def __init__(self, directory, sequence_length):
        self.sequence_length = sequence_length
        paths = sorted(Path(directory).glob("*.bin"))
        if not paths:
            raise FileNotFoundError(f"No .bin shards found in {directory}")
        arrays = [np.memmap(p, dtype=np.uint32, mode="r") for p in paths]
        self.arrays = arrays
        self.ends = []
        total = 0
        for a in arrays:
            total += len(a)
            self.ends.append(total)
        self.total_tokens = total
        self.samples = max(0, (total - 1) // sequence_length)

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        start = index * self.sequence_length
        end = start + self.sequence_length + 1
        pieces = []
        cursor = start
        while cursor < end:
            shard_index = 0
            while shard_index < len(self.ends) and cursor >= self.ends[shard_index]:
                shard_index += 1
            local_start = cursor if shard_index == 0 else cursor - self.ends[shard_index - 1]
            take = min(end - cursor, self.ends[shard_index] - cursor)
            pieces.append(np.asarray(self.arrays[shard_index][local_start:local_start + take], dtype=np.int64))
            cursor += take
        ids = torch.from_numpy(np.concatenate(pieces).astype(np.int64, copy=False))
        return ids[:-1], ids[1:]
