"""Memory-mapped packed blocks and one index permutation per training epoch."""

from __future__ import annotations

import json
from bisect import bisect_right
from itertools import accumulate
from operator import index
from pathlib import Path

import numpy as np


class TokenBlocks:
    def __init__(self, directory, sequence_length=4096):
        if sequence_length <= 0:
            raise ValueError('Sequence length must be positive.')
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['status'] != 'complete' or manifest['format_version'] != 1 or manifest['dtype'] != '<u2':
            raise ValueError('Only completed little-endian uint16 token data is supported.')
        shards = manifest['shards']
        names = [shard['file'] for shard in shards]
        if len(set(names)) != len(names) or any(Path(name).name != name for name in names):
            raise ValueError('Shard names must be unique basenames.')
        for shard in shards:
            if (shard['tokens'] <= 0 or shard['bytes'] != shard['tokens'] * 2
                    or (directory / shard['file']).stat().st_size != shard['bytes']):
                raise ValueError('Token shard size does not match its manifest.')
        self.ends = list(accumulate(shard['tokens'] for shard in shards))
        self.token_count = self.ends[-1] if self.ends else 0
        if self.token_count != manifest['tokens'] or manifest['bytes'] != self.token_count * 2:
            raise ValueError('Token totals do not match the shard manifest.')
        self.sequence_length = sequence_length
        self.maps = [np.memmap(directory / name, mode='r', dtype='<u2') for name in names]

    def __len__(self):
        # Keep the trailing tokens on disk; full blocks also need one next-token target.
        return max(0, (self.token_count - 1) // self.sequence_length)

    @property
    def tail_tokens(self):
        return max(0, self.token_count - (len(self) * self.sequence_length + 1))

    def __getitem__(self, block):
        block = index(block)
        if block < 0:
            block += len(self)
        if not 0 <= block < len(self):
            raise IndexError('Packed block index is out of range.')
        start = block * self.sequence_length
        remaining = self.sequence_length + 1
        shard = bisect_right(self.ends, start)
        offset = start - (self.ends[shard - 1] if shard else 0)
        chunks = []
        while remaining:
            part = self.maps[shard][offset:offset + remaining]
            chunks.append(part)
            remaining -= len(part)
            shard += 1
            offset = 0
        values = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        values = values.astype(np.int64)
        return values[:-1], values[1:]


class EpochShuffle:
    def __init__(self, size):
        if size < 0:
            raise ValueError('Sampler size cannot be negative.')
        self.size = size
        self.rng = np.random.Generator(np.random.PCG64(137))

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self.rng.permutation(self.size))
