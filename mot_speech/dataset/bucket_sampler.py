"""Length- and duration-bucketed batch samplers for Continuous MoT-TTS & Mimi-VAE training."""

from __future__ import annotations

import random

import torch
from torch.utils.data import BatchSampler, Sampler

SR = 24000


class LengthBucketBatchSampler(BatchSampler):
    """Dynamic length-bucketed batch sampler bounded by max padded tokens and max batch size."""

    def __init__(
        self,
        costs: list[int],
        *,
        max_tokens: int = 1600,
        max_batch_size: int = 8,
        bucket_size: int = 1024,
        seed: int = 42,
        epoch: int = 0,
    ):
        self.costs = costs
        self.max_tokens = int(max_tokens)
        self.max_batch_size = int(max_batch_size)
        self.bucket_size = int(bucket_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.batches = self._build_batches(self.epoch)

    def _build_batches(self, epoch: int) -> list[list[int]]:
        gen = torch.Generator().manual_seed(self.seed + epoch)
        n = len(self.costs)
        perm = torch.randperm(n, generator=gen).tolist()
        batches: list[list[int]] = []
        for start in range(0, n, self.bucket_size):
            bucket = perm[start:start + self.bucket_size]
            bucket.sort(key=lambda idx: self.costs[idx])
            cur_batch: list[int] = []
            cur_max = 0
            for idx in bucket:
                c = self.costs[idx]
                next_max = max(cur_max, c)
                next_len = len(cur_batch) + 1
                if cur_batch and (next_len > self.max_batch_size or next_len * next_max > self.max_tokens):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max = c
                else:
                    cur_batch.append(idx)
                    cur_max = next_max
            if cur_batch:
                batches.append(cur_batch)
        batch_order = torch.randperm(len(batches), generator=gen).tolist()
        return [batches[i] for i in batch_order]

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self.batches = self._build_batches(self.epoch)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class SecondsBucketSampler(Sampler):
    """Batches of similar length with padded duration <= batch_seconds."""

    def __init__(self, utts, batch_seconds, max_sec, max_batch, shuffle=True, seed=0):
        self.lens = [min(u["num_samples"] / u.get("sample_rate", SR), max_sec) for u in utts]
        self.bs, self.maxb, self.shuffle, self.seed, self.epoch = batch_seconds, max_batch, shuffle, seed, 0
        self._cached_batches = self._batches()

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(len(self.lens)))
        if self.shuffle:
            rng.shuffle(idx)
        batches = []
        for c in range(0, len(idx), 4096):
            chunk = sorted(idx[c:c + 4096], key=lambda j: self.lens[j])
            cur, cur_max = [], 0.0
            for j in chunk:
                m = max(cur_max, self.lens[j])
                if cur and (m * (len(cur) + 1) > self.bs or len(cur) >= self.maxb):
                    batches.append(cur)
                    cur, m = [], self.lens[j]
                cur.append(j)
                cur_max = m
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self._cached_batches = self._batches()

    def __iter__(self):
        batches = self._cached_batches
        self.epoch += 1
        self._cached_batches = self._batches()
        yield from batches

    def __len__(self):
        return len(self._cached_batches)
