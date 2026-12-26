"""Bound temporary memory for the exploratory no-timing CA graph.

Only NumPy's concatenate-then-unique is changed. Node IDs are the same ranks
in the sorted set of doublets, and link order and all CA kernels are frozen.
"""
from types import FunctionType

import numpy as np

from offset4d.chain import candidates


class DoubletArrays:
    """Keep incoming and outgoing codes separate until sorted node IDs exist."""

    chunk = 8_000_000
    union_batch = 24_000_000

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def concatenate(arrays):
        assert len(arrays) == 2 and arrays[0].dtype == arrays[1].dtype == np.int64
        return tuple(arrays)

    def unique(self, arrays, return_inverse):
        assert return_inverse
        inverse = np.empty(sum(len(a) for a in arrays), dtype=np.int32)
        chunks = []
        base = 0
        for values in arrays:
            for j in range(0, len(values), self.chunk):
                part = values[j:j + self.chunk]
                local_nodes, local_inverse = np.unique(part, return_inverse=True)
                sl = slice(base + j, base + j + len(part))
                inverse[sl] = local_inverse
                chunks.append((sl, local_nodes))
            base += len(values)
        nodes = np.empty(0, dtype=np.int64)
        group, size = [], 0
        for _, local_nodes in chunks:
            group.append(local_nodes)
            size += len(local_nodes)
            if size >= self.union_batch:
                nodes = np.unique(np.concatenate([nodes, *group]))
                group, size = [], 0
        if group:
            nodes = np.unique(np.concatenate([nodes, *group]))
        assert len(nodes) <= np.iinfo(np.int32).max
        for sl, local_nodes in chunks:
            inverse[sl] = np.searchsorted(nodes, local_nodes)[inverse[sl]]
        return nodes, inverse


compact_candidates = FunctionType(candidates.__code__, {**candidates.__globals__, "np": DoubletArrays()},
                                  candidates.__name__, candidates.__defaults__, candidates.__closure__)
