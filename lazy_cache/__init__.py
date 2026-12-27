"""Lazy bounded LRU cache extension for diffusion-pipe (Form B).

Public API:
    - LazyCache: bounded on-disk LRU store implementing the Cache-like
      ``__getitem__`` / ``__len__`` / ``get_or_compute`` contract.
    - LazyLRUDataset: drop-in replacement for ``Dataset`` that computes VAE
      latents and text embeddings lazily instead of pre-caching everything.
    - SampleSource / RegisteredSource: plugin protocol for custom media sources.
"""

from .cache import LazyCache, LazyCacheStats
from .dataset import LazyLRUDataset, LazySizeBucketDataset
from .source import SampleSource, register_source, get_source

__all__ = [
    'LazyCache',
    'LazyCacheStats',
    'LazyLRUDataset',
    'LazySizeBucketDataset',
    'SampleSource',
    'register_source',
    'get_source',
]
