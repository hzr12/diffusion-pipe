"""Pluggable sample source interface for lazy datasets.

A source yields lightweight ``Sample`` records (a URL/reference to the media plus
its caption and optional dimensions).  No VAE / text-encoder work happens here;
that is done on demand by the lazy dataset when a latent or embedding is needed.

The built-in ``local`` source enumerates a directory of ``image + matching .txt``
files, i.e. exactly the layout upstream diffusion-pipe already expects.  External
plugins (for example a streaming booru/parquet+tar reader) can register a factory
under a name and select it with ``[source] plugin = 'name'`` in dataset.toml.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Sample:
    """One media sample from a source.

    ``ref`` is a source-defined string (a local path, or e.g.
    ``booru://danbooru2026/0042/1234567.webp``).  It is passed unchanged to
    ``SampleSource.open_media(ref)`` when the sample is actually needed.
    """

    ref: str
    caption: str
    width: int = 0
    height: int = 0
    frames: int = 1
    meta: dict[str, Any] = field(default_factory=dict)


class SampleSource:
    """Protocol for a lazy sample source."""

    name = 'base'

    def __len__(self) -> int:
        raise NotImplementedError

    def __iter__(self) -> Iterable[Sample]:
        raise NotImplementedError

    def get(self, index: int) -> Sample:
        raise NotImplementedError

    def open_media(self, ref: str):
        """Return a PIL image (or media bytes) for ``ref``.

        The upstream ``PreprocessMediaFile`` handles PIL images and file-like
        objects; returning a PIL Image is the simplest contract for image sources.
        """
        raise NotImplementedError


class LocalDirectorySource(SampleSource):
    """Built-in source: local directory of ``image + same-stem .txt`` files."""

    name = 'local'

    def __init__(self, path: str, extensions: tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.webp')):
        self.path = Path(path)
        if not self.path.is_dir():
            raise RuntimeError(f'Invalid lazy_cache directory: {self.path}')
        files = sorted(p for p in self.path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
        self.samples: list[Sample] = []
        for p in files:
            cap_path = p.with_suffix('.txt')
            caption = cap_path.read_text(encoding='utf-8').strip() if cap_path.exists() else ''
            self.samples.append(Sample(ref=str(p), caption=caption))
        if not self.samples:
            raise RuntimeError(f'No media found in {self.path}')

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def get(self, index: int) -> Sample:
        return self.samples[index]

    def open_media(self, ref: str):
        from PIL import Image

        with Image.open(ref) as img:
            img.load()
            return img.copy()


_SOURCE_FACTORIES: dict[str, Callable[[dict[str, Any]], SampleSource]] = {
    'local': lambda cfg: LocalDirectorySource(cfg['path']),
}


def register_source(name: str, factory: Callable[[dict[str, Any]], SampleSource]) -> None:
    """Register a source factory.  ``factory`` receives the ``[source]`` table."""
    _SOURCE_FACTORIES[name] = factory


def get_source(config: dict[str, Any]) -> SampleSource:
    """Instantiate a source from a ``[source]`` TOML table.

    Built-in names: ``local``.  For ``plugin = 'pkg.module:factory'`` (or
    ``'pkg.module'`` exposing ``build_source``), the module is imported and
    called with the ``[source]`` table; the returned object must implement
    ``SampleSource``.
    """
    if not config:
        raise ValueError('lazy_cache requires a [source] table')
    name = config.get('plugin', 'local')
    if name == 'local':
        return LocalDirectorySource(config['path'])
    if name in _SOURCE_FACTORIES:
        return _SOURCE_FACTORIES[name](config)
    if ':' in name:
        module_name, attr = name.split(':', 1)
    else:
        module_name, attr = name, 'build_source'
    module = importlib.import_module(module_name)
    factory = getattr(module, attr)
    source = factory(config)
    if not isinstance(source, SampleSource):
        raise TypeError(f'source factory {name} must return a SampleSource')
    return source
