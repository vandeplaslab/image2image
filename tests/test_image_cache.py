"""Tests for the cache of images read for the preview of the whole-slide registration apps."""

from __future__ import annotations

import threading
import typing as ty
from collections import OrderedDict
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from image2image_io.readers.array_reader import ArrayImageReader

import image2image.qt._dialog_wsi as dialog_wsi
from image2image.qt._dialog_wsi import ImageWsiPluginWidget


class CountingReader(ArrayImageReader):
    """Reader that counts how often its pyramid is accessed."""

    n_reads = 0

    @property
    def pyramid(self) -> list:
        self.n_reads += 1
        return super().pyramid


def _make_plugin() -> ty.Any:
    """Minimal stand-in for the plugin with just the image cache."""
    plugin = SimpleNamespace(_image_cache=OrderedDict(), _image_cache_lock=threading.Lock(), _image_jobs={})
    plugin._read_image = partial(ImageWsiPluginWidget._read_image, plugin)
    plugin._cancel_all_image_jobs = partial(ImageWsiPluginWidget._cancel_all_image_jobs, plugin)
    return plugin


def _make_reader(name: str = "test", shape: tuple[int, ...] = (2, 64, 64)) -> CountingReader:
    return CountingReader(name, np.arange(np.prod(shape), dtype=np.uint16).reshape(shape), resolution=1.0)


def test_read_image_reuses_image():
    """Reading the same image again doesn't access the reader and returns a read-only copy."""
    plugin, reader = _make_plugin(), _make_reader()
    image, scale = plugin._read_image(reader, -1)
    assert reader.n_reads > 0
    np.testing.assert_array_equal(image, reader.pyramid[-1])
    assert not image.flags.writeable
    with pytest.raises(ValueError):
        image[0, 0, 0] = 1

    n_reads = reader.n_reads
    again, again_scale = plugin._read_image(reader, -1)
    assert again is image
    assert again_scale == scale
    assert reader.n_reads == n_reads


def test_read_image_rereads_after_pixel_size_change():
    """The scale depends on the pixel size, so a new pixel size reads the image again."""
    plugin, reader = _make_plugin(), _make_reader()
    _, scale = plugin._read_image(reader, -1)
    reader.resolution = 2.0
    _, new_scale = plugin._read_image(reader, -1)
    assert new_scale == (2 * scale[0], 2 * scale[1])
    assert len(plugin._image_cache) == 2


def test_read_image_drops_least_recently_used(monkeypatch):
    """Images are dropped, least recently used first, once the cache is full, and are not kept if too large."""
    plugin = _make_plugin()
    readers = [_make_reader(f"test{i}") for i in range(3)]
    image_bytes = 2 * 64 * 64 * 2
    monkeypatch.setattr(dialog_wsi, "IMAGE_CACHE_MAX_BYTES", 2 * image_bytes)
    plugin._read_image(readers[0], -1)
    plugin._read_image(readers[1], -1)
    plugin._read_image(readers[0], -1)  # now the most recently used
    plugin._read_image(readers[2], -1)
    assert [key[0] for key in plugin._image_cache] == [readers[0].key, readers[2].key]

    plugin._read_image(_make_reader("large", (5, 64, 64)), -1)
    assert [key[0] for key in plugin._image_cache] == [readers[0].key, readers[2].key]


def test_cancel_all_image_jobs_clears_cache():
    """Closing the project drops the cached images."""
    plugin = _make_plugin()
    plugin._read_image(_make_reader(), -1)
    plugin._cancel_all_image_jobs()
    assert not plugin._image_cache
