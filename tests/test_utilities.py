"""Test image2image utilities."""

import numpy as np

from image2image.utils.utilities import (
    ensure_list,
    extract_extension,
    extract_number,
    get_groups,
    get_random_hex_color,
    get_simple_contrast_limits,
    list_paths_safe,
    pad_str,
    round_to_half,
)


def test_ensure_list():
    """Test ensure_list."""
    assert ensure_list("a") == ["a"]
    assert ensure_list(["a"]) == ["a"]
    assert ensure_list(1) == [1]
    assert ensure_list(None) == [None]


def test_pad_str(monkeypatch):
    """Test pad_str."""
    from koyo import system

    # Mock IS_MAC to True
    monkeypatch.setattr(system, "IS_MAC", True)
    assert pad_str("hello") == "hello"

    # Mock IS_MAC to False
    monkeypatch.setattr(system, "IS_MAC", False)
    assert pad_str("hello") == '"hello"'


def test_extract_number():
    """Test extract_number."""
    assert extract_number("image_001.tif", "image_") == "001"
    assert extract_number("data123.dat", "data") == "123"
    assert extract_number("no_number.txt", "data") is None


def test_extract_extension():
    """Test extract_extension."""
    formats = "*.tif;;*.png;;*.jpg"
    exts = extract_extension(formats)
    assert ".tif" in exts
    assert ".png" in exts
    assert ".jpg" in exts
    assert len(exts) == 3


def test_round_to_half():
    """Test round_to_half."""
    arr = np.array([0.1, 0.4, 0.6, 0.9])
    rounded = round_to_half(arr)
    expected = np.array([0.0, 0.5, 0.5, 1.0])
    np.testing.assert_array_equal(rounded, expected)


def test_get_groups():
    """Test get_groups."""
    filenames = ["img_s1.tif", "img_s1_b.tif", "img_s2.tif", "other.txt"]
    groups = get_groups(filenames, "img_s")
    # Groups logic depends on extract_number
    # img_s1 -> group 1
    # img_s2 -> group 2
    # other.txt -> no group

    # Check logic of get_groups:
    # it uses extract_number(filename, keyword)
    # extract_number("img_s1.tif", "img_s") -> "1"

    assert "1" in groups
    assert "img_s1.tif" in groups["1"]
    assert "img_s1_b.tif" in groups["1"]
    assert "2" in groups
    assert "img_s2.tif" in groups["2"]
    assert "no group" in groups
    assert "other.txt" in groups["no group"]


def test_get_random_hex_color():
    """Test get_random_hex_color."""
    color = get_random_hex_color()
    assert color.startswith("#")
    assert len(color) == 7
    # Check it is valid hex
    int(color[1:], 16)


def test_get_simple_contrast_limits_widens_integer_constant_range() -> None:
    """Test that a constant integer image gets a non-zero contrast range."""
    contrast_limits, _ = get_simple_contrast_limits(np.zeros((2, 2), dtype=np.uint16))

    assert contrast_limits == (0.0, 1.0)


def test_get_simple_contrast_limits_widens_float_constant_range() -> None:
    """Test that a constant float image gets a non-zero contrast range."""
    contrast_limits, _ = get_simple_contrast_limits(np.zeros((2, 2), dtype=np.float32))

    assert contrast_limits == (0.0, 0.001)


def test_list_paths_safe(tmp_path, monkeypatch):
    """Test list_paths_safe skips unreadable directories instead of raising."""
    import os

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "image.tiff").touch()
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "hidden.tiff").touch()
    (tmp_path / "top.tiff").touch()

    original_scandir = os.scandir

    def _scandir(path):
        if os.fspath(path).endswith("broken"):
            raise OSError(59, "An unexpected network error occurred", os.fspath(path))
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)
    paths, errors = list_paths_safe(tmp_path)
    assert set(paths) == {
        tmp_path / "a",
        tmp_path / "a" / "image.tiff",
        tmp_path / "broken",
        tmp_path / "top.tiff",
    }
    assert len(errors) == 1
    assert errors[0].filename.endswith("broken")


def test_list_paths_safe_missing(tmp_path):
    """Test list_paths_safe with a directory that does not exist."""
    paths, errors = list_paths_safe(tmp_path / "missing")
    assert paths == []
    assert len(errors) == 1


def test_contrast_sample_strides_only_spatial_axes() -> None:
    """Test that sampling keeps the channel axis and leaves small arrays untouched."""
    from image2image.utils.utilities import _contrast_sample

    small = np.zeros((10, 10))
    assert _contrast_sample(small) is small

    channels_first = np.zeros((3, 2000, 2000))
    sampled = _contrast_sample(channels_first, target=10_000)
    assert sampled.shape[0] == 3
    assert sampled.size <= 4 * 10_000

    rgb = np.zeros((2000, 2000, 3))
    sampled = _contrast_sample(rgb, target=10_000)
    assert sampled.shape[-1] == 3


def test_pick_contrast_level_prefers_smallest_adequate_level() -> None:
    """Test that the smallest level with enough pixels is used, or the smallest level overall."""
    from image2image.utils.utilities import _pick_contrast_level

    pyramid = [np.zeros((4000, 4000)), np.zeros((2000, 2000)), np.zeros((1000, 1000)), np.zeros((500, 500))]
    assert _pick_contrast_level(pyramid) is pyramid[2]
    assert _pick_contrast_level(pyramid[3:]) is pyramid[3]


def test_get_contrast_limits_sets_range_for_large_uint16() -> None:
    """Test that the integer slider range is set regardless of image size."""
    from image2image.utils.utilities import get_contrast_limits

    for shape in [(100, 100), (1000, 1000), (4000, 4000)]:
        _, contrast_range = get_contrast_limits([np.ones(shape, dtype=np.uint16)])
        assert contrast_range == (0, 65535)


def test_get_cached_contrast_limits_reuses_result(monkeypatch) -> None:
    """Test that repeated requests for the same key do not recompute limits."""
    from image2image.utils import utilities

    calls = []

    def fake(array):
        calls.append(1)
        return (0.0, 1.0), None

    monkeypatch.setattr(utilities, "get_contrast_limits", fake)
    monkeypatch.setattr(utilities, "_CONTRAST_CACHE", utilities.OrderedDict())
    data = [np.zeros((8, 8))]
    assert utilities.get_cached_contrast_limits(("path", "c1"), data) == ((0.0, 1.0), None)
    assert utilities.get_cached_contrast_limits(("path", "c1"), data) == ((0.0, 1.0), None)
    assert len(calls) == 1
    # a different shape for the same key is treated as new data
    utilities.get_cached_contrast_limits(("path", "c1"), [np.zeros((4, 4))])
    assert len(calls) == 2
