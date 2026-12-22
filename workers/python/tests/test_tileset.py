"""Tilesets: neighbours agree along every shared side, corner tiles are complete, Tiled files parse."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image

from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.tileset import TilesetProvider
from forge_worker.providers.tileset.terrains import TERRAINS, base
from forge_worker.providers.tileset.wang import NE, NW, SE, SW, field, wobble


def run(tmp_path: Path, **params: Any) -> list[Path]:
    tmp_path.mkdir(exist_ok=True)
    ctx = JobContext("job", params, [], tmp_path, time.monotonic() + 60)
    return [o.path for o in TilesetProvider().run(ctx)]


def test_transitions_continue_across_shared_sides() -> None:
    size = 32
    bend = wobble(size, 3, 1.0)
    fields = [field(bits, size, bend) for bits in range(16)]
    for a in range(16):
        for b in range(16):
            # `b` on the right of `a`, then below it.
            if bool(a & NE) == bool(b & NW) and bool(a & SE) == bool(b & SW):
                assert np.abs(fields[a][:, -1] - fields[b][:, 0]).max() < 0.35
            if bool(a & SW) == bool(b & NW) and bool(a & SE) == bool(b & NE):
                assert np.abs(fields[a][-1] - fields[b][0]).max() < 0.35
    assert (fields[15] > 0).all() and (fields[0] < 0).all()


@pytest.mark.parametrize("name", TERRAINS)
def test_variants_of_a_ground_share_their_borders(name: str) -> None:
    first, second = base(name, 32, 1, "a"), base(name, 32, 1, "b")
    border = np.ones((32, 32), dtype=bool)
    border[1:-1, 1:-1] = False
    assert (first[border] == second[border]).all()
    if not TERRAINS[name].stones:
        assert (first != second).any()


def test_files_open_in_tiled(tmp_path: Path) -> None:
    preview, sheet, archive = run(tmp_path, tileSize="32", cliff=60, seed=4)
    image = Image.open(sheet)
    assert image.size == (8 * 32, 4 * 32) and Image.open(preview).width >= 640
    with zipfile.ZipFile(archive) as files:
        names = files.namelist()
        tileset = ElementTree.fromstring(files.read(next(n for n in names if n.endswith(".tsx"))))  # noqa: S314
        level = ElementTree.fromstring(files.read(next(n for n in names if n.endswith(".tmx"))))  # noqa: S314
        described = json.loads(files.read(next(n for n in names if n.endswith(".json"))))
        source = tileset.find("image")
        assert source is not None and source.get("source") in names
        assert Image.open(io.BytesIO(files.read(str(source.get("source"))))).size == image.size
    tiles = tileset.findall("./wangsets/wangset/wangtile")
    assert len(tiles) == 32 and len({t.get("wangid") for t in tiles}) == 16
    corners = [t["corners"] for t in described["tiles"]]
    data = level.find("./layer/data")
    assert data is not None and data.text is not None
    rows = [[int(v) - 1 for v in line.strip(",").split(",")] for line in data.text.split()]
    for above, below in zip(rows, rows[1:], strict=False):
        for a, b in zip(above, below, strict=True):
            assert corners[a]["sw"] == corners[b]["nw"] and corners[a]["se"] == corners[b]["ne"]


def test_same_seed_same_files_and_equal_terrains_are_refused(tmp_path: Path) -> None:
    first, second = run(tmp_path / "a", seed=9), run(tmp_path / "b", seed=9)
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    assert run(tmp_path / "c", seed=10)[1].read_bytes() != first[1].read_bytes()
    with pytest.raises(ProviderError):
        run(tmp_path / "d", upper="water", lower="water")
