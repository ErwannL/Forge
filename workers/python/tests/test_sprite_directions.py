"""Sprite directions: atlas, stable canvas, untouched front view, coherent sides, legs that move."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from forge_worker.providers.base import JobContext
from forge_worker.providers.sprite_directions import SpriteDirectionsProvider

SKIN, HAIR, SHIRT, PANTS = (240, 200, 160), (110, 60, 30), (50, 110, 210), (60, 60, 90)
EYE = (30, 30, 40)


def hero() -> Image.Image:
    pixels = np.zeros((24, 14, 4), dtype=np.uint8)

    def box(top: int, bottom: int, left: int, right: int, colour: tuple[int, int, int]) -> None:
        pixels[top:bottom, left:right] = (*colour, 255)

    box(0, 4, 3, 11, HAIR)
    box(4, 9, 3, 11, SKIN)
    box(5, 7, 5, 6, EYE)
    box(5, 7, 8, 9, EYE)
    box(9, 16, 4, 10, SHIRT)
    box(10, 16, 1, 3, SHIRT)
    box(10, 16, 11, 13, SHIRT)
    box(9, 11, 1, 13, SHIRT)
    box(16, 24, 4, 6, PANTS)
    box(16, 24, 8, 10, PANTS)
    return Image.fromarray(pixels)


def run(tmp_path: Path, image: Image.Image, **params: Any) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
    source, out = tmp_path / "in.png", tmp_path / "out"
    image.save(source)
    out.mkdir(exist_ok=True)
    ctx = JobContext("job", params, [source], out, time.monotonic() + 60)
    preview, sheet, atlas = (o.path for o in SpriteDirectionsProvider().run(ctx))
    with Image.open(preview) as animated:
        assert getattr(animated, "n_frames", 1) >= 1
    return json.loads(atlas.read_text()), np.asarray(Image.open(sheet))


def cell(data: dict[str, Any], sheet: np.ndarray[Any, Any], name: str) -> np.ndarray[Any, Any]:
    f = data["frames"][name]["frame"]
    return sheet[f["y"] : f["y"] + f["h"], f["x"] : f["x"] + f["w"]]


def count(picture: np.ndarray[Any, Any], colour: tuple[int, int, int], within: int = 6) -> int:
    near = np.abs(picture[..., :3].astype(int) - colour).max(axis=-1) <= within
    return int((near & (picture[..., 3] > 0)).sum())


def test_each_direction_has_its_frames(tmp_path: Path) -> None:
    data, sheet = run(tmp_path, hero(), frames=4)
    names = [t["name"] for t in data["meta"]["frameTags"]]
    assert names[0] == "walk-south" and "walk-east" in names and len(names) == 8
    assert len(data["frames"]) == 32
    assert len({(f["frame"]["w"], f["frame"]["h"]) for f in data["frames"].values()}) == 1
    # Hard pixels only, and the legs move.
    assert set(np.unique(sheet[..., 3])) == {0, 255}
    assert (cell(data, sheet, "walk-east_00") != cell(data, sheet, "walk-east_01")).any()


def test_the_front_is_the_original_and_the_back_has_no_face(tmp_path: Path) -> None:
    data, sheet = run(tmp_path, hero(), directions="4", animation="none", shading=0)
    front, back = cell(data, sheet, "south_00"), cell(data, sheet, "north_00")
    solid = front[..., 3] > 0
    rows, columns = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    cropped = front[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    source = np.asarray(hero())
    source = source[:, 1:13]
    assert cropped.shape == source.shape
    assert ((cropped == source).all(axis=-1)).mean() > 0.97
    assert count(front, EYE) == 4 and count(back, EYE) == 0
    side = cell(data, sheet, "west_00")
    # The subject keeps its height when it turns, without holes.
    assert np.ptp(np.flatnonzero((side[..., 3] > 0).any(1))) == np.ptp(rows)


def test_east_and_west_look_away_from_each_other(tmp_path: Path) -> None:
    data, sheet = run(tmp_path, hero(), animation="none", shading=0)
    left, right = cell(data, sheet, "south-west_00"), cell(data, sheet, "south-east_00")

    def eyes(picture: np.ndarray[Any, Any]) -> float:
        dark = np.abs(picture[..., :3].astype(int) - EYE).max(axis=-1) < 6
        return float(np.nonzero(dark & (picture[..., 3] > 0))[1].mean() / picture.shape[1])

    assert eyes(left) < 0.5 < eyes(right)


def test_an_animal_drawn_in_profile_walks_the_way_it_looks(tmp_path: Path) -> None:
    pixels = np.zeros((14, 22, 4), dtype=np.uint8)
    fur, nose = (120, 80, 50), (20, 20, 20)
    pixels[4:10, 3:18] = (*fur, 255)
    pixels[0:7, 15:21] = (*fur, 255)
    for x in (4, 14):
        pixels[10:14, x : x + 3] = (*fur, 255)
    pixels[4:6, 20:21] = (*nose, 255)
    data, sheet = run(tmp_path, Image.fromarray(pixels), directions="4", animation="none", outline="off")
    wide = {n: np.ptp(np.flatnonzero(cell(data, sheet, f"{n}_00")[..., 3].any(0))) for n in ("east", "south")}
    assert wide["east"] == 17 and wide["south"] < 12
    east = cell(data, sheet, "east_00")
    assert (
        np.nonzero(np.abs(east[..., :3].astype(int) - nose).max(-1) + (east[..., 3] == 0) * 255 < 30)[1].min()
        > 11
    )
