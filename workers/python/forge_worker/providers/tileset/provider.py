"""Pixel-art tilesets that connect by themselves. Procedural drawing, NOT an AI model."""

from __future__ import annotations

import json
import zipfile
from typing import ClassVar
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam, Param
from .terrains import TERRAINS, U8, base, decorate, rng_for
from .wang import NE, NW, SE, SW, Edge, compose, wobble

_COLUMNS = 8
_VARIANTS = 8
_MAP = (20, 14)
_PREVIEW_WIDTH = 960


class TilesetProvider(Provider):
    model_id = "forge/tileset"
    version = "1.0.0"
    kind = "algorithmic"
    min_inputs = 0
    max_inputs = 0
    params: ClassVar[tuple[Param, ...]] = (
        EnumParam("upper", "grass", tuple(TERRAINS)),
        EnumParam("lower", "water", tuple(TERRAINS)),
        EnumParam("tileSize", "16", ("16", "32", "48", "64")),
        IntParam("cliff", 0, 0, 100),
        IntParam("ragged", 50, 0, 100),
        IntParam("decoration", 100, 0, 250),
        BoolParam("outline", True),
        IntParam("hue", 0, -180, 180),
        IntParam("saturation", 100, 0, 200),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        upper, lower, seed = params["upper"], params["lower"], params["seed"]
        if upper == lower:
            raise ProviderError("invalid_input", "The two terrains must be different", retryable=False)
        ctx.set_stage("processing")
        size = int(params["tileSize"])
        amount = params["decoration"] / 100
        edge = Edge(params["ragged"] / 100, round(params["cliff"] / 100 * 0.42 * size), params["outline"])
        bend = wobble(size, seed, edge.ragged)
        tiles, corners = [], []
        for bits in range(16):
            ctx.check()
            rng = rng_for(seed, f"tile/{bits}")
            # Motifs cut by an edge look like dirt: transitions keep fewer of them.
            share = amount if bits in (0, 15) else 0.45 * amount
            over = decorate(upper, base(upper, size, seed, str(bits)), rng, share)
            under = decorate(lower, base(lower, size, seed, str(bits)), rng, share)
            tiles.append(compose(upper, lower, over, under, bits, bend, edge))
            corners.append(bits)
        for name, bits in ((upper, 15), (lower, 0)):
            for number in range(_VARIANTS):
                ctx.check()
                rng = rng_for(seed, f"variant/{name}/{number}")
                ground = decorate(
                    name, base(name, size, seed, f"v{number}"), rng, amount * (0.3 + 0.25 * number)
                )
                tiles.append(compose(upper, lower, ground, ground, bits, bend, edge))
                corners.append(bits)
        tiles = [_graded(tile, params["hue"], params["saturation"]) for tile in tiles]
        ctx.check()

        ctx.set_stage("finalizing")
        name = f"{upper}-{lower}-{size}px"
        sheet = _sheet(tiles)
        layout = _example(corners, rng_for(seed, "map"))
        picture = _draw(tiles, layout)
        zoom = max(1, _PREVIEW_WIDTH // picture.shape[1])
        out = ctx.output_dir
        Image.fromarray(picture.repeat(zoom, 0).repeat(zoom, 1)).save(out / "preview.png")
        Image.fromarray(sheet).save(out / f"{name}.png")
        image = out / f"{name}.png"
        files = {
            f"{name}.png": image.read_bytes(),
            f"{name}.tsx": _tsx(name, upper, lower, corners, size).encode(),
            f"{name}-map.tmx": _tmx(name, layout, size).encode(),
            f"{name}.json": json.dumps(_description(upper, lower, corners, size), indent=1).encode(),
        }
        with zipfile.ZipFile(out / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for file, data in files.items():
                archive.writestr(zipfile.ZipInfo(file, (1980, 1, 1, 0, 0, 0)), data)
        order = ("preview.png", f"{name}.png", f"{name}.zip")
        return [ProviderOutput(out / file, file) for file in order]


def _graded(tile: U8, hue: int, saturation: int) -> U8:
    if hue == 0 and saturation == 100:
        return tile
    hsv = np.asarray(Image.fromarray(tile).convert("HSV"), dtype=np.int64).copy()
    hsv[..., 0] = (hsv[..., 0] + round(hue / 360 * 256)) % 256
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation // 100, 0, 255)
    return np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))


def _sheet(tiles: list[U8]) -> U8:
    rows = [np.concatenate(tiles[i : i + _COLUMNS], axis=1) for i in range(0, len(tiles), _COLUMNS)]
    return np.concatenate(rows)


def _example(corners: list[int], rng: np.random.Generator) -> NDArray[np.int64]:
    """Tile numbers of a small random island map, chosen from its corners like an autotiler does."""
    columns, rows = _MAP
    field = ndimage.gaussian_filter(rng.standard_normal((rows + 1, columns + 1)), 1.3)
    field /= field.std()
    y, x = np.mgrid[-1 : 1 : (rows + 1) * 1j, -1 : 1 : (columns + 1) * 1j]
    land = 1.4 * field + 1.1 - 1.9 * np.hypot(x, y) ** 2 > 0
    bits = NW * land[:-1, :-1] + NE * land[:-1, 1:] + SE * land[1:, 1:] + SW * land[1:, :-1]
    options = [np.flatnonzero(np.array(corners) == value) for value in range(16)]
    pick = rng.random(bits.shape)
    return np.array(
        [
            [options[b][int(p * len(options[b]))] for b, p in zip(row, chances, strict=True)]
            for row, chances in zip(bits.tolist(), pick.tolist(), strict=True)
        ],
        dtype=np.int64,
    )


def _draw(tiles: list[U8], layout: NDArray[np.int64]) -> U8:
    return np.concatenate([np.concatenate([tiles[i] for i in row], axis=1) for row in layout.tolist()])


def _description(upper: str, lower: str, corners: list[int], size: int) -> dict[str, object]:
    names = {NW: "nw", NE: "ne", SE: "se", SW: "sw"}
    return {
        "tileSize": size,
        "columns": _COLUMNS,
        "type": "corner-wang",
        "tiles": [
            {"id": i, "corners": {n: upper if bits & bit else lower for bit, n in names.items()}}
            for i, bits in enumerate(corners)
        ],
    }


def _tsx(name: str, upper: str, lower: str, corners: list[int], size: int) -> str:
    """Tiled tileset with a corner terrain set: the terrain brush works right after opening it."""
    count = len(corners)
    rows = -(-count // _COLUMNS)
    wang = []
    for tile, bits in enumerate(corners):
        # Order expected by Tiled: top, top-right, right, bottom-right, bottom, bottom-left, left, top-left.
        ids = [0] * 8
        for position, bit in ((1, NE), (3, SE), (5, SW), (7, NW)):
            ids[position] = 1 if bits & bit else 2
        wang.append(f'   <wangtile tileid="{tile}" wangid="{",".join(map(str, ids))}"/>')
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<tileset version="1.10" name={quoteattr(name)} tilewidth="{size}" tileheight="{size}"'
        f' tilecount="{count}" columns="{_COLUMNS}">',
        f' <image source="{name}.png" width="{_COLUMNS * size}" height="{rows * size}"/>',
        " <wangsets>",
        f'  <wangset name="{upper} / {lower}" type="corner" tile="-1">',
        f'   <wangcolor name="{upper}" color="#4caf50" tile="15" probability="1"/>',
        f'   <wangcolor name="{lower}" color="#2196f3" tile="0" probability="1"/>',
        *wang,
        "  </wangset>",
        " </wangsets>",
        "</tileset>",
        "",
    ]
    return "\n".join(lines)


def _tmx(name: str, layout: NDArray[np.int64], size: int) -> str:
    rows, columns = layout.shape
    data = ",\n".join(",".join(str(i + 1) for i in row) for row in layout.tolist())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<map version="1.10" orientation="orthogonal" renderorder="right-down" width="{columns}"'
        f' height="{rows}" tilewidth="{size}" tileheight="{size}" infinite="0">\n'
        f' <tileset firstgid="1" source="{name}.tsx"/>\n'
        f' <layer id="1" name="ground" width="{columns}" height="{rows}">\n'
        f'  <data encoding="csv">\n{data}\n</data>\n </layer>\n</map>\n'
    )
