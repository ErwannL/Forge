from __future__ import annotations

import time
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.sfx import SfxProvider
from forge_worker.providers.sfx.dsp import SR, Arr
from forge_worker.providers.sfx.library import SOUNDS
from forge_worker.providers.sfx.mastering import loudness, true_peak_db
from forge_worker.providers.sfx.prompts import match_prompt

LOOPS = [name for name, sound in SOUNDS.items() if sound.loop]
HITS = [name for name, sound in SOUNDS.items() if not sound.loop]


def generate(tmp_path: Path, **params: Any) -> list[Path]:
    ctx = JobContext("job", params, [], tmp_path, time.monotonic() + 60)
    return [output.path for output in SfxProvider().run(ctx)]


def read(path: Path) -> Arr:
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (SR, 2, 3)
        raw = np.frombuffer(wav.readframes(wav.getnframes()), np.uint8).reshape(-1, 3)
    padded = np.zeros((len(raw), 4), np.uint8)
    padded[:, 1:] = raw
    return (padded.view("<i4").ravel() / 2.0**31).reshape(-1, 2).T


def bands(x: Arr) -> Arr:
    """Level in dB over time (20 ms) and frequency, independent of the overall gain."""
    size = 960
    mono = x.mean(axis=0)
    frames = mono[: len(mono) // size * size].reshape(-1, size) * np.hanning(size)
    power = np.abs(np.fft.rfft(frames)) ** 2
    edges = np.unique(np.geomspace(1, 330, 20).astype(int))
    level = np.add.reduceat(power, edges, axis=1)
    return np.asarray(10 * np.log10(level / level.max() + 1e-4))


@pytest.mark.parametrize("category", HITS)
def test_one_shots_are_mastered(category: str, tmp_path: Path) -> None:
    x = read(generate(tmp_path, category=category, variations=1)[0])
    assert true_peak_db(x) < -1.0
    assert np.max(np.abs(x)) > 0.05
    assert np.max(np.abs(x.mean(axis=1))) < 1e-3
    assert np.all(x[:, 0] == 0) and np.max(np.abs(x[:, -1])) < 1e-4
    assert np.std(x[0] - x[1]) > 0.02 * np.std(x[0] + x[1])
    assert 0.04 < x.shape[1] / SR < 9


@pytest.mark.parametrize("category", LOOPS)
def test_loops_are_seamless(category: str, tmp_path: Path) -> None:
    path = generate(tmp_path, category=category, variations=1, durationMs=1500)[0]
    x = read(path)
    assert x.shape[1] == 1.5 * SR
    assert true_peak_db(x) < -1.0
    assert b"smpl" in path.read_bytes()[-80:]
    # Slope and curvature across the seam stay within what happens elsewhere in the sound.
    joined = np.concatenate([x[:, -500:], x[:, :500]], axis=1)
    for order in (1, 2):
        inside = np.abs(np.diff(x, order, axis=1))
        seam = np.abs(np.diff(joined, order, axis=1))[:, 497:502]
        assert np.max(seam) <= np.quantile(inside, 0.9999) * 1.5 + 1e-4


def test_loop_can_be_opened(tmp_path: Path) -> None:
    x = read(generate(tmp_path, category="rain-loop", variations=1, durationMs=2000, loop=False)[0])
    assert np.max(np.abs(x[:, :200])) < 0.01 and np.max(np.abs(x[:, -20:])) < 1e-3


@pytest.mark.parametrize("category", ["footstep-gravel", "punch", "coin", "explosion", "ui-error"])
def test_variations_differ_but_share_their_level(category: str, tmp_path: Path) -> None:
    paths = generate(tmp_path, category=category, variations=3)
    takes = [read(p) for p in paths[:-1]]
    levels = [loudness(x, False) for x in takes]
    assert max(levels) - min(levels) < 1.0
    prints = [bands(x) for x in takes]
    for i, a in enumerate(prints):
        for b in prints[:i]:
            m = min(len(a), len(b))
            audible = np.maximum(a[:m], b[:m]) > -35
            assert np.mean(np.abs(a[:m] - b[:m])[audible]) > 2.5


def test_archive_and_determinism(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        runs.append(generate(tmp_path / name, category="laser", variations=3, seed=8 if name == "c" else 7))
    first, second, other = runs
    assert [p.name for p in first] == ["laser-01.wav", "laser-02.wav", "laser-03.wav", "laser.zip"]
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    assert first[0].read_bytes() != other[0].read_bytes()
    with zipfile.ZipFile(first[-1]) as archive:
        assert archive.namelist() == [p.name for p in first[:-1]]
        assert archive.read("laser-02.wav") == first[1].read_bytes()


def test_controls_act_in_the_expected_direction(tmp_path: Path) -> None:
    def centroid(**params: Any) -> float:
        x = read(generate(tmp_path, variations=1, space="dry", **params)[0]).mean(axis=0)
        power = np.abs(np.fft.rfft(x)) ** 2
        return float(np.sum(power * np.fft.rfftfreq(len(x), 1 / SR)) / np.sum(power))

    assert centroid(category="sword-clash", size=90) < 0.8 * centroid(category="sword-clash", size=10)
    assert centroid(category="coin", pitch=12) > 1.6 * centroid(category="coin")
    assert centroid(category="explosion", brightness=-12) < centroid(category="explosion", brightness=12)

    def seconds(**params: Any) -> float:
        return read(generate(tmp_path, variations=1, **params)[0]).shape[1] / SR

    assert seconds(category="punch", space="cave") > 1.5 * seconds(category="punch", space="dry")
    assert seconds(category="glass-break", durationMs=777) == pytest.approx(0.777)
    assert seconds(category="explosion", durationMs=1) == pytest.approx(0.05)


@pytest.mark.parametrize(
    "params",
    [
        {"size": 0, "pitch": 12, "intensity": 0, "variety": 100, "stereoWidth": 150, "brightness": 12},
        {"size": 100, "pitch": -12, "intensity": 100, "variety": 100, "stereoWidth": 0, "reverb": 100},
    ],
)
def test_extreme_settings_stay_clean(params: dict[str, int], tmp_path: Path) -> None:
    for category in ("creature-growl", "ui-click", "footstep-snow", "sword-clash"):
        x = read(generate(tmp_path, category=category, variations=1, space="cave", **params)[0])
        assert true_peak_db(x) < -1.0 and np.max(np.abs(x)) > 0.03


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("Une énorme explosion", "explosion"),
        ("pas dans la neige", "footstep-snow"),
        ("footsteps on a wooden floor", "footstep-wood"),
        ("marcher dans une flaque d'eau", "footstep-water"),
        ("boule de feu", "magic-fire"),
        ("feu de camp", "fire-loop"),
        ("coup de feu", "gunshot"),
        ("coup de poing", "punch"),
        ("pistolet laser", "laser"),
        ("porte qui claque", "door-close"),
        ("creaky door", "door-open"),
        ("deux épées qui s'entrechoquent", "sword-clash"),
        ("coin", "coin"),
        ("bruit de cœur", "heartbeat-loop"),
        ("dragon roar", "creature-roar"),
        ("pluie sur le toit", "rain-loop"),
        ("window smashed", "glass-break"),
        ("bouton de menu", "ui-click"),
        ("level up!", "level-up"),
    ],
)
def test_prompt_keywords(text: str, category: str) -> None:
    match = match_prompt(text)
    assert match is not None and match.category == category


def test_prompt_adjusts_settings(tmp_path: Path) -> None:
    match = match_prompt("petit monstre violent et aigu dans une grotte")
    assert match is not None
    assert (match.category, match.space) == ("creature-growl", "cave")
    assert match.size < 0 < match.intensity and match.pitch > 0
    assert generate(tmp_path, prompt="clic discret", variations=1)[0].name == "ui-click-01.wav"


@pytest.mark.parametrize("prompt", ["", "xylophage quantique", "!!!"])
def test_unknown_prompt_is_explained(prompt: str, tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="mot-clé") as error:
        generate(tmp_path, prompt=prompt)
    assert error.value.code == "invalid_input" and not error.value.retryable


@pytest.mark.parametrize("params", [{"category": "nope"}, {"variations": 9}, {"size": "big"}, {"x": 1}])
def test_bad_params(params: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ProviderError) as error:
        generate(tmp_path, **params)
    assert error.value.code == "invalid_input"


def test_honours_deadline(tmp_path: Path) -> None:
    ctx = JobContext("job", {"category": "coin"}, [], tmp_path, time.monotonic() - 1)
    with pytest.raises(ProviderError) as error:
        SfxProvider().run(ctx)
    assert error.value.code == "timeout"
