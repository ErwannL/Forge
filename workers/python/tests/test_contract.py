"""Every provider must mirror its API catalog entry (contracts/catalog.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from forge_worker.providers import PROVIDERS, load_provider
from forge_worker.providers.params import BoolParam, EnumParam, IntParam, Param, TextParam

CONTRACT = json.loads((Path(__file__).parents[3] / "contracts" / "catalog.json").read_text())


def describe(param: Param) -> dict[str, Any]:
    base = {"name": param.name, "default": param.default}
    match param:
        case IntParam():
            return {**base, "type": "integer", "min": param.min, "max": param.max}
        case BoolParam():
            return {**base, "type": "boolean"}
        case EnumParam():
            return {**base, "type": "enum", "options": list(param.options)}
        case TextParam():
            return {**base, "type": "text", "maxLength": param.max_length}


def test_catalog_and_registry_list_the_same_models() -> None:
    assert {m["id"] for m in CONTRACT} == set(PROVIDERS)


@pytest.mark.parametrize("model", CONTRACT, ids=lambda m: m["id"])
def test_provider_matches_catalog(model: dict[str, Any]) -> None:
    provider = load_provider(model["id"])
    assert provider.model_id == model["id"]
    assert provider.version == model["version"]
    assert provider.kind == model["kind"]
    assert (provider.min_inputs, provider.max_inputs) == (model["minInputs"], model["maxInputs"])
    assert [describe(p) for p in provider.params] == model["params"]
