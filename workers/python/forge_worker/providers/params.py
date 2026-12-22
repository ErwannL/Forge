"""Declarative parameter specs shared by every provider."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


class ParamError(ValueError):
    """A parameter is unknown, has the wrong type or is out of bounds."""


@dataclass(frozen=True)
class IntParam:
    name: str
    default: int
    min: int
    max: int

    def check(self, value: Any) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or not self.min <= value <= self.max:
            raise ParamError(f"{self.name} must be an integer in [{self.min}, {self.max}]")
        return value


@dataclass(frozen=True)
class BoolParam:
    name: str
    default: bool

    def check(self, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ParamError(f"{self.name} must be a boolean")
        return value


@dataclass(frozen=True)
class EnumParam:
    name: str
    default: str
    options: tuple[str, ...]

    def check(self, value: Any) -> str:
        if not isinstance(value, str) or value not in self.options:
            raise ParamError(f"{self.name} must be one of {list(self.options)}")
        return value


@dataclass(frozen=True)
class TextParam:
    name: str
    default: str
    max_length: int

    def check(self, value: Any) -> str:
        if not isinstance(value, str) or len(value) > self.max_length:
            raise ParamError(f"{self.name} must be a string of at most {self.max_length} characters")
        return value


Param = IntParam | BoolParam | EnumParam | TextParam

SEED = IntParam("seed", 1, 0, 2_147_483_647)


def validate(specs: Iterable[Param], params: dict[str, Any]) -> dict[str, Any]:
    """Returns every declared parameter, checked, with defaults for the missing ones."""
    by_name = {spec.name: spec for spec in specs}
    unknown = set(params) - set(by_name)
    if unknown:
        raise ParamError(f"Unknown parameters: {sorted(unknown)}")
    return {name: spec.check(params.get(name, spec.default)) for name, spec in by_name.items()}
