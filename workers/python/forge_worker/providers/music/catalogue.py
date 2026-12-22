"""Registry of every style, in the order shown to users."""

from .styles import Style
from .styles_acoustic import ACOUSTIC
from .styles_electronic import ELECTRONIC

_ORDER = (
    "orchestral-epic",
    "adventure",
    "fantasy-tavern",
    "lofi",
    "synthwave",
    "chiptune",
    "drum-and-bass",
    "ambient",
    "piano",
    "jazz",
    "horror",
    "uplifting",
)
STYLES: dict[str, Style] = {name: (ACOUSTIC | ELECTRONIC)[name] for name in _ORDER}
