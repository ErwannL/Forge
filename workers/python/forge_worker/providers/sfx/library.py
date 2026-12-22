"""Catalogue of sounds: which recipe renders a category and how it should be presented."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import recipes_body as body
from . import recipes_energy as energy
from . import recipes_loops as loops
from . import recipes_tonal as tonal
from .dsp import Arr
from .synth import Synth


@dataclass(frozen=True)
class Sound:
    render: Callable[[Synth], Arr]
    #: Natural length of the dry sound; for loops, the default loop length.
    seconds: float
    #: Space used when the user leaves `space` on "auto", and how much of it.
    space: str
    send: float
    #: Loudness target (LUFS) at medium intensity.
    loudness: float
    loop: bool = False
    #: Musical sounds keep their exact tuning; variations change the melody instead.
    tonal: bool = False


SOUNDS: dict[str, Sound] = {
    "footstep-concrete": Sound(body.footstep_concrete, 0.45, "room", 0.45, -19),
    "footstep-wood": Sound(body.footstep_wood, 0.55, "room", 0.45, -19),
    "footstep-grass": Sound(body.footstep_grass, 0.55, "outdoor", 0.35, -21),
    "footstep-gravel": Sound(body.footstep_gravel, 0.55, "outdoor", 0.40, -19),
    "footstep-snow": Sound(body.footstep_snow, 0.60, "outdoor", 0.30, -21),
    "footstep-metal": Sound(body.footstep_metal, 1.0, "room", 0.50, -19),
    "footstep-water": Sound(body.footstep_water, 0.75, "outdoor", 0.40, -19),
    "jump": Sound(body.jump, 0.40, "dry", 0.35, -18),
    "land": Sound(body.land, 0.50, "room", 0.40, -16),
    "whoosh": Sound(body.whoosh, 0.60, "room", 0.40, -18),
    "sword-swing": Sound(body.sword_swing, 0.60, "room", 0.45, -17),
    "sword-clash": Sound(body.sword_clash, 1.8, "room", 0.60, -14),
    "shield-block": Sound(body.shield_block, 0.9, "room", 0.55, -14),
    "punch": Sound(body.punch, 0.40, "room", 0.40, -13),
    "arrow-shot": Sound(body.arrow_shot, 0.65, "outdoor", 0.45, -16),
    "gunshot": Sound(energy.gunshot, 1.0, "outdoor", 0.80, -11),
    "laser": Sound(energy.laser, 0.55, "room", 0.40, -14),
    "explosion": Sound(energy.explosion, 2.6, "outdoor", 0.80, -11),
    "electric-zap": Sound(energy.electric_zap, 0.75, "room", 0.45, -15),
    "magic-cast": Sound(energy.magic_cast, 1.6, "hall", 0.55, -16),
    "magic-fire": Sound(energy.magic_fire, 1.4, "outdoor", 0.55, -14),
    "magic-ice": Sound(energy.magic_ice, 1.3, "hall", 0.55, -17),
    "heal": Sound(energy.heal, 2.2, "hall", 0.60, -18, tonal=True),
    "teleport": Sound(energy.teleport, 1.5, "hall", 0.50, -15),
    "coin": Sound(tonal.coin, 1.1, "room", 0.30, -18, tonal=True),
    "pickup": Sound(tonal.pickup, 0.50, "room", 0.35, -18, tonal=True),
    "power-up": Sound(tonal.power_up, 1.6, "room", 0.55, -16, tonal=True),
    "level-up": Sound(tonal.level_up, 1.7, "hall", 0.45, -15, tonal=True),
    "ui-click": Sound(tonal.ui_click, 0.10, "dry", 0.0, -23),
    "ui-hover": Sound(tonal.ui_hover, 0.10, "dry", 0.0, -26, tonal=True),
    "ui-success": Sound(tonal.ui_success, 1.1, "room", 0.35, -19, tonal=True),
    "ui-error": Sound(tonal.ui_error, 0.45, "room", 0.25, -19, tonal=True),
    "notification": Sound(tonal.notification, 1.6, "room", 0.45, -19, tonal=True),
    "door-open": Sound(body.door_open, 1.4, "room", 0.60, -19),
    "door-close": Sound(body.door_close, 0.75, "room", 0.70, -14),
    "glass-break": Sound(body.glass_break, 1.3, "room", 0.50, -14),
    "wood-break": Sound(body.wood_break, 0.90, "room", 0.45, -14),
    "water-splash": Sound(body.water_splash, 1.6, "outdoor", 0.50, -15),
    "thunder": Sound(energy.thunder, 6.5, "outdoor", 0.90, -13),
    "creature-growl": Sound(body.creature_growl, 1.5, "room", 0.45, -15),
    "creature-roar": Sound(body.creature_roar, 2.1, "outdoor", 0.80, -12),
    "fire-loop": Sound(loops.fire_loop, 10.0, "outdoor", 0.30, -23, loop=True),
    "wind-loop": Sound(loops.wind_loop, 12.0, "dry", 0.0, -23, loop=True),
    "rain-loop": Sound(loops.rain_loop, 10.0, "outdoor", 0.30, -23, loop=True),
    "stream-loop": Sound(loops.stream_loop, 10.0, "outdoor", 0.30, -23, loop=True),
    "engine-loop": Sound(loops.engine_loop, 5.0, "outdoor", 0.30, -19, loop=True),
    "portal-loop": Sound(loops.portal_loop, 10.0, "hall", 0.50, -21, loop=True),
    "heartbeat-loop": Sound(body.heartbeat_loop, 6.0, "room", 0.35, -20, loop=True),
}
