"""French and English keyword matching: turns a short description into a category and settings.

This is a dictionary lookup, not language understanding. Unknown words are simply ignored.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Each entry lists phrases; every word of a phrase must be present, in any order.
#: "~" ends a stem: "explo~" matches "explosion", "exploser", "exploding"...
_STEP = ("pas", "marche~", "marcher", "footstep~", "step~", "walk~", "bottes", "boots", "running", "cour~")
_SURFACES: dict[str, tuple[str, ...]] = {
    "footstep-wood": ("bois", "parquet", "plancher", "wood~", "plank~", "floorboard~"),
    "footstep-grass": (
        "herbe~",
        "feuille~",
        "foret",
        "grass",
        "leaves",
        "forest",
        "prairie",
        "terre",
        "dirt",
    ),
    "footstep-gravel": ("gravier~", "cailloux", "gravel", "pebble~", "sable", "sand"),
    "footstep-snow": ("neige", "snow~"),
    "footstep-metal": ("metal~", "grille", "grate", "steel", "acier"),
    "footstep-water": ("eau", "flaque~", "water", "puddle~", "boue", "mud~"),
    "footstep-concrete": ("beton", "pierre", "carrelage", "concrete", "stone~", "tile~", "pave~", "bitume"),
}
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "footstep-concrete": ("bruit~ pas", "pas homme", "footstep~", "marcher", "bruits pas", "walk~"),
    "footstep-snow": ("neige", "snow"),
    "footstep-gravel": ("gravier~", "gravel"),
    "jump": ("saut~", "sauter", "jump~", "bond", "bondir", "hop"),
    "land": ("atterri~", "land", "landing", "chute", "tombe~", "fall~ ground", "retombe~"),
    "whoosh": ("whoosh~", "swoosh~", "swish~", "souffle rapide", "passage rapide", "frole~"),
    "sword-swing": (
        "epee~",
        "sword~",
        "lame~",
        "blade~",
        "sword swing~",
        "sword slash~",
        "coup epee",
        "fend air",
        "slash~",
        "katana~",
        "dague~",
        "dagger~",
        "hache~",
        "axe",
    ),
    "sword-clash": (
        "epee~ choc~",
        "epee~ entrechoqu~",
        "choc epee~",
        "choc lame~",
        "sword~ clash~",
        "sword~ hit~",
        "clash~",
        "parade epee",
        "duel",
        "epee~ metal~",
        "sword~ metal~",
        "lame~ croise~",
        "epee~ croise~",
        "parry",
    ),
    "shield-block": ("bouclier~", "shield~", "parade", "block~", "blocage", "armure", "armor"),
    "punch": (
        "coup poing",
        "poing~",
        "punch~",
        "frapp~",
        "baffe",
        "gifle",
        "slap~",
        "coup",
        "hit",
        "impact~",
        "uppercut",
    ),
    "arrow-shot": ("fleche~", "arc", "archer~", "arrow~", "bow", "arbalete~", "crossbow~"),
    "gunshot": (
        "coup feu",
        "tir",
        "fusil~",
        "pistolet~",
        "gun~",
        "shot",
        "revolver~",
        "rifle~",
        "pistol~",
        "arme feu",
        "shotgun~",
        "detonation~",
        "sniper~",
    ),
    "laser": (
        "laser~",
        "tir laser",
        "pistolet laser",
        "laser gun~",
        "blaster~",
        "pew",
        "rayon~",
        "plasma",
        "sci-fi",
        "phaser",
    ),
    "explosion": (
        "explo~",
        "bombe~",
        "bomb~",
        "grenade~",
        "dynamite",
        "boum",
        "boom",
        "blast~",
        "tnt",
        "missile~",
    ),
    "electric-zap": (
        "electri~",
        "zap~",
        "etincelle~",
        "spark~",
        "taser",
        "arc electri~",
        "court-circuit",
        "shock",
    ),
    "magic-cast": (
        "magi~",
        "sort",
        "sortilege~",
        "spell~",
        "cast",
        "wizard",
        "sorcier~",
        "incantation~",
        "enchant~",
    ),
    "magic-fire": (
        "boule feu",
        "fireball~",
        "fire ball",
        "sort feu",
        "fire spell~",
        "magie feu",
        "fire magic",
        "lance-flamme~",
        "flamethrower~",
    ),
    "magic-ice": (
        "glace~",
        "gel",
        "geler",
        "ice",
        "freez~",
        "frost~",
        "sort glace",
        "ice spell~",
        "magie glace",
        "ice magic",
        "cristal~",
        "crystal~",
        "givre",
    ),
    "heal": ("soin~", "soign~", "gueri~", "heal~", "potion~", "cure", "regenerat~", "regeneration"),
    "teleport": ("teleport~", "warp~", "disparai~", "disparition", "vanish~", "blink"),
    "coin": ("piece~", "coin~", "monnaie", "money", "argent", "gold", "or", "tresor~", "piece ramasse~"),
    "pickup": ("ramass~", "pickup~", "pick up", "collect~", "objet", "item~", "loot~", "gem~", "bonus"),
    "power-up": (
        "power-up~",
        "powerup~",
        "power up",
        "amelioration~",
        "upgrade~",
        "boost~",
        "puissance",
        "renforce~",
    ),
    "level-up": (
        "level up",
        "level-up",
        "levelup",
        "niveau superieur",
        "niveau",
        "victoire~",
        "victory",
        "fanfare~",
        "win",
        "gagne~",
        "triomph~",
        "achievement~",
    ),
    "ui-click": ("clic~", "click~", "bouton~", "button~", "interrupteur", "switch", "menu"),
    "ui-hover": ("survol~", "hover~", "bouton~ survol~", "button~ hover~", "menu survol~", "menu hover~"),
    "ui-success": ("succes", "reussi~", "success~", "valid~", "confirm~", "correct~", "bravo"),
    "ui-error": (
        "erreur~",
        "error~",
        "refus~",
        "denied",
        "echec",
        "fail~",
        "invalid~",
        "incorrect~",
        "wrong",
        "buzzer",
    ),
    "notification": (
        "notif~",
        "message~",
        "alerte~",
        "alert~",
        "sonnerie",
        "ding",
        "cloche~",
        "bell~",
        "chime~",
    ),
    "door-open": (
        "porte~",
        "door~",
        "porte~ ouvr~",
        "door~ open~",
        "porte~ grin~",
        "grince~",
        "creak~",
        "coffre~",
        "chest~",
        "ouvr~ coffre~",
    ),
    "door-close": (
        "porte~ ferm~",
        "porte~ claqu~",
        "door~ clos~",
        "door~ slam~",
        "door~ shut~",
        "claque~ porte~",
    ),
    "glass-break": (
        "verre~",
        "glass~",
        "vitre~",
        "fenetre~",
        "window~",
        "bouteille~",
        "bottle~",
        "verre~ bris~",
        "verre~ cass~",
        "glass break~",
        "miroir",
    ),
    "wood-break": (
        "bois cass~",
        "bois bris~",
        "caisse~",
        "crate~",
        "wood~ break~",
        "break~ wood~",
        "planche~",
        "branche~",
        "wood~ crack~",
        "bois craqu~",
        "tonneau~",
        "barrel~",
    ),
    "water-splash": (
        "splash~",
        "plouf",
        "plong~",
        "eclabouss~",
        "eau",
        "water",
        "dive",
        "diving",
        "tombe~ eau",
        "saut~ eau",
    ),
    "thunder": (
        "tonnerre~",
        "thunder~",
        "orage~",
        "foudre",
        "lightning",
        "eclair~",
        "storm~",
        "tempete orage",
    ),
    "creature-growl": (
        "grogn~",
        "growl~",
        "monstre~",
        "monster~",
        "creature~",
        "loup~",
        "wolf~",
        "zombie~",
        "bete",
        "ours",
    ),
    "creature-roar": (
        "rugi~",
        "roar~",
        "dragon~",
        "lion~",
        "dinosaur~",
        "monstre~ rugi~",
        "monster~ roar~",
        "hurle~ monstre~",
        "t-rex",
    ),
    "fire-loop": (
        "feu",
        "fire",
        "feu camp",
        "campfire~",
        "camp fire",
        "chemine~",
        "fireplace~",
        "flamme~",
        "flame~",
        "torche~",
        "torch~",
        "brasier~",
        "incendie~",
    ),
    "wind-loop": ("vent", "wind~", "tempete~", "blizzard", "bourrasque~", "brise", "breeze"),
    "rain-loop": ("pluie~", "rain~", "averse~", "downpour", "goutte~"),
    "stream-loop": (
        "riviere~",
        "ruisseau~",
        "river~",
        "stream~",
        "cascade~",
        "waterfall~",
        "torrent",
        "creek",
        "fontaine~",
    ),
    "engine-loop": (
        "moteur~",
        "engine~",
        "voiture~",
        "car",
        "camion~",
        "truck~",
        "moto~",
        "motor~",
        "vehicule~",
    ),
    "portal-loop": ("portail magi~", "portail~", "portal~", "vortex", "drone", "aura"),
    "heartbeat-loop": ("coeur", "heart~", "heartbeat~", "battement~ coeur", "pouls"),
}

_SPACES: dict[str, tuple[str, ...]] = {
    "cave": ("grotte~", "caverne~", "cave~", "tunnel~", "donjon~", "dungeon~"),
    "hall": ("hall~", "cathedrale~", "cathedral~", "eglise~", "church", "temple~", "chateau", "castle"),
    "outdoor": ("dehors", "exterieur~", "outdoor~", "outside", "montagne~", "canyon~"),
    "room": ("piece fermee", "interieur~", "indoor~", "chambre~", "bedroom", "bureau"),
    "dry": ("sec", "dry", "sans reverb~", "no reverb"),
}
#: (setting, offset, words)
_MODIFIERS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("size", 40, ("geant~", "enorme~", "giant~", "huge", "massive", "colossal~", "gigantesque~")),
    ("size", 22, ("gros", "grosse~", "grand~", "big", "large", "heavy", "lourd~", "profond~", "deep")),
    ("size", -28, ("petit~", "small", "little", "tiny", "minuscule~", "leger~", "light", "mini")),
    (
        "intensity",
        35,
        ("violent~", "puissant~", "powerful", "fort", "forte", "loud", "strong", "brutal~", "intense"),
    ),
    (
        "intensity",
        -30,
        ("doux", "douce~", "soft~", "faible~", "quiet", "gentle", "calme~", "discret~", "weak"),
    ),
    ("pitch", 4, ("aigu~", "high", "high-pitched", "strident~")),
    ("pitch", -4, ("grave~", "low", "low-pitched", "sourd~")),
)


@dataclass(frozen=True)
class PromptMatch:
    category: str
    space: str | None
    size: int = 0
    intensity: int = 0
    pitch: int = 0


def tokenize(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe"))
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", plain)


def _position(word: str, tokens: list[str]) -> int | None:
    for i, token in enumerate(tokens):
        if token.startswith(word[:-1]) if word.endswith("~") else token == word:
            return i
    return None


def _score(phrase: str, tokens: list[str]) -> tuple[int, int] | None:
    """(number of words, -position of the first one): longer phrases, then earlier words, win."""
    found = [_position(word, tokens) for word in phrase.split()]
    hits = [p for p in found if p is not None]
    return (len(found), -min(hits)) if len(hits) == len(found) else None


def _contains(words: tuple[str, ...], tokens: list[str]) -> bool:
    return any(_score(word, tokens) is not None for word in words)


def match_prompt(text: str) -> PromptMatch | None:
    """Best category for a description, or None when no keyword is known."""
    tokens = tokenize(text)
    category = None
    if _contains(_STEP, tokens):
        category = next((name for name, words in _SURFACES.items() if _contains(words, tokens)), None)
    if category is None:
        best = (0, 0)
        for name, phrases in _KEYWORDS.items():
            for phrase in phrases:
                score = _score(phrase, tokens)
                if score is not None and (category is None or score > best):
                    category, best = name, score
    if category is None and _contains(_STEP, tokens):
        category = "footstep-concrete"
    if category is None:
        return None
    space = next((name for name, words in _SPACES.items() if _contains(words, tokens)), None)
    offsets = {"size": 0, "intensity": 0, "pitch": 0}
    for setting, amount, words in _MODIFIERS:
        if offsets[setting] == 0 and _contains(words, tokens):
            offsets[setting] = amount
    return PromptMatch(category, space, **offsets)
