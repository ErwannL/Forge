"""Provider registry. Add new adapters here; the worker advertises exactly these model ids."""

from __future__ import annotations

from importlib import import_module

from .base import Provider

#: model id -> "module:class". Imported on demand so that a CPU worker never loads GPU libraries.
PROVIDERS: dict[str, str] = {
    "forge/pixelate": "pixelate:PixelateProvider",
    "forge/sprite-animate": "sprite_animate:SpriteAnimateProvider",
    "forge/sprite-directions": "sprite_directions:SpriteDirectionsProvider",
    "forge/texture": "texture:TextureProvider",
    "forge/tileset": "tileset:TilesetProvider",
    "forge/image-to-3d": "image3d:ImageTo3DProvider",
    "forge/voxelize": "voxelize:VoxelizeProvider",
    "forge/music": "music:MusicProvider",
    "forge/sfx": "sfx:SfxProvider",
    "ace-step/ace-step-1.5": "ai.ace_step:AceStepProvider",
    "tongyi/z-image-turbo": "ai.z_image:ZImageProvider",
    "resemble/chatterbox-multilingual": "ai.chatterbox:ChatterboxProvider",
    "microsoft/trellis-2": "ai.trellis:TrellisProvider",
}


def load_provider(model_id: str) -> type[Provider]:
    module, _, name = PROVIDERS[model_id].partition(":")
    provider = getattr(import_module(f"{__name__}.{module}"), name)
    if not (isinstance(provider, type) and issubclass(provider, Provider)):
        raise TypeError(f"{PROVIDERS[model_id]} is not a Provider")
    return provider


def build_registry(enabled: list[str]) -> dict[str, Provider]:
    """Instantiates the providers named in `enabled`. Unknown names are a configuration error."""
    unknown = [name for name in enabled if name not in PROVIDERS]
    if unknown:
        raise ValueError(f"Unknown providers in FORGE_WORKER_PROVIDERS: {unknown}")
    return {name: load_provider(name)() for name in enabled}
