# Forge

Forge est une plateforme de création d'assets 2D/3D. Elle reçoit une demande (une image de
référence et des paramètres), l'exécute de façon asynchrone sur des workers interchangeables,
puis stocke, versionne et sert le résultat. Elle fonctionne seule ; l'intégration avec Orqea est
facultative (voir [docs/integration-orqea.md](docs/integration-orqea.md)).

## Studios

| Studio    | Modèle                             | Résultat                                                                                 | État                   |
| --------- | ---------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------- |
| Sprites   | `forge/pixelate` 2.0               | Image → pixel art : détourage, palettes, contours, retour à la grille native             | ✅ disponible          |
| Sprites   | `forge/sprite-animate`             | Un sprite → 13 animations (marche, course, attaque…) : GIF/WebP, spritesheet, atlas JSON | ✅ disponible          |
| Sprites   | `forge/sprite-directions`          | Un personnage de face → 4 ou 8 directions, avec la marche : GIF, spritesheet, atlas JSON | ✅ disponible          |
| Sprites   | `forge/tileset`                    | 15 terrains à relier deux par deux : 32 tuiles, projet Tiled prêt à peindre              | ✅ disponible          |
| Textures  | `forge/texture`                    | 24 matières raccordables ou votre image : cartes PBR, aperçu éclairé, GLB, ZIP           | ✅ disponible          |
| 3D        | `forge/image-to-3d`                | Image → maillage fermé et texturé (gonflé, construit, tourné, extrudé…) : GLB, OBJ, LOD  | ✅ disponible          |
| 3D        | `forge/voxelize`                   | Image → voxel art, personnages animés : GLB, `.vox`, OBJ                                 | ✅ disponible          |
| Musique   | `forge/music`                      | Compositeur : 12 styles, 10 à 180 s, boucles, pistes séparées ; WAV 48 kHz, MP3, MIDI    | ✅ disponible          |
| Bruitages | `forge/sfx`                        | 48 familles de sons, variations, boucles ; WAV 48 kHz 24 bits                            | ✅ disponible          |
| Musique   | `ace-step/ace-step-1.5`            | Texte et paroles → musique                                                               | 🧪 IA, GPU, non validé |
| Sprites   | `tongyi/z-image-turbo`             | Texte → image ou sprite                                                                  | 🧪 IA, GPU, non validé |
| Voix      | `resemble/chatterbox-multilingual` | Texte → voix en 23 langues                                                               | 🧪 IA, GPU, non validé |
| 3D        | `microsoft/trellis-2`              | Image → 3D PBR                                                                           | 🧪 IA, GPU, non validé |

**Les modèles `forge/*` ne sont pas de l'IA** : ce sont des moteurs algorithmiques sur CPU, présentés
comme tels dans l'API (`kind: "algorithmic"`) et l'interface (badge « non-IA »). Ils ne comprennent pas
une description libre et n'inventent pas ce que l'image ne montre pas.

**Les quatre modèles IA n'ont jamais tourné sur un vrai GPU.** Leurs adaptateurs sont écrits et testés
avec des poids factices ; ils restent bloqués tant que `SPENDING_KILL_SWITCH=true`. Mise en route :
[docs/gpu-worker.md](docs/gpu-worker.md). La voix dépend entièrement d'eux.

La plateforme fournit aussi : comptes et clés API à scopes, projets, file de jobs PostgreSQL (leases,
retries, annulation), idempotence, quotas, OpenAPI (`/docs`). Reste planifié : stockage S3, webhooks
signés, GPU loués à la demande ([ROADMAP.md](ROADMAP.md)).

## Prérequis

- Node.js ≥ 20.11 (testé avec 22) et pnpm 10 (`corepack enable`)
- PostgreSQL ≥ 14 (testé avec 16)
- Python ≥ 3.11 pour le worker (testé avec 3.13)
- Pour `forge/music` : FluidSynth, ffmpeg et une SoundFont General MIDI
  (Debian/Ubuntu : `apt install fluidsynth ffmpeg musescore-general-soundfont`). Ailleurs, indiquer le
  chemin d'un fichier `.sf2`/`.sf3` dans `FORGE_SOUNDFONT`. Sinon, retirer `forge/music` de
  `FORGE_WORKER_PROVIDERS`.

## Démarrage local

```bash
pnpm install
```

```bash
cp .env.example .env   # puis remplacer chaque CHANGE_ME (ex. WORKER_TOKEN: openssl rand -hex 32)
```

Créer la base référencée par `DATABASE_URL`, puis :

```bash
pnpm --filter @forge/shared build && pnpm migrate
```

```bash
pnpm dev:api           # API sur http://127.0.0.1:3000 (OpenAPI: /docs)
```

```bash
pnpm dev:web           # interface sur http://localhost:5173 (proxy /v1 → API)
```

```bash
cd workers/python && python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

```bash
cd workers/python && set -a && . ../../.env && set +a && .venv/bin/python -m forge_worker
```

Toutes les variables sont **obligatoires** et validées au démarrage : l'API et le worker refusent
de démarrer avec un message listant chaque variable manquante ou invalide.

### Docker (composants non-GPU)

`docker-compose.yml` décrit postgres + api + worker CPU + web (nginx, port 8080). Ajouter
`POSTGRES_PASSWORD` dans `.env`, puis `docker compose up --build`. ⚠️ Ces images n'ont **pas
encore été construites** : l'environnement de développement initial n'avait pas de démon Docker.

## Vérifications

```bash
pnpm lint && pnpm typecheck && pnpm format:check
```

```bash
TEST_DATABASE_URL=postgres://forge:…@localhost:5432/forge_test pnpm test
```

```bash
cd workers/python && .venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest -q
```

Les tests de l'API sont des tests d'intégration sur un vrai PostgreSQL : la base de test est
**entièrement réinitialisée** (`DROP SCHEMA public`) — ne pointez jamais `TEST_DATABASE_URL`
vers une base contenant des données.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — composants, flux, décisions
- [ROADMAP.md](ROADMAP.md) — étapes et critères d'acceptation
- [SECURITY.md](SECURITY.md) — règles et signalement
- [docs/api.md](docs/api.md) — API publique v1
- [docs/worker-protocol.md](docs/worker-protocol.md) — protocole interne des workers
- [docs/gpu-worker.md](docs/gpu-worker.md) — activer les modèles IA sur un GPU
- [docs/models.md](docs/models.md) — modèles étudiés, licences vérifiées
- [docs/storage.md](docs/storage.md) — stockage et rétention
- [docs/integration-orqea.md](docs/integration-orqea.md) — contrat d'intégration (planifié)
- [docs/adr/](docs/adr) — décisions d'architecture
- [PROMPT.md](PROMPT.md) — cahier des charges d'origine
