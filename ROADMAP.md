# Roadmap

Légende : ✅ fait et testé · 🔶 partiel · 🗓️ planifié.

## Phase 0–3 — Fondations et vertical slice ✅

Critères d'acceptation du MVP (PROMPT.md §16) :

| Critère                                      | État | Preuve                                                             |
| -------------------------------------------- | ---- | ------------------------------------------------------------------ |
| Démarrage documenté                          | ✅   | README « Démarrage local » (exécuté)                               |
| Variables obligatoires validées au démarrage | ✅   | `config.ts`, `forge_worker/config.py` + tests                      |
| Créer un projet                              | ✅   | API + UI, E2E navigateur                                           |
| Soumettre une génération                     | ✅   | `POST /v1/jobs`, UI                                                |
| Traitement asynchrone                        | ✅   | file PG + worker séparé                                            |
| États persistés                              | ✅   | `jobs`, `job_events`                                               |
| Erreurs et retries gérés                     | ✅   | tests retry / lease / timeout / annulation                         |
| Résultat réel stocké                         | ✅   | PNG produit par le worker — **traitement algorithmique, pas d'IA** |
| Prévisualiser et télécharger                 | ✅   | UI + `GET /v1/assets/:id/content`                                  |
| Accès contrôlés                              | ✅   | tests d'isolation et de scopes                                     |
| Tests, lint, typecheck                       | ✅   | CI GitHub Actions                                                  |
| Documentation fidèle                         | ✅   | ce dépôt                                                           |
| Aucun secret exposé                          | ✅   | `.env` ignoré, secrets hachés, logs masqués                        |

Non validé : images Docker (pas de démon Docker dans l'environnement initial) ; exécution de la CI
sur GitHub.

## Phase 4 — Durcissement 🔶

- 🗓️ Purge des blobs soft-deleted et des entrées selon la politique de rétention (docs/storage.md).
- 🗓️ Driver de stockage S3 (même interface `Storage`) + URLs signées à durée courte.
- 🗓️ Rate limit partagé (multi-instances), jetons par worker et rotation.
- 🗓️ Métriques Prometheus (durée, file, échecs par modèle), suivi d'erreurs.
- 🗓️ Construire et tester les images Docker en CI.
- 🗓️ Test E2E navigateur (Playwright) dans la CI.

## Studios algorithmiques ✅

Musique, bruitages, pixel art v2, animation de sprites, textures PBR, image → 3D et voxels, avec leurs
lecteurs web. Reste à faire : écoute critique des sons par une personne, essais d'import dans Unity,
Godot et Phaser, détourage des photos chargées.

## Phase 5 — Modèles IA sur GPU 🔶

Les adaptateurs ACE-Step 1.5, Z-Image Turbo, Chatterbox et TRELLIS.2 sont écrits mais **jamais exécutés
sur un GPU**. Suivre la liste de validation de [docs/gpu-worker.md](docs/gpu-worker.md) avant de les
passer en `available`. Le plan initial ci-dessous reste valable pour les GPU loués.

Prérequis : **autorisation explicite de dépense** et choix du fournisseur GPU.

1. Construire `workers/python/Dockerfile.gpu` et valider un modèle à la fois.
2. Sortie GLB validée côté API (magic `glTF`, taille), aperçu web avec un viewer glTF.
3. Coût réel par job (durée × tarif GPU) inscrit au ledger ; `SPENDING_KILL_SWITCH` testé.
4. Démarrage/arrêt à la demande d'un worker loué (RunPod ou Vast.ai après vérification des
   tarifs, régions et conditions actuels) avec concurrence bornée.

Critère : un utilisateur obtient un GLB réel depuis une image, avec coût mesuré, et l'arrêt
d'urgence coupe toute nouvelle dépense.

## Phase 6 — Intégration Orqea 🗓️

Contrat dans [docs/integration-orqea.md](docs/integration-orqea.md) : clés API à scopes et
`Idempotency-Key` (✅ déjà en place), `externalRef` (✅), webhooks signés HMAC + timestamp +
anti-rejeu (🗓️), URLs de téléchargement temporaires (🗓️).

## Au-delà

Animation squelettique des maillages, tilesets, voix : Qwen3-TTS pour remplacer Chatterbox, export FBX via Blender headless isolé, workflows composables, ComfyUI si son système de
graphes apporte une valeur mesurable.
