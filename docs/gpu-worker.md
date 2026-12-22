# Worker GPU : modèles d'IA

Quatre modèles à poids ouverts peuvent tourner sur votre propre carte NVIDIA ou sur un GPU loué.

> **État au 2026-12-22 : expérimental.** Ces adaptateurs ont été écrits d'après le code et la
> documentation officiels, puis testés avec des bibliothèques simulées ou de minuscules réseaux
> aléatoires. **Aucun n'a encore tourné sur un vrai GPU avec ses vrais poids**, et l'image Docker n'a
> pas encore été construite. Qualité et vitesse n'ont donc pas été mesurées. Suivez la
> [validation](#validation-pas-à-pas) avant tout usage réel.

## Modèles

| Valeur de `MODEL` | Provider                           | VRAM annoncée par les auteurs                                                   | À télécharger                        |
| ----------------- | ---------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------ |
| `z-image`         | `tongyi/z-image-turbo`             | « 16 Go »                                                                       | 32,9 Go                              |
| `ace-step`        | `ace-step/ace-step-1.5`            | XL : 20 Go ou plus, ou 12 Go avec déchargement sur le CPU **et** quantification | 11,1 Go (Rapide), non relevé (Haute) |
| `chatterbox`      | `resemble/chatterbox-multilingual` | Non précisée                                                                    | Non relevé                           |
| `trellis`         | `microsoft/trellis-2`              | 24 Go minimum, Linux uniquement                                                 | Non relevé                           |

- Forge ne quantifie pas ACE-Step : entre 12 et 16 Go, rien ne garantit que le modèle tienne.
- Sous 23 Go (Z-Image) ou 19 Go (ACE-Step), Forge décharge automatiquement les parties inutilisées
  du modèle dans la mémoire vive. C'est plus lent.
- `chatterbox` et `trellis` imposent PyTorch 2.6 avec CUDA 12.4, antérieur aux **RTX 50** : ne comptez
  pas dessus avec ces cartes. `z-image` et `ace-step` utilisent CUDA 12.8, qui les prend en charge.

Les dépendances de ces modèles sont incompatibles entre elles : il faut **une image et un worker par
modèle**. Sur une seule carte, n'en lancez qu'un à la fois.

## Avant de commencer

1. **Pilote NVIDIA** récent sur la machine, et Docker avec le
   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
   Sous Windows : Docker Desktop avec WSL 2. Cette commande doit afficher votre carte :

   ```sh
   docker run --rm --gpus all ubuntu nvidia-smi
   ```

2. **Pour `trellis` seulement** : l'encodeur d'image DINOv3 de Meta est en accès restreint. Connectez-vous
   à Hugging Face, acceptez ses conditions sur
   [sa page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), puis créez un jeton en
   lecture seule (`HF_TOKEN`). Les autres modèles n'en ont pas besoin.

## 1. Construire l'image

```sh
cd workers/python
docker build -f Dockerfile.gpu --build-arg MODEL=z-image -t forge-gpu:z-image .
```

`trellis` compile des extensions CUDA : prévoyez une construction longue et beaucoup d'espace disque.

## 2. Télécharger les poids

À faire avant le premier job : le téléchargement compte dans le délai maximal du job.

```sh
docker volume create forge-models
run="docker run --rm -v forge-models:/models"

# z-image
$run forge-gpu:z-image hf download Tongyi-MAI/Z-Image-Turbo \
  --revision f332072aa78be7aecdf3ee76d5c247082da564a6

# ace-step : qualité Rapide, puis Haute (facultative)
$run forge-gpu:ace-step hf download ACE-Step/acestep-v15-xl-turbo-diffusers \
  --revision 200ba991ae448051e14b0183157e35c2d27c9fb0
$run forge-gpu:ace-step hf download ACE-Step/acestep-v15-xl-sft-diffusers \
  --revision 4bf7b60a63b27144f539f980927eeb89f5f912b0

# chatterbox
$run forge-gpu:chatterbox hf download ResembleAI/chatterbox \
  ve.pt t3_mtl23ls_v3.safetensors s3gen.pt grapheme_mtl_merged_expanded_v1.json conds.pt Cangjie5_TC.json \
  --revision 5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18

# trellis (HF_TOKEN doit être défini dans votre terminal)
$run forge-gpu:trellis hf download microsoft/TRELLIS.2-4B \
  --revision af44b45f2e35a493886929c6d786e563ec68364d
$run forge-gpu:trellis hf download microsoft/TRELLIS-image-large \
  ckpts/ss_dec_conv3d_16l8_fp16.json ckpts/ss_dec_conv3d_16l8_fp16.safetensors
$run -e HF_TOKEN forge-gpu:trellis hf download facebook/dinov3-vitl16-pretrain-lvd1689m
```

En mode hors ligne, Chatterbox ne retrouve pas sa table de caractères chinois : la qualité du chinois peut en
souffrir, les autres langues ne sont pas concernées.

Les révisions sont figées dans le code. Exception : `trellis2` charge lui-même les deux derniers dépôts,
sans permettre de choisir leur révision.

## 3. Configurer le worker

Créez un fichier `gpu-worker.env`, **sans commentaire en fin de ligne** (Docker les garderait dans la
valeur) et hors de Git :

```ini
FORGE_API_URL=http://api:3000
FORGE_WORKER_TOKEN=la_valeur_de_WORKER_TOKEN
FORGE_WORKER_ID=gpu-z-image-1
FORGE_WORKER_PROVIDERS=tongyi/z-image-turbo
FORGE_WORKER_POLL_SECONDS=2
FORGE_WORKER_MAX_INPUT_BYTES=20971520
FORGE_WORKER_MAX_IMAGE_PIXELS=40000000
```

| Variable                 | Rôle                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------ |
| `FORGE_WORKER_PROVIDERS` | Le provider du tableau ci-dessus, et **lui seul** : l'image ne contient que celui-là |
| `FORGE_WORKER_ID`        | Unique par worker                                                                    |
| `HF_TOKEN`               | Jeton Hugging Face, pour `trellis` uniquement                                        |
| `HF_HOME`                | Dossier des poids ; `/models` dans l'image                                           |
| `HF_HUB_OFFLINE=1`       | Interdit tout accès à Hugging Face. Recommandé une fois les poids téléchargés        |

## 4. Lancer

### Sur le PC qui héberge Forge

Le réseau Docker porte le nom du dossier du projet, suivi de `_default` (`docker network ls`) :

```sh
docker run --rm --gpus all --network forge_default \
  --env-file gpu-worker.env -e HF_HUB_OFFLINE=1 -v forge-models:/models forge-gpu:z-image
```

### Sur un GPU loué

Les routes des workers ne sont **volontairement pas publiques** : nginx répond 404 sur `/internal/`. Ne
les exposez pas. Passez par un réseau privé (WireGuard, Tailscale) ou un tunnel SSH ouvert depuis la
machine de Forge :

1. Rendez l'API joignable en local seulement, avec un fichier `docker-compose.override.yml` :

   ```yaml
   services:
     api:
       ports: ['127.0.0.1:3000:3000']
   ```

2. Ouvrez le tunnel : `ssh -N -R 127.0.0.1:3000:127.0.0.1:3000 utilisateur@machine-gpu`
3. Sur la machine GPU, mettez `FORGE_API_URL=http://127.0.0.1:3000`, puis lancez la même commande
   avec `--network host` à la place de `--network forge_default`.

Beaucoup de loueurs ne donnent accès qu'à un conteneur, sans Docker. Poussez alors votre image dans un
registre privé et choisissez-la comme image de l'instance. La machine louée voit passer vos fichiers et
le jeton du worker : changez ce jeton à la fin de la location.

## Coupe-circuit et coûts

- `SPENDING_KILL_SWITCH=true` (valeur par défaut) refuse tout job d'IA à la création. Pour les
  autoriser : `false` dans le `.env` de l'API, puis `docker compose up -d api`. Remettez `true` pour
  tout bloquer.
- ⚠️ **Le coupe-circuit n'arrête pas la facturation d'un GPU loué.** Une instance est facturée tant
  qu'elle existe, même sans job, et son disque parfois même à l'arrêt. Fixez un plafond de dépense chez
  le loueur et supprimez l'instance après usage.
- Les unités Forge (image 5, voix 5, musique 10, 3D 20) alimentent le quota `QUOTA_DAILY_UNITS`. Ce ne
  sont pas des euros.

## Validation pas à pas

Pour chaque modèle, un seul job à la fois :

- [ ] L'image se construit.
- [ ] Les poids se téléchargent. Une erreur « revision not found » signale une révision mal relevée.
- [ ] Le worker démarre et reste en attente sans erreur.
- [ ] Coupe-circuit actif : la création d'un job est refusée (`spending_disabled`).
- [ ] Coupe-circuit levé : un premier job réussit avec les réglages par défaut.
- [ ] Un deuxième job identique ne recharge pas le modèle, et donne le même résultat à l'oreille ou à
      l'œil (une égalité au bit près n'est pas garantie sur GPU).
- [ ] Un job annulé en cours s'arrête à l'étape suivante (Chatterbox : à la fin du passage en cours), et
      le job d'après réussit.
- [ ] Les réglages maximaux passent, ou échouent avec « Not enough GPU memory » sans nouvel essai.
- [ ] Relevez la durée et le pic de VRAM (`nvidia-smi`) dans `docs/models.md`.

Points propres à chaque modèle :

- [ ] **Z-Image** : les 6 types d'image respectent la consigne ; le détourage laisse un contour propre ;
      le pixel art est lisible ; des descriptions en français sont comprises.
- [ ] **ACE-Step** : instrumental sans voix ; paroles françaises intelligibles ; tempo et tonalité
      approximativement suivis ; 300 secondes sans coupure.
- [ ] **Chatterbox** : accent français de la voix intégrée ; pas de mot sauté ni répété sur un texte
      long ; une voix clonée ne réapparaît pas dans le job suivant ; le filigrane est toujours
      détecté dans le WAV final (script du dépôt officiel).
- [ ] **TRELLIS.2** : le GLB s'ouvre dans Blender et dans votre moteur, à l'endroit, avec des normales
      correctes ; couleur, métal et rugosité au bon endroit ; pas de couture visible ; budget de
      triangles respecté.

Une fois un modèle validé, passez-le en `available` dans `apps/api/src/catalog/models/ai.ts` et
retirez l'avertissement de sa description.

## Dépannage

| Message                                         | Cause probable                                                                     |
| ----------------------------------------------- | ---------------------------------------------------------------------------------- |
| `cannot import 'torch'`, `'diffusers'`…         | Le provider demandé ne correspond pas à l'image                                    |
| `needs an NVIDIA GPU with CUDA`                 | `--gpus all` oublié, ou pilote absent ou trop ancien                               |
| `Could not load …`                              | Poids absents en mode hors ligne, disque plein, ou conditions DINOv3 non acceptées |
| `Not enough GPU memory`                         | Réduisez durée ou résolution, ou fermez les autres programmes qui utilisent le GPU |
| `The subject could not be isolated` (TRELLIS.2) | Donnez une image transparente ou sur fond uni                                      |
| `Job exceeded its time limit`                   | Poids téléchargés pendant le job, ou carte trop lente                              |
