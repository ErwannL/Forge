# Modèles et licences

Règle : la licence du **code** ne couvre pas automatiquement les **poids**. Chaque modèle est réévalué
à partir de ses sources officielles avant intégration. Dernière vérification : **2026-12-22**. Ce
document est un relevé technique, pas un avis juridique.

## Outils algorithmiques (sans IA)

Ils tournent sur CPU, sans poids de modèle. Paramètres et licences détaillées figurent dans le
catalogue (`apps/api/src/catalog/models/`).

`forge/music` utilise FluidSynth (LGPL-2.1, lancé comme programme externe) et la SoundFont MuseScore
General (MIT, échantillons en partie CC0 ou domaine public).

| Id                        | Rôle                        |
| ------------------------- | --------------------------- |
| `forge/pixelate`          | Image → pixel art           |
| `forge/sprite-animate`    | Animation de sprites        |
| `forge/sprite-directions` | Sprite en 4 ou 8 directions |
| `forge/tileset`           | Tilesets raccordables       |
| `forge/texture`           | Textures                    |
| `forge/image-to-3d`       | Image → 3D                  |
| `forge/voxelize`          | Image → voxels              |
| `forge/music`             | Musique                     |
| `forge/sfx`               | Effets sonores              |

## Modèles d'IA intégrés (expérimentaux)

Aucun n'a encore été validé sur un vrai GPU : voir [gpu-worker.md](gpu-worker.md).

| Id                                 | Code                                                                                                                                                                                         | Poids                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ace-step/ace-step-1.5`            | MIT ([dépôt](https://github.com/ace-step/ACE-Step-1.5), fichier LICENSE lu) ; diffusers : Apache-2.0                                                                                         | MIT selon les fiches [XL Turbo](https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers) et [XL SFT](https://huggingface.co/ACE-Step/acestep-v15-xl-sft-diffusers) ; encodeur de texte Qwen3 : Apache-2.0. Usage commercial confirmé par l'équipe dans [une discussion](https://huggingface.co/ACE-Step/Ace-Step1.5/discussions/27) |
| `tongyi/z-image-turbo`             | Apache-2.0 ([dépôt](https://github.com/Tongyi-MAI/Z-Image), fichier LICENSE lu) ; diffusers : Apache-2.0                                                                                     | Apache-2.0 selon la [fiche](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), sans fichier LICENSE dans le dépôt des poids                                                                                                                                                                                                                 |
| `resemble/chatterbox-multilingual` | MIT ([dépôt](https://github.com/resemble-ai/chatterbox), fichier LICENSE lu) ; filigrane [PerTh](https://github.com/resemble-ai/Perth) : MIT                                                 | MIT selon la [fiche](https://huggingface.co/ResembleAI/chatterbox)                                                                                                                                                                                                                                                                         |
| `microsoft/trellis-2`              | MIT ([dépôt](https://github.com/microsoft/TRELLIS.2)), comme [CuMesh](https://github.com/JeffreyXiang/CuMesh) et [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) (fichiers LICENSE lus) | MIT selon les fiches [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) et [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) (un décodeur) ; encodeur d'image **DINOv3** : [licence Meta](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)                                            |

« Fiche » désigne la page Hugging Face, lue à travers un outil qui sert parfois une copie de quelques
jours à quelques semaines. Les fichiers LICENSE des dépôts GitHub ont été lus directement.

### Points d'attention

- **TRELLIS.2 n'est pas utilisable commercialement tel quel.** Son installation officielle dépend de
  trois composants non commerciaux, que Forge n'installe pas :
  - [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) (CC BY-NC 4.0), remplacé par le détourage de
    Forge. Contrepartie : il faut une image transparente ou sur fond simple ;
  - [nvdiffrast](https://github.com/NVlabs/nvdiffrast) (usage non commercial, article 3.3), remplacé
    par le calcul de textures de Forge (`providers/ai/mesh_bake.py`) ;
  - `nvdiffrec` (même restriction), qui ne sert qu'au rendu d'aperçus.
- **DINOv3** : la licence n'interdit pas l'usage commercial, mais elle exige une acceptation sur Hugging
  Face et proscrit notamment les usages militaires, nucléaires, d'espionnage et liés aux armes.
- **Chatterbox est archivé** : depuis août 2026, Resemble AI ne le maintient plus. La licence MIT reste
  valable, mais il n'y aura plus de correctif. Remplaçant conseillé plus bas.
- **Voix** : un extrait vocal n'est accepté qu'avec une confirmation explicite du droit de l'utiliser
  (`voiceConsent`), et le filigrane du modèle est conservé. Cette confirmation ne remplace pas l'accord
  de la personne.

## Alternatives étudiées en décembre 2026

| Modèle                                                                                  | Licence                                                                                       | Conclusion                                                                                                             |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Qwen3-TTS 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (voix)           | Apache-2.0 (fiche)                                                                            | **Successeur conseillé de Chatterbox** : français inclus, clonage. Sa fiche ne mentionne pas de filigrane              |
| [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) (image → 3D)                       | MIT (fiche)                                                                                   | À suivre : construit sur TRELLIS.2, donc avec les mêmes dépendances à remplacer. Notice des composants tiers à étudier |
| [YuE2](https://rits.shanghai.nyu.edu/ai/yue2-matches-suno-v5-editable-score/) (musique) | Code Apache-2.0, poids **CC BY-NC 4.0** (source secondaire)                                   | Écarté : poids non commerciaux, malgré de meilleurs résultats annoncés qu'ACE-Step 1.5                                 |
| FLUX.2 klein 4B, Qwen-Image 2512 (image)                                                | Apache-2.0 ([source secondaire](https://invideo.io/blog/open-source-image-models-licenses/))  | Alternatives sérieuses à Z-Image, à vérifier à la source avant tout essai                                              |
| Voxtral TTS, Fish Audio S2 Pro (voix)                                                   | Non commerciales ([source secondaire](https://texttolab.com/blog/open-source-text-to-speech)) | Écartés                                                                                                                |
| **Stable Fast 3D** (image → 3D)                                                         | Stability AI Community License (vérifiée le 2026-11-28)                                       | Remplacé par TRELLIS.2. Usage commercial gratuit seulement sous 1 M$ de revenus annuels                                |
| **TripoSR** (image → 3D)                                                                | Code MIT (vérifié le 2026-11-28), poids non vérifiés                                          | Reste « planifié » : piste légère pour les cartes de moins de 24 Go                                                    |
| **Hunyuan3D 2.0 / 2.1** (3D)                                                            | Tencent Hunyuan 3D Community License (vérifiée le 2026-11-28)                                 | ⚠️ Exclu : la licence ne s'applique pas dans l'Union européenne, au Royaume-Uni ni en Corée du Sud                     |

## Ajouter un modèle

1. Entrée dans `apps/api/src/catalog/models/` (id, version, paramètres, types MIME, coût, délai,
   licence), en `availability: 'experimental'` d'abord.
2. Adaptateur dans `workers/python/forge_worker/providers/` implémentant `Provider` : paramètres
   identiques, `ctx.check()` entre les étapes, erreurs `ProviderError`.
3. Enregistrement dans `providers/__init__.py`, puis `pnpm --filter @forge/api catalog:export` pour
   régénérer le contrat ; tests unitaires et de contrat.
4. Modèle GPU : `kind: 'ai'` (soumis au coupe-circuit), adaptateur dans `providers/ai/`, révision des
   poids figée, un fichier dans `requirements-gpu/` et une cible dans `Dockerfile.gpu`.
