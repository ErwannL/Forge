# Modèles et licences

Règle : la licence du **code** ne couvre pas automatiquement les **poids**. Chaque modèle est
réévalué à partir de ses sources officielles avant intégration. Dernière vérification : 2026-11-28.

## Intégré

| Id                     | Type                   | Code                                       | Poids | Exécution                          |
| ---------------------- | ---------------------- | ------------------------------------------ | ----- | ---------------------------------- |
| `forge/pixelate@1.0.0` | Algorithmique (non-IA) | Code Forge + Pillow (licence MIT-CMU/HPND) | Aucun | CPU, < 1 s pour une image courante |

Paramètres : `pixelSize` 2–64, `paletteColors` 2–256 (quantification median-cut), `outputScale`
1–8 (agrandissement plus proche voisin), `dither` (Floyd–Steinberg), `transparentBackground`
(rend transparente la couleur du coin supérieur gauche). Sortie PNG RGBA.

## Étudiés (planifiés, non intégrés)

| Modèle                                     | Licence vérifiée à la source                                                                       | Points d'attention                                                                                                                                                                                                                            |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **TripoSR** (image → 3D)                   | Code : **MIT** (fichier LICENSE du dépôt `VAST-AI-Research/TripoSR`, vérifié).                     | Licence des poids publiée sur HuggingFace : **non vérifiée** (hôte bloqué par le réseau de l'environnement). GPU recommandé ; sortie maillage (export GLB/OBJ). Candidat n°1 pour la première intégration IA si les poids sont confirmés MIT. |
| **Stable Fast 3D** (image → 3D texturé)    | **Stability AI Community License** (LICENSE.md du dépôt, mise à jour du 5 juillet 2024, vérifiée). | Usage commercial gratuit seulement sous **1 M$ de revenus annuels** ; au-delà, licence entreprise. Accès aux poids soumis à acceptation.                                                                                                      |
| **Hunyuan3D 2.0 / 2.1** (image/texte → 3D) | **Tencent Hunyuan 3D Community License** (vérifiée).                                               | ⚠️ La licence **ne s'applique pas dans l'Union européenne, au Royaume-Uni ni en Corée du Sud**. Inutilisable pour un service opéré depuis ou pour l'UE sans accord séparé.                                                                    |

## Non encore étudiés à la source

Génération d'images/sprites (famille SDXL/FLUX et dérivés pixel-art), rigging automatique,
retargeting d'animation, Blender headless (GPL — à exécuter comme outil externe isolé),
ComfyUI. Chaque étude devra renseigner : licence code, licence poids, usage commercial,
restrictions géographiques/sectorielles, VRAM, formats, maintenance du projet.

## Ajouter un modèle

1. Entrée dans `apps/api/src/catalog/catalog.ts` (id, version explicite, schéma de paramètres,
   types MIME, coût, timeout, licence) — `availability: 'experimental'` d'abord.
2. Adaptateur `workers/python/forge_worker/providers/<nom>.py` implémentant `Provider`
   (revalidation des paramètres, `ctx.check()` entre les étapes, erreurs `ProviderError`).
3. Enregistrement dans `providers/__init__.py` ; tests unitaires et de contrat.
4. Si le modèle a un coût GPU : `kind: 'ai'` (bloqué par le kill switch tant qu'il est actif).
