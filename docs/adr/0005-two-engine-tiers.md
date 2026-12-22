# ADR 0005 — Deux niveaux de moteurs : algorithmique sur CPU, IA sur GPU

Statut : accepté (2026-12-22)

**Contexte.** Le seul modèle disponible donnait un résultat médiocre, sans audio ni 3D. L'objectif est de
rivaliser avec ElevenLabs, PixelLab et Meshy. L'environnement de développement n'a ni GPU ni accès aux
poids sur Hugging Face, et aucune dépense n'est autorisée.

**Décision.**

1. Des moteurs `forge/*` déterministes couvrent sprites, textures, 3D, musique et bruitages. Ils tournent
   partout, gratuitement, et sont annoncés comme non-IA.
2. Des adaptateurs pour modèles ouverts à licence permissive couvrent ce qu'un algorithme ne sait pas
   faire : comprendre un texte libre, parler, imaginer l'arrière d'un objet. Ils sont `experimental` et
   bloqués par le kill switch jusqu'à validation sur un vrai GPU.
3. `contracts/catalog.json`, exporté du catalogue TypeScript et comparé aux providers Python par les
   tests, empêche les deux côtés de diverger.

**Conséquences.** Le produit est utile sans GPU, mais n'égale pas encore les trois concurrents sur la
génération libre depuis un texte ni sur la voix : cela dépend de la validation des modèles IA.
