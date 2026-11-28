# ADR 0004 — Premier workflow vertical : image → sprite pixel art (algorithmique)

Statut : accepté (2026-11-28)

**Contexte.** Contraintes mesurées : aucun GPU, aucun démon Docker, HuggingFace bloqué (aucun
poids téléchargeable), aucune autorisation de dépense. Options comparées :

| Option                          | Faisable ici      | Coût     | Valeur                         | Licence                 |
| ------------------------------- | ----------------- | -------- | ------------------------------ | ----------------------- |
| Image → 3D (TripoSR/SF3D)       | non (GPU + poids) | GPU loué | élevée                         | MIT / Community (<1 M$) |
| Texte → image (diffusion)       | non (GPU + poids) | GPU loué | élevée                         | variable selon modèle   |
| Image → pixel art algorithmique | **oui**           | ~0 (CPU) | moyenne, réelle pour du sprite | code propre + Pillow    |

**Décision.** Construire le workflow complet (import → job → worker → stockage → suivi →
aperçu → téléchargement) avec un provider algorithmique réel, **présenté comme non-IA**, puis
brancher un modèle IA derrière la même interface `Provider` dès qu'un GPU est autorisé.

**Conséquences.** Toute la plateforme (file, retries, quotas, sécurité, UI) est validée de bout
en bout sur un résultat réel, sans simulation. La valeur « IA » reste à livrer (ROADMAP, phase 5).
