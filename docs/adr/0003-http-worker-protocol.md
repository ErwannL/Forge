# ADR 0003 — Les workers passent par l'API (HTTP), sans accès BD ni stockage

Statut : accepté (2026-11-28)

**Contexte.** Les workers GPU seront loués chez des tiers (RunPod, Vast.ai…), sur des machines
moins dignes de confiance que l'infrastructure principale.

**Décision.** Protocole interne `/internal/v1/worker` (claim, heartbeat, inputs, outputs,
complete, fail, cancelled) authentifié par jeton. Les sorties sont revalidées par l'API comme
des uploads utilisateur.

**Conséquences.** Un worker compromis ne voit que les jobs qu'il réclame, jamais la base ni les
autres fichiers. Les transferts passent par l'API (acceptable pour des images ; pour de gros
maillages, passer à des URLs signées vers le stockage objet).
