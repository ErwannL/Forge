# ADR 0002 — La file de jobs est PostgreSQL

Statut : accepté (2026-11-28)

**Contexte.** Il faut créer un job, débiter le quota et appliquer l'idempotence de façon
atomique ; les volumes du MVP sont faibles (jobs de secondes à minutes).

**Décision.** La table `jobs` est la file : `claim` = `SELECT … FOR UPDATE SKIP LOCKED`, leases
avec heartbeat, reaper périodique. Pas de Redis/BullMQ.

**Conséquences.** Une seule dépendance d'infrastructure ; création du job, débit et journal dans
une même transaction (aucun double débit possible). Limite : le polling des workers coûte
quelques requêtes par seconde ; au-delà de quelques centaines de jobs/minute, envisager
`LISTEN/NOTIFY` ou un broker dédié, derrière la même interface `WorkerService`.
