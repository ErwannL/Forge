# ADR 0001 — Stack : TypeScript (API, web) + Python (workers)

Statut : accepté (2026-11-28)

**Contexte.** Dépôt vide. L'écosystème IA (PyTorch, diffusers, modèles 3D) est en Python ;
l'interface et l'API bénéficient d'un typage partagé.

**Décision.** pnpm monorepo : `apps/api` (Fastify 5, zod 4 + OpenAPI généré, `pg` en SQL
explicite, migrations SQL versionnées), `apps/web` (React 18 + Vite), `packages/shared`
(contrats). Workers en Python 3.11+, bibliothèque standard + Pillow, sans framework.

**Conséquences.** Les contrats de jobs sont dupliqués entre TS et Python : le protocole worker
est documenté et testé des deux côtés. Pas d'ORM : requêtes lisibles et contrôle fin des
verrous, au prix d'un mapping manuel.
