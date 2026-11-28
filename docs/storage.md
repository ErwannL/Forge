# Stockage des assets

- Les octets vont dans le `Storage` (interface `apps/api/src/storage/storage.ts`) ; la base ne
  contient que les métadonnées : clé, nom affiché assaini, type MIME détecté, taille, SHA-256,
  dimensions, projet, propriétaire, job source, asset parent (lignée), `externalRef`.
- Clés générées par le serveur : `projects/<projectId>/<inputs|outputs>/<uuid>.<ext>`.
- Driver implémenté : `local` (écriture atomique fichier temporaire + rename, garde
  anti-traversée). Driver S3 : planifié, même interface.
- Lignée : une sortie référence son job (`source_job_id`) et son entrée (`parent_asset_id`) ;
  `job_events` conserve l'historique des transformations.

## Politique de conservation (actuelle)

| Donnée                                  | Règle                                                                    |
| --------------------------------------- | ------------------------------------------------------------------------ |
| Entrées et sorties                      | Conservées jusqu'à suppression par l'utilisateur.                        |
| Suppression asset / projet              | Soft delete immédiat (invisible, inaccessible).                          |
| Sorties d'une tentative échouée/annulée | Soft delete automatique.                                                 |
| Fichiers temporaires du worker          | Supprimés à la fin de chaque job (`TemporaryDirectory`).                 |
| Purge physique des blobs soft-deleted   | **Planifiée** (non implémentée) : tâche périodique après délai de grâce. |
