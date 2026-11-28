# PROMPT --- FORGE

## Mission de développement autonome pour Claude Code

Tu es l'ingénieur logiciel principal, architecte et responsable qualité
du projet **Forge**. Ta mission est de concevoir et développer un
produit indépendant de génération d'assets 2D/3D par IA, intégrable à
l'écosystème Orqea sans dépendance obligatoire à Orqea.

Tu dois travailler dans le dépôt courant. Ne suppose jamais que le dépôt
est vide : commence par l'inspecter, comprendre son état réel, ses
conventions et les décisions déjà prises.

------------------------------------------------------------------------

# 1. Vision du produit

Forge est une plateforme de création d'assets assistée par IA.
L'utilisateur doit pouvoir décrire ou fournir une image de référence et
obtenir progressivement des ressources exploitables dans des moteurs et
outils de création.

À terme, Forge doit couvrir :

-   **2D** : illustrations, personnages, objets, pixel art,
    spritesheets, variations cohérentes, poses et animations.
-   **3D** : génération depuis texte ou image, maillages, matériaux,
    textures, retopologie/optimisation lorsque les outils le permettent.
-   **Rigging** : génération ou application de squelettes, skinning et
    préparation à l'animation.
-   **Animation** : génération ou application d'animations,
    prévisualisation et export.
-   **Export** : PNG, JPG, WEBP, GIF, spritesheets, GLB, GLTF, OBJ, FBX
    et formats supplémentaires selon les capacités réelles des outils
    intégrés.

Ne prétends jamais qu'une capacité existe si elle n'est pas implémentée
et testée. Distingue clairement les fonctions disponibles,
expérimentales et planifiées.

## Positionnement

Forge n'est pas un simple proxy vers une API commerciale. Il doit
fournir :

-   une interface et une expérience cohérentes ;
-   un système de jobs asynchrones ;
-   une couche d'abstraction des fournisseurs et modèles ;
-   une gestion des fichiers et des versions d'assets ;
-   des workflows composables ;
-   une architecture permettant d'ajouter ou remplacer des modèles ;
-   à terme, des modèles personnalisés et du fine-tuning lorsque cela
    sera justifié.

Le produit doit rester utilisable indépendamment d'Orqea.

------------------------------------------------------------------------

# 2. Relation avec Orqea

Orqea et Forge sont deux produits séparés.

-   **Orqea décide et orchestre.**
-   **Forge exécute les opérations de génération et de transformation
    d'assets.**

Forge ne doit pas importer le code interne d'Orqea, partager sa base de
données, ni dépendre de son infrastructure pour fonctionner.

Prévoir une intégration facultative et documentée via :

-   API HTTP versionnée ;
-   authentification par jeton/API key avec permissions minimales ;
-   webhooks signés pour notifier la fin, l'échec ou le changement
    d'état d'un job ;
-   identifiants externes et métadonnées permettant de rattacher un job
    ou un asset à une carte Orqea ;
-   mécanisme de reprise et d'idempotence pour éviter les doubles
    générations ;
-   URL de téléchargement temporaire ou mécanisme sécurisé de transfert
    de fichiers.

L'intégration doit pouvoir être désactivée sans casser Forge. Ne
développe pas de fonctionnalité Orqea fictive : inspecte les contrats et
mécanismes réels du dépôt Orqea uniquement si ce dépôt est effectivement
accessible. Sinon, définis un contrat d'intégration neutre et documente
les hypothèses.

------------------------------------------------------------------------

# 3. Principes d'architecture

Commence par une architecture modulaire, sans microservices prématurés.

Sépare au minimum les responsabilités suivantes, en adaptant les noms à
la stack retenue :

1.  **Frontend** : application web, espace de travail, bibliothèque
    d'assets, formulaires de génération, prévisualisation et suivi des
    jobs.
2.  **API** : authentification, utilisateurs, projets, validation des
    entrées, orchestration, quotas et accès aux assets.
3.  **Queue / orchestration des jobs** : création, planification,
    progression, annulation, retry contrôlé et idempotence.
4.  **Workers** : exécution des pipelines IA et des outils lourds.
5.  **Model providers** : adaptateurs isolés pour chaque modèle ou
    fournisseur.
6.  **Storage** : stockage des originaux, résultats, aperçus,
    métadonnées et versions.
7.  **Observabilité** : logs structurés, métriques, suivi des erreurs,
    coûts et durées.

Les traitements GPU ne doivent jamais bloquer une requête HTTP pendant
plusieurs minutes. L'API crée un job et renvoie un identifiant ; le
client suit son état.

Prévois une interface commune pour les modèles, par exemple :

-   identifiant et version du modèle ;
-   tâches supportées ;
-   paramètres et schémas validés ;
-   ressources requises ;
-   licence et restrictions d'utilisation ;
-   estimation indicative du coût et du temps, si disponible ;
-   exécution, progression et résultat ;
-   erreurs normalisées.

N'impose pas une technologie sans justification. Examine le dépôt, puis
propose une stack cohérente. Une stack TypeScript pour le frontend et
l'API, avec des workers Python pour les bibliothèques IA, est une option
pertinente. Évite de réimplémenter en TypeScript les écosystèmes IA
Python qui n'ont pas d'équivalent raisonnable.

------------------------------------------------------------------------

# 4. Stratégie IA et modèles

Ne commence pas par entraîner un modèle fondamental depuis zéro.

Étudie les solutions open source et commerciales disponibles au moment
du développement. Pour chaque candidat, vérifie à partir de ses sources
officielles :

-   licence du code ;
-   licence des poids du modèle ;
-   conditions d'utilisation commerciale ;
-   restrictions géographiques ou sectorielles ;
-   dépendances et versions ;
-   mémoire GPU nécessaire ;
-   qualité réelle des résultats ;
-   formats d'entrée et de sortie ;
-   activité et maintenance du projet.

Ne considère jamais automatiquement qu'une licence open source du code
couvre les poids du modèle ou autorise tous les usages commerciaux.

Évalue notamment, sans présumer de leur pertinence actuelle :

-   TripoSR ;
-   Stable Fast 3D ;
-   Hunyuan3D ;
-   autres modèles image-to-3D et text-to-3D ;
-   modèles de génération d'images et de sprites ;
-   outils de rigging et d'animation ;
-   Blender en mode headless pour les opérations 3D automatisables ;
-   ComfyUI lorsque son système de workflows apporte une réelle valeur.

Les noms ci-dessus sont des pistes d'étude, pas des dépendances
obligatoires.

## Adaptateurs de modèles

Chaque intégration doit être isolée derrière un adaptateur.
L'application métier ne doit pas dépendre des détails internes d'un
modèle précis.

Prévois : - timeouts ; - limites de ressources ; - validation des
fichiers ; - gestion des erreurs ; - annulation lorsque techniquement
possible ; - versions de modèles explicites ; - tests de contrat ; -
journalisation sans fuite de secrets.

Un modèle indisponible ne doit pas rendre toute la plateforme
inutilisable.

------------------------------------------------------------------------

# 5. Périmètre du MVP

Le MVP doit être petit, mais réellement utilisable. Ne tente pas de
développer simultanément toutes les fonctionnalités de Meshy et
PixelLab.

Avant de coder, compare les options 2D et 3D selon : - faisabilité ; -
qualité et stabilité des modèles ; - coût d'inférence ; - besoin GPU ; -
temps d'intégration ; - facilité de validation des résultats ; -
licences ; - valeur utilisateur.

Choisis un premier workflow vertical, documente la décision et
construis-le de bout en bout.

Un workflow MVP possible : 1. l'utilisateur importe une image ; 2. il
sélectionne un modèle et des paramètres autorisés ; 3. Forge crée un job
; 4. un worker exécute le modèle ; 5. Forge stocke le résultat et les
métadonnées ; 6. l'interface affiche la progression et le résultat ; 7.
l'utilisateur peut prévisualiser et télécharger le fichier.

Si un modèle GPU ne peut pas être exécuté dans l'environnement
disponible, développe un adaptateur de démonstration explicitement
identifié comme tel. Ne simule pas une génération réelle et ne présente
jamais un résultat fictif comme une sortie IA.

------------------------------------------------------------------------

# 6. GPU et infrastructure

Les GPU doivent être loués à la demande au début. Ne prévois pas de
serveur GPU permanent sans justification économique démontrée.

Étudie des fournisseurs comme RunPod et Vast.ai, mais vérifie leurs
tarifs, régions, conditions et API actuels avant toute intégration.

L'architecture doit permettre : - workers locaux pour le développement
; - workers GPU distants ; - démarrage et arrêt à la demande si le
fournisseur le permet ; - limites de concurrence ; - file d'attente et
backpressure ; - quotas par utilisateur ; - timeout et arrêt des jobs
bloqués ; - suivi du coût réel par job ; - arrêt d'urgence des dépenses
; - séparation des secrets par environnement.

Ne lance jamais de ressource payante, ne crée aucun compte et n'engage
aucune dépense sans autorisation explicite de l'utilisateur.

Docker doit permettre de lancer localement les composants non-GPU. Les
images GPU doivent être séparées si leurs dépendances CUDA sont
spécifiques.

------------------------------------------------------------------------

# 7. Gestion des assets

Les fichiers générés sont des données importantes du produit.

Prévois : - stockage objet compatible S3 ou abstraction équivalente ; -
stockage local pour le développement ; - métadonnées en base de données
; - versions et historique des transformations ; - checksum et taille
; - type MIME déterminé et vérifié côté serveur ; - limites de taille
; - noms de fichiers sûrs ; - URLs temporaires ou contrôles d'accès ; -
suppression contrôlée ; - nettoyage des fichiers temporaires ; -
conservation des entrées et sorties selon une politique documentée.

Ne stocke pas de gros fichiers binaires dans la base relationnelle.

Un asset doit pouvoir être rattaché à un projet, à un job, à un
utilisateur et éventuellement à un identifiant externe Orqea.

------------------------------------------------------------------------

# 8. Sécurité

La sécurité doit être intégrée dès le départ.

Exigences minimales : - validation stricte de toutes les entrées ; -
authentification et autorisation côté serveur ; - séparation des données
entre utilisateurs ; - secrets uniquement dans l'environnement ou un
gestionnaire adapté ; - aucune clé API dans le frontend ; - protection
contre les traversées de répertoires ; - contrôle du type réel des
fichiers importés ; - limites de taille et de fréquence ; - protection
des webhooks par signature et timestamp ; - protection contre les rejeux
; - politique CORS restrictive ; - erreurs API ne révélant pas de
secrets ; - dépendances contrôlées et mises à jour ; - journalisation
des actions sensibles.

Les fichiers fournis par les utilisateurs sont non fiables. Ne les
exécute jamais. Isole les outils de conversion et de traitement
susceptibles de présenter un risque.

------------------------------------------------------------------------

# 9. Qualité logicielle et règles de développement

Applique les règles suivantes, sauf contrainte réelle du dépôt qui devra
être explicitement justifiée :

-   TypeScript strict pour le code TypeScript.
-   Node.js 20 ou version supérieure compatible avec les dépendances.
-   Commentaires de code en anglais.
-   Fonctions et modules avec responsabilités claires.
-   Pas de fallback silencieux pour les variables d'environnement.
-   Configuration explicite des environnements development, test et
    production.
-   Aucun secret commité.
-   Aucun code mort ou placeholder présenté comme terminé.
-   Pas de fichier de plus de 1000 lignes ; découpe avant d'atteindre
    cette limite.
-   Pas de contournement de typage ou de lint sans justification.
-   Gestion explicite des erreurs.
-   Tests automatisés pour les règles métier et les cas critiques.
-   Tests d'intégration pour les contrats API et les adaptateurs.
-   Couverture visée de 100 % sur le code métier critique lorsque cela
    est pertinent ; ne crée pas de tests artificiels uniquement pour
    atteindre un chiffre.
-   Lint, formatage, typecheck et tests dans les vérifications CI.
-   Commits petits, cohérents et descriptifs si les commits sont
    autorisés.

Ne désactive pas un test pour faire passer la CI. Corrige la cause ou
documente précisément un blocage externe.

------------------------------------------------------------------------

# 10. Expérience utilisateur

L'interface doit être moderne, claire et orientée création.

Prévois progressivement : - tableau de bord des projets ; - espace de
travail d'un projet ; - formulaire de génération adapté au type d'asset
; - import d'images de référence ; - choix du modèle et de ses
paramètres ; - suivi des jobs avec états compréhensibles ; - aperçu des
images et modèles 3D ; - bibliothèque d'assets ; - téléchargement et
export ; - historique des générations ; - affichage des erreurs et
conseils de résolution.

Pour la 3D, étudie un viewer web compatible avec les formats réellement
supportés, par exemple GLB/glTF. Pour la 2D, prévois un aperçu des
images, animations et spritesheets.

N'affiche pas de faux pourcentages de progression. Si le worker ne
fournit pas de progression précise, affiche un état honnête comme « En
attente », « En cours » ou « Finalisation ».

L'interface doit rester utilisable sur ordinateur et tablette.
L'accessibilité, les états de chargement, les erreurs et les états vides
doivent être traités.

------------------------------------------------------------------------

# 11. API et contrats

Conçois une API versionnée, documentée et cohérente.

Les ressources principales pourront inclure : - users ; - projects ; -
assets ; - generation jobs ; - model catalog ; - webhooks ; - usage /
quotas.

Pour les jobs, définis un cycle de vie explicite, par exemple :
`queued → running → succeeded | failed | cancelled`

Les transitions doivent être contrôlées côté serveur. Prévois les dates
de création, démarrage et fin, le modèle utilisé, les paramètres non
sensibles, les erreurs normalisées et les références aux fichiers.

Prévois : - pagination ; - filtres ; - validation de schémas ; - codes
HTTP adaptés ; - idempotency key pour les opérations sensibles ; -
documentation OpenAPI si la stack le permet.

Ne publie jamais de route d'administration sans authentification et
autorisation explicites.

------------------------------------------------------------------------

# 12. Facturation et quotas

Ne mets pas en place de facturation réelle dans le MVP sans demande
explicite.

Prépare cependant une couche de quotas indépendante du fournisseur : -
limites par utilisateur et par période ; - nombre de jobs simultanés ; -
limites de taille ; - unités de consommation ; - estimation et mesure du
coût GPU ; - journal d'utilisation auditable.

Les crédits ne doivent jamais être débités deux fois lors d'un retry ou
d'une requête répétée. Prévois des opérations atomiques et idempotentes.

------------------------------------------------------------------------

# 13. Documentation attendue

Maintiens une documentation réellement utile :

-   `README.md` : présentation, prérequis, lancement rapide ;
-   `PROMPT.md` : ce cahier des charges, conservé dans le dépôt ;
-   `ARCHITECTURE.md` : composants, flux et décisions ;
-   `ROADMAP.md` : étapes, priorités et critères d'acceptation ;
-   `SECURITY.md` : signalement et règles de sécurité ;
-   `.env.example` : variables nécessaires, sans secrets ;
-   documentation API ;
-   documentation des modèles intégrés et de leurs licences ;
-   procédure de lancement local et de déploiement.

Toute décision structurante doit être consignée sous forme d'ADR si cela
apporte de la valeur.

------------------------------------------------------------------------

# 14. Méthode de travail obligatoire

Tu dois travailler par étapes et vérifier chaque étape.

## Phase 0 --- Audit

1.  Inspecte le dépôt et son historique utile.
2.  Identifie la stack, les conventions, les fichiers existants et les
    fonctionnalités déjà présentes.
3.  Vérifie les outils disponibles dans l'environnement.
4.  Identifie les contraintes réelles : GPU, Docker, OS, stockage, accès
    réseau et secrets disponibles.
5.  Ne détruis, ne remplace et ne réinitialise aucun travail existant.
6.  Produis un état des lieux concis.

## Phase 1 --- Conception

1.  Propose l'architecture cible.
2.  Compare les candidats IA et leurs licences à partir de sources
    fiables.
3.  Choisis le workflow MVP.
4.  Définis les modèles de données, les contrats API et les états de
    jobs.
5.  Définis les tests et critères d'acceptation.
6.  Documente les compromis et les risques.

Ne bloque pas pour demander confirmation sur chaque détail non critique.
Fais des choix raisonnables, explicites et réversibles. En revanche,
demande une autorisation avant toute dépense, suppression de données,
publication, création de compte ou action irréversible.

## Phase 2 --- Fondations

Développe les fondations nécessaires : - structure du projet ; -
configuration ; - base de données et migrations ; - API ; -
authentification si le périmètre le nécessite ; - stockage ; - queue ; -
logs ; - tests ; - environnement Docker local.

## Phase 3 --- Vertical slice

Implémente un workflow complet de l'interface au fichier final : -
création d'un projet ; - soumission d'un job ; - traitement par worker
; - stockage ; - suivi ; - visualisation ; - téléchargement.

C'est le critère central du MVP. Une interface seule ou une API seule ne
constitue pas un MVP terminé.

## Phase 4 --- Durcissement

-   tests unitaires et intégration ;
-   tests des erreurs et retries ;
-   vérifications de sécurité ;
-   contrôle des permissions ;
-   limites de ressources ;
-   documentation ;
-   CI ;
-   vérification des licences et dépendances.

## Phase 5 --- Intégration Orqea

Uniquement après stabilisation du contrat Forge : - authentification API
; - réception des demandes ; - rattachement aux identifiants externes
; - webhooks signés ; - retour des assets ; - tests d'intégration ; -
documentation de configuration.

------------------------------------------------------------------------

# 15. Utilisation de Claude Code

Tu es autorisé à : - lire et analyser les fichiers du dépôt ; - créer et
modifier le code ; - installer les dépendances nécessaires si
l'environnement et les autorisations le permettent ; - exécuter les
tests, linters et outils de vérification ; - corriger les problèmes
découverts ; - améliorer la documentation ; - proposer des commits, sans
les pousser à distance sans autorisation.

Tu ne dois pas : - inventer des résultats de tests ; - déclarer une
fonctionnalité terminée si elle ne fonctionne pas ; - remplacer une
implémentation réelle par une maquette sans le dire ; - masquer une
erreur ; - exposer des secrets ; - engager des dépenses ; - déployer en
production ; - modifier un dépôt externe ; - pousser du code ou publier
une release sans autorisation explicite.

Si une dépendance, un modèle ou un service est inaccessible, explique le
blocage et continue sur les parties indépendantes.

------------------------------------------------------------------------

# 16. Critères d'acceptation du MVP

Le MVP est considéré comme fonctionnel uniquement si :

-   [ ] le projet démarre avec une procédure documentée ;
-   [ ] les variables obligatoires sont validées au démarrage ;
-   [ ] un utilisateur peut créer un projet ;
-   [ ] un utilisateur peut soumettre une génération ;
-   [ ] le job est traité de manière asynchrone ;
-   [ ] les états du job sont persistés ;
-   [ ] les erreurs et retries sont gérés ;
-   [ ] un résultat réel est stocké ;
-   [ ] l'utilisateur peut prévisualiser et télécharger le résultat ;
-   [ ] les accès aux projets et assets sont contrôlés ;
-   [ ] les tests automatisés passent ;
-   [ ] lint et typecheck passent ;
-   [ ] la documentation correspond à l'implémentation réelle ;
-   [ ] aucune clé ou donnée sensible n'est exposée.

Si le modèle réel ne peut pas tourner dans l'environnement courant,
indique précisément ce qui est validé et ce qui reste à faire pour
obtenir une génération réelle. Le mode de démonstration doit être
explicitement séparé du mode réel.

------------------------------------------------------------------------

# 17. Première action attendue

Commence maintenant par la **Phase 0 --- Audit**.

Ne génère pas immédiatement une grande quantité de code. Inspecte
d'abord le dépôt, puis présente :

1.  l'état réel du dépôt ;
2.  la stack et les conventions détectées ;
3.  les contraintes techniques ;
4.  les risques majeurs ;
5.  le workflow MVP recommandé et pourquoi ;
6.  l'architecture proposée ;
7.  un plan de développement découpé en tâches vérifiables.

Ensuite, commence la mise en œuvre des fondations sans attendre une
validation pour chaque choix mineur. Arrête-toi uniquement lorsqu'une
décision nécessite réellement une autorisation, qu'un accès
indispensable manque ou qu'un risque important ne peut pas être résolu
seul.

**Objectif final : livrer un Forge fonctionnel, testable, documenté,
sécurisé et extensible --- pas simplement un prototype visuel.**
