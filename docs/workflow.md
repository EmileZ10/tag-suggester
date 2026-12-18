# Workflow complet et choix de conception

## Diagramme

Bleu = étape **automatique** (GitHub Actions / Render). Orange = étape **humaine**.

```mermaid
flowchart TD
    classDef auto fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef human fill:#ffedd5,stroke:#c2410c,color:#0f172a,stroke-width:2px
    classDef stop fill:#fee2e2,stroke:#b91c1c,color:#0f172a

    DS["Nouveau dataset CSV<br/>(déposé dans data/ + configs/nom.yaml)"]:::human
    DEVCODE["Développement local<br/>docker compose up"]:::human
    DEVCI["Push / PR sur dev<br/>ruff + tests unitaires + intégration"]:::auto
    PR["Revue et merge vers preprod"]:::human

    TRAIN["train.py → candidate/<br/>(modèle + metadata.json avec métriques)"]:::auto
    GATE{"evaluate.py<br/>porte qualité"}:::auto
    REFUSE["Échec : rien n'est déployé<br/>(résumé du job)"]:::stop
    COMMIT["Commit du modèle sur preprod"]:::auto

    PRECI["Build Docker + tests système<br/>(docker compose) + OAT"]:::auto
    PREDEP["Déploiement Render preprod<br/>(auto-deploy sur push)"]:::auto
    PREOAT["Attente du commit déployé<br/>smoke tests + OAT sur preprod"]:::auto
    UAT["UAT humain sur le Streamlit preprod<br/>(docs/acceptance_tests.md)"]:::human
    PROMOTE["Lancer « Promote to prod »"]:::human
    APPROVE["Approbation du reviewer<br/>(Environment GitHub production)"]:::human
    MERGE["Merge preprod → main (avance rapide)"]:::auto
    PRODDEP["Déploiement Render prod<br/>(auto-deploy sur push)"]:::auto
    SMOKE["Smoke test + OAT allégés sur prod"]:::auto

    DS --> TRAIN --> GATE
    GATE -- "moins bon / sous le seuil" --> REFUSE
    GATE -- "OK" --> COMMIT --> PRECI
    DEVCODE --> DEVCI --> PR --> PRECI
    PRECI --> PREDEP --> PREOAT --> UAT --> PROMOTE --> APPROVE --> MERGE --> PRODDEP --> SMOKE
```

## Tâche / Automatisé ou Humain / Pourquoi

| Tâche | Automatisé ou Humain | Pourquoi |
|-------|----------------------|----------|
| Fournir le dataset et écrire sa config YAML | **Humain** | Seul un humain sait quelle colonne prédire et quelles colonnes servent d'entrée. |
| Lint, tests unitaires et d'intégration | **Automatisé** | Rapide, déterministe, doit tourner à chaque push. |
| Entraînement (`train.py`) | **Automatisé** | Reproductible (graines fixées, config versionnée) ; refaire à la main est source d'erreurs. |
| Porte qualité (`evaluate.py`) | **Automatisé** | Règle chiffrée et objective (seuil + baisse tolérée) ; un humain ne doit pas décider « à l'œil » sur un score. |
| Commit du modèle sur `preprod` | **Automatisé** | C'est ce commit qui déclenche le déploiement : pas d'étape de copie manuelle. |
| Revue / merge d'une PR vers `preprod` | **Humain** | Relecture du code par un second regard. |
| Build Docker + tests système | **Automatisé** | Vérifie que l'image démarre et répond comme en production, avant de déployer. |
| Déploiement Render preprod et prod | **Automatisé** | `autoDeploy` : un push sur la branche suffit, pas de clic. |
| Smoke tests et OAT | **Automatisé** | Mesures objectives : latence, RAM, démarrage, erreurs propres. |
| UAT (le modèle prédit-il bien ? le formulaire est-il clair ?) | **Humain** | Juger « c'est cohérent » et « c'est compréhensible » demande du jugement et de la connaissance métier. |
| Décision GO / NO GO et approbation `production` | **Humain** | Responsabilité de la mise en production : une personne valide, GitHub garde la trace. |
| Merge preprod → main et déploiement prod | **Automatisé** | Une fois approuvé, aucune raison de recopier à la main (et risque d'erreur). |
| Rollback | **Humain** déclenché, **automatisé** exécuté | On décide de revenir en arrière ; `git revert` + push fait le reste. |

## Mes choix

**FastAPI + Streamlit.** FastAPI valide les entrées avec des schémas, génère `/docs` et reste léger. Streamlit permet de bâtir un
formulaire en quelques lignes, sans front-end JavaScript. Les deux sont séparés : l'API est la **seule source de vérité**, le Streamlit
n'est qu'un client (il pourrait être remplacé par une autre interface sans toucher aux modèles).

**Un modèle léger (DistilBERT quantifié en ONNX).** Le DistilBERT entraîné en PyTorch pesait 268 Mo et l'API avec `torch` + `transformers`
consommait environ 475 Mo de RAM : trop pour les 512 Mo de Render gratuit. Exporté en ONNX et quantifié en int8, il pèse **67 Mo** (4× moins),
tourne avec `onnxruntime` et la bibliothèque `tokenizers` seules (plus de torch ni de transformers à l'exécution) : **~200 Mo de RAM**, ~8 ms par
prédiction (un seul thread, en local), avec un F1 micro de 0,59 sur le jeu de test (0,5895 ; la version PyTorch affichait 0,59).

**`metadata.json` plutôt qu'un model registry externe.** MLflow ou équivalent demande un serveur, une base de données et un stockage : trop lourd
pour ce besoin. Un fichier JSON à côté du modèle porte tout ce qu'il faut (schéma d'entrée, labels, métriques, dataset d'entraînement). Il est
versionné dans git avec le modèle : on voit dans une PR ce qui change, et revenir à un ancien modèle = revenir à un ancien commit. Limite : pas
d'interface de comparaison d'expériences, pas de stockage de gros artefacts (un fichier de 67 Mo reste acceptable pour git).

**Render Blueprint (`render.yaml`).** Toute l'infrastructure est décrite dans un fichier relu en PR : services, branches, variables, auto-deploy. Pas
de clic dans un dashboard à refaire. Dev reste en local (`docker compose`) : l'offre gratuite ne justifie pas six services, et un dev local redémarre
en quelques secondes au lieu de ~50 s.

**Comment le système s'adapte à un nouveau dataset.** `train.py` ne connaît aucun dataset : tout vient du `config.yaml` (colonne cible, colonnes
d'entrée, tâche, modèle, découpage, seuil de qualité). Les bornes, les valeurs possibles des listes et les labels sont **déduits des données** et écrits
dans `metadata.json`, que l'API et le Streamlit lisent pour construire formulaire et validation. Donc : nouveau CSV + nouvelle config → modèle entraîné,
évalué par `evaluate.py`, commité sur `preprod`, déployé, et apparaît tout seul dans le Streamlit. Aucun fichier Python à modifier. Testé avec un
dataset d'avis (une étiquette par ligne) et un dataset tabulaire (`tests/unit/test_train.py`).

**Ajouter un modèle sans toucher au code.** L'API scanne `models/` : un dossier avec `model.*` et `metadata.json` suffit (redéploiement ou
`POST /reload`). Le choix du prédicteur vient de `task` + `framework` (`predictors.py`). Le formulaire du Streamlit vient de `input_schema`. Un nouveau
**type** de modèle (ex. audio) demande une classe de prédicteur, ajoutée une fois pour toutes.

## Limites connues

- **Cold start Render.** L'offre gratuite endort un service après ~15 minutes sans requête : la première prend ~50 s (l'interface l'indique, les
  tests acceptent jusqu'à 120 s, 900 s juste après un déploiement qui reconstruit l'image).
- **RAM (512 Mo).** Tient avec ONNX (~200 à 290 Mo selon les modèles chargés) mais un modèle PyTorch complet ne tiendrait pas. Chaque modèle ajouté
  consomme de la mémoire : surveiller `/health.memory_mb` (OAT O4).
- **Offre gratuite.** Pas de réseau privé entre services (le Streamlit appelle l'API par son URL publique) ; heures de calcul mensuelles limitées ;
  disque éphémère. Ici cela ne gêne pas : l'API ne stocke rien à l'exécution, les modèles viennent de l'image.
- **`API_URL` dans `render.yaml`.** Déduite du nom du service (`https://<nom>.onrender.com`). Si Render ajoute un suffixe parce que le nom est pris,
  la corriger une fois.
- **BERT n'est pas réentraîné par la CI.** Un fine-tuning dure trop longtemps (et sans GPU) pour un runner GitHub. La CI réentraîne les modèles sklearn ;
  DistilBERT se fabrique à part (`train_bert_Emile_Zanna.py` puis `export_onnx.py`) et se dépose dans `models/` comme les autres.
- **Comparaison des scores.** `evaluate.py` compare deux scores mesurés sur des jeux de test différents quand le dataset change : c'est un garde-fou, pas
  une preuve. D'où l'UAT humain avant la prod.
- **Sécurité.** `POST /reload` est protégé par un jeton unique (`ADMIN_TOKEN`), sans comptes ni limitation de débit. Les fichiers `joblib` exécutent du
  code à la lecture : ne déposer dans `models/` que des modèles de confiance (le dossier est modifié uniquement par commit relu).
- **Déclenchement des workflows.** Un push fait avec le `GITHUB_TOKEN` (le commit du modèle) ne déclenche pas d'autre workflow : `retrain.yml` relance
  explicitement `preprod.yml`. Le push de `promote.yml` sur `main` échoue si une règle de protection de branche l'interdit au bot : l'autoriser pour le
  workflow, ou utiliser un jeton dédié.
