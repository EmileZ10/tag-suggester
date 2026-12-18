# Serveur de modèles : API + Streamlit génériques, testés, sur trois environnements

Projet « Poc to Prod » (Emile Zanna). Le POC suggère les tags Stack Overflow d'une question à partir de son titre ; le système est devenu
**générique** : l'API sert tous les modèles déposés dans `models/`, décrits par un `metadata.json`, et le Streamlit construit son formulaire à partir de ce
que renvoie l'API. Ajouter un modèle ou réentraîner sur un nouveau dataset ne demande aucun changement de code.

```
data/*.csv + configs/*.yaml ──train.py──▶ models/<nom>/{model.*, metadata.json} ──▶ API FastAPI ──▶ Streamlit
                                  └── evaluate.py (porte qualité)                   (seule source de vérité)
```

| Dossier / fichier | Rôle |
|---|---|
| `api.py`, `metadata.py`, `predictors.py`, `registry.py` | API générique : routes, schéma de `metadata.json` + validation, un prédicteur par (task, framework), chargement/rechargement des modèles |
| `app.py`, `form_spec.py` | Streamlit générique : formulaire généré depuis `input_schema` (`form_spec.py` est testable sans interface) |
| `train.py`, `configs/` | Entraînement piloté par config (colonne cible, entrées, tâche, modèle, seuil de qualité) |
| `evaluate.py` | Porte qualité avant déploiement (code de sortie ≠ 0 si le nouveau modèle est moins bon) |
| `export_onnx.py` | Convertit le DistilBERT fine-tuné en ONNX int8 (modèle léger) |
| `fetch_stackexchange.py`, `stackexchange.py` | Crée un dataset à partir de l'API Stack Exchange |
| `models/` | Un sous-dossier par modèle (`tags_ml`, `tags_distilbert`) |
| `tests/unit`, `tests/integration`, `tests/system`, `tests/acceptance` | Tests white / grey / black box et OAT |
| `docker-compose.yml`, `Dockerfile`, `Dockerfile.streamlit`, `render.yaml` | Dev local et déploiement |
| `.github/workflows/` | CI/CD (`ci`, `preprod`, `retrain`, `promote`) |
| `docs/workflow.md`, `docs/acceptance_tests.md` | Diagramme, choix de conception, OAT/UAT |
| `train_*_Emile_Zanna.py`, `predict.py`, `data.py` | Scripts du POC d'origine (conservés ; BERT : graines, validation, checkpoints) |

## Lancer en local

**Avec Docker (environnement dev)**

```powershell
docker compose up --build        # API http://localhost:8000/docs   Streamlit http://localhost:8501
```

**Sans Docker**

```powershell
pip install -r requirements-api.txt -r requirements-streamlit.txt
$env:ADMIN_TOKEN = "dev-token"; $env:DEFAULT_MODEL = "tags_distilbert"
uvicorn api:app --port 8000                       # un terminal
$env:API_URL = "http://127.0.0.1:8000"; streamlit run app.py     # un autre
```

Variables d'environnement de l'**API** : `MODELS_DIR` (défaut `models`), `DEFAULT_MODEL` (modèle présélectionné), `APP_ENV` (`dev|preprod|prod`, affiché
dans le Streamlit), `ADMIN_TOKEN` (protège `POST /reload` ; absent = route désactivée). Du **Streamlit** : `API_URL` (obligatoire, rien n'est codé en dur).

### Routes de l'API

| Route | Rôle |
|---|---|
| `GET /health` | environnement, commit déployé, modèles chargés ou en échec, mémoire |
| `GET /models` | liste des modèles (nom, version, tâche, framework, métriques) et modèle par défaut |
| `GET /models/{name}` | fiche complète : `input_schema`, `parameters`, `labels`, `metrics`, `trained_on` |
| `POST /models/{name}/predict` | `{"inputs": {...}, "params": {"threshold": 0.3, "top_k": 3}}` → labels et scores |
| `POST /models/{name}/predict/batch` | idem avec `"inputs": [{...}, ...]` (64 max) |
| `POST /reload` | header `X-Admin-Token` : rescanne `models/` sans redémarrer |

Entrée invalide → **422** avec la liste des problèmes ; modèle inconnu → 404 ; jamais de 500 sur une entrée utilisateur.

## Ajouter un modèle (3 étapes, sans modifier le code)

1. **Déposer** `models/<nom>/model.<joblib|onnx>` et `models/<nom>/metadata.json` (copier celui d'un modèle existant). Les champs :

   | Champ | Contenu |
   |---|---|
   | `name`, `version` | `name` = nom du dossier (minuscules, chiffres, `-`, `_`) |
   | `task` | `text_classification` \| `tabular` \| `image_classification` |
   | `framework` | `sklearn` (fichier `model.joblib`) ou `onnx` (`model.onnx`) ; avec `model_file` si le nom diffère |
   | `input_schema` | `{"fields": [{"name", "type": text\|number\|integer\|category\|image, "label", "help", "values", "min", "max", "default", "required"}]}` |
   | `parameters` | réglages de la prédiction (`name`, `type`, `min`, `max`, `default`, `step`) : `threshold`, `top_k` |
   | `labels`, `multilabel` | classes dans l'ordre des sorties du modèle ; `multilabel: true` = plusieurs labels possibles par entrée |
   | `metrics`, `trained_on` | `accuracy`, `f1_micro`… ; `{"dataset", "date", "rows"}` |
   | `runtime` | réglages propres au prédicteur (`max_length`, `activation`, `size`, `mean`/`std` pour les images…) |
   | `quality_gate` | `{"metric", "min", "max_drop"}` utilisé par `evaluate.py` et les OAT |

2. **Publier** : `git push` (Render redéploie), ou en local `curl -X POST http://localhost:8000/reload -H "X-Admin-Token: dev-token"`
   (avec `docker compose`, `./models` est monté dans le conteneur : pas de rebuild).
3. **Ouvrir le Streamlit** : le modèle est dans la liste déroulante, avec son formulaire, ses réglages et ses métriques.

`GET /health` liste sous `models_failed` un dossier invalide (avec la raison) sans empêcher les autres modèles de servir.
Le prédicteur est choisi par `task` + `framework` (`predictors.py`) ; seul un **nouveau type** de modèle demande d'ajouter une classe.

## Réentraîner sur un nouveau dataset

1. Poser le CSV dans `data/` et écrire sa config (copier `configs/stackoverflow_posts.yaml`) : colonnes d'entrée, colonne cible, tâche, modèle,
   seuil de qualité. Convention : `data/<nom>.csv` ↔ `configs/<nom>.yaml`.
2. En local :

   ```powershell
   python train.py --dataset data/mon_dataset.csv --config configs/mon_dataset.yaml
   python evaluate.py --candidate models/<nom> --config configs/mon_dataset.yaml --baseline <metadata.json du modèle en prod>
   ```

3. Ou **automatiquement** : pousser le CSV (et sa config) sur la branche `preprod`, ou lancer *Actions > Retrain* en indiquant le dataset. La CI entraîne,
   applique la porte qualité, committe le modèle sur `preprod` si elle passe, et le déploiement suit.

`train.py` gère `text_classification` (TF-IDF + régression logistique, mono ou multi-label, format « une ligne par label » grâce à `group_by`) et `tabular`
(random forest ou régression logistique). Les valeurs possibles des listes, les bornes numériques et les labels sont déduits des données.
Données Stack Overflow récentes : `python fetch_stackexchange.py --count 500 --base data/stackoverflow_posts.csv --out data/stackoverflow_plus.csv`.

## Modèle BERT léger

| | PyTorch (avant) | ONNX int8 (`tags_distilbert`) |
|---|---|---|
| Taille du modèle | 268 Mo | **67 Mo** |
| RAM de l'API (conteneur, Linux) | ~475 Mo (torch + transformers) | **~200 Mo** (205 Mo après 50 requêtes) ; 287 Mo avec les deux modèles |
| Latence d'une prédiction | n.m. | ~8 ms (1 thread, CPU local) ; p95 ~48 ms HTTP compris, en conteneur |
| F1 micro (jeu de test) | 0,59 | 0,5895 (precision@1 0,646) |
| Dépendances d'exécution | torch, transformers | onnxruntime, tokenizers |

`python export_onnx.py` (nécessite `requirements-train.txt`) refait l'export depuis `model_bert_Emile_Zanna.pt` et mesure le modèle ONNX avec le
même prédicteur que l'API. Les mesures sont aussi dans `models/tags_distilbert/metadata.json` (`runtime`). Le fichier `.onnx` (67 Mo) est versionné dans git :
c'est ce qui permet « déposer un modèle = le committer ».

## Bonus : modèle de vision

`python export_cv_onnx.py` (torch + torchvision) exporte MobileNetV2 pré-entraîné ImageNet dans `models/cv_mobilenetv2/` (14 Mo, `task: image_classification`).
Il apparaît dans le Streamlit avec un champ d'upload d'image, **sans modifier `api.py` ni `app.py`** (le prédicteur image/onnx existait déjà). Sa métrique
(`imagenet_top1_published` = 0,718) est le chiffre publié par torchvision, pas une mesure faite ici.

## Tests

```powershell
pip install -r requirements-dev.txt
pytest                      # unit (white box) + integration (grey box) ; les tests system sont ignorés sans BASE_URL
ruff check .                # lint
docker compose up -d --wait
$env:BASE_URL = "http://localhost:8000"; $env:APP_URL = "http://localhost:8501"; pytest tests/system     # black box sur l'API lancée
python tests/acceptance/oat.py http://localhost:8000                                                      # OAT
```

Chaque fichier de test indique en commentaire s'il est white, grey ou black box. Les tests d'intégration utilisent de vrais petits modèles entraînés par
`train.py` au moment du test. Détail des OAT et de l'UAT humain : [docs/acceptance_tests.md](docs/acceptance_tests.md).

## Environnements et CI/CD

| Environnement | Branche | Où | Déploiement |
|---|---|---|---|
| dev | `dev` | local (`docker compose`) | `ci.yml` : ruff, tests unitaires puis d'intégration à chaque push/PR |
| preprod | `preprod` | Render (`tagsuggest-api-preprod`, `tagsuggest-app-preprod`) | `preprod.yml` : tests, build Docker, tests système, déploiement auto Render, smoke tests + OAT sur l'URL |
| prod | `main` | Render (`tagsuggest-api-prod`, `tagsuggest-app-prod`) | `promote.yml` : **approbation humaine** (Environment `production`) puis merge, déploiement et smoke test |

URLs (à confirmer après la création du Blueprint, voir `render.yaml`) :

| | API | Streamlit |
|---|---|---|
| preprod | `https://tagsuggest-api-preprod.onrender.com` | `https://tagsuggest-app-preprod.onrender.com` |
| prod | `https://tagsuggest-api-prod.onrender.com` | `https://tagsuggest-app-prod.onrender.com` |

Le premier appel après une période d'inactivité prend ~50 s (veille de l'offre gratuite).
`retrain.yml` : nouveau dataset → `train.py` → `evaluate.py` → commit du modèle sur `preprod` si la porte est passée. Schéma complet, tableau
« automatique ou humain » et choix de conception : [docs/workflow.md](docs/workflow.md).

### À faire une fois à la main

1. **Branches** : créer `dev` et `preprod` à partir de `main` (`git branch dev; git branch preprod; git push -u origin dev preprod`).
2. **Render** : New > Blueprint > ce dépôt (branche `main`) → 4 services. Saisir `ADMIN_TOKEN` sur les deux API. Si une URL a un suffixe, corriger `API_URL` du Streamlit correspondant.
   Supprimer les anciens services `tag-api` / `tag-app`.
3. **GitHub > Settings > Secrets and variables > Actions > Variables** : `PREPROD_API_URL`, `PREPROD_APP_URL`, `PROD_API_URL`, `PROD_APP_URL`.
4. **GitHub > Settings > Environments** : créer `production` et y ajouter un *Required reviewer*.
5. Si `main` est protégée, autoriser le workflow *Promote to prod* à y pousser.

## Reproductibilité du POC (BERT)

Graines fixées (`SEED=42`), choix de l'epoch sur un jeu de validation (jamais sur le test) avec early stopping, checkpoints `checkpoints_bert/last.pt` (reprise) et
`best.pt` (meilleur epoch) : relancer `python train_bert_Emile_Zanna.py` reprend automatiquement, `--fresh` repart de zéro. Vérifié : 2 epochs + reprise = 3 epochs d'un coup.
