Suggestion de tags Stack Overflow à partir du titre d'une question (TP Poc to Prod, Emile Zanna).

On garde les 40 tags les plus fréquents du dataset (les tags rares n'ont pas assez d'exemples pour être appris), avec un split 80/20. Deux modèles sont entraînés : un TF-IDF + régression logistique (ML) et un DistilBERT fine-tuné (DL). Un tag est prédit si sa probabilité dépasse 0.3.

Résultats sur le jeu de test : ML F1 micro 0.52 et precision@1 0.57 ; BERT F1 micro 0.59 et precision@1 0.65.

Utilisation : `python train_ml_Emile_Zanna.py`, `python train_bert_Emile_Zanna.py`, puis `python predict.py "votre titre de question"`. Les poids de BERT (model_bert_Emile_Zanna.pt, environ 260 Mo) ne sont pas sur GitHub, ils sont recréés par le script d'entraînement (quelques minutes sur GPU).


## Reproductibilité et checkpoints (BERT)

- Environnement : `pip install -r requirements.txt` (versions figées).
- Graines fixées (`SEED=42`), et ordre des exemples dépendant uniquement du numéro d'epoch : même résultat d'un ordinateur à l'autre (à quelques écarts GPU/CPU près).
- Le choix de l'epoch se fait sur un jeu de validation (10 % du train) avec early stopping (patience 3), jamais sur le test. Le modèle final est toujours celui du **meilleur epoch**, pas du dernier.
- Checkpoints dans `checkpoints_bert/` : `last.pt` (modèle + optimiseur, pour reprendre après un arrêt) et `best.pt` (meilleur epoch). Relancer `python train_bert_Emile_Zanna.py` reprend automatiquement ; `--fresh` repart de zéro ; `--epochs N` change le maximum. Vérifié : 2 epochs + reprise donne exactement les mêmes résultats que 3 epochs d'un coup.

## API (FastAPI)

```
uvicorn api:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

- `GET /health` : état et modèles chargés
- `POST /predict` : `{"title": "...", "model": "bert" | "ml"}` -> tags suggérés pour une question
- `POST /predict/batch` : `{"titles": ["...", "..."], "model": "bert"}` -> une prédiction par titre (max 64)


## Interface Streamlit

```
uvicorn api:app --port 8000
streamlit run app.py
```

Choix du modèle (BERT, ML ou comparaison des deux), seuil de probabilité, nombre max de tags, mode une question ou lot (texte ou CSV avec colonne `title`). L'URL de l'API se règle dans la barre latérale ou par `API_URL`. L'API accepte aussi `threshold` et `max_tags` dans le corps des requêtes POST.

## Docker

```
docker build -t tag-api .
docker run -p 8000:8000 tag-api
docker build -f Dockerfile.streamlit -t tag-app .
docker run -p 8501:8501 -e API_URL=http://host.docker.internal:8000 tag-app
```

Les poids BERT (255 Mo) ne sont pas dans git. Sans eux, l'API ne sert que le modèle ML. Pour activer BERT : publier `model_bert_Emile_Zanna.pt` dans une GitHub Release et passer son lien dans `BERT_WEIGHTS_URL` (téléchargé au démarrage), ou monter le fichier dans le conteneur.

## Déploiement sur Render

1. Pousser le dépôt sur GitHub.
2. Render > New > Blueprint > choisir ce dépôt : `render.yaml` crée `tag-api` et `tag-app`.
3. Le lien public de l'interface est celui du service `tag-app`.
4. Le plan gratuit a 512 Mo de RAM et se met en veille : le modèle ML passe, DistilBERT + torch demande en général un plan payant.


## Nouveau jeu de données : déposer, entraîner, mettre en production

Dans Streamlit, onglet « Nouvelles données » (tout passe par l'API, routes `/admin/...`) :

1. **Déposer** un CSV (`post_id`, `title`, `tag_name`). Il est validé (colonnes, taille, au moins 100 questions et 2 tags exploitables) puis sauvegardé dans `store/datasets/`.
2. **Entraîner** : un modèle TF-IDF + régression logistique est entraîné dans un thread de l'API. Il est enregistré comme **nouvelle version** (`store/models/<id>/`) avec ses métriques (F1, précision du 1er tag, version de scikit-learn). La production ne change pas.
3. **Mettre en production** : on choisit une version et l'API la charge à chaud, sans redémarrage. Choisir `baseline` revient au modèle livré avec le dépôt (retour arrière). La version active est mémorisée dans `store/current.json` et rechargée au redémarrage.

Les routes d'administration sont protégées par un jeton : sans `ADMIN_TOKEN` côté serveur, elles sont refusées (403). Pour tester en local :

```
$env:ADMIN_TOKEN = "demo"
uvicorn api:app --port 8000
streamlit run app.py     # saisir le jeton dans l'onglet « Nouvelles données »
```

`STORE_DIR` change le dossier de stockage (par défaut `store/`, ignoré par git).

## Tests et workflow CI

`pytest` (dossier `tests/`) vérifie les routes, la validation des CSV, le jeton, le flux complet dépôt → entraînement → production → retour arrière, et la reprise après redémarrage, avec un jeu de données synthétique (ni GPU, ni poids BERT).

Le workflow `.github/workflows/ci.yml` s'exécute à chaque push sur `main` et chaque pull request : installation des dépendances figées, `pytest`, puis construction des deux images Docker. Un push qui casse les tests ou un Dockerfile est donc repéré avant le déploiement Render.

## Problèmes et limites

- **Disque éphémère sur Render (plan gratuit).** Les jeux de données et les modèles entraînés sont écrits dans le conteneur : ils disparaissent à chaque redéploiement ou redémarrage, et l'API retombe alors sur le modèle livré (`baseline`). Pour les garder : disque persistant (payant), stockage objet (S3) ou Hugging Face Hub.
- **Sécurité.** Une page publique qui permet d'envoyer des données et de changer le modèle est une porte d'entrée : accès protégé par jeton (refusé si absent), fichiers limités à 20 Mo, identifiants contrôlés (pas de chemin arbitraire) et on n'accepte que des CSV, jamais de fichiers modèle (`joblib` exécute du code à la lecture). Limites : un seul jeton partagé, pas de comptes, pas de limitation de débit. Le jeton ne doit jamais être mis sur `tag-app`, dont la page est publique.
- **Confidentialité.** Les titres déposés sont stockés tels quels, sans anonymisation ni suppression. Avec des données réelles, il faudrait une durée de conservation et un moyen de les effacer.
- **BERT non réentraînable depuis l'interface.** Il demande un GPU, des minutes de calcul, ~255 Mo de poids et de la mémoire que le plan gratuit n'a pas. Seul le modèle ML est réentraîné en ligne ; BERT passe par `train_bert_Emile_Zanna.py` (graines, validation, checkpoints).
- **Scores non comparables.** Deux jeux de données différents donnent deux jeux de test différents : un F1 plus bas ne veut pas dire un modèle moins bon. La mise en production est donc manuelle. Mieux : un jeu de test de référence fixe pour comparer toutes les versions.
- **Petits jeux de données.** Peu de questions = peu de tags appris et un modèle moins bon (essai avec 2 500 questions : F1 0,45 contre 0,52 pour le modèle livré).
- **Entraînement dans le processus de l'API.** Il ralentit les prédictions pendant quelques dizaines de secondes. Avec plusieurs workers `uvicorn`, chaque worker a sa propre copie du modèle en mémoire et l'activation ne se propagerait pas aux autres. Mieux : une file de tâches (Celery, RQ) et un service d'entraînement séparé.
- **Reproductibilité.** Un modèle `joblib` ne se relit correctement qu'avec la même version de scikit-learn : elle est figée dans `requirements*.txt` et enregistrée avec chaque version du modèle.
- **Veille du plan gratuit.** Après un moment d'inactivité, la première requête met environ une minute (l'interface l'indique).


## Récupérer de nouvelles questions (API Stack Exchange)

Dans l'onglet « Nouvelles données », le bouton **Récupérer et réentraîner** (route `POST /admin/fetch`) enchaîne :

1. **Récupération** des `N` dernières questions de Stack Overflow par l'API officielle (`api.stackexchange.com`, titres et tags). Les récupérations suivantes reprennent juste après la dernière question déjà vue (`store/fetch_state.json`), sans trou.
2. **Fusion** avec tout ce qu'on a déjà : les données d'origine (`stackoverflow_posts.csv`) plus toutes les récupérations précédentes (`store/fetched.csv`), sans doublons. Le résultat est enregistré comme un nouveau jeu de données.
3. **Réentraînement complet** du modèle ML sur l'ensemble, repartant de zéro (et non en l'ajustant : le vocabulaire TF-IDF et la liste des tags changent avec les données). Une nouvelle version apparaît avec ses scores ; elle n'est pas mise en production automatiquement.

Limites de l'API : 300 requêtes par jour sans clé, 100 questions par requête, donc 1 000 questions maximum par récupération (10 requêtes). Une clé gratuite (variable `STACKEXCHANGE_KEY`, créée sur stackapps.com) passe le quota à 10 000 requêtes par jour. L'API demande parfois d'attendre (`backoff`) : le client le respecte.

Les questions de Stack Overflow sont sous licence CC BY-SA 4.0 : en cas de republication, il faut citer Stack Overflow et la licence.

À savoir : les données d'origine datent de 2009-2010, les questions récupérées sont d'aujourd'hui (autres technologies, autres tags populaires). Les ajouter déplace le modèle vers les sujets actuels, mais avec 100 à 1 000 nouvelles questions face à plus de 4 600 anciennes, l'effet reste modeste. Comme pour le dépôt de fichier, tout est perdu sur Render à chaque redémarrage (disque éphémère), sauf les données d'origine, livrées dans l'image.
