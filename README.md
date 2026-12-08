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
