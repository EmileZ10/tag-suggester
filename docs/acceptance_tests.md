# Tests d'acceptation (OAT et UAT)

Rappel des niveaux de tests : unitaires (white box), intégration (grey box), système (black box) sont dans `tests/`
et lancés par la CI. Ici : **l'acceptation**, c'est-à-dire « est-ce que ça marche en vrai, et est-ce que c'est ce qu'on voulait ? ».

- **OAT** (Operational Acceptance Tests) : le service tient-il en exploitation ? Surtout **automatiques**.
- **UAT** (User Acceptance Tests) : le résultat est-il utile et compréhensible pour un utilisateur ? Surtout **humains**.

## OAT

Script : `python tests/acceptance/oat.py <URL de l'API>` (options : `--cold-start-s`, `--p95-ms`, `--requests`, `--max-ram-mb`, `--expect-commit`).
Code de sortie non nul si un test échoue. La CI le lance sur les conteneurs locaux, puis sur preprod après chaque déploiement.

| # | Test | Type | Comment / seuil par défaut |
|---|------|------|----------------------------|
| O1 | `/health` répond 200 rapidement après un déploiement | **Automatique** | `oat.py` interroge `/health` toutes les 3 s pendant `--cold-start-s` (120 s en local, 900 s en CI : build Render + réveil ~50 s). Avec `--expect-commit`, il attend que l'API annonce **le commit déployé** (sinon on testerait l'ancienne version). |
| O2 | Tous les modèles sont chargés, aucun en erreur | **Automatique** | `/health` : `status == ok`, `models_failed` vide |
| O3 | Latence de `/predict` | **Automatique** | p95 sur 30 requêtes par modèle < 1500 ms, aller-retour réseau compris (`--p95-ms`). Mesuré en local : ~40 ms ; sur Render gratuit, prévoir plus (CPU partagé, réseau). |
| O4 | RAM sous la limite de Render | **Automatique** | `/health.memory_mb` (RSS du processus, relu **après** les prédictions) < 400 Mo (`--max-ram-mb`) pour 512 Mo disponibles. Mesuré : 205 Mo (DistilBERT ONNX seul), 287 Mo (deux modèles). Ignoré hors Linux. |
| O5 | Une entrée invalide renvoie une erreur propre | **Automatique** | champ inconnu, champ manquant, mauvais type → **422** avec la liste des problèmes ; modèle inconnu → **404**. Jamais de 500. |
| O6 | Les métriques dépassent le seuil de la porte qualité | **Automatique** | pour chaque modèle : `metrics[quality_gate.metric] >= quality_gate.min` (lu dans `GET /models/{name}`) |
| O7 | `POST /reload` est protégé | **Automatique** | `tests/system/test_smoke.py` : 401/403 sans jeton |
| O8 | Rollback possible | **Humain** (testé une fois, puis procédure) | voir ci-dessous |
| O9 | Le service redémarre seul après un crash ou une mise en veille | **Humain** | dans Render, « Restart service » puis attendre que `/health` redevienne 200 (c'est aussi ce que mesure O1) |

### Procédure de rollback (O8)

Référence, valable partout : **annuler le commit fautif** puis pousser. L'auto-deploy redéploie la version précédente.

```
git checkout preprod          # ou main pour la prod
git revert <commit fautif>    # crée un commit qui annule l'autre ; l'historique reste lisible
git push
```

Alternative immédiate : dashboard Render > le service > *Events* / *Deploys* > redéployer un déploiement précédent.
(Render peut alors suspendre l'auto-deploy du service : le réactiver ensuite dans *Settings*.)

Vérification : `/health` renvoie l'ancien `commit` (`oat.py --expect-commit <ancien sha>`) et `GET /models` l'ancienne version du modèle.
Les modèles étant des fichiers versionnés dans git, **revenir à un ancien modèle = revenir à un ancien commit**.

## UAT

Réalisés sur le **Streamlit de preprod** (URL dans le README), par une personne, avant de lancer le workflow *Promote to prod*.
Cocher chaque ligne ; une case non cochée bloque la promotion.

### U1 – Avec le dataset du prof (obligatoire)

- [ ] Le CSV du prof est déposé dans `data/` sur la branche `preprod`, avec sa config `configs/<nom>.yaml` (ou workflow *Retrain* lancé à la main)
- [ ] Le workflow *Retrain* est vert : la porte qualité est passée (sinon : voir le résumé du job, ajuster la config ou les données)
- [ ] Le workflow *Preprod* est vert (tests système, déploiement, OAT)
- [ ] Dans le Streamlit de preprod, le **nouveau modèle apparaît dans la liste** avec la bonne version, la bonne date et le bon nom de dataset (« Métriques et données d'entraînement »)
- [ ] Il prédit correctement : saisir 5 exemples connus du dataset (ou fournis par le prof) et comparer au résultat attendu

| Entrée saisie | Résultat attendu | Résultat obtenu | OK ? |
|---------------|------------------|-----------------|------|
|               |                  |                 | ☐    |
|               |                  |                 | ☐    |
|               |                  |                 | ☐    |
|               |                  |                 | ☐    |
|               |                  |                 | ☐    |

### U2 – Compréhension

- [ ] Le formulaire se comprend sans explication (libellés, aides au survol des « ? »)
- [ ] Les labels affichés sont lisibles (pas de codes internes)
- [ ] Les réglages (seuil, nombre de résultats) ont un effet visible et cohérent
- [ ] Un message d'erreur clair apparaît si on envoie une entrée invalide (texte vide, champ manquant)
- [ ] L'environnement affiché en haut est bien **preprod**

### U3 – Exemples métier (exemple pour le modèle de tags Stack Overflow)

- [ ] « How to read a CSV file in Python? » → `python` en tête
- [ ] « jQuery ajax post returns undefined » → `jquery`, `javascript` ou `ajax`
- [ ] « Spring Boot bean not found » → `java`
- [ ] Une phrase absurde ne produit pas un score de 100 % (la confiance reste basse)

### U4 – Validation avant la promotion (obligatoire)

- [ ] Les cases ci-dessus sont cochées
- [ ] Le **commit testé** (affiché en haut du Streamlit, 7 premiers caractères) est celui qu'on va promouvoir
- [ ] Décision : **GO / NO GO** — nom, date :
- [ ] GO : lancer *Actions > Promote to prod* ; le reviewer de l'Environment `production` approuve (deuxième validation humaine, tracée par GitHub)
