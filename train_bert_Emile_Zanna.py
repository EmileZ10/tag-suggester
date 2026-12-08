import argparse
import os
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_with_val

NAME = "distilbert-base-uncased"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
MAX_EPOCHS = 15
PATIENCE = 3  # on s'arrete apres 3 epochs sans amelioration du F1 de validation
THRESHOLD = 0.3
CKPT_DIR = "checkpoints_bert"
LAST = f"{CKPT_DIR}/last.pt"  # modele + optimiseur : sert a REPRENDRE l'entrainement
BEST = f"{CKPT_DIR}/best.pt"  # meilleur epoch selon la validation : sert a REVENIR au bon epoch
FINAL = "model_bert_Emile_Zanna.pt"

parser = argparse.ArgumentParser()
parser.add_argument("--fresh", action="store_true", help="ignore les checkpoints et repart de zero")
parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
args = parser.parse_args()

os.makedirs(CKPT_DIR, exist_ok=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    # on ecrit dans un fichier temporaire : un crash en plein save ne corrompt pas le checkpoint
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


X_train, X_val, X_test, Y_train, Y_val, Y_test, tags = load_with_val()

seed_everything(SEED)
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    NAME, num_labels=len(tags), problem_type="multi_label_classification"
).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
Yt = torch.tensor(Y_train, dtype=torch.float)


def encode(texts):
    return tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt").to(DEVICE)


def predict_probs(texts):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            out.append(torch.sigmoid(model(**encode(texts[i : i + 64])).logits).cpu().numpy())
    return np.vstack(out)


# ---- reprise eventuelle depuis le dernier checkpoint ----
start_epoch, best_f1, best_epoch, bad = 0, -1.0, 0, 0
if os.path.exists(LAST) and not args.fresh:
    ck = torch.load(LAST, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    start_epoch, best_f1, best_epoch, bad = ck["epoch"], ck["best_f1"], ck["best_epoch"], ck["bad"]
    print(f"Reprise apres l'epoch {start_epoch} (meilleur: epoch {best_epoch}, F1 val {best_f1:.4f})")

for epoch in range(start_epoch, args.epochs):
    if bad >= PATIENCE:
        print(f"Early stopping deja atteint (meilleur epoch: {best_epoch})")
        break
    # graine et ordre des exemples ne dependent que du numero d'epoch :
    # reprendre apres un arret donne exactement le meme resultat que ne jamais s'arreter
    seed_everything(SEED + epoch)
    model.train()
    perm = np.random.RandomState(SEED + epoch).permutation(len(X_train))
    for i in range(0, len(perm), 32):
        idx = perm[i : i + 32]
        out = model(**encode([X_train[j] for j in idx]), labels=Yt[idx].to(DEVICE))
        out.loss.backward()
        opt.step()
        opt.zero_grad()

    val_f1 = f1_score(Y_val, predict_probs(X_val) > THRESHOLD, average="micro")
    improved = val_f1 > best_f1
    if improved:
        best_f1, best_epoch, bad = val_f1, epoch + 1, 0
        atomic_save({"state_dict": model.state_dict(), "epoch": best_epoch, "val_f1": best_f1}, BEST)
    else:
        bad += 1
    atomic_save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch + 1,
         "best_f1": best_f1, "best_epoch": best_epoch, "bad": bad},
        LAST,
    )
    print(f"epoch {epoch + 1} loss {out.loss.item():.4f} val F1 {val_f1:.4f}" + (" *meilleur*" if improved else ""))

# ---- le modele final est TOUJOURS celui du meilleur epoch, pas du dernier ----
best = torch.load(BEST, map_location=DEVICE, weights_only=True)
model.load_state_dict(best["state_dict"])
print(f"Meilleur epoch: {best['epoch']} (F1 val {best['val_f1']:.4f})")

probs = predict_probs(X_test)
print("F1 micro:", f1_score(Y_test, probs > THRESHOLD, average="micro"))
print("Precision@1:", Y_test[range(len(Y_test)), probs.argmax(1)].mean())

torch.save({"state_dict": model.state_dict(), "tags": list(tags), "best_epoch": best["epoch"]}, FINAL)
