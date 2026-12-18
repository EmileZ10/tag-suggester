"""Porte qualite : le nouveau modele est-il assez bon pour etre deploye ?

    python evaluate.py --candidate models/tags_ml --config configs/stackoverflow_tags.yaml \
                       --baseline <metadata.json du modele en prod | URL GET /models/<name> de l'API de prod>

Code de sortie : 0 = deploiement autorise, 1 = refuse (modele moins bon), 2 = erreur d'usage.
Regles (section `quality_gate` de la config) :
  - `metric` : la metrique comparee (ex. f1_micro)
  - `min`    : seuil absolu, le nouveau modele doit le depasser
  - `max_drop` : baisse tolerée par rapport au modele en prod
Sans modele en prod (premier deploiement), seule la regle `min` s'applique.

Limite connue : les deux scores viennent de jeux de test differents si le dataset a change ; la comparaison est
un garde-fou, pas une preuve. C'est pourquoi la promotion en prod reste validee par un humain (voir docs/).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml


def decide(candidate: dict[str, float], baseline: dict[str, float] | None, gate: dict[str, Any]) -> tuple[bool, list[str]]:
    """Renvoie (autorise, explications). Fonction pure : facile a tester."""
    metric = gate.get("metric")
    if not metric:
        return False, ["quality_gate.metric absent de la config"]
    if metric not in candidate:
        return False, [f"le modele candidat n'a pas la metrique '{metric}' (metriques : {', '.join(candidate) or 'aucune'})"]
    new = candidate[metric]
    reasons = [f"candidat : {metric} = {new:.4f}"]
    ok = True
    if "min" in gate:
        passes = new >= gate["min"]
        reasons.append(f"seuil minimum {gate['min']} : {'OK' if passes else 'ECHEC'}")
        ok &= passes
    if baseline is None:
        reasons.append("pas de modele en production : comparaison ignoree")
    elif metric not in baseline:
        reasons.append(f"le modele en production n'a pas la metrique '{metric}' : comparaison ignoree")
    else:
        old, tolerance = baseline[metric], float(gate.get("max_drop", 0.0))
        passes = new >= old - tolerance
        reasons.append(f"production : {metric} = {old:.4f}, baisse tolerée {tolerance} : {'OK' if passes else 'ECHEC (modele moins bon)'}")
        ok &= passes
    return ok, reasons


def load_metrics(source: str) -> dict[str, float] | None:
    """Metriques d'un metadata.json (chemin ou URL). None s'il n'existe pas (rien en production)."""
    try:
        if source.startswith(("http://", "https://")):
            with urllib.request.urlopen(source, timeout=60) as r:
                data = json.load(r)
        else:
            path = Path(source)
            if not path.exists() or path.stat().st_size == 0:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return data.get("metrics", {})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, type=Path, help="dossier du nouveau modele (models/<name>)")
    parser.add_argument("--config", required=True, type=Path, help="config contenant la section quality_gate")
    parser.add_argument("--baseline", help="metadata.json (ou URL de l'API) du modele en production")
    args = parser.parse_args()
    try:
        gate = (yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}).get("quality_gate", {})
        candidate = load_metrics(str(args.candidate / "metadata.json"))
        if candidate is None:
            raise FileNotFoundError(f"{args.candidate / 'metadata.json'} introuvable")
        baseline = load_metrics(args.baseline) if args.baseline else None
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    ok, reasons = decide(candidate, baseline, gate)
    print("\n".join(f"- {r}" for r in reasons))
    print("PORTE QUALITE : " + ("PASSEE" if ok else "REFUSEE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
