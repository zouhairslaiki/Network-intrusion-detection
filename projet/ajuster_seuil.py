"""Ajuster le seuil d'alerte du modèle binaire et le comparer sur des flux réservés."""
from zipfile import ZipFile
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from analyse import candidates, pipeline
from donnees import ARCHIVE, CLEAN, OUTPUT, SEED


def empreintes(features):
    # Même précision que les entrées numériques de XGBoost, zéros signés unifiés.
    x = features.astype("float32")
    return pd.util.hash_pandas_object(x.mask(x.eq(0), 0.0), index=False)


def nouveaux_flux(features):
    exclus = pd.Index(empreintes(features).unique())
    lots = []
    with ZipFile(ARCHIVE) as archive:
        for nom in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            with archive.open(nom) as fichier:
                for bloc in pd.read_csv(fichier, encoding="cp1252", encoding_errors="replace",
                                        chunksize=40000):
                    bloc.columns = bloc.columns.str.strip()
                    x = bloc[features.columns].astype("float64")
                    h = empreintes(x)
                    garder = (h.mod(32).eq(0) & ~h.isin(exclus)
                              & np.isfinite(x).all(axis=1) & bloc.Label.notna())
                    if garder.any():
                        lot = x.loc[garder].copy()
                        lot["attaque"] = bloc.Label.loc[garder].str.strip().ne("BENIGN")
                        lot["empreinte"] = h.loc[garder]
                        lots.append(lot)
    echantillon = pd.concat(lots, ignore_index=True).drop_duplicates(["empreinte", "attaque"])
    return echantillon.drop_duplicates("empreinte", keep=False).drop(columns="empreinte")


def entrainer(x, y, params):
    modele = pipeline(candidates()["XGBoost"][0].set_params(**params), scale=False)
    modele.fit(x, y, modele__sample_weight=compute_sample_weight("balanced", y))
    return modele


def main():
    donnees = pd.read_csv(CLEAN)
    x = donnees.drop(columns="Label")
    decoupage = pd.read_csv(OUTPUT / "decoupage.csv")
    assert np.array_equal(decoupage.ligne_csv, np.arange(len(x)) + 2)
    train = decoupage.ensemble.eq("entraînement")
    x_train = x.loc[train].reset_index(drop=True)
    y_train = donnees.Label.loc[train].ne("BENIGN").to_numpy(dtype=int)
    scores = pd.read_csv(OUTPUT / "modeles.csv")
    params = json.loads(scores.loc[scores["tâche"].eq("binaire") &
                                  scores["modèle"].eq("XGBoost"), "paramètres"].item())
    validation = np.empty(len(x_train))
    for apprentissage, controle in StratifiedKFold(3, shuffle=True, random_state=SEED).split(x_train, y_train):
        modele = entrainer(x_train.iloc[apprentissage], y_train[apprentissage], params)
        validation[controle] = modele.predict_proba(x_train.iloc[controle])[:, 1]
    fpr, rappel, seuils = roc_curve(y_train, validation, drop_intermediate=False)
    # Maximiser le rappel sous la limite du cahier des charges. En cas d'égalité,
    # le premier seuil (ordre décroissant) génère le moins de fausses alertes.
    eligibles = np.flatnonzero((fpr <= 0.02) & np.isfinite(seuils))
    i = eligibles[np.argmax(rappel[eligibles])]
    seuil = float(seuils[i])
    modele = entrainer(x_train, y_train, params)
    print(f"Seuil choisi sur validation : {seuil:.6f}. Lecture des flux réservés.", flush=True)
    nouveaux = nouveaux_flux(x)
    cible = nouveaux.pop("attaque")
    proba = modele.predict_proba(nouveaux)[:, 1]
    lignes = []
    for nom, predictions, s in [("initial", modele.predict(nouveaux), 0.5),
                                ("ajusté", proba >= seuil, seuil)]:
        vn, fp, fn, vp = confusion_matrix(cible, predictions, labels=[0, 1]).ravel()
        lignes.append(dict(version=nom, seuil=s, VN=vn, FP=fp, FN=fn, VP=vp,
                           rappel=vp/(vp+fn), taux_fausses_alertes=fp/(vn+fp)))
    bilan = pd.DataFrame(lignes)
    bilan.to_csv(OUTPUT / "comparaison_seuils.csv", index=False)
    joblib.dump({"modele": modele, "seuil": seuil, "colonnes": x.columns.tolist()},
                OUTPUT / "xgboost_binaire_ajuste.joblib")
    print(bilan.to_string(index=False))


if __name__ == "__main__":
    main()
