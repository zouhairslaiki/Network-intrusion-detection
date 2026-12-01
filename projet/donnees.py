"""Chargement et préparation du jeu CICIDS2017."""
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEED = 42
CAP = 12_000
ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "CIC-IDS-2017" / "CSVs" / "MachineLearningCSV.zip"
OUTPUT = ROOT / "resultats"
CLEAN = OUTPUT / "flux_nettoyes.csv.gz"


def prepare(archive=ARCHIVE, cap=CAP):
    """Compte toutes les lignes, puis conserve jusqu'à cap flux uniques par classe."""
    OUTPUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    selected = {}
    counts = []
    fields = None
    with ZipFile(archive) as files:
        names = sorted(name for name in files.namelist() if name.endswith(".csv"))
        if not names:
            raise ValueError("Aucun CSV dans l'archive.")
        for name in names:
            print(Path(name).name, flush=True)
            with files.open(name) as stream:
                for chunk in pd.read_csv(stream, encoding="cp1252", encoding_errors="replace",
                                         chunksize=40_000):
                    chunk.columns = chunk.columns.str.strip()
                    labels = chunk.pop("Label").str.strip()
                    labels = labels.str.replace(r"^Web Attack\W+(Brute Force|XSS|Sql Injection)$",
                                                r"Web Attack - \1", regex=True)
                    if labels.isna().any():
                        raise ValueError(f"Étiquette absente dans {name}")
                    if fields is None:
                        fields = list(chunk.columns)
                    if list(chunk.columns) != fields:
                        raise ValueError(f"Colonnes inattendues dans {name}")
                    chunk = chunk.astype("float64").replace([np.inf, -np.inf], np.nan)
                    counts.append(pd.DataFrame({
                        "fichier": Path(name).name,
                        "classe": labels,
                        "invalide": chunk.isna().any(axis=1),
                    }).groupby(["fichier", "classe"]).invalide.agg(brut="size", invalides="sum"))
                    chunk["Label"] = labels
                    chunk = chunk.dropna().drop_duplicates()
                    for label, group in chunk.groupby("Label", sort=True):
                        # Priorité déterministe par profil : les doublons n'ont pas plus de chances.
                        group = group.copy()
                        features = group[fields].where(group[fields] != 0, 0.0)
                        group["_hash"] = pd.util.hash_pandas_object(features, index=False)
                        group["_priorite"] = group["_hash"] ^ np.uint64(SEED)
                        previous = selected.get(label)
                        candidates = group if previous is None else pd.concat([previous, group])
                        selected[label] = (candidates.drop_duplicates("_hash")
                                           .nsmallest(cap, "_priorite"))
    raw = pd.concat(counts).groupby(level=[0, 1]).sum()
    raw.to_csv(OUTPUT / "inventaire.csv")
    sample = pd.concat(selected.values(), ignore_index=True)
    # Pour un profil identique associé à plusieurs étiquettes, retirer toutes ses occurrences.
    conflict = sample["_hash"].duplicated(keep=False)
    pd.DataFrame({"classe": sample.loc[conflict, "Label"]}).value_counts().rename(
        "conflits_retires").to_csv(OUTPUT / "conflits.csv")
    sample = sample.loc[~conflict].drop(columns=["_hash", "_priorite"])
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.to_csv(CLEAN, index=False, compression="gzip")
    print(f"{raw.brut.sum():,} flux bruts | {len(fields)} variables | {len(sample):,} flux retenus")
    print(sample.Label.value_counts().to_string())
    return sample, raw.reset_index()


if __name__ == "__main__":
    prepare()
