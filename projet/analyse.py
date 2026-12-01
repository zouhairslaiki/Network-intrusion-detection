"""Analyse exploratoire et comparaison des trois modèles de détection."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from donnees import OUTPUT, SEED

JOBS = 4


def save_plot(name):
    figure = plt.gcf()
    figure.tight_layout()
    figure.savefig(OUTPUT / f"{name}.png", dpi=155, bbox_inches="tight")
    return figure


def explore(sample, inventory):
    counts = inventory.groupby("classe").brut.sum().sort_values()
    counts = pd.DataFrame({"Archive": counts, "Échantillon": sample.Label.value_counts()})
    counts = counts.sort_values("Archive")
    counts.plot.barh(figsize=(9, 6), logx=True, color=["#24405e", "#15978b"])
    plt.xlabel("Nombre de flux (axe logarithmique)")
    plt.title("Effectifs par classe")
    save_plot("classes")

    columns = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
               "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean", "Average Packet Size"]
    plt.figure(figsize=(9, 6))
    sns.heatmap(sample[columns].corr(method="spearman"), vmin=-1, vmax=1,
                center=0, cmap="vlag", annot=True, fmt=".2f")
    plt.title("Corrélations de Spearman dans l’échantillon")
    save_plot("correlations")

    views = sample[columns[:3]].copy()
    views["Groupe"] = np.where(sample.Label.eq("BENIGN"), "Bénin", "Attaque")
    for name in columns[:3]:
        views[name] = np.log1p(views[name].clip(lower=0))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col in zip(axes, columns[:3]):
        sns.histplot(views, x=col, hue="Groupe", stat="probability",
                     common_norm=False, element="step", fill=False, ax=ax)
        ax.set_xlabel(f"log(1 + {col})")
        ax.set_ylabel("Proportion")
    save_plot("distributions")

    view = sample.sample(n=min(len(sample), 8_000), random_state=SEED)
    matrix = StandardScaler().fit_transform(view.drop(columns="Label"))
    pca = PCA(n_components=2, random_state=SEED)
    projection = pca.fit_transform(matrix)
    plt.figure(figsize=(8, 5))
    for mask, label, color in [(view.Label.eq("BENIGN"), "Bénin", "#24405e"),
                               (view.Label.ne("BENIGN"), "Attaque", "#15978b")]:
        plt.scatter(*projection[mask].T, s=6, alpha=.35, label=label, c=color)
    for i, axis_label in enumerate([plt.xlabel, plt.ylabel]):
        axis_label(f"CP{i + 1} ({pca.explained_variance_ratio_[i]:.1%})")
    plt.legend()
    plt.title("ACP descriptive sur un sous-échantillon de 8 000 flux")
    save_plot("pca")
    pd.DataFrame({"composante": [1, 2], "variance_expliquee":
                  pca.explained_variance_ratio_}).to_csv(OUTPUT / "pca.csv", index=False)


def candidates():
    return {
        "Régression logistique": (LogisticRegression(max_iter=2000, solver="lbfgs"),
                                  {"C": [.1, 1]}),
        "Random Forest": (RandomForestClassifier(n_estimators=100, n_jobs=JOBS,
                                                random_state=SEED),
                          {"max_depth": [14, 24]}),
        "XGBoost": (XGBClassifier(n_estimators=120, tree_method="hist", n_jobs=JOBS,
                                   random_state=SEED, learning_rate=.1),
                    {"max_depth": [4, 7]}),
    }


def pipeline(model, scale):
    return Pipeline([("constantes", VarianceThreshold()),
                     ("echelle", StandardScaler() if scale else "passthrough"),
                     ("modele", model)])


def score(y, predicted, binary):
    return f1_score(y, predicted, average="binary" if binary else "macro",
                    zero_division=0)


def plot_importance(importance, task, name):
    _, ax = plt.subplots(figsize=(9, 5))
    importance.tail(10).plot.barh(ax=ax, color="#15978b")
    ax.set_xlabel("Baisse moyenne du F1 après permutation")
    ax.set_title(f"Variables influentes • {task} • {name}")
    save_plot(f"importance_{task}")


def evaluate(sample):
    X = sample.drop(columns="Label")
    # Un seul découpage, stratifié sur le type détaillé, partagé par les deux tâches.
    train, test = train_test_split(np.arange(len(X)), test_size=.2,
                                   random_state=SEED, stratify=sample.Label)
    assert not set(train).intersection(test)
    pd.DataFrame({"ligne_csv": np.arange(len(sample)) + 2,
                  "ensemble": np.where(np.isin(np.arange(len(sample)), train),
                                       "entraînement", "test")}).to_csv(
        OUTPUT / "decoupage.csv", index=False)
    X_train, X_test = X.iloc[train], X.iloc[test]
    metrics, best = [], {}
    for task in ["binaire", "multiclasse"]:
        binary = task == "binaire"
        if binary:
            target = sample.Label.ne("BENIGN").to_numpy(dtype=int)
            labels = ["BENIGN", "Attaque"]
        else:
            encoder = LabelEncoder().fit(sample.Label.iloc[train])
            target = encoder.transform(sample.Label)
            labels = encoder.classes_.tolist()
        y_train, y_test = target[train], target[test]
        cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
                  .split(X_train, y_train))
        tested = []
        for index, (name, (model, grid)) in enumerate(candidates().items()):
            print(f"{task} | {name}", flush=True)
            variant_scores = []
            for params in ParameterGrid(grid):
                fold_scores = []
                for left, right in cv:
                    estimator = pipeline(model.set_params(**params), scale=index == 0)
                    weights = compute_sample_weight("balanced", y_train[left])
                    estimator.fit(X_train.iloc[left], y_train[left], modele__sample_weight=weights)
                    fold_scores.append(score(y_train[right], estimator.predict(X_train.iloc[right]), binary))
                variant_scores.append((float(np.mean(fold_scores)), params))
            cv_score, params = max(variant_scores, key=lambda item: item[0])
            estimator = pipeline(model.set_params(**params), scale=index == 0)
            estimator.fit(X_train, y_train,
                          modele__sample_weight=compute_sample_weight("balanced", y_train))
            predicted = estimator.predict(X_test)
            matrix = confusion_matrix(y_test, predicted, labels=np.arange(len(labels)))
            pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
                OUTPUT / f"matrice_{task}_{index}.csv")
            report = classification_report(y_test, predicted, target_names=labels,
                                           output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(OUTPUT / f"classes_{task}_{index}.csv")
            average = "binary" if binary else "macro"
            metrics.append({
                "tâche": task, "modèle": name, "CV F1": cv_score,
                "précision": precision_score(y_test, predicted, average=average, zero_division=0),
                "rappel": recall_score(y_test, predicted, average=average, zero_division=0),
                "F1": score(y_test, predicted, binary),
                "faux positifs": matrix[0, 1] / matrix[0].sum() if binary else np.nan,
                "paramètres": json.dumps(params), "variables": int(estimator[0].get_support().sum()),
            })
            tested.append((cv_score, name, index, params))
        # Le choix du modèle repose exclusivement sur la validation croisée.
        best[task] = max(tested, key=lambda item: item[0])
        _, name, index, params = best[task]
        model = candidates()[name][0].set_params(**params)
        estimator = pipeline(model, scale=index == 0)
        estimator.fit(X_train, y_train,
                      modele__sample_weight=compute_sample_weight("balanced", y_train))
        matrix = pd.read_csv(OUTPUT / f"matrice_{task}_{index}.csv", index_col=0)
        normalized = matrix.div(matrix.sum(axis=1), axis=0)
        plt.figure(figsize=(10 if binary else 12, 5 if binary else 9))
        sns.heatmap(normalized, cmap="Blues", vmin=0, vmax=1, annot=binary,
                    fmt=".1%", cbar_kws={"format": "{x:.0%}"})
        plt.xlabel("Classe prédite")
        plt.ylabel("Classe réelle")
        plt.title(f"Matrice normalisée • {task} • {name}")
        save_plot(f"matrice_{task}")
        scorer = make_scorer(f1_score, average=average, zero_division=0)
        impacts = permutation_importance(estimator, X_test, y_test, scoring=scorer,
                                         n_repeats=2, random_state=SEED)
        importance = pd.Series(impacts.importances_mean, index=X.columns).sort_values()
        importance.rename("baisse_moyenne_F1").to_csv(OUTPUT / f"importance_{task}.csv")
        plot_importance(importance, task, name)
    results = pd.DataFrame(metrics)
    results.to_csv(OUTPUT / "modeles.csv", index=False)
    (OUTPUT / "selection.json").write_text(
        json.dumps({task: {"modèle": row[1], "index": row[2]} for task, row in best.items()},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(train)} lignes d’entraînement, {len(test)} lignes de test.")
    return results, train, test


if __name__ == "__main__":
    clean_file = OUTPUT / "flux_nettoyes.csv.gz"
    inventory_file = OUTPUT / "inventaire.csv"
    if clean_file.exists() and inventory_file.exists():
        sample = pd.read_csv(clean_file)
        inventory = pd.read_csv(inventory_file)
    else:
        from donnees import prepare
        sample, inventory = prepare()
    explore(sample, inventory)
    results, _, _ = evaluate(sample)
    print(results[["tâche", "modèle", "CV F1", "précision", "rappel", "F1",
                   "faux positifs"]].to_string(index=False))
