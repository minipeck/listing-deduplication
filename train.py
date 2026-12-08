"""Train and evaluate on disjoint catalog IDs using Abt-Buy's labeled pairs."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score

from features import PairFeatures


def load_data(directory):
    catalogs = []
    for prefix, filename in (("abt:", "tableA.csv"), ("buy:", "tableB.csv")):
        catalog = pd.read_csv(directory / filename, dtype=str, keep_default_na=False)
        catalog = catalog.rename(columns={"id": "itemID", "name": "title"})
        catalog["itemID"] = prefix + catalog.itemID
        catalogs.append(catalog.set_index("itemID", verify_integrity=True))
    items = pd.concat(catalogs).fillna("")

    parts = [
        pd.read_csv(directory / f"{name}.csv", dtype=str, keep_default_na=False)
        for name in ("train", "valid", "test")
    ]
    pairs = pd.concat(parts, ignore_index=True).rename(
        columns={"ltable_id": "itemID_1", "rtable_id": "itemID_2", "label": "isDuplicate"}
    )
    pairs["itemID_1"] = "abt:" + pairs.itemID_1
    pairs["itemID_2"] = "buy:" + pairs.itemID_2
    id_columns = ["itemID_1", "itemID_2"]
    if pairs.groupby(id_columns).isDuplicate.nunique().gt(1).any():
        raise ValueError("Для одной пары указаны противоречивые метки")
    wanted = set(pairs.itemID_1) | set(pairs.itemID_2)
    if wanted.difference(items.index):
        raise ValueError("Для части пар отсутствуют записи в каталогах")
    return items.loc[sorted(wanted)], pairs.drop_duplicates(id_columns)


def threshold_at_precision(y, scores, target):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    eligible = np.flatnonzero(precision[:-1] >= target)
    if not len(eligible):
        return None
    return float(thresholds[eligible[np.argmax(recall[eligible])]])


def run(directory, output, seed):
    rng = np.random.default_rng(seed)
    items, pairs = load_data(directory)
    assignment = pd.Series(rng.choice(3, len(items), p=[.6, .2, .2]), index=items.index)
    folds = [pairs[(pairs.itemID_1.map(assignment) == i) & (pairs.itemID_2.map(assignment) == i)] for i in range(3)]
    y = [f.isDuplicate.astype(int).to_numpy() for f in folds]
    if any(set(labels) != {0, 1} for labels in y):
        raise ValueError("В одном из разбиений отсутствует класс. Проверьте данные или измените --seed.")
    train_ids = set(folds[0].itemID_1) | set(folds[0].itemID_2)
    features = PairFeatures().fit(items.loc[sorted(train_ids)])
    x = [pd.concat([features.transform(items, f.iloc[i:i+2000]) for i in range(0, len(f), 2000)], ignore_index=True) for f in folds]
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for name in ("title_tfidf", "catboost_words", "catboost_chars"):
        model = None
        columns = list(x[0].columns)
        if name == "title_tfidf":
            scores = [frame.title_words.to_numpy() for frame in x[1:]]
        else:
            if name == "catboost_words":
                columns.remove("title_chars")
            model = CatBoostClassifier(iterations=200, depth=5, random_seed=seed, verbose=False,
                                       thread_count=4, allow_writing_files=False)
            model.fit(x[0][columns], y[0])
            scores = [model.predict_proba(frame[columns])[:, 1] for frame in x[1:]]
        threshold = threshold_at_precision(y[1], scores[0], .95)
        summary = {"validation_ap": float(average_precision_score(y[1], scores[0])),
                   "test_ap": float(average_precision_score(y[2], scores[1])), "threshold": threshold}
        if threshold is not None:
            pred = scores[1] >= threshold
            summary.update(test_precision=float(precision_score(y[2], pred, zero_division=0)),
                           test_recall=float(recall_score(y[2], pred)), flagged=int(pred.sum()))
        results[name] = summary
        if name == "catboost_chars":
            joblib.dump((features, model, columns, threshold), output / "model.joblib")
            folds[2].assign(score=scores[1]).to_csv(output / "test_scores.csv", index=False)
    report = {"seed": seed, "unique_candidate_pairs": len(pairs),
              "split_sizes_train_val_test": [len(a) for a in y], "positive_counts": [int(a.sum()) for a in y],
              "excluded_cross_split_pairs": len(pairs)-sum(map(len,y)), "models": results}
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.out, args.seed)
