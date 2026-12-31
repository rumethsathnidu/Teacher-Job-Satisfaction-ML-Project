"""Check a low-satisfaction rule on unrounded three-input regression scores.

Run from the project root after notebooks 01–03. Only international training
systems enter cutoff selection. Local evaluation uses the de-identified extract.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/tables"
FIELDS = ["experience", "level", "choose_again"]


def select_cutoff(train, estimator):
    """Pick the midpoint of the best F1 interval between distinct training scores."""
    groups = train.system.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(train, groups=groups))
    for fit, valid in folds:
        assert set(groups[fit]).isdisjoint(groups[valid])
    scores = cross_val_predict(clone(estimator), train[FIELDS], train.score, cv=folds)
    low = train.score.to_numpy() <= 2
    # Each split includes all ties. Include the two constant predictions as well.
    values, ix = np.unique(scores, return_inverse=True)
    thresholds = np.r_[1., (values[1:] + values[:-1])/2, 4.]
    flagged = np.r_[0, np.cumsum(np.bincount(ix))]
    hits = np.r_[0, np.cumsum(np.bincount(ix[low], minlength=len(values)))]
    f1 = 2 * hits / (flagged + low.sum())
    best = int(f1.argmax())  # lower cutoff wins a tie
    assert 0 < best < len(values)
    return dict(cutoff=float(thresholds[best]), left=float(values[best-1]),
                right=float(values[best]), pooled_training_f1=float(f1[best]),
                n=len(train), systems=train.system.nunique(), folds=len(folds),
                decision="Low if unrounded three-input regression score is below cutoff",
                criterion="Highest pooled out-of-fold F1 for ratings 1 or 2, midpoint between adjacent distinct scores")


def evaluate(data, name, model, cutoff):
    scores = model.predict(data[FIELDS])
    low = data.score.to_numpy() <= 2
    career = data.choose_again.eq("No").to_numpy()
    rules = {"Always satisfied": np.zeros(len(data), dtype=bool),
             "Round then group": np.rint(scores) <= 2,
             "Career rule": career,
             "Training cutoff": scores < cutoff}
    for rule, flags in rules.items():
        tp = int((flags & low).sum())
        fp = int((flags & ~low).sum())
        fn = int((~flags & low).sum())
        tn = int((~flags & ~low).sum())
        yield dict(sample=name, rule=rule, n=len(low), correct=tp+tn, detected=tp,
                   missed=fn, false_alarms=fp, true_negatives=tn,
                   accuracy=(tp+tn)/len(low), recall=tp/(tp+fn),
                   precision=tp/(tp+fp) if tp+fp else np.nan, f1=2*tp/(2*tp+fp+fn),
                   differences_from_career_rule=int((flags != career).sum()))


def main():
    estimator = joblib.load(ROOT / "models/satisfaction.joblib")
    data = pd.read_csv(ROOT / "data/processed/talis.csv")
    train = data.loc[data["sample"] == "Training"].reset_index(drop=True)
    assert len(train) == 78724 and train.system.nunique() == 42
    settings = select_cutoff(train, estimator)
    cutoff = settings["cutoff"]
    print(settings)
    # Freeze the training-only choice before scoring either evaluation sample.
    (ROOT / "models/score_cutoff.json").write_text(json.dumps(settings, indent=2)+"\n")
    test = data.loc[data["sample"] == "Test"]
    assert set(train.system).isdisjoint(test.system)
    local = pd.read_csv(ROOT / "data/processed/sri_lanka.csv")
    rows = list(evaluate(test, "TALIS test", estimator, cutoff))
    rows.extend(evaluate(local, "Western Province", estimator, cutoff))
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "score_cutoff.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
