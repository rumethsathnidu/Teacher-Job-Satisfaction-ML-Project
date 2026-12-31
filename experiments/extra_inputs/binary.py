"""Exploratory TALIS screening experiment. Run python3 experiments/extra_inputs/binary.py."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from run import BASE, CONFIG, ITEMS, OUT, load_responses


def forest(extra, balanced=False):
    encoder = OneHotEncoder(categories=[CONFIG['features'][k] for k in BASE],
                            drop='first', sparse_output=False)
    steps = [('original', encoder, BASE)]
    if extra:
        steps.append(('added', SimpleImputer(strategy='most_frequent'), list(ITEMS)))
    params = dict(CONFIG['parameters'], criterion='gini', n_jobs=3,
                  class_weight='balanced' if balanced else None)
    return make_pipeline(ColumnTransformer(steps), RandomForestClassifier(**params))


def choose_thresholds(y, scores, recall_floor):
    # Only out-of-fold training scores enter this search. Use >= throughout.
    precision, recall, cuts = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-15)
    return {'F1 threshold': cuts[f1.argmax()],
            'Recall target': cuts[np.where(r >= recall_floor, p, -1).argmax()]}


def metrics(y, flags):
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    assert tp + fp + tn + fn == len(y)
    return dict(n=len(y), detected=tp, missed=fn, false_alarms=fp, true_negatives=tn,
                flagged=tp + fp, recall=tp / (tp + fn),
                precision=tp / (tp + fp) if tp + fp else np.nan,
                f1=2 * tp / (2 * tp + fp + fn), accuracy=(tp + tn) / len(y))


def main():
    train, test = load_responses()
    y = (train.score <= 2).astype(int).to_numpy()
    rule = train.choose_again.eq('No').to_numpy()
    floor = metrics(y, rule)['recall']
    folds = list(GroupKFold(5).split(train, groups=train.system))
    for a, b in folds:
        assert set(train.system.iloc[a]).isdisjoint(train.system.iloc[b])
    assert np.array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(len(y)))

    selections = []
    test_flags = [('Always satisfied', 0, np.nan, np.zeros(len(test), dtype=bool)),
                  ('Career rule', 1, np.nan, test.choose_again.eq('No').to_numpy())]
    for extra in (False, True):
        features = BASE + (list(ITEMS) if extra else [])
        X = train[features]
        for balanced in (False, True):
            model = forest(extra, balanced)
            if balanced:
                choices = {'Balanced weights': 0.5}
            else:
                scores = cross_val_predict(model, X, y, cv=folds, method='predict_proba')[:, 1]
                choices = {'Unweighted': 0.5, **choose_thresholds(y, scores, floor)}
                for name, cut in choices.items():
                    selections.append(dict(method=name, inputs=len(features), threshold=cut,
                                           career_rule_recall=floor, **metrics(y, scores >= cut)))
            prob = model.fit(X, y).predict_proba(test[features])[:, 1]
            for name, cut in choices.items():
                test_flags.append((name, len(features), cut, prob >= cut))

    truth = (test.score <= 2).astype(int).to_numpy()
    rows = [dict(method=name, inputs=k, threshold=cut, **metrics(truth, flag),
                 disagreements_with_rule=int(np.sum(flag != test_flags[1][3])))
            for name, k, cut, flag in test_flags]
    assert (rows[1]['detected'], rows[1]['flagged'], truth.sum()) == (2098, 6926, 2897)
    summary = pd.DataFrame(rows)
    pd.DataFrame(selections).to_csv(OUT / 'binary_thresholds.csv', index=False)
    summary.to_csv(OUT / 'binary_test.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
