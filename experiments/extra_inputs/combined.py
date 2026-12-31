"""Compare fixed and tuned cutoffs on class-weighted binary random forests.

Run after run.py and binary.py. No test outcomes enter the threshold search.
"""
import numpy as np
import joblib
import json
from run import ROOT
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from binary import BASE, ITEMS, OUT, choose_thresholds, forest, load_responses, metrics


def main():
    train, test = load_responses()
    y = train.score.le(2).astype(int).to_numpy()
    folds = list(GroupKFold(5).split(train, groups=train.system))
    target = metrics(y, train.choose_again.eq('No').to_numpy())['recall']
    training, predictions = [], []
    for extra in [False, True]:
        fields = BASE + (list(ITEMS) if extra else [])
        model = forest(extra, balanced=True)
        x = train[fields]
        scores = cross_val_predict(model, x, y, cv=folds, method='predict_proba')[:, 1]
        cuts = {'Balanced weights': 0.5, **choose_thresholds(y, scores, target)}
        test_scores = model.fit(x, y).predict_proba(test[fields])[:, 1]
        if extra:
            joblib.dump(model, ROOT / 'models/international_binary.joblib', compress=3)
            settings = dict(features=fields, target='1 for ratings 1 or 2, 0 for 3 or 4',
                            class_weight='balanced', thresholds=cuts,
                            comparison='predict_proba for class 1 >= cutoff',
                            scope='Exploratory TALIS comparison only. No Western Province validation.')
            (ROOT / 'models/international_binary.json').write_text(json.dumps(settings, indent=2)+'\n')
        for method, cut in cuts.items():
            key = dict(inputs=len(fields), method=method, threshold=cut)
            training.append(dict(**key, **metrics(y, scores >= cut)))
            predictions.append((key, test_scores >= cut))

    truth = test.score.le(2).astype(int).to_numpy()
    outputs = [dict(**key, **metrics(truth, flags)) for key, flags in predictions]
    previous = pd.read_csv(OUT / 'binary_test.csv')
    for row in outputs:
        if row['method'] == 'Balanced weights':
            prior = previous[(previous.method == row['method']) &
                             (previous.inputs == row['inputs'])].iloc[0]
            for name in ['detected', 'missed', 'false_alarms', 'true_negatives']:
                assert prior[name] == row[name]
    pd.DataFrame(training).to_csv(OUT / 'weighted_thresholds.csv', index=False)
    results = pd.DataFrame(outputs)
    results.to_csv(OUT / 'weighted_test.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
