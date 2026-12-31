"""Exploratory TALIS comparison. Run with python3 experiments/extra_inputs/run.py."""
import json
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CONFIG = json.loads((ROOT / 'models/model.json').read_text())
BASE = list(CONFIG['features'])
ITEMS = {'work_stress': 'TT4G76A', 'school_enjoyment': 'TT4G78E'}
VARIANTS = [[], ['work_stress'], ['school_enjoyment'], list(ITEMS)]


def load_responses():
    # Rebuild the original cohort in source order (notebook 01), verifying
    # every original input, system, score and stress value before adding items.
    raw = pd.read_csv(ROOT / 'data/raw/talis/ttgintt4.csv', sep=';', usecols=[
        'CNTRY', 'IDPOP', 'TT4G47E', 'T4TYEXPTT', 'TT4G78B', 'TT4G78J',
        'T4WLOADT', *ITEMS.values()])
    r = raw.loc[~raw.CNTRY.isin(['BFL', 'BFR']) & raw.TT4G47E.between(2, 7)
                & raw.T4TYEXPTT.between(1, 4) & raw.TT4G78B.between(1, 4)
                & raw.TT4G78J.between(1, 4)].reset_index(drop=True)
    original = pd.DataFrame({
        'system': r.CNTRY,
        'experience': r.T4TYEXPTT.map({1: 'Up to 5', 2: '6–10', 3: 'Over 10', 4: 'Over 10'}),
        'level': r.IDPOP.map({1: 'Primary', 2: 'Secondary', 3: 'Secondary'}),
        'choose_again': np.where(r.TT4G78B.ge(3), 'Yes', 'No'),
        'score': r.TT4G78J.astype(int),
        'stress': r.T4WLOADT.mask(r.T4WLOADT.isin([9997, 9998, 9999])),
    })
    d = pd.read_csv(ROOT / 'data/processed/talis.csv')
    pd.testing.assert_frame_equal(original, d[original.columns], check_dtype=False)
    for name, code in ITEMS.items():
        d[name] = r[code].where(r[code].isin([1, 2, 3, 4]))
    train = d[d['sample'] == 'Training'].reset_index(drop=True)
    test = d[d['sample'] == 'Test'].reset_index(drop=True)
    assert (len(train), len(test)) == (78724, 31897)
    assert set(train.system) == set(CONFIG['training_systems'])
    assert set(test.system) == set(CONFIG['test_systems'])
    assert set(train.system).isdisjoint(test.system)
    print('Missing items by sample', d[list(ITEMS)].isna().groupby(d['sample']).sum())
    return train, test


def evaluate(train, valid, phase):
    assert set(train.system).isdisjoint(valid.system)
    encoder = OneHotEncoder(categories=[CONFIG['features'][k] for k in BASE],
                            drop='first', sparse_output=False)
    a = encoder.fit_transform(train[BASE])
    b = encoder.transform(valid[BASE])
    # Keep the same people in every comparison. Fit modes on training rows only.
    imputer = SimpleImputer(strategy='most_frequent')
    u = imputer.fit_transform(train[list(ITEMS)])
    v = imputer.transform(valid[list(ITEMS)])
    y = valid.score.to_numpy()
    low = y <= 2
    params = dict(CONFIG['parameters'], n_jobs=3)
    for extra in VARIANTS:
        cols = [list(ITEMS).index(k) for k in extra]
        x_train = np.column_stack([a, u[:, cols]])
        x_valid = np.column_stack([b, v[:, cols]])
        for method, cls, criterion in [('Rounded regression', RandomForestRegressor, 'squared_error'),
                                       ('Classification', RandomForestClassifier, 'gini')]:
            model = cls(**dict(params, criterion=criterion)).fit(x_train, train.score)
            if phase == 'international_test' and len(extra) == 2:
                from sklearn.pipeline import make_pipeline
                from sklearn.compose import ColumnTransformer
                design = ColumnTransformer([('base', encoder, BASE), ('items', imputer, extra)])
                # Fit the complete pipeline so the saved model accepts raw feature columns.
                pipeline = make_pipeline(design, cls(**dict(params, criterion=criterion)))
                pipeline.fit(train[BASE + extra], train.score)
                np.testing.assert_allclose(pipeline.predict(valid[BASE + extra]), model.predict(x_valid), rtol=0, atol=1e-12)
                key = 'regression' if cls is RandomForestRegressor else 'four_class'
                joblib.dump(pipeline, ROOT / 'models' / f'international_{key}.joblib', compress=3)
            p = model.predict(x_valid)
            label = np.rint(p).astype(int)
            flagged = label <= 2
            hits = (flagged & low).sum()
            row = dict(phase=phase, method=method, added='+'.join(extra) or 'none',
                       n=len(y), correct=(y == label).sum(), accuracy=(y == label).mean(),
                       dissatisfied=low.sum(), detected=hits, false_alarms=(flagged & ~low).sum(),
                       low_recall=hits / low.sum(),
                       low_precision=hits / flagged.sum() if flagged.any() else np.nan)
            if cls is RandomForestRegressor:
                row.update(rmse=np.sqrt(np.mean((p-y)**2)), mae=np.mean(np.abs(p-y)))
            for k in range(1, 5):
                row[f'predicted_{k}'] = (label == k).sum()
            yield row


def main():
    train, test = load_responses()
    rows = []
    folds = GroupKFold(5).split(train, groups=train.system)
    for i, (fit, val) in enumerate(folds, start=1):
        rows.extend(evaluate(train.iloc[fit], train.iloc[val], f'fold_{i}'))
        print('Finished fold', i, flush=True)
    cv = pd.DataFrame(rows)
    assert (cv.groupby(['method', 'added']).n.sum() == len(train)).all()
    summary = pd.DataFrame(evaluate(train, test, 'international_test'))
    original = pd.read_csv(ROOT / 'results/tables/talis_metrics.csv').iloc[-1]
    assert summary.iloc[0].correct == 18393
    np.testing.assert_allclose(summary.iloc[0].rmse, original.RMSE)
    np.testing.assert_allclose(summary.iloc[0].mae, original.MAE)
    summary = summary.join(cv.groupby(['method', 'added']).accuracy.mean().rename('mean_fold_accuracy'),
                           on=['method', 'added'])
    summary['gain_pp'] = 100 * (summary.accuracy - summary.groupby('method').accuracy.transform('first'))
    assert (summary.filter(regex='^predicted_').sum(axis=1) == summary.n).all()
    cv.to_csv(OUT / 'folds.csv', index=False)
    summary.to_csv(OUT / 'comparison.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
