"""Check the completed study from the project root. No survey rows are written or printed."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import warnings

import joblib
import nbformat
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import spearmanr

from src.study import ROOT, TABLES, MODELS, PROCESSED, FIELDS, digest

if not __debug__:
    raise RuntimeError('Run verification without Python optimisation flags.')


def read(name):
    return pd.read_csv(TABLES / (name + '.csv'))


def verify_notebooks():
    paths = sorted((ROOT / 'notebooks').glob('*.ipynb'))
    assert len(paths) == 4
    for i, path in enumerate(paths, 1):
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        cells = [c for c in book.cells if c.cell_type == 'code']
        assert [c.execution_count for c in cells] == list(range(1, len(cells)+1))
        assert all(o.output_type != 'error' for c in cells for o in c.outputs)
        code = '\n'.join(c.source for c in cells)
        assert ('data/raw/sri_lanka' in code) == (i == 3)
        if i in (2, 3):
            diagnostic, = [c for c in cells if 'display_rounded(' in c.source]
            html = ''.join(o.get('data', {}).get('text/html', '') for o in diagnostic.outputs)
            data = read(('talis' if i == 2 else 'local') + '_rounded_metrics').iloc[0]
            assert 'Predicted 4' in html
            assert all(f'{v:.2%}' in html for v in data.iloc[2:])
        if i == 3:
            assert '.fit(' not in code and 'joblib.dump' not in code
            assert info['sha256'][:16] in path.read_text(encoding='utf8')
    print('Four executed notebooks passed validation.')


def check_rounded(y, p, train, name):
    """Verify all cells and support-weighted scores independently of scikit-learn."""
    matrix = read(name + '_confusion').set_index('reported')
    assert list(matrix.index) == [1, 2, 3, 4]
    assert list(matrix.columns) == [f'predicted_{i}' for i in range(1,5)]
    actual = y.astype(int)
    predicted = np.rint(p).astype(int)
    assert (predicted == train.score.mode().iloc[0]).all()
    counts = np.zeros((4,4), dtype=int)
    np.add.at(counts, (actual - 1, predicted - 1), 1)
    np.testing.assert_array_equal(counts, matrix.to_numpy())
    support, guesses, correct = counts.sum(axis=1), counts.sum(axis=0), counts.diagonal()
    def weighted(numer, denom):
        ratios = np.divide(numer, denom, out=np.zeros(4), where=denom > 0)
        return np.average(ratios, weights=support)
    expected = {'responses': len(y), 'correct': counts.trace(), 'accuracy': counts.trace()/len(y),
                'weighted_precision': weighted(correct, guesses),
                'weighted_recall': weighted(correct, support),
                'weighted_F1': weighted(2*correct, support+guesses)}
    result = read(name + '_rounded_metrics')
    assert result.shape == (1,len(expected)) and list(result) == list(expected)
    np.testing.assert_allclose(result.iloc[0], list(expected.values()), atol=1e-12)
    print(f'{name} rounded ratings verified, {counts.trace():,}/{len(y):,} exact matches.')


def check_scores(frame, train, name):
    """Recompute every reported test metric directly, independently of the notebook helpers."""
    y = frame.score.to_numpy()
    p = model.predict(frame[FIELDS])
    check_rounded(y, p, train, name)
    groups = train.groupby(['experience', 'level']).score.mean()
    background = groups.loc[pd.MultiIndex.from_frame(frame[['experience','level']])].to_numpy()
    career = frame.choose_again.map(train.groupby('choose_again').score.mean()).to_numpy()
    predictions = {'Training mean':np.full(len(y), train.score.mean()),
                   'Training median':np.full(len(y), train.score.median()),
                   'Background only':background, 'Career only':career, 'Selected model':p}
    reported = read(name + '_metrics').set_index('method')
    assert list(reported.index) == list(predictions)
    for method, values in predictions.items():
        err = values - y
        stats = [np.sqrt(np.mean(err**2)), np.mean(err**2), np.mean(abs(err)), 1-np.mean(err**2)/np.var(y),
                 err.mean(), spearmanr(values, y).statistic if np.ptp(values) else np.nan]
        np.testing.assert_allclose(stats, reported.loc[method], atol=1e-10, equal_nan=True)
    assert round(reported.at['Selected model','RMSE'], 4) == {'local':.6097, 'talis':.5897}[name]
    return p


def verify_career_evidence():
    """Reproduce the subgroup gaps from aggregate counts, including in the public ZIP."""
    rates = read('career_by_system')
    comparison = read('career_comparison').set_index(['sample','choose_again'])
    estimates = read('career_transfer').set_index('choose_again')
    assert rates.system.nunique() == 11 and rates.n.sum() == 31897
    assert not rates.duplicated(['system','choose_again']).any()
    np.testing.assert_allclose(rates.low_pct, 100 * rates.low_n / rates.n)
    rng = np.random.default_rng(42)
    system_index = rng.integers(0, 11, size=(5000,11))
    for answer in ('No','Yes'):
        subset = rates[rates.choose_again.eq(answer)].sort_values('system')
        assert len(subset) == 11
        talis = comparison.loc[('TALIS test',answer)]
        local = comparison.loc[('Western Province',answer)]
        assert (subset.low_n.sum(), subset.n.sum()) == (talis.lower_two, talis.n)
        nt, nl = int(local.n), int(local.lower_two)
        # In a sorted vector of flags the first nl positions are low ratings.
        local_draws = (rng.integers(0, nt, (5000,nt)) < nl).mean(axis=1)
        test_draws = (subset.low_n.to_numpy()[system_index].sum(axis=1) /
                      subset.n.to_numpy()[system_index].sum(axis=1))
        bounds = np.percentile((local_draws - test_draws) * 100, [2.5,97.5])
        international, western = 100*talis.lower_two/talis.n, 100*nl/nt
        np.testing.assert_allclose(estimates.loc[answer].values,
                                   [international, western, western-international, *bounds])
    local = comparison.loc['Western Province']
    assert local.n.sum() == 47
    assert local.at['No','n'] - local.at['No','lower_two'] == 8
    assert local.at['Yes','lower_two'] == 2
    print('Verified career groups, bootstrap intervals and 10 of 47 discordant answers.')


def verify_talis():
    source = ROOT / 'data/raw/talis/ttgintt4.csv'
    assert digest(source) == 'd6cc0b101783fb5f80ee24b28c19b4bca4f7dea109b7307f2efecd10ca4e0b10'
    cols = 'CNTRY IDPOP TT4G78B TT4G78J T4TYEXPTT TT4G47E T4WLOADT'.split()
    source_rows = pd.read_csv(source, sep=';', usecols=cols)
    r = source_rows.loc[~source_rows.CNTRY.isin(['BFR','BFL']) &
                        source_rows.TT4G47E.between(2,7) &
                        source_rows[['TT4G78J','TT4G78B','T4TYEXPTT']].isin([1,2,3,4]).all(axis=1)]
    assert len(r) == 110621 and r.CNTRY.nunique() == 53 and 'LKA' not in set(r.CNTRY)
    d = pd.read_csv(PROCESSED / 'talis.csv')
    np.testing.assert_array_equal(r.CNTRY, d.system)
    np.testing.assert_array_equal(r.TT4G78J, d.score)
    np.testing.assert_array_equal(r.T4TYEXPTT.clip(upper=3), d.experience.map({'Up to 5':1,'6–10':2,'Over 10':3}))
    np.testing.assert_array_equal(r.IDPOP.eq(1), d.level.eq('Primary'))
    np.testing.assert_array_equal(r.TT4G78B.le(2), d.choose_again.eq('No'))
    np.testing.assert_allclose(r.T4WLOADT.where(r.T4WLOADT.lt(9997)), d.stress, equal_nan=True)
    a,b = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d, groups=d.system))
    train, test = d.iloc[a], d.iloc[b]
    assert train['sample'].eq('Training').all() and test['sample'].eq('Test').all()
    assert not set(train.system) & set(test.system)
    assert len(train) == info['training_rows'] == 78724 and len(test) == 31897
    assert sorted(train.system.unique()) == info['training_systems']
    assert sorted(test.system.unique()) == info['test_systems']
    folds = read('cv_folds').set_index('fold')
    assert len(folds) == 5 and folds.mean().idxmin() == info['method'] == 'Random forest'
    np.testing.assert_allclose(folds.mean(), read('validation').mean_RMSE)
    # Refit a copy on TALIS only and compare all possible profile scores.
    refit = clone(model).fit(train[FIELDS], train.score)
    profiles = train[FIELDS].drop_duplicates()
    assert len(profiles) == 12
    np.testing.assert_allclose(model.predict(profiles), refit.predict(profiles), atol=1e-12)
    check_scores(test, train, 'talis')
    actual = test.assign(low=test.score.le(2)).groupby(['choose_again','system']).low.agg(['size','sum'])
    saved = read('career_by_system').set_index(['choose_again','system']).sort_index()
    assert saved.index.equals(actual.index)
    np.testing.assert_array_equal(saved[['n','low_n']], actual)
    assert len(read('systems')) == 11 and read('systems').gain.gt(0).all()
    print('Verified the raw TALIS cohort, separate systems, refit and held-out results.')
    return train


def verify_local(train):
    paths = [p for p in (ROOT/'data/raw/sri_lanka').glob('*.xlsx') if not p.name.startswith('~$')]
    assert len(paths) == 1
    assert digest(paths[0]) == '0801a0ab07f6a3c216a6f5c7ab88dbee73f56f5e60754fc1f2a01411a9f8d228'
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Workbook contains no default style.*')
        book = load_workbook(paths[0], read_only=True, data_only=True)
    try:
        sheet = book['Sheet0']
        sheet.reset_dimensions()
        header, words, *rows = sheet.values
    finally:
        book.close()
    assert len(rows) == 227 and len(header) == 63 and 'start over' in words[33]
    branch = [r for r in rows if r[8]=='anonymous' and r[5]==1 and r[10]==1 and r[32] in (1,2,3,4)]
    eligible = [r for r in branch if r[13] in (2,3,4,5) and r[11] in (1,2,3,4)]
    assert len(branch)==52 and len(eligible)==len({r[7] for r in eligible})==47
    frame = pd.DataFrame([['Up to 5' if r[13]<4 else '6–10' if r[13]==4 else 'Over 10',
                           {1:'Primary',2:'Secondary'}[r[15]], {1:'Yes',2:'No'}[r[33]], r[32]]
                          for r in eligible], columns=FIELDS+['score'])
    p = check_scores(frame, train, 'local')
    assert np.bincount(frame.score.astype(int), minlength=5)[1:].tolist()==[0,15,24,8]
    assert round(p.mean(),3)==3.043 and round(frame.score.mean(),3)==2.851
    local_groups = read('career_comparison').query("sample == 'Western Province'").set_index('choose_again')
    for answer, group in frame.groupby('choose_again'):
        np.testing.assert_allclose(local_groups.loc[answer, ['n','reported','predicted','lower_two']].astype(float),
                                   [len(group),group.score.mean(),p[group.index].mean(),group.score.le(2).sum()])
    print('Verified local eligibility, scores, benchmarks and career groups from the workbook.')


def verify_followup(raw):
    folder = ROOT / 'experiments' / 'extra_inputs'
    def results(name):
        return pd.read_csv(folder / (name + '.csv'))
    four = results('comparison')
    assert len(four) == 8 and four.n.eq(31897).all()
    np.testing.assert_allclose(four.correct / four.n, four.accuracy)
    assert four.filter(regex='^predicted_').sum(axis=1).eq(31897).all()
    assert results('folds').groupby(['method', 'added']).n.sum().eq(78724).all()
    wt = results('weighted_test')
    for table in [results('binary_test'), wt]:
        tp, fp, fn, tn = table.detected, table.false_alarms, table.missed, table.true_negatives
        assert (tp+fn).eq(2897).all() and (tn+fp).eq(29000).all()
        assert (tp+fp).equals(table.flagged)
        np.testing.assert_allclose(tp/(tp+fn), table.recall)
        np.testing.assert_allclose(tp/(tp+fp), table.precision, equal_nan=True)
        np.testing.assert_allclose(2*tp/(2*tp+fp+fn), table.f1)
        np.testing.assert_allclose((tp+tn)/31897, table.accuracy)
    target = wt[wt.inputs == 5].set_index('method')
    assert list(target.detected.iloc[:2]) == [2352, 1572]
    assert list(target.false_alarms.iloc[:2]) == [5796, 1945]
    cfg = json.loads((MODELS / 'international_binary.json').read_text())
    fitted = {key:joblib.load(MODELS / ('international_'+key+'.joblib'))
              for key in ['regression', 'four_class', 'binary']}
    for clf in fitted.values():
        assert list(clf.feature_names_in_) == cfg['features']
    if raw:
        from experiments.extra_inputs.run import load_responses
        _, held = load_responses()
        x = held[cfg['features']]
        prob = fitted['binary'].predict_proba(x)[:, 1]
        truth = held.score.to_numpy()
        for key, cut in cfg['thresholds'].items():
            assert np.isclose(cut, target.loc[key, 'threshold'])
            assert ((prob>=cut) & (truth<=2)).sum() == target.loc[key, 'detected']
            assert ((prob>=cut) & (truth>2)).sum() == target.loc[key, 'false_alarms']
        for key, method in [('regression','Rounded regression'), ('four_class','Classification')]:
            pred = fitted[key].predict(x)
            row = four[(four.method==method)&(four.added=='work_stress+school_enjoyment')].iloc[0]
            assert (np.rint(pred)==truth).sum() == row.correct
            if key == 'regression':
                np.testing.assert_allclose([np.mean(abs(pred-truth)), np.mean((pred-truth)**2)**0.5],
                                           [row.mae, row.rmse])
    print('Verified international follow-up models and classification metrics.')


def verify_score_cutoff(raw):
    cfg = json.loads((MODELS / 'score_cutoff.json').read_text())
    cutoff = cfg['cutoff']
    assert (cfg['n'], cfg['systems'], cfg['folds']) == (78724, 42, 5)
    assert np.isclose(cutoff, (cfg['left'] + cfg['right'])/2)
    profiles = read('profile_scores')
    assert len(profiles) == 6 and profiles.No.max() < cutoff < profiles.Yes.min()
    assert (np.rint(profiles[['No','Yes']].to_numpy()) == 3).all()
    counts = read('score_cutoff').set_index(['sample','rule'])
    groups = read('career_comparison').set_index(['sample','choose_again'])
    for sample in ['Western Province','TALIS test']:
        no, yes = [groups.loc[(sample, a)] for a in ['No','Yes']]
        tp, fn = no.lower_two, yes.lower_two
        fp, tn = no.n - tp, yes.n - fn
        for method in ['Career rule','Training cutoff']:
            row = counts.loc[(sample, method)]
            np.testing.assert_array_equal(row[['detected','missed','false_alarms','true_negatives','correct']],
                                          [tp,fn,fp,tn,tp+tn])
            assert row.differences_from_career_rule == 0
            np.testing.assert_allclose(row[['recall','precision','accuracy']],
                                       [tp/(tp+fn),tp/(tp+fp),(tp+tn)/(no.n+yes.n)])
        for method in ['Always satisfied','Round then group']:
            row = counts.loc[(sample,method)]
            assert row.correct == fp+tn and row.detected == 0
    results = pd.read_csv(ROOT/'experiments/extra_inputs/comparison.csv')
    clf = results[results.method=='Classification'].set_index('added')
    assert clf.loc['none','predicted_3'] == 31897
    assert clf.loc['none','correct'] == read('talis_confusion').iloc[2,1:].sum() == 18393
    assert clf.loc['work_stress+school_enjoyment','correct'] - clf.loc['school_enjoyment','correct'] == 27
    if raw:
        from experiments.extra_inputs.score_cutoff import select_cutoff
        data = pd.read_csv(PROCESSED/'talis.csv')
        train = data[data['sample']=='Training'].reset_index(drop=True)
        repeat = select_cutoff(train, model)
        np.testing.assert_allclose([repeat['cutoff'],repeat['pooled_training_f1']],
                                   [cutoff, cfg['pooled_training_f1']])
        local = pd.read_csv(PROCESSED/'sri_lanka.csv')
        np.testing.assert_array_equal(model.predict(local[FIELDS]) < cutoff, local.choose_again.eq('No'))
    print('Regression cutoff, career rule, majority baseline and enjoyment comparison verified.')


def verify_slides():
    folder = ROOT / 'deliverables'
    samples = ['talis','local']
    percentages = [f'{v:.2%}' for a in samples for v in read(a + '_rounded_metrics').iloc[0,2:]]
    measures = [f'{v:.3f}' for a in samples for v in
                read(a+'_metrics').set_index('method').loc['Selected model', ['MSE','rho']]]
    for ext in ['docx','pptx']:
        with ZipFile(folder / f'Teacher_satisfaction.{ext}') as z:
            assert z.testzip() is None
            if ext == 'pptx':
                for n in range(1,19):
                    note = ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{n}.xml'))
                    text = list(note.itertext())
                    assert 'Sources' in text and 'Notes' in text
                assert len([a for a in z.namelist() if a.endswith('.xlsx')]) == 3
                parts = [f'ppt/slides/slide{n}.xml' for n in (16,17,18)]
            else:
                parts = ['word/document.xml']
            content = ' '.join(v for part in parts for v in ET.fromstring(z.read(part)).itertext())
            assert all(val in content for val in percentages + measures)
            evidence_parts = (['ppt/slides/slide10.xml','ppt/slides/slide15.xml',
                               'ppt/notesSlides/notesSlide10.xml'] if ext == 'pptx' else parts)
            evidence = ' '.join(v for part in evidence_parts for v in ET.fromstring(z.read(part)).itertext())
            checks = ([f'ppt/slides/slide{n}.xml' for n in (11,12,15)] if ext=='pptx' else parts)
            results = ' '.join(t for part in checks for t in ET.fromstring(z.read(part)).itertext())
            for number in ['3.0314','78.7%','68.1%','69.31%','69.40%','11.73','13 of 15']:
                assert number in results, (ext,number)
            for term in ['31.6', '9.4 to 51.9', '10 of 47']:
                assert term in evidence
            all_parts = [f'ppt/slides/slide{n}.xml' for n in (12,13,14)] if ext == 'pptx' else parts
            extra = ' '.join(t for part in all_parts for t in ET.fromstring(z.read(part)).itertext())
            for value in ['69.40%', '69.02%', '81.19%', '28.87%', '54.26%', '44.70%', '5,796', '1,945']:
                assert value in extra, (ext, value)
    assert (folder / "Teacher_satisfaction.pdf").read_bytes().startswith(b"%PDF")
    print('Report and presentation metrics verified. All 18 slides have notes and sources.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', action='store_true',
                        help='Check the shared files without opening any raw survey data.')
    args = parser.parse_args()
    info = json.loads((MODELS / 'model.json').read_text(encoding='utf8'))
    path = MODELS / 'satisfaction.joblib'
    assert digest(path) == info['sha256']
    model = joblib.load(path)
    settings = model.steps[-1][1].get_params()
    assert all(settings[k] == v for k,v in info['parameters'].items())
    assert list(model.feature_names_in_) == FIELDS == list(info['features'])
    verify_notebooks()
    if not args.submission:
        verify_local(verify_talis())
    verify_followup(not args.submission)
    verify_career_evidence()
    verify_score_cutoff(not args.submission)
    verify_slides()
