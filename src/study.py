"""Shared scoring and display helpers. Never fit a model or read survey responses here."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.metrics import (mean_absolute_error, mean_squared_error, root_mean_squared_error,
                             r2_score, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results/tables'
FIGURES = ROOT / 'results/figures'
MODELS = ROOT / 'models'
PROCESSED = ROOT / 'data/processed'
for folder in [TABLES, FIGURES, MODELS, PROCESSED]:
    folder.mkdir(parents=True, exist_ok=True)

FIELDS = ['experience', 'level', 'choose_again']
BANDS = ['Up to 5', '6–10', 'Over 10']
LEVELS = ['Primary', 'Secondary']
ANSWERS = ['No', 'Yes']
SEED = 42
INK, TEAL, RUST, PALE, GREY = '#133748', '#007568', '#B74424', '#D6E5E7', '#4B6575'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def setup():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 14,
        'figure.dpi': 108, 'axes.titleweight': 'bold', 'axes.titlepad': 14,
        'text.color': INK, 'axes.labelcolor': GREY, 'axes.labelpad': 10,
        'xtick.color': GREY, 'ytick.color': INK, 'xtick.major.size': 0,
        'ytick.major.size': 0, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.spines.bottom': False,
        'axes.axisbelow': True, 'grid.color': '#E0E9EB', 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white'
    })


def figure(fig, name):
    fig.tight_layout(pad=1.3)
    fig.savefig(FIGURES / f'{name}.png', dpi=190, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)


def table(df, name=None, digits=3):
    """Keep numerical precision in CSV and round only for reading."""
    if name:
        df.to_csv(TABLES / f'{name}.csv', index=False)
    pretty = df.copy()
    pretty.columns = [{'R2': 'R²', 'rho': 'Spearman ρ'}.get(
        c, str(c).replace('_', ' ').capitalize() if str(c).islower() else str(c))
        for c in pretty]
    style = pretty.style.hide(axis='index').format(precision=digits, thousands=',', na_rep='—')
    style.set_table_styles([
        {'selector': 'th', 'props': 'background:#153b4a;color:white;padding:8px;text-align:right;'},
        {'selector': 'td', 'props': 'color:#143646;padding:7px 10px;text-align:right;'},
        {'selector': 'tbody tr:nth-child(odd)', 'props': 'background:#edf5f5;'},
        {'selector': 'tbody tr:nth-child(even)', 'props': 'background:white;'},
        {'selector': 'td:first-child, th:first-child', 'props': 'text-align:left;'}])
    display(style)


def scores(y, predictions):
    """Bias is signed. A positive value means that the model predicts too high."""
    rows = []
    for method, p in predictions.items():
        p = np.asarray(p)
        assert p.shape == np.shape(y) and np.isfinite(p).all()
        rows.append(dict(method=method, RMSE=root_mean_squared_error(y, p),
                         MSE=mean_squared_error(y, p),
                         MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
                         bias=np.mean(p - np.asarray(y)),
                         rho=spearmanr(y, p).statistic if np.ptp(p) else np.nan))
    return pd.DataFrame(rows)


def rounded_diagnostics(y, estimates):
    """Summarise exact agreement after rounding. Keep even unobserved ratings."""
    labels = [1, 2, 3, 4]
    y, estimates = np.asarray(y), np.asarray(estimates)
    if (y.ndim != 1 or not y.size or estimates.shape != y.shape or
            not np.isin(y, labels).all() or not ((1 <= estimates) & (estimates <= 4)).all()):
        raise ValueError('Expected paired ratings and estimates on the 1–4 scale.')
    rounded = np.rint(estimates).astype(int)
    counts = confusion_matrix(y, rounded, labels=labels)
    matrix = pd.DataFrame(counts, columns=[f'predicted_{i}' for i in labels])
    matrix.insert(0, 'reported', labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, rounded, labels=labels, average='weighted', zero_division=0)
    summary = pd.DataFrame([{
        'responses': len(y), 'correct': counts.trace(), 'accuracy': accuracy_score(y, rounded),
        'weighted_precision': precision, 'weighted_recall': recall, 'weighted_F1': f1,
    }])
    return summary, matrix


def display_rounded(y, estimates, sample):
    """Write count matrices and full precision fractions, display percentages in the notebook."""
    summary, matrix = rounded_diagnostics(y, estimates)
    summary.to_csv(TABLES / f'{sample}_rounded_metrics.csv', index=False)
    matrix.to_csv(TABLES / f'{sample}_confusion.csv', index=False)
    pretty = summary.copy()
    for col in pretty.columns[2:]:
        pretty[col] = pretty[col].map('{:.2%}'.format)
    pretty.columns = ['Responses', 'Correct', 'Accuracy', 'Weighted precision',
                      'Weighted recall', 'Weighted F1']
    table(pretty)
    counts = matrix.set_index('reported')
    counts.index.name = 'Reported rating'
    counts.columns = [f'Predicted {k}' for k in range(1, 5)]
    def highlight(row):
        return [('background-color:' + ('#D5EEE8' if row.name == i else '#FAE5DC') +
                 ';color:#133748;font-weight:bold') if value else 'color:#526B74'
                for i, value in enumerate(row, 1)]
    display(counts.style.format('{:,}').apply(highlight, axis=1).set_table_styles([
        {'selector': 'th', 'props': 'background:#153b4a;color:white;padding:8px 14px'},
        {'selector': 'td', 'props': 'padding:8px 18px;text-align:right'}]))
    return summary, matrix


def paired_intervals(y, predictions, units, draws=5000):
    """Resample whole units in pairs. Preserve unequal cluster sizes and row weighting."""
    y = np.asarray(y)
    z = pd.DataFrame({k: (np.asarray(p) - y)**2 for k, p in predictions.items()})
    z['n'] = 1
    totals = z.groupby(np.asarray(units)).sum().to_numpy()
    rng = np.random.default_rng(SEED)
    n = len(totals)
    sums = totals[rng.integers(n, size=(draws, n))].sum(axis=1)
    rmse = np.sqrt(sums[:, :-1] / sums[:, -1:])
    estimate = np.sqrt(z[list(predictions)].mean())
    def summary(label, value, samples):
        lo, hi = np.quantile(samples, [.025, .975])
        return dict(comparison=label, estimate=value, lower_95=lo, upper_95=hi)
    j = list(predictions).index('Selected model')
    rows = [summary('Model RMSE', estimate.iloc[j], rmse[:, j])]
    for i, label in enumerate(predictions):
        if i != j:
            rows.append(summary('Gain vs ' + label, estimate.iloc[i] - estimate.iloc[j],
                                rmse[:, i] - rmse[:, j]))
    return pd.DataFrame(rows)


def by_answer(frame, prediction, population):
    d = frame.assign(predicted=prediction, low=frame.score.le(2))
    out = d.groupby('choose_again').agg(n=('score','size'), reported=('score','mean'),
              predicted=('predicted','mean'), lower_two=('low','sum')).reset_index()
    out.insert(0, 'sample', population)
    out['bias'] = out.predicted - out.reported
    out['lower_pct'] = 100 * out.lower_two / out.n
    return out


def reference_predictions(frame, ref):
    """Apply the same fixed training summaries to either evaluation set."""
    return {
        'Training mean': np.full(len(frame), ref['mean']),
        'Training median': np.full(len(frame), ref['median']),
        'Background only': np.array([ref['background'][level][band]
                                    for level, band in zip(frame.level, frame.experience)]),
        'Career only': frame.choose_again.map(ref['career']).to_numpy(),
    }
