"""
Group : B13 (IDs: 100430639, 100432516, 100463712, 100463800)
Author : Will (100430639)
On : 2026-11-26
Aim : Train, tune and compare the classifiers for Task 7. For each classifier:
cross-validate the default settings (baseline), tune at least two
hyperparameters with 5-fold cross-validation on the training set, retrain the
best configuration on the whole training set, save it, evaluate it once on
the test set, and produce the tables and graphs for the report and poster.

Run:  python training_and_optimisation.py            (all classifiers)
      python training_and_optimisation.py --models knn (only kNN)
Outputs go to results/ (CSV tables), figures/ (PNG graphs) and models/ (pickles).
"""

import argparse
import contextlib
import io
import itertools
import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier  # only to sanity-check our kNN
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from knn import KNNClassifier
from preprocessing import SEED, TEST_SIZE, load_dataset, preprocess

N_FOLDS = 5
SELECTION_METRIC = 'accuracy'   # metric used to pick the best configuration
METRICS = ['accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc_ovr']

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'
MODELS_DIR = 'models'

# ---------------------------------------------------------------------------
# Classifiers and the hyperparameter values tried for each one.
# 'fixed' settings are applied to every configuration but are not tuned.
# 'default' is the baseline: the library's default values ({} = all defaults).
# 'plot' says which parameter goes on the x axis and which one gives the lines
# in the tuning graph (the remaining parameters are held at their best value).
# ---------------------------------------------------------------------------
CLASSIFIERS = {
    'knn': {
        'name': 'kNN (from scratch)',
        'model': KNNClassifier,
        'fixed': {},
        'default': {},   # k=5, Euclidean, uniform votes
        'grid': {
            'n_neighbors': [1, 3, 5, 7, 9, 11, 15, 21],
            'metric': ['euclidean', 'manhattan'],
            'weights': ['uniform', 'distance'],
        },
        'plot': ('n_neighbors', 'metric', 'weights'),
    },
    'dt': {
        'name': 'Decision Tree',
        'model': DecisionTreeClassifier,
        'fixed': {'random_state': SEED},
        'default': {},   # gini, max_depth=None, min_samples_leaf=1
        'grid': {
            'criterion': ['gini', 'entropy'],
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_leaf': [1, 2, 4, 8],
        },
        'plot': ('max_depth', 'criterion', 'min_samples_leaf'),
    },
    'mlp': {
        'name': 'MLP',
        'model': MLPClassifier,
        # max_iter raised from 200 so every network converges on this small
        # dataset; it is a stopping rule, not a tuned hyperparameter
        'fixed': {'random_state': SEED, 'max_iter': 1000},
        'default': {},   # hidden_layer_sizes=(100,), alpha=0.0001
        'grid': {
            'hidden_layer_sizes': [(32,), (64,), (100,), (64, 32), (100, 50)],
            'alpha': [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        },
        'plot': ('alpha', 'hidden_layer_sizes', None),
    },
}


# ---------------------------------------------------------------------------
# Building and evaluating models
# ---------------------------------------------------------------------------

def build(spec, params):
    """Create a new, untrained classifier with the fixed + given settings."""
    return spec['model'](**spec['fixed'], **params)


def all_configurations(grid):
    """Every combination of the grid values, as a list of dicts."""
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*grid.values())]


def evaluate(model, X, y):
    """
    Compute the same metrics for any fitted classifier (ours or sklearn's):
    - accuracy: proportion of correct predictions (classes are nearly
      balanced, ~40 images per letter, so accuracy is meaningful)
    - balanced_accuracy: mean recall over the 26 letters, so a letter that
      is always wrong cannot hide behind the others
    - f1_macro: mean F1 over letters (balances precision and recall)
    - roc_auc_ovr: one-vs-rest ROC AUC averaged over letters, from the
      predicted class probabilities (how well the model ranks the true letter)
    """
    y = np.asarray(y)
    predictions = np.asarray(model.predict(X))
    scores = {
        'accuracy': accuracy_score(y, predictions),
        'balanced_accuracy': balanced_accuracy_score(y, predictions),
        'f1_macro': f1_score(y, predictions, average='macro', zero_division=0),
    }
    try:
        probabilities = np.asarray(model.predict_proba(X))
        scores['roc_auc_ovr'] = roc_auc_score(y, probabilities, multi_class='ovr',
                                              average='macro', labels=model.classes_)
    except ValueError:      # e.g. a letter missing from this fold
        scores['roc_auc_ovr'] = np.nan
    return scores


def cross_validate(spec, params, X, y, folds):
    """
    k-fold cross-validation of one configuration on the training set.
    The same folds are used for every classifier and configuration, so the
    comparison is fair. Returns the mean and std of each metric.
    """
    fold_scores = []
    start = time.perf_counter()
    for train_idx, val_idx in folds:
        model = build(spec, params).fit(X[train_idx], y[train_idx])
        fold_scores.append(evaluate(model, X[val_idx], y[val_idx]))
    seconds = time.perf_counter() - start

    result = {}
    for metric in METRICS:
        values = [s[metric] for s in fold_scores]
        result[f'{metric}_mean'] = float(np.mean(values))
        result[f'{metric}_std'] = float(np.std(values))
    result['cv_seconds'] = seconds
    return result


def grid_search(spec, X, y, folds):
    """
    Cross-validate every configuration in the grid. Returns a DataFrame with
    one row per configuration, best first.
    """
    rows = []
    configurations = all_configurations(spec['grid'])
    for n, params in enumerate(configurations, 1):
        scores = cross_validate(spec, params, X, y, folds)
        # 'params' keeps the exact Python values (None, tuples) for later use;
        # the separate columns make the CSV easy to read
        rows.append({'params': params, **{k: str(v) for k, v in params.items()}, **scores})
        print(f'  [{n:>3}/{len(configurations)}] {params} '
              f'-> {SELECTION_METRIC} {scores[SELECTION_METRIC + "_mean"]:.4f}')

    # Best = highest mean accuracy; ties go to the higher macro F1,
    # then to the lower spread across folds (more stable)
    table = pd.DataFrame(rows)
    return table.sort_values(
        [f'{SELECTION_METRIC}_mean', 'f1_macro_mean', f'{SELECTION_METRIC}_std'],
        ascending=[False, False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def deployment_scaler(X_train):
    """
    Rebuild the StandardScaler that load_dataset() fitted on the training set
    (same cleaning, same split, same seed). a3_advGame.py needs it to scale a
    new hand pose exactly like the training data. We check that it reproduces
    X_train before saving it.
    """
    with contextlib.redirect_stdout(io.StringIO()):   # already logged once
        data = preprocess()
    X = data.drop(['image_path', 'label'], axis=1).to_numpy()
    y = data['label'].to_numpy()
    X_raw_train, _, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(X_raw_train)
    assert np.allclose(scaler.transform(X_raw_train), X_train), \
        'Rebuilt scaler does not match the training data'
    return scaler


def save_model(key, model, params, scaler):
    """Pickle the trained model together with what is needed to use it."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f'{key}.pkl')
    bundle = {'model': model, 'params': params, 'scaler': scaler,
              'classes': list(model.classes_)}
    with open(path, 'wb') as f:
        pickle.dump(bundle, f)
    return path


def load_model(key):
    """Load a bundle saved by save_model(), e.g. load_model('knn')['model']."""
    with open(os.path.join(MODELS_DIR, f'{key}.pkl'), 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------

def save_figure(fig, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=150)
    plt.close(fig)


def plot_class_distribution(y_train, y_test):
    """Number of instances per letter in the training and test sets."""
    letters = sorted(set(y_train) | set(y_test))
    train_counts = [int(np.sum(y_train == c)) for c in letters]
    test_counts = [int(np.sum(y_test == c)) for c in letters]

    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(letters))
    ax.bar(x, train_counts, label=f'Train ({len(y_train)})')
    ax.bar(x, test_counts, bottom=train_counts, label=f'Test ({len(y_test)})')
    ax.set_xticks(x, letters)
    ax.set_xlabel('Letter')
    ax.set_ylabel('Instances')
    ax.set_title('Class distribution after cleaning (stratified 70/30 split)')
    ax.legend()
    save_figure(fig, 'class_distribution_split.png')


def plot_tuning(key, spec, table, best):
    """
    Mean cross-validation accuracy (shaded band = +/- 1 std across folds)
    against one hyperparameter (x axis), with one line per value of a second
    one, and one panel per value of a third (if any). Any other tuned
    hyperparameter is held at its best value.
    """
    x_param, line_param, panel_param = spec['plot']
    panels = spec['grid'][panel_param] if panel_param else [None]
    x_values = spec['grid'][x_param]
    positions = np.arange(len(x_values))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels) + 1, 4),
                             sharey=True, squeeze=False)
    for ax, panel_value in zip(axes[0], panels):
        for line_value in spec['grid'][line_param]:
            means, stds = [], []
            for x_value in x_values:
                wanted = dict(best, **{x_param: x_value, line_param: line_value})
                if panel_param:
                    wanted[panel_param] = panel_value
                row = table[table['params'].apply(lambda p: p == wanted)].iloc[0]
                means.append(row['accuracy_mean'])
                stds.append(row['accuracy_std'])
            means, stds = np.array(means), np.array(stds)
            ax.plot(positions, means, marker='o', label=f'{line_param}={line_value}')
            ax.fill_between(positions, means - stds, means + stds, alpha=0.15)

        ax.set_xticks(positions, [str(v) for v in x_values])
        ax.set_xlabel(x_param)
        ax.set_title(f'{panel_param}={panel_value}' if panel_param else spec['name'])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel(f'{N_FOLDS}-fold CV accuracy')
    fig.suptitle(f'{spec["name"]}: cross-validation accuracy by hyperparameter')
    save_figure(fig, f'tuning_{key}.png')


def plot_confusion(key, spec, model, X_test, y_test):
    """26x26 confusion matrix on the test set (rows = true letter)."""
    predictions = np.asarray(model.predict(X_test))
    labels = list(model.classes_)
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, colorbar=False, cmap='Blues', values_format='d')
    ax.set_title(f'{spec["name"]} - test set confusion matrix '
                 f'(accuracy {accuracy_score(y_test, predictions):.3f})')
    save_figure(fig, f'confusion_{key}.png')


def plot_comparison(summary):
    """
    Accuracy of every classifier at each stage: default settings (CV), best
    settings (CV), retrained on the whole training set, and the test set.
    """
    stages = [('cv_default_accuracy', 'CV, default'),
              ('cv_best_accuracy', 'CV, tuned'),
              ('train_accuracy', 'Whole training set'),
              ('test_accuracy', 'Test set')]
    names = summary['classifier'].tolist()
    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (column, label) in enumerate(stages):
        errors = None
        if column.startswith('cv_'):
            errors = summary[column.replace('accuracy', 'std')]
        bars = ax.bar(x + (i - 1.5) * width, summary[column], width,
                      yerr=errors, capsize=3, label=label)
        ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel('Accuracy')
    ax.set_ylim(min(0.5, summary[[c for c, _ in stages]].min().min() - 0.05), 1.12)
    ax.set_title('Accuracy at each stage of training')
    ax.legend(fontsize=8, loc='upper center', ncol=4)
    ax.grid(axis='y', alpha=0.3)
    save_figure(fig, 'comparison_accuracy.png')


def plot_test_metrics(summary):
    """All test-set metrics side by side for every classifier."""
    names = summary['classifier'].tolist()
    x = np.arange(len(METRICS))
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(names):
        row = summary[summary['classifier'] == name].iloc[0]
        values = [row[f'test_{m}'] for m in METRICS]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, values, width, label=name)
        ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2)
    ax.set_xticks(x, ['Accuracy', 'Balanced acc.', 'Macro F1', 'ROC AUC (OvR)'])
    ax.set_ylim(0.5, 1.12)
    ax.set_title('Test set performance of the tuned classifiers')
    ax.legend(fontsize=8, loc='upper center', ncol=len(names))
    ax.grid(axis='y', alpha=0.3)
    save_figure(fig, 'comparison_test_metrics.png')


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------

def check_knn_against_sklearn(X_train, y_train, X_test):
    """
    Sanity check: our kNN should make the same predictions as sklearn's
    KNeighborsClassifier with the same settings. Small differences can only
    come from tied votes, which the two break differently.
    """
    print('\nChecking our kNN against sklearn:')
    for params in [{'n_neighbors': 1}, {'n_neighbors': 5},
                   {'n_neighbors': 5, 'metric': 'manhattan', 'weights': 'distance'}]:
        ours = KNNClassifier(**params).fit(X_train, y_train).predict(X_test)
        theirs = KNeighborsClassifier(algorithm='brute', **params).fit(X_train, y_train).predict(X_test)
        agreement = np.mean(np.asarray(ours) == theirs)
        print(f'  {params}: {agreement:.1%} identical predictions')


def run_classifier(key, X_train, y_train, X_test, y_test, folds, scaler):
    """Steps b) to f) of Task 7 for one classifier."""
    spec = CLASSIFIERS[key]
    print(f'\n=== {spec["name"]} ===')

    # c) baseline: default hyperparameters, cross-validated
    default_scores = cross_validate(spec, spec['default'], X_train, y_train, folds)
    print(f'Default settings: CV accuracy {default_scores["accuracy_mean"]:.4f} '
          f'(+/- {default_scores["accuracy_std"]:.4f})')

    # b) tune with 5-fold CV on the training set only
    print(f'Grid search over {len(all_configurations(spec["grid"]))} configurations:')
    table = grid_search(spec, X_train, y_train, folds)
    table.drop(columns='params').to_csv(os.path.join(RESULTS_DIR, f'cv_{key}.csv'), index=False)
    params = table.iloc[0]['params']
    best_scores = table.iloc[0]
    print(f'Best settings: {params}: CV accuracy {best_scores["accuracy_mean"]:.4f} '
          f'(+/- {best_scores["accuracy_std"]:.4f})')
    plot_tuning(key, spec, table, params)

    # d) retrain the best configuration on the whole training set
    start = time.perf_counter()
    model = build(spec, params).fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    train_scores = evaluate(model, X_train, y_train)

    # e) save it for a3_advGame.py
    path = save_model(key, model, params, scaler)
    print(f'Saved to {path}')

    # f) evaluate once on the unseen test set
    start = time.perf_counter()
    test_scores = evaluate(model, X_test, y_test)
    predict_ms = (time.perf_counter() - start) / len(y_test) * 1000
    print(f'Whole training set accuracy {train_scores["accuracy"]:.4f}, '
          f'test accuracy {test_scores["accuracy"]:.4f}')
    plot_confusion(key, spec, model, X_test, y_test)

    row = {'classifier': spec['name'], 'best_params': str(params),
           'cv_default_accuracy': default_scores['accuracy_mean'],
           'cv_default_std': default_scores['accuracy_std'],
           'cv_best_accuracy': best_scores['accuracy_mean'],
           'cv_best_std': best_scores['accuracy_std'],
           'fit_seconds': fit_seconds, 'predict_ms_per_sample': predict_ms}
    for metric in METRICS:
        row[f'cv_default_{metric}'] = default_scores[f'{metric}_mean']
        row[f'cv_best_{metric}'] = best_scores[f'{metric}_mean']
        row[f'train_{metric}'] = train_scores[metric]
        row[f'test_{metric}'] = test_scores[metric]
    return row


def main(model_keys):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # MLP configurations that stop at max_iter are still valid results
    warnings.filterwarnings('ignore', category=ConvergenceWarning)

    # a) the same cleaned, normalised, stratified 70/30 split and scaling
    #    (fitted on the training set only) for every classifier
    X_train, X_test, y_train, y_test = load_dataset()
    print(f'\nTraining set {X_train.shape}, test set {X_test.shape}')
    plot_class_distribution(y_train, y_test)
    scaler = deployment_scaler(X_train)

    # One fixed set of stratified folds, shared by every classifier
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(X_train, y_train))

    if 'knn' in model_keys:
        check_knn_against_sklearn(X_train, y_train, X_test)

    rows = [run_classifier(key, X_train, y_train, X_test, y_test, folds, scaler)
            for key in model_keys]
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS_DIR, 'summary.csv'), index=False)
    plot_comparison(summary)
    plot_test_metrics(summary)

    # h) compare
    columns = ['classifier', 'cv_default_accuracy', 'cv_best_accuracy',
               'train_accuracy', 'test_accuracy', 'test_balanced_accuracy',
               'test_f1_macro', 'test_roc_auc_ovr', 'predict_ms_per_sample']
    print('\n=== Summary ===')
    print(summary[columns].round(4).to_string(index=False))
    winner = summary.sort_values(['cv_best_accuracy', 'cv_best_f1_macro'],
                                 ascending=False).iloc[0]['classifier']
    print(f'\nBest by tuned cross-validation accuracy: {winner}')
    print(f'Tables in {RESULTS_DIR}/, graphs in {FIGURES_DIR}/, models in {MODELS_DIR}/')


def tester():
    """Run the full pipeline (all classifiers, or a chosen subset)."""
    parser = argparse.ArgumentParser(description=__doc__.split('Run:')[0])
    parser.add_argument('--models', nargs='+', choices=list(CLASSIFIERS),
                        default=list(CLASSIFIERS), help='classifiers to run')
    main(parser.parse_args().models)


if __name__ == '__main__':
    tester()