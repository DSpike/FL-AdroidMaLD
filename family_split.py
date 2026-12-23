"""
Family-disjoint evaluation protocol for CCCS-CIC-AndMal-2020.

WHY THIS EXISTS
The 164 malware families in this dataset are nested inside its 12 categories.
A stratified random row split therefore leaves close relatives of nearly every
test sample in the training set, so a model can score well by recognising
families it has already seen rather than by learning category-level behaviour.
The effect is large and measurable: a 1-nearest-neighbour classifier, which
performs no training at all, reaches 94.56% macro-F1 under a random split and
59.93% when families are held out. Gradient boosting falls from 99.13% to
87.66%.

Detecting previously unseen malware families is the deployment question, so
this module provides the split that asks it.

SELF-CONTAINED BY DESIGN. It does not import federated_data_distribution, so it
can be developed and tested while experiments using that module are running.
Integration is a separate step.

Usage:
    from family_split import load_with_families, family_disjoint_split
    X, y, fam, feat, classes, le = load_with_families(CSV)
    tr, te = family_disjoint_split(y, fam, test_frac=0.2, random_state=42)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_with_families(data_path, label_col='Category', family_col='Family'):
    """Load features, category labels AND family labels.

    Structurally absent cells are filled with zero, matching the corrected
    behaviour of federated_data_distribution.load_and_prepare. They are not
    missing data: the dataset is assembled from per-category files whose column
    sets differ, so an empty cell means the feature was all-zero in that
    category's source file. Mean-imputing them made the label recoverable from
    the missingness pattern alone.
    """
    df = pd.read_csv(data_path)
    if family_col not in df.columns:
        raise ValueError("'%s' column absent; family-disjoint splitting needs it"
                         % family_col)
    feature_cols = [c for c in df.columns if c not in (label_col, family_col)]
    X = df[feature_cols].fillna(0.0).values
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].values)
    fam = df[family_col].astype(str).values
    return X, y, fam, feature_cols, le.classes_, le


def family_disjoint_split(y, fam, test_frac=0.2, random_state=42,
                          min_train_families=1):
    """Hold out whole families, stratified within each category.

    For every category, a fraction of its families is assigned entirely to the
    test side. No family appears on both sides, so every test sample belongs to
    a family the model has never seen.

    A category contributes to the test set only if it retains at least
    `min_train_families` families for training; categories with a single family
    cannot be split this way and stay wholly in training, which is reported by
    `split_report` rather than hidden.

    Returns (train_idx, test_idx) as integer arrays.
    """
    rng = np.random.RandomState(random_state)
    test_families = []
    for c in np.unique(y):
        fams = np.unique(fam[y == c])
        n_test = int(round(test_frac * len(fams)))
        n_test = min(n_test, max(0, len(fams) - min_train_families))
        if n_test > 0:
            test_families.extend(rng.choice(fams, size=n_test, replace=False))
    test_mask = np.isin(fam, test_families)
    return np.where(~test_mask)[0], np.where(test_mask)[0]


def split_report(y, fam, train_idx, test_idx, class_names=None):
    """Describe the split, including anything that would invalidate it."""
    lines, ok = [], True
    overlap = set(fam[train_idx]) & set(fam[test_idx])
    lines.append("families: %d train, %d test, %d overlapping"
                 % (len(set(fam[train_idx])), len(set(fam[test_idx])), len(overlap)))
    if overlap:
        ok = False
        lines.append("  ERROR: family overlap breaks the protocol -> %s"
                     % sorted(overlap)[:5])
    lines.append("samples : %d train, %d test (%.1f%% held out)"
                 % (len(train_idx), len(test_idx),
                    100.0 * len(test_idx) / (len(train_idx) + len(test_idx))))
    missing = []
    for c in np.unique(y):
        n_tr = int(np.sum(y[train_idx] == c))
        n_te = int(np.sum(y[test_idx] == c))
        nm = class_names[c] if class_names is not None else str(c)
        if n_te == 0:
            missing.append(nm)
        lines.append("  %-16s train %5d  test %5d  (%d families -> %d train / %d test)"
                     % (nm, n_tr, n_te,
                        len(np.unique(fam[y == c])),
                        len(np.unique(fam[train_idx][y[train_idx] == c])),
                        len(np.unique(fam[test_idx][y[test_idx] == c])) if n_te else 0))
    if missing:
        lines.append("  NOTE: absent from test (too few families to split): %s"
                     % ", ".join(missing))
    return ok, "\n".join(lines)


if __name__ == '__main__':
    CSV = r"C:\Users\Dspike\Documents\FL-AdroidMaLD\normalized_dataset\combined_dataset.csv"
    X, y, fam, feat, classes, le = load_with_families(CSV)
    print("loaded %d samples, %d features, %d categories, %d families\n"
          % (X.shape[0], X.shape[1], len(classes), len(np.unique(fam))))
    for seed in (42, 123, 456):
        tr, te = family_disjoint_split(y, fam, 0.2, seed)
        ok, rep = split_report(y, fam, tr, te, classes)
        print("--- seed %d --- %s" % (seed, "OK" if ok else "INVALID"))
        print(rep)
        print()
