"""
Exact prediction-pattern enumeration on binary features, following the
evaluation in "Model Class and Feature Availability in Predictive Multiplicity".

  - Records are grouped by identical binary feature vector; groups are sorted in
    lexicographic order of their feature values.
  - A pattern is the vector of hard predictions on the records; each distinct
    vector is counted once.
  - a(p) = sample accuracy, a* = best accuracy in the condition,
    p* = the lexicographically first optimal pattern (in sorted group order).
  - P_eps = {p : a* - a(p) <= eps}, eps in percentage points.
  - Ambiguity and discrepancy relative to p* (Marx, Calmon & Ustun, 2020), with
    disagreement weighted by the number of records in each group.

Model classes
  tree    decision trees of depth at most two (constant leaves combined with all
          allowable binary splits)
  linear  linear classifiers on two binary features: all 16 patterns on the four
          input combinations except the two diagonal (XOR / XNOR) patterns
"""

import itertools

import numpy as np


# ---------------------------------------------------------------------------
# Patterns on the full grid of binary inputs
# ---------------------------------------------------------------------------
def binary_grid(d):
    """All 2^d binary vectors in lexicographic order."""
    return np.array(list(itertools.product([0, 1], repeat=d)), dtype=np.int8)


def tree_grid_patterns(d):
    """Predictions of every depth-<=2 tree on every point of the binary grid.

    Returns an array (n_trees, 2^d) with duplicate rows removed.
    """
    grid = binary_grid(d)
    G = len(grid)
    out = [np.zeros(G, np.int8), np.ones(G, np.int8)]           # depth 0: constant leaves

    def subtrees(exclude):
        """Depth-<=1 subtrees: a constant leaf, or one split with two leaves."""
        subs = [np.zeros(G, np.int8), np.ones(G, np.int8)]
        for k in range(d):
            if k == exclude:
                continue
            for a, b in itertools.product([0, 1], repeat=2):
                subs.append(np.where(grid[:, k] == 0, a, b).astype(np.int8))
        return subs

    for j in range(d):                                         # root split on feature j
        subs = subtrees(j)
        for left, right in itertools.product(subs, repeat=2):
            out.append(np.where(grid[:, j] == 0, left, right).astype(np.int8))
    return np.unique(np.array(out), axis=0)


def linear_grid_patterns(d):
    """Linear classifiers on two binary features: every labeling of the 4 grid
    points except XOR (0,1,1,0) and XNOR (1,0,0,1)."""
    if d != 2:
        raise ValueError("the linear class is implemented for two binary features")
    pats = [np.array(p, np.int8) for p in itertools.product([0, 1], repeat=4)]
    pats = [p for p in pats if tuple(p) not in {(0, 1, 1, 0), (1, 0, 0, 1)}]
    return np.array(pats)


GRID_PATTERNS = {"tree": tree_grid_patterns, "linear": linear_grid_patterns}


# ---------------------------------------------------------------------------
# Grouping records and evaluating patterns
# ---------------------------------------------------------------------------
def group_records(X, y):
    """Distinct feature vectors (sorted), their record counts and positive counts."""
    X = np.asarray(X, dtype=np.int8)
    y = np.asarray(y)
    groups, inverse = np.unique(X, axis=0, return_inverse=True)   # lexicographic order
    inverse = inverse.ravel()
    n_g = np.bincount(inverse, minlength=len(groups))
    k_g = np.bincount(inverse, weights=y, minlength=len(groups)).astype(int)
    return groups, n_g, k_g


def grid_index(groups):
    """Position of each group in the lexicographic binary grid."""
    d = groups.shape[1]
    weights = 2 ** np.arange(d - 1, -1, -1)
    return groups @ weights


def sample_patterns(model_class, groups):
    """Distinct prediction patterns on the observed groups, plus one full-grid
    pattern per distinct sample pattern (used to predict on new records)."""
    full = GRID_PATTERNS[model_class](groups.shape[1])
    on_sample = full[:, grid_index(groups)]
    uniq, first = np.unique(on_sample, axis=0, return_index=True)  # sorted lexicographically
    return uniq, full[first]


def evaluate(model_class, X, y, eps_list_pp=(0, 0.5, 1, 2), X_test=None, y_test=None):
    """Ambiguity / discrepancy at each tolerance (eps in percentage points).

    Returns a list of dicts. If X_test is given, the patterns selected on (X, y)
    are also applied to the test records (held-out ambiguity and discrepancy).
    """
    groups, n_g, k_g = group_records(X, y)
    n = int(n_g.sum())
    pats, full = sample_patterns(model_class, groups)
    correct = pats @ k_g + (1 - pats) @ (n_g - k_g)              # records predicted correctly
    best = correct.max()
    ref = int(np.flatnonzero(correct == best)[0])                # lexicographically first optimum

    # single-group flip cost (in records) relative to the reference pattern
    flip_cost = np.where(pats[ref] == 1, 2 * k_g - n_g, n_g - 2 * k_g)

    if X_test is not None:
        Xt = np.asarray(X_test, dtype=np.int8)
        weights = 2 ** np.arange(Xt.shape[1] - 1, -1, -1)
        t_idx = Xt @ weights
        test_pred = full[:, t_idx]                                 # (patterns, n_test)
        y_test = np.asarray(y_test)

    rows = []
    for eps in eps_list_pp:
        in_set = (best - correct) * 100 <= eps * n + 1e-9
        diff = pats[in_set] != pats[ref]                           # (patterns in set, groups)
        row = {
            "eps_pp": eps,
            "best_accuracy": best / n,
            "n_patterns": int(in_set.sum()),
            "ambiguity": float((diff.any(axis=0) * n_g).sum() / n),
            "discrepancy": float((diff @ n_g).max() / n),
            # Groups whose own flip costs at most eps. Equals ambiguity exactly when the
            # class can flip each group independently; otherwise an upper bound.
            "single_flip_prediction": float(n_g[flip_cost * 100 <= eps * n + 1e-9].sum() / n),
            "n": n,
        }
        if X_test is not None:
            tdiff = test_pred[in_set] != test_pred[ref]
            row["test_ambiguity"] = float(tdiff.any(axis=0).mean())
            row["test_discrepancy"] = float(tdiff.mean(axis=1).max())
            row["test_accuracy_reference"] = float(np.mean(test_pred[ref] == y_test))
        rows.append(row)
    return rows


def group_table(X, y):
    """Per-group sizes, labels, minority share and cost to flip the majority prediction."""
    groups, n_g, k_g = group_records(X, y)
    n = n_g.sum()
    minority = np.minimum(k_g, n_g - k_g)
    return [{
        "group": "".join(map(str, g)), "records": int(m), "positives": int(k),
        "minority_share": float(mi / m), "flip_cost_records": int(abs(2 * k - m)),
        "flip_cost_pp": float(100 * abs(2 * k - m) / n),
    } for g, m, k, mi in zip(groups, n_g, k_g, minority)]
