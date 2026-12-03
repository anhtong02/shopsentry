"""Drift metrics: compare a feature's distribution now vs. a reference (training) set.

Two methods, so we can compare them:
- PSI (Population Stability Index): bucket the data, compare % per bucket.
  Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
- KS statistic: biggest gap between the two cumulative distributions (0 to 1).
  No buckets needed. We use the statistic, not the p-value, because with
  thousands of rows the p-value calls almost any tiny difference "significant".
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4  # stops log(0) when a bucket is empty


def make_bucket_edges(reference: np.ndarray, n_buckets: int = 10) -> np.ndarray:
    """Bucket edges built from the reference data.

    - Few distinct values (e.g. has_payment is only 0/1): one bucket per value,
      split at the midpoints. Quantiles would collapse into a single bucket here.
    - Otherwise: quantile buckets, each holding ~1/n of reference rows.
      np.unique drops repeated edges (zero-heavy features just get fewer buckets).
    - Outer edges are -inf/+inf so live values outside the training range
      still land in a bucket instead of being dropped.
    """
    uniq = np.unique(reference)
    
    if len(uniq) <= n_buckets:
        mids = (uniq[:-1] + uniq[1:]) / 2
        return np.concatenate([[-np.inf], mids, [np.inf]])
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_buckets + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def bucket_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Fraction of values falling in each bucket."""
    counts, _ = np.histogram(values, bins=edges)
    return counts / max(len(values), 1)


def psi(reference: np.ndarray, current: np.ndarray, n_buckets: int = 10) -> float:
    edges = make_bucket_edges(reference, n_buckets)
    ref = np.clip(bucket_shares(reference, edges), EPS, None)
    cur = np.clip(bucket_shares(current, edges), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI for text categories (e.g. payment_method = ACH / card / RTP).

    Each category is its own bucket. Categories that never appeared in the
    reference are pooled into one "__unseen__" bucket, so a brand-new value
    (a new payment method, a new device type) still shows up as drift.
    """
    ref_cats = set(reference.dropna().unique())
    ref = reference.value_counts(normalize=True)
    cur = current.where(current.isin(ref_cats), "__unseen__").value_counts(normalize=True)
    buckets = ref.index.union(cur.index)
    ref = np.clip(ref.reindex(buckets, fill_value=0).to_numpy(), EPS, None)
    cur = np.clip(cur.reindex(buckets, fill_value=0).to_numpy(), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def ks_stat(reference: np.ndarray, current: np.ndarray) -> float:
    return float(ks_2samp(reference, current).statistic)


def drift_table(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    bucket_options: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """One row per feature: PSI at several bucket counts, plus KS.

    Text (categorical) columns get categorical PSI only: buckets are the
    categories themselves, and KS doesn't apply because categories have no order.
    """
    rows = []
    for f in features:
        if not pd.api.types.is_numeric_dtype(reference[f]):
            p = round(psi_categorical(reference[f], current[f]), 3)
            row = {"feature": f, "type": "categorical"}
            row.update({f"psi_{n}": p for n in bucket_options})
            row["ks"] = None
            rows.append(row)
            continue
        ref = reference[f].dropna().to_numpy(dtype=float)
        cur = current[f].dropna().to_numpy(dtype=float)
        row = {"feature": f, "type": "numeric"}
        for n in bucket_options:
            row[f"psi_{n}"] = round(psi(ref, cur, n), 3)
        row["ks"] = round(ks_stat(ref, cur), 3)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(f"psi_{bucket_options[1]}", ascending=False)