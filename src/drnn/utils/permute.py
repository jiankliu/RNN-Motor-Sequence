"""Cluster-based permutation testing (Maris & Oostenveld 2007)."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from scipy.ndimage import label


def permutest(
    trial_group_1,
    trial_group_2,
    dependent_samples=True,
    p_threshold=0.05,
    num_permutations=1000,
    two_sided=False,
    num_clusters=float("inf"),
    final_p_threshold=0.05,
    bonferroni_correction=False,
):
    """
    Permutation test for dependent or independent measures of 1-D or 2-D data.
    Based on Maris & Oostenveld 2007.
    """
    if trial_group_1.ndim not in [2, 3] or trial_group_2.ndim not in [2, 3]:
        raise ValueError("Input arrays must be 2D or 3D")

    if trial_group_1.ndim == 2:
        trial_group_1 = trial_group_1[:, np.newaxis, :]
        trial_group_2 = trial_group_2[:, np.newaxis, :]

    num_data_points_x, num_data_points_y, num_trials_1 = trial_group_1.shape
    _, _, num_trials_2 = trial_group_2.shape

    if dependent_samples:
        if not np.array_equal(trial_group_1.shape, trial_group_2.shape):
            raise ValueError("Dependent samples must have identical dimensions")
        num_trials = num_trials_1
    else:
        if not np.array_equal(trial_group_1.shape[:2], trial_group_2.shape[:2]):
            raise ValueError("Independent samples must have identical dimensions except for trials")

    if dependent_samples:
        max_num_permutations = 2**num_trials
    else:
        from scipy.special import comb

        max_num_permutations = int(comb(num_trials_1 + num_trials_2, num_trials_1))

    if num_permutations > max_num_permutations:
        warnings.warn(f"Only {max_num_permutations} permutations possible. Using this value instead.")
        num_permutations = max_num_permutations

    if dependent_samples:
        t_threshold = abs(stats.t.ppf(p_threshold, num_trials - 1))
    else:
        t_threshold = abs(stats.t.ppf(p_threshold, num_trials_1 + num_trials_2 - 1))

    def simple_ttest(x, m=0):
        sample_size = x.shape[-1]
        x_mean = np.mean(x, axis=-1)
        x_std = np.std(x, axis=-1, ddof=1)
        ser = x_std / np.sqrt(sample_size)
        return (x_mean - m) / ser

    def simple_ttest2(x1, x2):
        n1, n2 = x1.shape[-1], x2.shape[-1]
        mean1, mean2 = np.mean(x1, axis=-1), np.mean(x2, axis=-1)
        var1, var2 = np.var(x1, axis=-1, ddof=1), np.var(x2, axis=-1, ddof=1)
        se = np.sqrt(var1 / n1 + var2 / n2)
        return (mean1 - mean2) / se

    if dependent_samples:
        perm_vectors = np.random.choice([-1, 1], size=(num_permutations, num_trials))
    else:
        perm_vectors = np.zeros((num_permutations, num_trials_1 + num_trials_2))
        for p in range(num_permutations):
            perm_vectors[p, np.random.choice(num_trials_1 + num_trials_2, num_trials_2, replace=False)] = 1

    if dependent_samples:
        t_values = simple_ttest(trial_group_1 - trial_group_2)
    else:
        t_values = simple_ttest2(trial_group_1, trial_group_2)

    clusters = []
    t_sums = []

    pos_clusters, _ = label(t_values > t_threshold)
    for i in range(1, pos_clusters.max() + 1):
        cluster_mask = pos_clusters == i
        clusters.append(np.where(cluster_mask))
        t_sums.append(np.sum(t_values[cluster_mask]))

    if two_sided:
        neg_clusters, _ = label(t_values < -t_threshold)
        for i in range(1, neg_clusters.max() + 1):
            cluster_mask = neg_clusters == i
            clusters.append(np.where(cluster_mask))
            t_sums.append(np.sum(t_values[cluster_mask]))

    t_sums = np.array(t_sums)
    permutation_distribution = np.zeros(num_permutations)

    for p in range(num_permutations):
        if dependent_samples:
            perm_data = (trial_group_1 - trial_group_2) * perm_vectors[p][np.newaxis, np.newaxis, :]
            perm_t_values = simple_ttest(perm_data)
        else:
            mask = perm_vectors[p] == 1
            perm_t_values = simple_ttest2(
                np.concatenate([trial_group_1, trial_group_2], axis=-1)[:, :, mask],
                np.concatenate([trial_group_1, trial_group_2], axis=-1)[:, :, ~mask],
            )

        pos_clusters, _ = label(perm_t_values > t_threshold)
        neg_clusters, _ = label(perm_t_values < -t_threshold)

        perm_t_sums = []

        for i in range(1, pos_clusters.max() + 1):
            perm_t_sums.append(np.sum(perm_t_values[pos_clusters == i]))

        if two_sided:
            for i in range(1, neg_clusters.max() + 1):
                perm_t_sums.append(np.sum(perm_t_values[neg_clusters == i]))

        if perm_t_sums:
            if two_sided:
                permutation_distribution[p] = max(abs(np.array(perm_t_sums)))
            else:
                permutation_distribution[p] = max(np.array(perm_t_sums))

    p_values = np.zeros(len(clusters))
    for i in range(min(num_clusters, len(clusters))):
        if two_sided:
            p_values[i] = (np.sum(permutation_distribution >= abs(t_sums[i])) + 1) / (num_permutations + 1)
        else:
            p_values[i] = (np.sum(permutation_distribution >= t_sums[i]) + 1) / (num_permutations + 1)

    if bonferroni_correction:
        p_values = p_values * bonferroni_correction

    passed_index = np.where(p_values < final_p_threshold)[0]
    clusters = [clusters[c] for c in passed_index]
    p_values = p_values[passed_index]
    t_sums = t_sums[passed_index]
    permutation_distribution = permutation_distribution[passed_index]

    return clusters, p_values, t_sums, permutation_distribution
