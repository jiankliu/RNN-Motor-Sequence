"""Schur / non-normality analysis for trained recurrent weights (Murphy & Miller 2009)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.linalg import schur


@dataclass(frozen=True)
class EIBlockStats:
    n_excitatory: int
    n_inhibitory: int
    fro_ee: float
    fro_ei: float
    fro_ie: float
    fro_ii: float
    fro_ei_over_ee: float
    fro_ie_over_ee: float
    fro_cross_over_ee: float


@dataclass(frozen=True)
class SchurNonnormalStats:
    henrici_departure: float
    feedforward_fro: float
    feedforward_ratio: float
    spectral_radius: float
    diff_to_sum_ff_fro: float
    diff_to_sum_ff_ratio: float
    sum_to_diff_ff_fro: float
    n_schur_modes: int
    n_sum_like: int
    n_diff_like: int
    ei_blocks: EIBlockStats


def henrici_departure(j: np.ndarray) -> float:
    """Henrici departure from normality: ||J*J - JJ*||_F / ||JJ*||_F."""
    j_star = j.conj().T
    num = np.linalg.norm(j_star @ j - j @ j_star, ord="fro")
    den = np.linalg.norm(j @ j_star, ord="fro")
    return float(num / max(den, 1e-12))


def _sum_diff_patterns(n_exc: int, n_inh: int) -> tuple[np.ndarray, np.ndarray]:
    n = n_exc + n_inh
    sum_pat = np.zeros(n, dtype=float)
    diff_pat = np.zeros(n, dtype=float)
    if n_exc > 0:
        sum_pat[:n_exc] = 1.0 / n_exc
        diff_pat[:n_exc] = 1.0 / n_exc
    if n_inh > 0:
        sum_pat[n_exc:] = 1.0 / n_inh
        diff_pat[n_exc:] = -1.0 / n_inh
    sum_pat /= max(np.linalg.norm(sum_pat), 1e-12)
    diff_pat /= max(np.linalg.norm(diff_pat), 1e-12)
    return sum_pat, diff_pat


def _classify_schur_modes(q: np.ndarray, exc_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (sum_like, diff_like) over Schur mode columns."""
    exc_idx = np.where(exc_mask)[0]
    n_exc = int(exc_idx.size)
    n_inh = int((~exc_mask).sum())
    sum_pat, diff_pat = _sum_diff_patterns(n_exc, n_inh)

    # Reorder J (and Q) as [E, I] before calling this helper.
    sum_scores = np.abs(q.T @ sum_pat)
    diff_scores = np.abs(q.T @ diff_pat)
    sum_like = sum_scores >= diff_scores
    diff_like = ~sum_like
    return sum_like, diff_like


def ei_block_stats(j: np.ndarray, exc_mask: np.ndarray) -> EIBlockStats:
    """Frobenius norms of E/I blocks after [E, I] reordering."""
    exc_idx = np.where(exc_mask)[0]
    inh_idx = np.where(~exc_mask)[0]
    order = np.concatenate([exc_idx, inh_idx])
    b = j[np.ix_(order, order)]
    n_exc = exc_idx.size
    j_ee = b[:n_exc, :n_exc]
    j_ei = b[:n_exc, n_exc:]
    j_ie = b[n_exc:, :n_exc]
    j_ii = b[n_exc:, n_exc:]
    fro_ee = float(np.linalg.norm(j_ee, ord="fro"))
    fro_ei = float(np.linalg.norm(j_ei, ord="fro"))
    fro_ie = float(np.linalg.norm(j_ie, ord="fro"))
    fro_ii = float(np.linalg.norm(j_ii, ord="fro"))
    return EIBlockStats(
        n_excitatory=int(n_exc),
        n_inhibitory=int(inh_idx.size),
        fro_ee=fro_ee,
        fro_ei=fro_ei,
        fro_ie=fro_ie,
        fro_ii=fro_ii,
        fro_ei_over_ee=fro_ei / max(fro_ee, 1e-12),
        fro_ie_over_ee=fro_ie / max(fro_ee, 1e-12),
        fro_cross_over_ee=(fro_ei + fro_ie) / max(fro_ee, 1e-12),
    )


def schur_feedforward_matrix(j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real Schur decomposition J = Q T Q^T; return upper-quasi-T and Q."""
    t, q = schur(j, output="real")
    return t, q


def analyze_schur_nonnormal(j: np.ndarray, exc_mask: np.ndarray | None) -> SchurNonnormalStats:
    """Schur-based non-normality and Murphy-Miller diff→sum feedforward stats."""
    if exc_mask is None or (~exc_mask).sum() == 0:
        t, q = schur_feedforward_matrix(j)
        ff = np.triu(t, k=1)
        ff_fro = float(np.linalg.norm(ff, ord="fro"))
        j_fro = float(np.linalg.norm(j, ord="fro"))
        eta = henrici_departure(j)
        eigs = np.linalg.eigvals(j)
        sr = float(np.max(np.abs(eigs)))
        blocks = EIBlockStats(
            n_excitatory=int(j.shape[0]),
            n_inhibitory=0,
            fro_ee=float(np.linalg.norm(j, ord="fro")),
            fro_ei=0.0,
            fro_ie=0.0,
            fro_ii=0.0,
            fro_ei_over_ee=0.0,
            fro_ie_over_ee=0.0,
            fro_cross_over_ee=0.0,
        )
        return SchurNonnormalStats(
            henrici_departure=eta,
            feedforward_fro=ff_fro,
            feedforward_ratio=ff_fro / max(j_fro, 1e-12),
            spectral_radius=sr,
            diff_to_sum_ff_fro=0.0,
            diff_to_sum_ff_ratio=0.0,
            sum_to_diff_ff_fro=0.0,
            n_schur_modes=q.shape[1],
            n_sum_like=0,
            n_diff_like=0,
            ei_blocks=blocks,
        )

    exc_idx = np.where(exc_mask)[0]
    inh_idx = np.where(~exc_mask)[0]
    order = np.concatenate([exc_idx, inh_idx])
    j_ord = j[np.ix_(order, order)]
    exc_ord = np.zeros(j.shape[0], dtype=bool)
    exc_ord[: exc_idx.size] = True

    t, q = schur_feedforward_matrix(j_ord)
    ff = np.triu(t, k=1)
    ff_fro = float(np.linalg.norm(ff, ord="fro"))
    j_fro = float(np.linalg.norm(j_ord, ord="fro"))
    eta = henrici_departure(j_ord)

    sum_like, diff_like = _classify_schur_modes(q, exc_ord)
    n_modes = q.shape[1]

    diff_to_sum = 0.0
    sum_to_diff = 0.0
    for i in range(n_modes):
        for k in range(i + 1, n_modes):
            # Upper triangle T[i,k]: feedforward from Schur mode k to mode i (k > i).
            val = abs(t[i, k])
            if diff_like[k] and sum_like[i]:
                diff_to_sum += val * val
            if sum_like[k] and diff_like[i]:
                sum_to_diff += val * val
    diff_to_sum_fro = float(np.sqrt(diff_to_sum))
    sum_to_diff_fro = float(np.sqrt(sum_to_diff))

    eigs = np.linalg.eigvals(j_ord)
    sr = float(np.max(np.abs(eigs)))

    blocks = ei_block_stats(j, exc_mask)
    return SchurNonnormalStats(
        henrici_departure=eta,
        feedforward_fro=ff_fro,
        feedforward_ratio=ff_fro / max(j_fro, 1e-12),
        spectral_radius=sr,
        diff_to_sum_ff_fro=diff_to_sum_fro,
        diff_to_sum_ff_ratio=diff_to_sum_fro / max(ff_fro, 1e-12),
        sum_to_diff_ff_fro=sum_to_diff_fro,
        n_schur_modes=n_modes,
        n_sum_like=int(sum_like.sum()),
        n_diff_like=int(diff_like.sum()),
        ei_blocks=blocks,
    )


def schur_stats_to_dict(stats: SchurNonnormalStats) -> dict[str, Any]:
    out = asdict(stats)
    out["ei_blocks"] = asdict(stats.ei_blocks)
    return out
