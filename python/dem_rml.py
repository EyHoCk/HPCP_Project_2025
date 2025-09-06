# HPCP_Project_2025/python/dem_rml.py
"""
dem_rml.py
A practical Regularized Maximum-Likelihood style DEM solver wrapper.

Provides:
    dem_rml(dn, edn, exptime, tr_rml, tresp_logt, tresp_dlogt, ...)
returns:
    dem (nt,)           : recovered DEM (cm^-5 K^-1 or whatever units your responses imply)
    dem_error (nt,)     : estimated errors (formal; approximate)
    r_pixel (nf,)       : reconstructed counts (R @ dem)
"""

from __future__ import annotations
import numpy as np
from scipy import linalg
from scipy.optimize import lsq_linear

def _build_L(nt: int, order: int = 1) -> np.ndarray:
    """Construct regularization operator L (finite-difference)."""
    if order == 0:
        return np.eye(nt)
    elif order == 1:
        L = -np.eye(nt) + np.eye(nt, k=1)
        return L[:-1, :].astype(float)
    elif order == 2:
        L = np.eye(nt) - 2.0 * np.eye(nt, k=1) + np.eye(nt, k=2)
        return L[:-2, :].astype(float)
    else:
        raise ValueError("order must be 0, 1, or 2")


def dem_rml(dn: np.ndarray,
            edn: np.ndarray,
            exptime: float,
            tr_rml: np.ndarray,
            tresp_logt: np.ndarray,
            tresp_dlogt: np.ndarray,
            silent: bool = False,
            order: int = 1,
            reg_init: float = 1e-3,
            reg_factor: float = 2.0,
            max_iter: int = 25,
            chi2_target: float = 1.0,
            tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Regularized NNLS DEM solver.

    Parameters
    ----------
    dn : (nf,) array
        Observed DN (data).
    edn : (nf,) array
        Uncertainties on DN.
    exptime : float
        Exposure time (used if responses expect per-second scaling).
    tr_rml : (nf, nt) array
        Response matrix: DN (or counts) contribution per unit DEM at each temperature bin.
    tresp_logt : (nt,) array
        Log10(T) centers (only used for shapes; not critical).
    tresp_dlogt : (nt,) array
        Delta log10(T) bin widths.
    silent : bool
        If True, suppress iteration prints.
    order, reg_init, reg_factor, max_iter, chi2_target, tol : tuning params.

    Returns
    -------
    dem : (nt,) array
        Recovered DEM (non-negative).
    dem_error : (nt,) array
        Estimated formal errors (approximate).
    r_pixel : (nf,) array
        Reconstructed DN: R @ dem.
    """
    # Basic checks
    dn = np.asarray(dn).astype(float).ravel()
    edn = np.asarray(edn).astype(float).ravel()
    R = np.asarray(tr_rml).astype(float)
    nt = R.shape[1]
    nf = R.shape[0]

    if dn.shape[0] != nf or edn.shape[0] != nf:
        raise ValueError("Dimensions mismatch: dn/edn length must equal number of rows in tr_rml")

    if tresp_logt.shape[0] != nt or tresp_dlogt.shape[0] != nt:
        raise ValueError("tresp_logt/tresp_dlogt length must match tr_rml columns")

    # Protect against bad input
    if np.any(~np.isfinite(R)) or np.any(~np.isfinite(dn)) or np.any(~np.isfinite(edn)):
        raise ValueError("Non-finite values present in inputs (R, dn, or edn)")

    # Weight the data by uncertainties
    w = 1.0 / (edn + 1e-20)
    Rw = R * w[:, None]
    bw = dn * w

    # Build regularization operator
    L = _build_L(nt, order=order)

    # Initial guess: small positive value
    x0 = np.maximum(1e-20, np.linalg.lstsq(R, dn, rcond=None)[0])
    if np.any(x0 < 0):
        x0 = np.abs(x0)

    # iterative increase of regularization until chi2_target reached
    reg = float(reg_init)
    prev_chi2 = np.inf
    dem = None
    dem_err = np.zeros(nt)
    for it in range(max_iter):
        # Form augmented system: [Rw; sqrt(reg)*L] x = [bw; 0]
        A_aug = np.vstack([Rw, np.sqrt(reg) * L])
        b_aug = np.concatenate([bw, np.zeros(L.shape[0])])

        # Solve non-negative least squares with bounds
        res = lsq_linear(A_aug, b_aug, bounds=(0, np.inf), max_iter=500, tol=1e-8, lsmr_tol='auto', verbose=0)
        x = res.x

        # compute chi2 on original (not augmented) system
        r = dn - R.dot(x)
        chi2 = np.sum((r / (edn + 1e-20)) ** 2)
        dof = max(1, nf - nt)  # approximate degrees of freedom
        red_chi2 = chi2 / dof

        if not silent:
            print(f"[dem_rml] iter {it+1}: reg={reg:.3e}, chi2={chi2:.3e}, red_chi2={red_chi2:.3f}")

        # check convergence (target or relative improvement)
        if abs(prev_chi2 - chi2) / (prev_chi2 + 1e-20) < tol:
            dem = x
            prev_chi2 = chi2
            break

        if red_chi2 <= chi2_target:
            dem = x
            prev_chi2 = chi2
            break

        # otherwise increase regularization and continue
        prev_chi2 = chi2
        reg *= reg_factor

    if dem is None:
        dem = x  # last solution

    # Estimate formal errors via covariance approximation:
    # Cov ~ inv(Rw^T Rw + reg * L^T L)
    # Use pseudo-inverse in case matrix is singular.
    try:
        RtR = Rw.T.dot(Rw)
        LtL = L.T.dot(L)
        A_cov = RtR + reg * LtL
        # Use stable solver
        cov = linalg.pinv(A_cov)
        dem_err = np.sqrt(np.abs(np.diag(cov))) * np.sqrt(max(1.0, prev_chi2 / dof))
    except Exception:
        dem_err = np.sqrt(np.maximum(dem, 0.0)) * 0.1  # fallback heuristic

    # reconstructed pixel DN
    r_pixel = R.dot(dem)

    return dem, dem_err, r_pixel
