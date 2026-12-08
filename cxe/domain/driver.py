"""Global temperature driver: annual global-mean surface temperature as a response to forcing.

The emulator needs, for any scenario, the forced part of global-mean temperature (GMST) from the forcings alone.
Greenhouse-gas effective radiative forcing (ERF) uses the standard simplified expressions (Myhre et al. 1998;
IPCC AR5 WG1 Table 8.SM.1), with fixed coefficients so nothing about them is fitted. The temperature response is a
linear two-timescale impulse response to that ERF plus an aerosol term driven by global-mean SO2, fitted by least
squares on the training runs (historical and the training SSPs):

    T(t) = c + a_fast * (F * k_fast)(t) + a_slow * (F * k_slow)(t) + b * (S * k_fast)(t)

where ``*`` is a causal convolution with a normalised exponential kernel of the given e-folding time in years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array

# Pre-industrial reference concentrations (mol/mol), taken from the 1850 values of the historical run at fit time.
CO2_COEFF = 5.35  # W m-2 per ln(C / C0)
CH4_COEFF = 0.036  # W m-2 per sqrt(ppb)
N2O_COEFF = 0.12  # W m-2 per sqrt(ppb)
CFC11_COEFF = 0.26  # W m-2 per ppb (CFC-11 equivalent)
CFC12_COEFF = 0.32  # W m-2 per ppb


@dataclass(frozen=True)
class GhgConcentrations:
    """Annual global greenhouse-gas concentrations of one run, in mol/mol.

    Attributes:
        co2: CO2 per year.
        ch4: CH4 per year.
        n2o: N2O per year.
        cfc11eq: CFC-11 equivalent per year.
        cfc12: CFC-12 (CF2CL2) per year.
    """

    co2: Array
    ch4: Array
    n2o: Array
    cfc11eq: Array
    cfc12: Array


def ghg_erf(conc: GhgConcentrations, reference: GhgConcentrations) -> Array:
    """Greenhouse-gas ERF per year relative to a reference (the first historical year).

    Args:
        conc: Concentrations of the run.
        reference: Run whose first year defines zero forcing.

    Returns:
        ERF in W m-2 per year.
    """
    ppb = 1e9
    co2 = CO2_COEFF * np.log(conc.co2 / reference.co2[0])
    ch4 = CH4_COEFF * (np.sqrt(conc.ch4 * ppb) - np.sqrt(reference.ch4[0] * ppb))
    n2o = N2O_COEFF * (np.sqrt(conc.n2o * ppb) - np.sqrt(reference.n2o[0] * ppb))
    halo = (
        CFC11_COEFF * (conc.cfc11eq - reference.cfc11eq[0]) * ppb
        + CFC12_COEFF * (conc.cfc12 - reference.cfc12[0]) * ppb
    )
    out: Array = co2 + ch4 + n2o + halo
    return out


def exp_filter(series: Array, tau: float, history: Array | None = None) -> Array:
    """Causal convolution with a unit-sum exponential kernel of e-folding time ``tau`` years.

    Args:
        series: Annual values of the run.
        tau: E-folding time in years (> 0).
        history: Annual values preceding the run (e.g. the historical run before an SSP), filtered first so the
            state carries over.

    Returns:
        Filtered series, same length as ``series``.

    Raises:
        DataError: If ``tau`` is not positive.
    """
    if tau <= 0:
        raise DataError(f"exp_filter: tau must be positive, got {tau}")
    alpha = 1.0 - np.exp(-1.0 / tau)
    full = series if history is None else np.concatenate([history, series])
    out = np.empty_like(full, dtype=np.float64)
    state = float(full[0])
    for i, value in enumerate(full):
        state += alpha * (float(value) - state)
        out[i] = state
    return out[-series.size :]


@dataclass(frozen=True)
class DriverModel:
    """Fitted two-timescale response of annual GMST to GHG ERF and global-mean SO2.

    Attributes:
        tau_fast: Fast e-folding time in years.
        tau_slow: Slow e-folding time in years.
        coef: Least-squares coefficients (intercept, fast GHG, slow GHG, SO2).
    """

    tau_fast: float
    tau_slow: float
    coef: Array

    def features(self, erf: Array, so2: Array, erf_hist: Array | None, so2_hist: Array | None) -> Array:
        """Design matrix of a run.

        Args:
            erf: GHG ERF per year.
            so2: Global-mean SO2 per year (scaled).
            erf_hist: ERF of the preceding historical years (None for the historical run itself).
            so2_hist: SO2 of the preceding historical years.

        Returns:
            Array (years, 4).
        """
        return np.column_stack(
            [
                np.ones(erf.size),
                exp_filter(erf, self.tau_fast, erf_hist),
                exp_filter(erf, self.tau_slow, erf_hist),
                exp_filter(so2, self.tau_fast, so2_hist),
            ]
        )

    def predict(self, erf: Array, so2: Array, erf_hist: Array | None, so2_hist: Array | None) -> Array:
        """Forced GMST per year of a run.

        Args:
            erf: GHG ERF per year.
            so2: Global-mean SO2 per year (scaled).
            erf_hist: ERF of the preceding historical years, or None.
            so2_hist: SO2 of the preceding historical years, or None.

        Returns:
            GMST per year (K).
        """
        out: Array = self.features(erf, so2, erf_hist, so2_hist) @ self.coef
        return out


def fit_driver(
    runs: list[tuple[Array, Array, Array, Array | None, Array | None]],
    tau_fast: float,
    tau_slow: float,
) -> DriverModel:
    """Fit the driver coefficients by least squares over several runs.

    Args:
        runs: Per run ``(gmst, erf, so2, erf_hist, so2_hist)``; the histories are None for the historical run.
        tau_fast: Fast e-folding time in years.
        tau_slow: Slow e-folding time in years.

    Returns:
        The fitted model.
    """
    model = DriverModel(tau_fast, tau_slow, np.zeros(4))
    x = np.concatenate([model.features(e, s, eh, sh) for _, e, s, eh, sh in runs])
    y = np.concatenate([g for g, *_ in runs])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return DriverModel(tau_fast, tau_slow, coef)


def running_mean(series: Array, half: int) -> Array:
    """Centred running mean whose window shrinks at the ends.

    Args:
        series: 1-D annual series.
        half: Half-width of the window in years (window ``2 * half + 1``).

    Returns:
        The smoothed series, same length as ``series``.
    """
    n = series.size
    out = np.empty(n)
    for i in range(n):
        out[i] = series[max(0, i - half) : i + half + 1].mean()
    return out


def bracket_gmst(
    target_pred: Array,
    low_pred: Array,
    high_pred: Array,
    low_gmst: Array,
    high_gmst: Array,
    half: int = 5,
) -> Array:
    """Forced GMST of a target scenario by interpolating between two bracketing training scenarios.

    The driver's predictions set a per-year weight ``w = (p_target - p_low) / (p_high - p_low)``, clipped to [0, 1];
    the estimate is the same weighted mix of the two scenarios' smoothed simulated GMST. The driver's own error,
    which is shared by the three scenarios, cancels in ``w``.

    Args:
        target_pred: Driver prediction for the target scenario.
        low_pred: Driver prediction for the cooler bracketing scenario.
        high_pred: Driver prediction for the warmer bracketing scenario.
        low_gmst: Simulated GMST of the cooler scenario.
        high_gmst: Simulated GMST of the warmer scenario.
        half: Half-width of the running mean applied to the simulated GMST.

    Returns:
        Estimated forced GMST per year (K).
    """
    denom = high_pred - low_pred
    safe = np.where(np.abs(denom) > 1e-6, denom, 1.0)
    w = np.where(np.abs(denom) > 1e-6, (target_pred - low_pred) / safe, 0.5)
    w = np.clip(w, 0.0, 1.0)
    lo = running_mean(low_gmst, half)
    hi = running_mean(high_gmst, half)
    out: Array = lo + w * (hi - lo)
    return out
