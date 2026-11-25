"""Spectrum of the gravitational atom: the interface and its analytic model.

Every spectrum object exposes the same four methods, all **dimensionless**:
frequencies are returned in units of ``1/M`` (``M`` = current BH mass) as
functions of ``alpha = mu*M`` and of the dimensionless spin ``atilde = a/M``.

    spec.E(n, l, m, alpha, atilde)        ->  M * E_{nlm}        (real part)
    spec.Gamma(n, l, m, alpha, atilde)    ->  M * Gamma_{nlm}    (imaginary part)
    spec.dE(n, l, m1, m2, alpha, atilde)  ->  M * (E_{n l m1} - E_{n l m2}),
                                              free of cancellation errors
    spec.threshold(n, l, m, alpha)        ->  atilde at which Gamma_{nlm} = 0

:class:`Detweiler` implements the small-alpha formulae of the paper,
eqn:E_nlm and eqn:Gamma_nlm.  The numerically exact spectrum (Leaver's
continued fraction) lives in :mod:`gravatom.leaver` and has the same interface.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

__all__ = ["Spectrum", "Detweiler", "threshold_analytic"]


def threshold_analytic(m, alpha):
    """eqn:threshold: ``atilde = 4 m alpha / (m^2 + 4 alpha^2)``.

    Superradiant threshold ``m Omega_+ = mu`` (i.e. eqn:Gamma_nlm = 0 with
    ``E_{nlm} ~ mu``).
    """
    return 4.0 * m * alpha / (m * m + 4.0 * alpha * alpha)


class Spectrum:
    """Interface shared by all spectrum models (see module docstring)."""

    name = "abstract"

    def E(self, n, l, m, alpha, atilde):
        raise NotImplementedError

    def Gamma(self, n, l, m, alpha, atilde):
        raise NotImplementedError

    def dE(self, n, l, m1, m2, alpha, atilde):
        return self.E(n, l, m1, alpha, atilde) - self.E(n, l, m2, alpha, atilde)

    def omega(self, n, l, m, alpha, atilde):
        """Complex ``M * omega_{nlm} = M * (E + i Gamma)``."""
        return self.E(n, l, m, alpha, atilde) + 1j * self.Gamma(n, l, m, alpha, atilde)

    def threshold(self, n, l, m, alpha, bracket=(1e-6, 1.0 - 1e-9)):
        """Spin ``atilde`` at which ``Gamma_{nlm}(alpha, atilde) = 0``."""
        f = lambda at: self.Gamma(n, l, m, alpha, at)
        return brentq(f, bracket[0], bracket[1], xtol=1e-15, rtol=1e-14)


class Detweiler(Spectrum):
    """Analytic spectrum, eqn:E_nlm (energies) and eqn:Gamma_nlm (widths).

    Parameters
    ----------
    E_in_Gamma : {"full", "mu"}
        Which energy enters the factor ``(m Omega_+ - E)`` and ``g_{lm}`` of
        eqn:Gamma_nlm.  ``"full"`` uses eqn:E_nlm; ``"mu"`` uses ``E = mu``,
        the approximation under which the threshold is exactly eqn:threshold
        and the explicit timescales eqn:T_lt, eqn:T-abs-explicit are derived.
    """

    def __init__(self, E_in_Gamma="mu"):
        if E_in_Gamma not in ("full", "mu"):
            raise ValueError("E_in_Gamma must be 'full' or 'mu'")
        self.E_in_Gamma = E_in_Gamma
        self.name = f"Detweiler(E_in_Gamma={E_in_Gamma!r})"

    # -- eqn:E_nlm ---------------------------------------------------------
    @staticmethod
    def _hyperfine(n, l, m, alpha, atilde):
        """Last term of eqn:E_nlm times M: ``2 atilde m alpha^6 / (n^3 l (l+1/2)(l+1))``."""
        if l == 0 or m == 0:
            return 0.0 * (alpha + atilde)
        return 2.0 * atilde * m * alpha**6 / (n**3 * l * (l + 0.5) * (l + 1.0))

    def E(self, n, l, m, alpha, atilde):
        a2 = alpha * alpha
        bracket = (1.0 - a2 / (2.0 * n * n) - a2 * a2 / (8.0 * n**4)
                   - (3.0 * n - 2.0 * l - 1.0) * a2 * a2 / (n**4 * (l + 0.5)))
        return alpha * bracket + self._hyperfine(n, l, m, alpha, atilde)

    def dE(self, n, l, m1, m2, alpha, atilde):
        return self._hyperfine(n, l, m1, alpha, atilde) - self._hyperfine(n, l, m2, alpha, atilde)

    # -- eqn:Gamma_nlm -----------------------------------------------------
    def Gamma(self, n, l, m, alpha, atilde):
        rp = 1.0 + np.sqrt(1.0 - atilde * atilde)          # r_+ / M
        Omega = atilde / (2.0 * rp)                        # M * Omega_+
        ME = self.E(n, l, m, alpha, atilde) if self.E_in_Gamma == "full" else alpha
        pref = (2.0 ** (4 * l + 2) * math.factorial(n + l)
                / (n ** (2 * l + 4) * math.factorial(n - l - 1))
                * (math.factorial(l) / (math.factorial(2 * l) * math.factorial(2 * l + 1))) ** 2)
        g = 1.0
        for k in range(1, l + 1):
            g = g * (k * k * (1.0 - atilde * atilde) + (atilde * m - 2.0 * rp * ME) ** 2)
        return pref * rp * (m * Omega - ME) * alpha ** (4 * l + 5) * g

    def threshold(self, n, l, m, alpha, bracket=(1e-6, 1.0 - 1e-9)):
        if self.E_in_Gamma == "mu":
            return threshold_analytic(m, alpha)
        return super().threshold(n, l, m, alpha, bracket)
