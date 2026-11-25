"""Physical-unit conversions for the numbers quoted in the paper.

The paper works in ``G = hbar = c = 1`` and quotes times in years for a black
hole of mass ``M = 10 M_sun``.  A time ``t`` expressed in units of ``M`` is
``t * (G M / c^3)`` seconds.
"""
import sympy as sp

#: G M_sun / c^3 in seconds (IAU 2015 nominal solar mass parameter
#: GM_sun = 1.3271244e20 m^3 s^-2, c = 299792458 m/s).
GMSUN_S = sp.Rational(13271244, 10**7) * 10**20 / sp.Integer(299792458) ** 3
#: Julian year in seconds.
YEAR_S = sp.Integer(31557600)


def M_to_years(t_over_M, M_in_Msun=10):
    """Convert a time in units of the BH mass ``M`` into years."""
    return sp.sympify(t_over_M) * M_in_Msun * GMSUN_S / YEAR_S
