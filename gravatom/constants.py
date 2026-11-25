"""Physical constants and unit conversions (the code itself uses G = c = hbar = 1)."""

#: G M_sun / c^3 in seconds (IAU 2015 nominal GM_sun = 1.3271244e20 m^3/s^2).
GMSUN_S = 1.3271244e20 / 299792458.0**3
#: Julian year in seconds.
YEAR_S = 365.25 * 86400.0


def M_to_years(t_over_M, M_in_Msun=10.0):
    """Convert a time expressed in units of the BH mass ``M`` into years."""
    return t_over_M * M_in_Msun * GMSUN_S / YEAR_S
