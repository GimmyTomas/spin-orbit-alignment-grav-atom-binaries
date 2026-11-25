"""Shared ingredients of the Sec. 3 ("Locked co-precession") checks.

This is a helper module, not a check script (``run_all.py`` only collects
``check_*.py``).  It contains

1. the *premises* of Sec. 3, i.e. the definitions and results of Sec. 2 of the
   paper transcribed verbatim (each tagged with its LaTeX label), so that the
   four ``check_locked_*.py`` scripts all start from the same input;
2. :class:`QuasiSteady`, the exact quasi-steady state of a complete hyperfine
   multiplet with self-consistent torques, expanded as a power series in
   ``T_lt/T_tidal``.  It is built from the master equations only (eqn:master-ca,
   eqn:torques, eqn:tidal-torques, eqn:Omega-z, eqn:cloud-observables) and is
   what the paper's leading-order formulae are compared with.

Nothing in here is taken from Sec. 3 of the paper.
"""
from __future__ import annotations

import os
import sys

import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from checklib import qm  # noqa: E402

half = sp.Rational(1, 2)


# ---------------------------------------------------------------------------
# 1. Premises: Sec. 2 of the paper, transcribed
# ---------------------------------------------------------------------------
def threshold_atilde(m, alpha):
    """eqn:threshold:  atilde|_{Gamma_a=0} = 4 m_a alpha / (m_a^2 + 4 alpha^2)."""
    return 4 * m * alpha / (m**2 + 4 * alpha**2)


def E_hyperfine(n, l, m, alpha, atilde, mu):
    """Last term of eqn:E_nlm (the only one that depends on m)."""
    return mu * 2 * atilde * m * alpha**5 / (n**3 * l * (l + half) * (l + 1))


def T_lt_general(n, l, alpha, atilde, M):
    """eqn:T_lt, first line:  M n^3 l (l+1/2)(l+1) / (2 atilde alpha^6)."""
    return M * n**3 * l * (l + half) * (l + 1) / (2 * atilde * alpha**6)


def T_lt_explicit(n, l, alpha, M):
    """eqn:T_lt, second line (on the threshold of |211> or |322>)."""
    if (n, l) == (2, 1):
        return 3 * M * (1 + 4 * alpha**2) / alpha**7
    if (n, l) == (3, 2):
        return 405 * M * (1 + alpha**2) / (4 * alpha**7)
    raise ValueError((n, l))


def T_tidal(alpha, a, e, q, X, M):
    """eqn:T_tidal:  alpha^3 a^3 (1-e^2)^{3/2} / (q (1+X) M^2)."""
    return alpha**3 * a**3 * (1 - e**2) ** sp.Rational(3, 2) / (q * (1 + X) * M**2)


def T_abs_explicit(n, l, alpha, M):
    """eqn:T-abs-explicit (Detweiler rate of |b_1> on the threshold of |a>)."""
    if (n, l) == (2, 1):
        return 12 * M * (1 + 4 * alpha**2) / alpha**10
    if (n, l) == (3, 2):
        return (5 * 3**11 * M / (2**5 * alpha**14)
                * (1 + alpha**2) ** 3 / (1 - alpha**2 + alpha**4))
    raise ValueError((n, l))


#: eqn:tidal-coefficients, column "C" (reduced tidal coefficient of the multiplet)
TIDAL_C = {(2, 1): sp.Integer(9), (3, 2): sp.Integer(9)}


def tidal_C1(C, l):
    """Below eqn:Vb1a-Vb2a:  C_1 = C (2 l_a - 1) sqrt(l_a / 2)."""
    return C * (2 * l - 1) * sp.sqrt(sp.Rational(l, 2) if isinstance(l, int) else l / 2)


def tidal_C2(C, l):
    """Below eqn:Vb1a-Vb2a:  C_2 = C sqrt((2 l_a - 1) l_a) / 2."""
    return C * sp.sqrt((2 * l - 1) * l) / 2


def L_star(q, M, X, a, e):
    """eqn:orbital-definitions:  L_* = sqrt(q^2 (M+M_c)^3 a (1-e^2) / (1+q))."""
    return sp.sqrt(q**2 * (M * (1 + X)) ** 3 * a * (1 - e**2) / (1 + q))


def gamma_dS(q, a, e):
    """eqn:geodetic:  gamma_dS = (2 + 3q/2) / (a^3 (1-e^2)^{3/2})."""
    return (2 + 3 * q / 2) / (a**3 * (1 - e**2) ** sp.Rational(3, 2))


def Gamma_detweiler(n, l, m, alpha, atilde, M, ME=None, root=None):
    """eqn:Gamma_nlm.  ``ME`` is M*E_{nlm} (default: M*mu = alpha, the
    approximation E ~ mu under which eqn:threshold is derived).  ``root`` may be
    given as a closed form of sqrt(1 - atilde^2) (the caller must have checked it)."""
    if ME is None:
        ME = alpha
    if root is None:
        root = sp.sqrt(1 - atilde**2)
    rp = 1 + root                                 # r_+/M
    MOm = atilde / (2 * rp)                       # M Omega_+
    pref = (sp.Integer(2) ** (4 * l + 2) * sp.factorial(n + l)
            / (sp.Integer(n) ** (2 * l + 4) * sp.factorial(n - l - 1))
            * (sp.factorial(l) / (sp.factorial(2 * l) * sp.factorial(2 * l + 1))) ** 2)
    g = sp.Integer(1)
    for k in range(1, l + 1):
        g *= k**2 * (1 - atilde**2) + (atilde * m - 2 * rp * ME) ** 2
    return pref * rp * (m * MOm - ME) * alpha ** (4 * l + 5) * g / M


def threshold_root(m, alpha):
    """sqrt(1 - atilde^2) on eqn:threshold for alpha < m/2:  (m^2 - 4 alpha^2)/(m^2 + 4 alpha^2)."""
    return (m**2 - 4 * alpha**2) / (m**2 + 4 * alpha**2)


def Lzprime(l, beta):
    """L_{z'} = L_z cos(beta) + L_x sin(beta)  (text above eqn:Vb1a-Vb2a)."""
    Lx, _, Lz = qm.L_matrices(l)
    return Lz * sp.cos(beta) + Lx * sp.sin(beta)


def Vbar_matrix(l, beta, C, T_tid):
    """eqn:Vbar-L* without the irrelevant identity:  -(C / T_tidal) L_{z'}^2."""
    Lzp = Lzprime(l, beta)
    return -(C / T_tid) * (Lzp * Lzp)


def formal_conj(expr, swap):
    """Complex conjugate of an expression whose symbols are all real except for
    the pairs in ``swap`` ({z: zbar, zbar: z})."""
    full = dict(swap)
    full[sp.I] = -sp.I
    return expr.xreplace(full)


# ---------------------------------------------------------------------------
# 2. Exact quasi-steady state of a hyperfine multiplet
# ---------------------------------------------------------------------------
class QuasiSteady:
    r"""Quasi-steady state of the full ``2l+1`` multiplet with ``m_a = l``.

    Units ``T_lt = 1`` and ``S = 1``.  The state is ``c = c_a (1, r_1, ..., r_{2l})``
    (basis ``m = l, l-1, ..., -l``; ``r_i = c_{b_i}/c_a``) and obeys eqn:master-ca,

        d c/dt = -i H c ,
        H = E + i Gamma - Omega_z L_z + Vbar + (tau_y L_x - tau_x L_y)/S ,

    with ``E = L_z/T_lt`` (hyperfine splitting, eqn:T_lt), ``Gamma_a = 0``
    (threshold), ``Gamma_{b_i} = -gam_i/T_lt``, ``Vbar = -(C/T_tidal) L_{z'}^2``
    (eqn:Vbar-L*), the torques of eqn:torques and eqn:tidal-torques summed over
    *all* pairs of states, the cloud spin of eqn:cloud-observables and
    ``Omega_z`` of eqn:Omega-z.  "Quasi-steady" means that the ratios ``r_i``
    are stationary, i.e. ``H c = lambda c`` with the nonlinear, self-consistent
    ``H``.

    Parameters (all dimensionless, symbols exposed as attributes):

    * ``eps   = T_lt/T_tidal``
    * ``sigma = S_c/S`` with the paper's identification ``S_c = m_a M_c0 |c_a|^2/mu``
    * ``rho   = eps * S_c/L_*``, kept fixed as ``eps -> 0`` so that the orbital
      backreaction term of ``Omega_z`` stays O(1) (it is the regime
      "backreaction strong enough for Omega_z to dominate the denominator");
      ``rho = 0`` is the fixed-orbit limit ``L_* -> oo``
    * ``g     = gamma_dS S T_lt``
    * ``gam_i = -Gamma_{b_i} T_lt`` (order ``T_lt/T_abs``)
    * ``f_tau``: bookkeeping flag multiplying the first term of eqn:Omega-z
      (``-cot(beta) tau_y/S``), equal to 1 in the real system.
    """

    def __init__(self, l, C=None, order=2, rho=None, g=None, gammas=None):
        self.l = l
        self.dim = dim = 2 * l + 1
        self.order = order
        self.eps = eps = sp.Symbol("epsilon", positive=True)
        self.sigma = sigma = sp.Symbol("sigma", positive=True)
        self.beta = sp.Symbol("beta", real=True)
        # cos(beta), sin(beta) are kept as algebraic symbols while solving
        self.cb, self.sb = cb, sb = sp.symbols("c_beta s_beta", real=True)
        self.trig = {cb: sp.cos(self.beta), sb: sp.sin(self.beta)}
        self.rho = sp.Symbol("rho", real=True) if rho is None else sp.sympify(rho)
        self.g = sp.Symbol("g", real=True) if g is None else sp.sympify(g)
        self.C = sp.Symbol("C", positive=True) if C is None else sp.sympify(C)
        self.f_tau = sp.Symbol("f_tau", real=True)
        if gammas is None:
            gammas = [sp.Symbol(f"gamma_{i}", positive=True) for i in range(1, dim)]
        self.gam = list(gammas)
        m_a = l

        Lx, Ly, Lz = qm.L_matrices(l)
        self.L = (Lx, Ly, Lz)
        Lzp = Lz * cb + Lx * sb                      # L_{z'} = L_z cos(beta) + L_x sin(beta)
        Vhat = -self.C * (Lzp * Lzp)                 # Vbar / eps  (T_lt = 1)
        E = Lz.copy()                                # E_m - const = m / T_lt
        Gam = sp.diag(0, *[-x for x in self.gam])

        # unknown ratios and their formal conjugates, as series in eps
        self.a = {(j, k): sp.Symbol(f"a_{j}_{k}") for j in range(1, dim) for k in range(1, order + 1)}
        self.ab = {(j, k): sp.Symbol(f"ab_{j}_{k}") for j in range(1, dim) for k in range(1, order + 1)}
        self.r = [sp.Symbol(f"r_{j}") for j in range(1, dim)]
        self.rb = [sp.Symbol(f"rb_{j}") for j in range(1, dim)]
        v = sp.Matrix([1] + self.r)
        vb = sp.Matrix([1] + self.rb)
        quad = lambda A: sp.expand((vb.T * A * v)[0, 0])

        # eqn:torques:  tau = -(M_c0/mu) sum_{jk} [i(E_j-E_k) + Gamma_j+Gamma_k] L_jk c_j^* c_k
        # in units of S:  (M_c0/mu)|c_a|^2 / S = sigma/m_a
        tau = [-(sigma / m_a) * quad(sp.I * (E * Li - Li * E) + Gam * Li + Li * Gam) for Li in self.L]
        # eqn:tidal-torques:  tau_* = i (M_c0/mu) <c|[Vbar, L]|c>   (divided by eps)
        taus_hat = [sp.I * (sigma / m_a) * quad(Vhat * Li - Li * Vhat) for Li in self.L]
        # eqn:cloud-observables:  S_c = (M_c0/mu) <c|L|c>
        Sc = [(sigma / m_a) * quad(Li) for Li in self.L]
        self.tau, self.taus_hat, self.Sc = tau, taus_hat, Sc

        cot = cb / sb
        # eqn:Omega-z:  Omega_z = -cot(beta) tau_y/S - tau_{*,y}/(L_* sin(beta))
        #                         + gamma_dS (S + S_cz - cot(beta) S_cx)
        # with 1/L_* = rho/(eps sigma) in units of S
        self.Omega_z = (-self.f_tau * cot * tau[1]
                        - self.rho / (sigma * sb) * taus_hat[1]
                        + self.g * (1 + Sc[2] - cot * Sc[0]))
        # eqn:master-ca
        H = E + sp.I * Gam - self.Omega_z * Lz + eps * Vhat + tau[1] * Lx - tau[0] * Ly
        w = H * v
        lam = w[0]
        self.lam = lam
        self.eqs = [sp.expand(w[j] - lam * v[j]) for j in range(1, dim)]
        # eqn:master-beta in units T_lt = S = 1:
        #   dbeta/dt = -tau_x/S + tau_{*,z}/(L_* sin(beta)) + gamma_dS S_cy
        self.betadot = (-tau[0] + self.rho / (sigma * sb) * taus_hat[2] + self.g * Sc[1])
        self._series = None

    # -- symbolic series -----------------------------------------------------
    def _ansatz(self):
        eps = self.eps
        sub = {}
        for j in range(1, self.dim):
            sub[self.r[j - 1]] = sum(eps**k * self.a[(j, k)] for k in range(1, self.order + 1))
            sub[self.rb[j - 1]] = sum(eps**k * self.ab[(j, k)] for k in range(1, self.order + 1))
        return sub

    def solve_series(self):
        """Solve ``H c = lambda c`` order by order in eps.  Returns the dict
        ``{(j, k): coefficient of eps^k in r_j}`` (functions of the algebraic
        symbols ``cb``, ``sb``; use :meth:`trigify` to restore ``beta``)."""
        if self._series is not None:
            return self._series
        eps = self.eps
        ans = self._ansatz()
        swap_a = {}
        for key in self.a:
            swap_a[self.a[key]] = self.ab[key]
            swap_a[self.ab[key]] = self.a[key]
        eqs = []
        for e in self.eqs:
            ee = sp.expand(e.subs(ans))
            eqs.append([ee.coeff(eps, k) for k in range(0, self.order + 1)])
            if eqs[-1][0] != 0:
                raise RuntimeError("zeroth-order residual does not vanish")
        sol = {}
        for k in range(1, self.order + 1):
            unknowns = ([self.a[(j, k)] for j in range(1, self.dim)]
                        + [self.ab[(j, k)] for j in range(1, self.dim)])
            system = []
            for e in eqs:
                ck_ = sp.expand(e[k].subs(sol))
                system.append(ck_)
                system.append(sp.expand(formal_conj(e[k], swap_a).subs(sol)))
            A, b = sp.linear_eq_to_matrix(system, unknowns)   # raises if not linear
            x = A.LUsolve(b)
            for u, val in zip(unknowns, x):
                sol[u] = sp.cancel(sp.together(val))
        self._series = {key: sol[self.a[key]] for key in self.a}
        self._series_bar = {key: sol[self.ab[key]] for key in self.ab}
        self._sol_symbols = sol
        return self._series

    def trigify(self, expr):
        """Replace the algebraic symbols ``cb``, ``sb`` by cos(beta), sin(beta)."""
        return sp.sympify(expr).subs(self.trig)

    def series_of(self, expr, kmax=None):
        """Coefficients ``[c_0, c_1, ..., c_kmax]`` of the eps-expansion of an
        expression in the ratios ``r_j`` (e.g. a torque), on the solution."""
        self.solve_series()
        kmax = self.order if kmax is None else kmax
        e = sp.expand(sp.expand(expr.subs(self._ansatz())).subs(self._sol_symbols))
        e = sp.expand(e)
        return [e.coeff(self.eps, k) for k in range(0, kmax + 1)]

    # -- numerically exact solution -----------------------------------------
    def solve_exact(self, values, dps=40, guess=None):
        """Solve the nonlinear quasi-steady equations numerically (Newton, at
        ``dps`` digits).  ``values`` maps every parameter symbol (including
        ``eps`` and ``f_tau``) to a number.  The starting point is the truncated
        series, unless ``guess`` (list of complex ``r_j``) is given.  Returns the
        list ``[r_1, ...]``."""
        self.solve_series()
        n = self.dim - 1
        vals = {k: sp.nsimplify(v, rational=True) if not isinstance(v, sp.Basic) else v for k, v in values.items()}
        eqs = [e.subs(vals) for e in self.eqs]
        free = set().union(*[e.free_symbols for e in eqs]) - set(self.r) - set(self.rb)
        if free:
            raise ValueError(f"unassigned parameters: {free}")
        fun = sp.lambdify(self.r + self.rb, eqs, modules="mpmath")
        start = []
        for j in range(1, self.dim):
            if guess is None:
                z = sum(self.eps**k * self._series[(j, k)] for k in range(1, self.order + 1)).subs(vals)
                z = complex(sp.N(z, 20))
            else:
                z = complex(guess[j - 1])
            start += [z.real, z.imag]
        with mp.workdps(dps):
            def F(*xy):
                rs = [mp.mpc(xy[2 * i], xy[2 * i + 1]) for i in range(n)]
                rbs = [mp.conj(z) for z in rs]
                out = fun(*rs, *rbs)
                flat = []
                for o in out:
                    flat += [mp.re(o), mp.im(o)]
                return flat
            root = mp.findroot(F, [mp.mpf(x) for x in start], tol=mp.mpf(10) ** (-(dps - 8)), maxsteps=60)
            return [mp.mpc(root[2 * i], root[2 * i + 1]) for i in range(n)]
