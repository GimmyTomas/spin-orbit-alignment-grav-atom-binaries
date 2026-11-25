"""Compiled kernels of :mod:`gravatom.master` (internal).

Loop-level implementation of the right-hand sides of the master equations in
the three formulations (``frame`` 0 = BH frame, 1 = orbit frame, 2 = inertial
axes) and of an adaptive Dormand--Prince 8(5,3) integrator that monitors the
conservation laws at every accepted step.  The functions are compiled with
``numba`` when it is available and run (slowly) as plain Python otherwise;
:mod:`gravatom.master` contains an independent, literal numpy transcription
of the same equations, and ``validation/validate_master.py`` checks that the
two agree to round-off.

All three formulations share one frame-agnostic core.  With ``s`` the unit
vector of the BH spin and ``u`` that of the orbital angular momentum, both in
the components of the working frame, the core evaluates

    a0 = -i H0(s) c ,      H0(s) = sum_m (E_m + i Gamma_m) P_m(s)   per multiplet,
    aV = -i Vbar(u) c ,    Vbar(u) = v(M) sum_ij u_i u_j Q^{ij}      (eqn:Vbar-quad),

where ``P_m(s)`` projects on the eigenvalue ``m`` of ``s.L``; ``H0(s)`` is
applied as the interpolating polynomial of degree ``2l`` in ``s.L`` (Horner
scheme).  The cloud's spin and the torques are the bilinears

    S_c    =  (M_c0/mu)   Re <c| L |c>          (eqn:cloud-observables)
    tau    = -(2 M_c0/mu) Re <a0| L |c>         (eqn:torques)
    tau_*  = +(2 M_c0/mu) Re <aV| L |c>         (eqn:tidal-torques)
    dM/dt  = -2 M_c0      Re <a0|c>             (eqn:master-Mdot)

which are identical to the printed double sums because ``a0`` and ``aV`` are
the contributions of ``H0`` and ``Vbar`` to ``dc/dt``.

State vectors
-------------
frames 0, 1:  ``y = [Re c (N), Im c (N), M, S, beta, varphi, C]``
frame 2:      ``y = [Re psi (N), Im psi (N), M, S_x, S_y, S_z, L_x, L_y, L_z, C]``

The last entry is the quadrature ``C = int cos(beta) dt``, which does not feed
back on the dynamics; it provides accurate time averages of the obliquity
between stored samples.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import _master_dop853 as _tab

HAVE_NUMBA = False
if not os.environ.get("GRAVATOM_NO_NUMBA"):
    try:  # optional accelerator
        import numba as _numba

        HAVE_NUMBA = True
    except Exception:  # pragma: no cover - depends on the environment
        HAVE_NUMBA = False


def _jit(fn):
    if HAVE_NUMBA:
        return _numba.njit(cache=True)(fn)
    return fn


# layout of the parameter arrays ------------------------------------------------
# ipar = [N, frame, gauge, nmult]
# fpar = [mu, Mc0, L_star, gamma_dS, v0, alpha_c, alpha_h, atilde_c, atilde_h]
#        v0 = M_* / (4 mu^3 a^3 (1-e^2)^{3/2}):  prefactor of eqn:Vbar-quad times r_c^2 is v0/M^2
NMON = 16          # length of the monitor vector
NWC = 9            # complex work rows
# monitor vector: 0 M+Mc, 1 |J|, 2-4 J (working-frame components), 5 L_*, 6 K,
#                 7 cos beta, 8 sin beta, 9 X, 10 alpha, 11 atilde, 12-14 S_hat


@_jit
def spec_eval(alpha, atilde, M, N, fpar, scoef, w, wr):
    """Complex frequencies ``w_a = (E_a - E_ref) + i Gamma_a`` from the Chebyshev patch."""
    nd = scoef.shape[1]
    x = (alpha - fpar[5]) / fpar[6]
    z = (atilde - fpar[7]) / fpar[8]
    wr[0] = 1.0
    wr[nd] = 1.0
    if nd > 1:
        wr[1] = x
        wr[nd + 1] = z
    for k in range(2, nd):
        wr[k] = 2.0 * x * wr[k - 1] - wr[k - 2]
        wr[nd + k] = 2.0 * z * wr[nd + k - 1] - wr[nd + k - 2]
    for a in range(N):
        re = 0.0
        im = 0.0
        for i in range(nd):
            ri = 0.0
            ii = 0.0
            for j in range(nd):
                tz = wr[nd + j]
                ri += scoef[a, i, j] * tz
                ii += scoef[N + a, i, j] * tz
            re += ri * wr[i]
            im += ii * wr[i]
        w[a] = complex(re / M, im / M)


@_jit
def _apply_L(N, c, mz, lp, Lxc, Lyc, Lzc):
    """``L_x c, L_y c, L_z c`` (eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements)."""
    for i in range(N):
        up = 0j
        dn = 0j
        if i + 1 < N:
            up = lp[i] * c[i + 1]          # (L_+ c)_i
        if i > 0:
            dn = lp[i - 1] * c[i - 1]      # (L_- c)_i
        Lxc[i] = 0.5 * (up + dn)
        Lyc[i] = -0.5j * (up - dn)
        Lzc[i] = mz[i] * c[i]


@_jit
def rhs(y, dy, ipar, fpar, mz, lp, mstart, vinv, Qr, Qi, scoef, wc, wr):
    """Right-hand side of the master equations (see the module docstring)."""
    N = ipar[0]
    frame = ipar[1]
    gauge = ipar[2]
    nmult = ipar[3]
    mu = fpar[0]
    Mc0 = fpar[1]
    Ls = fpar[2]
    gdS = fpar[3]
    v0 = fpar[4]
    c = wc[0]
    a0 = wc[1]
    aV = wc[2]
    Lxc = wc[3]
    Lyc = wc[4]
    Lzc = wc[5]
    w = wc[6]
    r = wc[7]
    r2 = wc[8]
    for i in range(N):
        c[i] = complex(y[i], y[N + i])
    M = y[2 * N]
    Svx = 0.0
    Svy = 0.0
    Svz = 0.0
    Lvx = 0.0
    Lvy = 0.0
    Lvz = 0.0
    sb = 0.0
    cb = 1.0
    if frame == 2:
        Svx = y[2 * N + 1]
        Svy = y[2 * N + 2]
        Svz = y[2 * N + 3]
        Lvx = y[2 * N + 4]
        Lvy = y[2 * N + 5]
        Lvz = y[2 * N + 6]
        S = math.sqrt(Svx * Svx + Svy * Svy + Svz * Svz)
        Lmag = math.sqrt(Lvx * Lvx + Lvy * Lvy + Lvz * Lvz)
        sx = Svx / S
        sy = Svy / S
        sz = Svz / S
        ux = Lvx / Lmag
        uy = Lvy / Lmag
        uz = Lvz / Lmag
    else:
        S = y[2 * N + 1]
        beta = y[2 * N + 2]
        sb = math.sin(beta)
        cb = math.cos(beta)
        if frame == 0:          # BH frame: S_hat = z, L_hat_* = (sin b, 0, cos b)   (eqn:axes)
            sx = 0.0
            sy = 0.0
            sz = 1.0
            ux = sb
            uy = 0.0
            uz = cb
        else:                   # orbit frame: L_hat_* = z', S_hat = (-sin b, 0, cos b)
            sx = -sb
            sy = 0.0
            sz = cb
            ux = 0.0
            uy = 0.0
            uz = 1.0
    alpha = mu * M
    atilde = S / (M * M)
    spec_eval(alpha, atilde, M, N, fpar, scoef, w, wr)

    # ---- a0 = -i H0(s) c --------------------------------------------------
    if frame == 0:
        for i in range(N):
            a0[i] = -1j * w[i] * c[i]
    else:
        sm = complex(0.5 * sx, -0.5 * sy)     # coefficient of L_+ in s.L
        sp = complex(0.5 * sx, 0.5 * sy)      # coefficient of L_-
        for q in range(nmult):
            i0 = mstart[q]
            i1 = mstart[q + 1]
            d = i1 - i0
            l = (d - 1) // 2
            pk = 0j
            for j in range(d):
                pk += vinv[l, d - 1, j] * w[i0 + j]
            for i in range(i0, i1):
                r[i] = pk * c[i]
            for k in range(d - 2, -1, -1):
                pk = 0j
                for j in range(d):
                    pk += vinv[l, k, j] * w[i0 + j]
                for i in range(i0, i1):
                    acc = sz * mz[i] * r[i]
                    if i + 1 < i1:
                        acc += sm * lp[i] * r[i + 1]
                    if i > i0:
                        acc += sp * lp[i - 1] * r[i - 1]
                    r2[i] = acc + pk * c[i]
                for i in range(i0, i1):
                    r[i] = r2[i]
            for i in range(i0, i1):
                a0[i] = -1j * r[i]

    # ---- aV = -i Vbar(u) c  (eqn:Vbar-quad) --------------------------------
    v = v0 / (M * M)
    kxx = ux * ux
    kyy = uy * uy
    kzz = uz * uz
    kxz = 2.0 * ux * uz
    kxy = 2.0 * ux * uy
    kyz = 2.0 * uy * uz
    for a in range(N):
        acc = 0j
        for b in range(N):
            re = kxx * Qr[0, a, b] + kyy * Qr[1, a, b] + kzz * Qr[2, a, b] + kxz * Qr[3, a, b]
            im = kxy * Qi[0, a, b] + kyz * Qi[1, a, b]
            acc += complex(re, im) * c[b]
        aV[a] = -1j * v * acc

    # ---- bilinears ---------------------------------------------------------
    _apply_L(N, c, mz, lp, Lxc, Lyc, Lzc)
    n2 = 0.0
    g0 = 0.0
    Scx = 0.0
    Scy = 0.0
    Scz = 0.0
    tx = 0.0
    ty = 0.0
    tz = 0.0
    tsx = 0.0
    tsy = 0.0
    tsz = 0.0
    for i in range(N):
        cr = c[i].real
        ci = c[i].imag
        n2 += cr * cr + ci * ci
        g0 += a0[i].real * cr + a0[i].imag * ci
        Scx += cr * Lxc[i].real + ci * Lxc[i].imag
        Scy += cr * Lyc[i].real + ci * Lyc[i].imag
        Scz += cr * Lzc[i].real + ci * Lzc[i].imag
        tx += a0[i].real * Lxc[i].real + a0[i].imag * Lxc[i].imag
        ty += a0[i].real * Lyc[i].real + a0[i].imag * Lyc[i].imag
        tz += a0[i].real * Lzc[i].real + a0[i].imag * Lzc[i].imag
        tsx += aV[i].real * Lxc[i].real + aV[i].imag * Lxc[i].imag
        tsy += aV[i].real * Lyc[i].real + aV[i].imag * Lyc[i].imag
        tsz += aV[i].real * Lzc[i].real + aV[i].imag * Lzc[i].imag
    f = Mc0 / mu
    Scx *= f
    Scy *= f
    Scz *= f
    tx *= -2.0 * f
    ty *= -2.0 * f
    tz *= -2.0 * f
    tsx *= 2.0 * f
    tsy *= 2.0 * f
    tsz *= 2.0 * f
    dM = -2.0 * Mc0 * g0                               # eqn:master-Mdot

    # ---- frame-specific closure -------------------------------------------
    if frame == 2:
        # inertial axes: no fictitious terms; the geodetic coupling
        # H_dS = gamma_dS L_* . (S + S_c) acts on the cloud as gamma_dS L_* . L
        ox = -gdS * Lvx
        oy = -gdS * Lvy
        oz = -gdS * Lvz
        Gx = Svx + Scx
        Gy = Svy + Scy
        Gz = Svz + Scz
        # eqn:dotS:  dS/dt = tau + gamma_dS L_* x S
        dy[2 * N + 1] = tx + gdS * (Lvy * Svz - Lvz * Svy)
        dy[2 * N + 2] = ty + gdS * (Lvz * Svx - Lvx * Svz)
        dy[2 * N + 3] = tz + gdS * (Lvx * Svy - Lvy * Svx)
        # eqn:dotL:  dL_*/dt = -tau_* + gamma_dS (S + S_c) x L_*
        dy[2 * N + 4] = -tsx + gdS * (Gy * Lvz - Gz * Lvy)
        dy[2 * N + 5] = -tsy + gdS * (Gz * Lvx - Gx * Lvz)
        dy[2 * N + 6] = -tsz + gdS * (Gx * Lvy - Gy * Lvx)
        dy[2 * N + 7] = sx * ux + sy * uy + sz * uz    # d/dt int cos(beta) dt
    else:
        if frame == 1:
            # components along the BH-frame axes: x = cos b x' + sin b z',
            # z = -sin b x' + cos b z'   (inverse of eqn:axes)
            tmp = cb * tx + sb * tz
            tz = -sb * tx + cb * tz
            tx = tmp
            tmp = cb * tsx + sb * tsz
            tsz = -sb * tsx + cb * tsz
            tsx = tmp
            tmp = cb * Scx + sb * Scz
            Scz = -sb * Scx + cb * Scz
            Scx = tmp
        cot = cb / sb
        # eqn:Omega-z
        Oz = -cot * ty / S - tsy / (Ls * sb) + gdS * (S + Scz - cot * Scx)
        # eqn:master-beta
        dbeta = -tx / S + tsz / (Ls * sb) + gdS * Scy
        # eqn:master-varphi
        Jx = Ls * sb + Scx
        Jz = S + Scz + Ls * cb
        J = math.sqrt(Jx * Jx + Scy * Scy + Jz * Jz)
        dphi = (J / S) * (Scy * tx + Jx * (gdS * Ls * S * sb - ty)) / (Jx * Jx + Scy * Scy)
        if frame == 0:
            ox = -ty / S                               # eqn:Omega
            oy = tx / S
            oz = Oz
        else:
            ox = -ty / S * cb - Oz * sb                # eqn:Omega-x-prime
            oy = tx / S + dbeta                        # eqn:Omega-y-prime
            oz = -ty / S * sb + Oz * cb                # eqn:Omega-z-prime
        dy[2 * N + 1] = tz                             # eqn:master-Sdot
        dy[2 * N + 2] = dbeta
        dy[2 * N + 3] = dphi
        dy[2 * N + 4] = cb                             # d/dt int cos(beta) dt
    dy[2 * N] = dM

    # dc/dt = a0 + aV + i (Omega . L) c     (eqn:master-ca / eqn:master-cprime)
    lam = 0.0
    for i in range(N):
        r[i] = a0[i] + aV[i] + 1j * (ox * Lxc[i] + oy * Lyc[i] + oz * Lzc[i])
        lam += c[i].real * r[i].imag - c[i].imag * r[i].real
    if gauge == 1 and n2 > 0.0:
        # parallel-transport phase gauge: remove the global phase rotation
        lam /= n2
        for i in range(N):
            r[i] = r[i] - 1j * lam * c[i]
    for i in range(N):
        dy[i] = r[i].real
        dy[N + i] = r[i].imag


@_jit
def monitor(y, ipar, fpar, mz, lp, wc, mon):
    """Conserved quantities and stopping variables of the state ``y``."""
    N = ipar[0]
    frame = ipar[1]
    mu = fpar[0]
    Mc0 = fpar[1]
    Ls = fpar[2]
    c = wc[0]
    Lxc = wc[3]
    Lyc = wc[4]
    Lzc = wc[5]
    for i in range(N):
        c[i] = complex(y[i], y[N + i])
    _apply_L(N, c, mz, lp, Lxc, Lyc, Lzc)
    n2 = 0.0
    Scx = 0.0
    Scy = 0.0
    Scz = 0.0
    for i in range(N):
        cr = c[i].real
        ci = c[i].imag
        n2 += cr * cr + ci * ci
        Scx += cr * Lxc[i].real + ci * Lxc[i].imag
        Scy += cr * Lyc[i].real + ci * Lyc[i].imag
        Scz += cr * Lzc[i].real + ci * Lzc[i].imag
    f = Mc0 / mu
    Scx *= f
    Scy *= f
    Scz *= f
    M = y[2 * N]
    Mc = Mc0 * n2
    if frame == 2:
        Svx = y[2 * N + 1]
        Svy = y[2 * N + 2]
        Svz = y[2 * N + 3]
        Lvx = y[2 * N + 4]
        Lvy = y[2 * N + 5]
        Lvz = y[2 * N + 6]
        S = math.sqrt(Svx * Svx + Svy * Svy + Svz * Svz)
        Lm = math.sqrt(Lvx * Lvx + Lvy * Lvy + Lvz * Lvz)
        ux = Lvx / Lm
        uy = Lvy / Lm
        uz = Lvz / Lm
        shx = Svx / S
        shy = Svy / S
        shz = Svz / S
        cosb = shx * ux + shy * uy + shz * uz
        cx = shy * uz - shz * uy
        cy = shz * ux - shx * uz
        cz = shx * uy - shy * ux
        sinb = math.sqrt(cx * cx + cy * cy + cz * cz)
    else:
        S = y[2 * N + 1]
        beta = y[2 * N + 2]
        sinb = math.sin(beta)
        cosb = math.cos(beta)
        Lm = Ls
        if frame == 0:
            shx = 0.0
            shy = 0.0
            shz = 1.0
            ux = sinb
            uy = 0.0
            uz = cosb
        else:
            shx = -sinb
            shy = 0.0
            shz = cosb
            ux = 0.0
            uy = 0.0
            uz = 1.0
        Svx = S * shx
        Svy = S * shy
        Svz = S * shz
        Lvx = Lm * ux
        Lvy = Lm * uy
        Lvz = Lm * uz
    Gx = Svx + Scx
    Gy = Svy + Scy
    Gz = Svz + Scz
    Jx = Gx + Lvx
    Jy = Gy + Lvy
    Jz = Gz + Lvz
    mon[0] = M + Mc
    mon[1] = math.sqrt(Jx * Jx + Jy * Jy + Jz * Jz)
    mon[2] = Jx
    mon[3] = Jy
    mon[4] = Jz
    mon[5] = Lm
    # eqn:Scons:  K = (S + S_c) . L_hat_* + |S + S_c|^2 / (2 L_*)
    mon[6] = Gx * ux + Gy * uy + Gz * uz + (Gx * Gx + Gy * Gy + Gz * Gz) / (2.0 * Lm)
    mon[7] = cosb
    mon[8] = sinb
    mon[9] = Mc / M
    mon[10] = mu * M
    mon[11] = S / (M * M)
    mon[12] = shx
    mon[13] = shy
    mon[14] = shz
    mon[15] = S


@_jit
def update_diagnostics(first, mon, hstep, frame, cons0, cons, st):
    """Fold one accepted step into the conservation maxima and band statistics.

    ``st = [cosb_min, cosb_max, int cosb dt, T, cosb_prev, phi_acc, px, py, pz]``;
    ``cons = max relative deviations of [M+Mc, |J|, J vector, L_*, K]``.
    """
    d = abs(mon[0] - cons0[0]) / cons0[0]
    if d > cons[0]:
        cons[0] = d
    d = abs(mon[1] - cons0[1]) / cons0[1]
    if d > cons[1]:
        cons[1] = d
    if frame == 2:
        dx = mon[2] - cons0[2]
        dyy = mon[3] - cons0[3]
        dz = mon[4] - cons0[4]
        d = math.sqrt(dx * dx + dyy * dyy + dz * dz) / cons0[1]
        if d > cons[2]:
            cons[2] = d
    d = abs(mon[5] - cons0[5]) / cons0[5]
    if d > cons[3]:
        cons[3] = d
    d = abs(mon[6] - cons0[6]) / cons0[7]
    if d > cons[4]:
        cons[4] = d
    cosb = mon[7]
    # azimuth of S_hat about the fixed J_hat (inertial run): accumulate the
    # rotation of the projection of S_hat on the plane orthogonal to J_hat
    px = 0.0
    py = 0.0
    pz = 0.0
    if frame == 2:
        jx = cons0[2] / cons0[1]
        jy = cons0[3] / cons0[1]
        jz = cons0[4] / cons0[1]
        dj = mon[12] * jx + mon[13] * jy + mon[14] * jz
        px = mon[12] - dj * jx
        py = mon[13] - dj * jy
        pz = mon[14] - dj * jz
    if first:
        st[0] = cosb
        st[1] = cosb
        st[2] = 0.0
        st[3] = 0.0
        st[5] = 0.0
    else:
        if cosb < st[0]:
            st[0] = cosb
        if cosb > st[1]:
            st[1] = cosb
        st[2] += 0.5 * (st[4] + cosb) * hstep
        st[3] += hstep
        if frame == 2:
            crx = st[7] * pz - st[8] * py
            cry = st[8] * px - st[6] * pz
            crz = st[6] * py - st[7] * px
            sn = crx * (cons0[2] / cons0[1]) + cry * (cons0[3] / cons0[1]) + crz * (cons0[4] / cons0[1])
            cs = st[6] * px + st[7] * py + st[8] * pz
            if sn != 0.0 or cs != 0.0:
                st[5] += math.atan2(sn, cs)
    st[4] = cosb
    st[6] = px
    st[7] = py
    st[8] = pz


# status codes of dop853_run
DONE, PATCH, XFLOOR, SINSTOP, MAXSTEPS, FAILED, SPIN, DOMAIN = 0, 1, 2, 3, 4, 5, 6, 7
STATUS_TEXT = {
    DONE: "reached t_max",
    PATCH: "left the spectrum patch",
    XFLOOR: "cloud exhausted (X below X_floor)",
    SINSTOP: "sin(beta) below the stopping threshold",
    MAXSTEPS: "step budget exhausted",
    FAILED: "step size underflow / non-finite right-hand side",
    SPIN: "BH spin left the interval 0 < atilde < 1",
    DOMAIN: "left the domain of the spectrum model",
}


@_jit
def dop853_run(y, t, h, t_eval, k, rtol, gid, gatol, ctrl, ipar, fpar, mz, lp, mstart, vinv,
               Qr, Qi, scoef, out_y, out_aux, cons0, cons, st, counters, tabC, tabA, tabB, tabE3, tabE5):
    """Adaptive DOP853 integration with per-step monitoring.

    Integrates from ``t`` (state ``y``, modified in place) through the output
    times ``t_eval[k:]``, landing on each of them exactly.  Returns
    ``(status, t, h, k)``.
    ``ctrl = [X_floor, sin_stop, max_steps, patch_frac, align_stop, c_rel]``.

    Error control: the components are grouped (``gid``) into the complex
    amplitudes, the vectors and the scalars; the local error of a component
    is measured against ``gatol + rtol * |group|``, where for an amplitude
    ``|group| = max(|c_a|, c_rel * ||c||)``.
    """
    ny = y.shape[0]
    N = ipar[0]
    frame = ipar[1]
    ns = tabC.shape[0]
    ng = gatol.shape[0]
    K = np.zeros((ns + 1, ny))
    ys = np.zeros(ny)
    ynew = np.zeros(ny)
    wc = np.zeros((NWC, N), dtype=np.complex128)
    wr = np.zeros(2 * scoef.shape[1] + 2)
    mon = np.zeros(NMON)
    gn0 = np.zeros(ng)
    gn1 = np.zeros(ng)
    X_floor = ctrl[0]
    sin_stop = ctrl[1]
    max_steps = int(ctrl[2])
    pfrac = ctrl[3]
    align_stop = ctrl[4]
    c_rel2 = ctrl[5] * ctrl[5]
    n_eval = t_eval.shape[0]
    nsteps = 0
    rejected = False
    rhs(y, K[0], ipar, fpar, mz, lp, mstart, vinv, Qr, Qi, scoef, wc, wr)
    counters[2] += 1
    while True:
        if k >= n_eval:
            return DONE, t, h, k
        if nsteps >= max_steps:
            return MAXSTEPS, t, h, k
        t_target = t_eval[k]
        rem = t_target - t
        land = False
        hs = h
        if hs * 1.01 >= rem:
            hs = rem
            land = True
        # ---- stages ----
        for s in range(1, ns):
            for i in range(ny):
                acc = 0.0
                for j in range(s):
                    acc += tabA[s, j] * K[j, i]
                ys[i] = y[i] + hs * acc
            rhs(ys, K[s], ipar, fpar, mz, lp, mstart, vinv, Qr, Qi, scoef, wc, wr)
        for i in range(ny):
            acc = 0.0
            for j in range(ns):
                acc += tabB[j] * K[j, i]
            ynew[i] = y[i] + hs * acc
        rhs(ynew, K[ns], ipar, fpar, mz, lp, mstart, vinv, Qr, Qi, scoef, wc, wr)
        counters[2] += ns
        nsteps += 1
        # ---- error estimate (group-wise scales) ----
        for g in range(ng):
            gn0[g] = 0.0
            gn1[g] = 0.0
        for i in range(ny):
            g = gid[i]
            gn0[g] += y[i] * y[i]
            gn1[g] += ynew[i] * ynew[i]
        cn2 = 0.0
        for g in range(N):                     # groups 0..N-1 are the complex amplitudes
            gn0[g] = max(gn0[g], gn1[g])
            cn2 += gn0[g]
        for g in range(N):
            gn0[g] = max(gn0[g], c_rel2 * cn2)
        e5 = 0.0
        e3 = 0.0
        for i in range(ny):
            g = gid[i]
            sc = gatol[g] + rtol * math.sqrt(max(gn0[g], gn1[g]))
            a5 = 0.0
            a3 = 0.0
            for j in range(ns + 1):
                a5 += tabE5[j] * K[j, i]
                a3 += tabE3[j] * K[j, i]
            a5 /= sc
            a3 /= sc
            e5 += a5 * a5
            e3 += a3 * a3
        if e5 == 0.0 and e3 == 0.0:
            err = 0.0
        else:
            err = abs(hs) * e5 / math.sqrt((e5 + 0.01 * e3) * ny)
        if err <= 1.0:
            # ---- accept ----
            if err == 0.0:
                fac = 10.0
            else:
                fac = min(10.0, 0.9 * err ** (-0.125))
            if rejected:
                fac = min(1.0, fac)
            rejected = False
            if land:
                t = t_target
                h = max(h, hs * fac)
            else:
                t = t + hs
                h = hs * fac
            for i in range(ny):
                y[i] = ynew[i]
                K[0, i] = K[ns, i]
            counters[0] += 1
            monitor(y, ipar, fpar, mz, lp, wc, mon)
            update_diagnostics(False, mon, hs, frame, cons0, cons, st)
            if land:
                for i in range(ny):
                    out_y[k, i] = y[i]
                out_aux[k, 0] = st[0]
                out_aux[k, 1] = st[1]
                if st[3] > 0.0:
                    out_aux[k, 2] = st[2] / st[3]
                else:
                    out_aux[k, 2] = mon[7]
                out_aux[k, 3] = st[5]
                st[0] = mon[7]
                st[1] = mon[7]
                st[2] = 0.0
                st[3] = 0.0
                k += 1
            if mon[9] < X_floor:
                return XFLOOR, t, h, k
            if frame != 2 and mon[8] < sin_stop:
                return SINSTOP, t, h, k
            if frame == 2 and mon[8] < align_stop and mon[7] > 0.0:
                return SINSTOP, t, h, k
            if not (mon[11] > 0.0 and mon[11] < 1.0):
                return SPIN, t, h, k
            if abs(mon[10] - fpar[5]) > pfrac * fpar[6] or abs(mon[11] - fpar[7]) > pfrac * fpar[8]:
                return PATCH, t, h, k
        else:
            # ---- reject (also when err is nan) ----
            counters[1] += 1
            rejected = True
            if err > 1.0:
                h = hs * max(0.2, 0.9 * err ** (-0.125))
            else:
                h = hs * 0.2
            if not (h > 1e-13 * max(abs(t), abs(rem))):
                return FAILED, t, h, k


def tableau():
    """The DOP853 coefficient arrays ``(C, A, B, E3, E5)``."""
    return (np.ascontiguousarray(_tab.C), np.ascontiguousarray(_tab.A), np.ascontiguousarray(_tab.B),
            np.ascontiguousarray(_tab.E3), np.ascontiguousarray(_tab.E5))
