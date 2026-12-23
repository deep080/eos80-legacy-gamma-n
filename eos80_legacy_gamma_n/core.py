#!/usr/bin/env python3
"""
eos80_legacy_gamma_n -- neutral density (gamma_n) in pure Python / NumPy.

A port of the TEOS-10 MATLAB function ``eos80_legacy_gamma_n`` (version
3.05.10, 6th March 2018) and of the library routines it calls, so that the
neutral density of Jackett & McDougall (1997) can be computed without MATLAB.
Results agree with the MATLAB function to well within the 1e-6 kg m^-3
tolerance of its own check function.

USAGE
    from eos80_legacy_gamma_n import gamma_n

    g = gamma_n(SP, t, p, long, lat)

INPUT
    SP    Practical Salinity                                   [ unitless ]
    t     in-situ temperature (ITS-90)                            [ deg C ]
    p     sea pressure (absolute pressure - 10.1325 dbar)          [ dbar ]
    long  longitude in decimal degrees                [ 0 ... +360 ] or [ -180 ... +180 ]
    lat   latitude in decimal degrees north                      [ -90 ... +90 ]

    SP and t must have the same shape.  p, long and lat may be scalars or
    have the same shape as SP.

OUTPUT
    gamma_n  neutral density, same shape as SP                  [ kg m^-3 ]
             NaN where gamma_n is undefined (land, or outside the limits
             0 <= SP <= 42, -2.5 <= t <= 40, 0 <= p <= 10000 dbar,
             -80 <= lat <= 64).

Note that ``t`` is the *in-situ* temperature, which is what the MATLAB
function expects.  If your data are TEOS-10 (Absolute Salinity SA and
Conservative Temperature CT) use ``gamma_n_from_SA_CT`` instead of passing CT
as ``t``.

The lookup table ``eos80_legacy_gamma_n_data.npz`` must sit next to this file.
It holds the same reference data set as ``eos80_legacy_gamma_n_data.mat`` in
the MATLAB toolbox; ``build_data_file`` recreates it from that .mat file.

REFERENCES
    Jackett, D.R., and T.J. McDougall, 1997: A Neutral Density Variable for
    the World's Oceans. J. Phys. Oceanogr., 27, 237-263.

    UNESCO, 1983: Algorithms for computation of fundamental properties of
    seawater. UNESCO Technical Papers in Marine Science 44, 53 pp.

    Bryden, H., 1973: Deep-Sea Res., 20, 401-408 (adiabatic lapse rate).
    Bigg, P.H., 1967: Br. J. Applied Physics, 8, 521-537 (pure water density).
    Millero, F.J., et al., 1980: Deep-Sea Res. 27A, 255-264 (EOS-80).

Notes
    This is a direct port, including the quirks of the MATLAB original: in
    particular eos80_legacy_sigma derives its pressure indices from p alone,
    so with a scalar pressure and vector SP/t only the first element receives
    the pressure correction.  For inputs of up to one million samples the port
    reproduces MATLAB's results to machine precision.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = ["gamma_n", "gamma_n_from_SA_CT", "build_data_file"]

_DATA_NAME = "eos80_legacy_gamma_n_data.npz"
_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), _DATA_NAME)

# Tolerance on the locally referenced potential density difference between the
# sample and the reference cast, in kg m^-3 (about 0.1 dbar in pressure).
_DELTA = 1e-9
# Far more than level-stepping plus bisection to double precision ever needs;
# MATLAB would loop forever in the pathological case this guards against.
_MAX_ITER = 500
# Samples are processed in blocks to bound the memory used by the (nz, n)
# reference-cast arrays.  One million matches the size of the TS grids in
# ts.ipynb (and therefore MATLAB's single-call batching on those cells).
_CHUNK = 1_000_000

# Vertices of the line separating the Pacific from the Atlantic through
# Central America (gsw_refdata_add_ca_barrier.m).
_LONGS_PAN = np.array([260.0, 272.59, 276.5, 278.65, 280.73, 295.217])
_LATS_PAN = np.array([19.55, 13.97, 9.6, 8.1, 9.33, 0.0])

_reference = None


def _load_reference():
    """Load the gamma_n look-up table once and keep it in memory."""
    global _reference
    if _reference is None:
        if not os.path.exists(_DATA_FILE):
            raise FileNotFoundError(
                f"{_DATA_NAME} not found next to eos80_legacy_gamma_n.py; "
                "build it with build_data_file(<path to eos80_legacy_gamma_n_data.mat>)")
        with np.load(_DATA_FILE) as d:
            # MATLAB keeps the reference casts in [level, lat, lon] arrays.
            # Flatten the horizontal dimensions the way MATLAB numbers them
            # (column = lat + lon*ny) so a cast is one column.
            _reference = {k: d[k] for k in d.files}
            for k in ("gamma_n_ref", "a_ref", "SP_ref", "t_ref"):
                v = _reference[k]
                _reference[k] = v.reshape((v.shape[0], -1), order="F")
    return _reference


# ----------------------------------------------------------------------------
# EOS-80 seawater routines (library of the MATLAB toolbox)
# ----------------------------------------------------------------------------

def _adiabatic_lapse_rate(SP, t, p):
    """Adiabatic temperature gradient [deg C / dbar] (Bryden, 1973).

    Check value: SP = 40, t = 40 deg C, p = 10000 dbar -> 3.255976e-4.
    """
    dSP = SP - 35.0
    a = ((-2.1687e-16 * t + 1.8676e-14) * t - 4.6206e-13)
    b = ((2.7759e-12 * t - 1.1351e-10) * dSP
         + ((-5.4481e-14 * t + 8.733e-12) * t - 6.7795e-10) * t + 1.8741e-8)
    return ((a * p + b) * p
            + (-4.2393e-8 * t + 1.8932e-6) * dSP
            + ((6.6228e-10 * t - 6.836e-8) * t + 8.5258e-6) * t + 3.5803e-5)


def _pt(SP, t, p, pr):
    """Potential temperature [deg C] referred to pressure pr, by 4th-order
    Runge-Kutta integration of the adiabatic lapse rate.

    Check value: SP = 40, t = 40 deg C, p = 10000 dbar, pr = 0 -> 36.89073.
    """
    h = pr - p
    xk = h * _adiabatic_lapse_rate(SP, t, p)
    t = t + 0.5 * xk
    q = xk
    p = p + 0.5 * h
    xk = h * _adiabatic_lapse_rate(SP, t, p)
    t = t + 0.29289322 * (xk - q)
    q = 0.58578644 * xk + 0.121320344 * q
    xk = h * _adiabatic_lapse_rate(SP, t, p)
    t = t + 1.707106781 * (xk - q)
    q = 3.414213562 * xk - 4.121320344 * q
    p = p + 0.5 * h
    xk = h * _adiabatic_lapse_rate(SP, t, p)
    return t + (xk - 2.0 * q) / 6.0


def _sigma(SP, t, p):
    """In-situ density of seawater minus 1000 [kg m^-3] (EOS-80, Millero &
    Poisson 1981; Bigg 1967 for pure water).

    Check value: SP = 40, t = 40 deg C, p = 10000 dbar -> 59.82037.
    """
    # Deliberately mirrors MATLAB's eos80_legacy_sigma: p_scaled is derived
    # from p alone, so when p is a scalar (as in the reference densities of
    # the extrapolation routine) find(p_scaled > 0) selects just index 0 even
    # when SP, t and sr are arrays.  Keeping this behaviour makes the port
    # bit-compatible with eos80_legacy_gamma_n for batched calls.
    p_scaled = np.atleast_1d(p) * 0.1
    sr = np.sqrt(SP)
    r3500 = 1028.1063
    v350p0 = 9.726620681149411e-04

    # pure water density at atmospheric pressure
    r1 = ((((6.536332e-9 * t - 1.120083e-6) * t + 1.001685e-4) * t
           - 9.095290e-3) * t + 6.793952e-2) * t - 28.263737
    # seawater density at atmospheric pressure
    r2 = (((5.3875e-9 * t - 8.2467e-7) * t + 7.6438e-5) * t - 4.0899e-3) * t + 8.24493e-1
    r3 = (-1.6546e-6 * t + 1.0227e-4) * t - 5.72466e-3
    sig = (4.8314e-4 * SP + r3 * sr + r2) * SP + r1
    sva = -sig * v350p0 / (r3500 + sig)
    sigma = sig + 28.106331

    # pressure dependence (only where p > 0, as in the MATLAB code)
    ip = np.flatnonzero(p_scaled > 0)
    if ip.size:
        SP, t, p, sr = SP[ip], t[ip], p_scaled[ip], sr[ip]
        e = (9.1697e-10 * t + 2.0816e-8) * t - 9.9348e-7
        bw = (5.2787e-8 * t - 6.12293e-6) * t + 3.47718e-5
        b = bw + e * SP
        c = (-1.6078e-6 * t - 1.0981e-5) * t + 2.2838e-3
        aw = ((-5.77905e-7 * t + 1.16092e-4) * t + 1.43713e-3) * t - 0.1194975
        a = (1.91075e-4 * sr + c) * SP + aw
        b1 = (-5.3009e-4 * t + 1.6483e-2) * t + 7.944e-2
        a1 = ((-6.1670e-5 * t + 1.09987e-2) * t - 0.603459) * t + 54.6746
        kw = (((-5.155288e-5 * t + 1.360477e-2) * t - 2.327105) * t + 148.4206) * t - 1930.06
        # secant bulk modulus: its anomaly from that of standard seawater (dk),
        # and that of standard seawater itself (k35)
        dk = (b * p + a) * p + (b1 * sr + a1) * SP + kw
        k35 = (5.03217e-5 * p + 3.359406) * p + 21582.27
        gam = p / k35
        pk = 1.0 - gam
        sva_i = sva[ip] * pk + (v350p0 + sva[ip]) * p * dk / (k35 * (k35 + dk))
        v350p = v350p0 * pk
        dr35p = gam / v350p
        dvan = sva_i / (v350p * (v350p + sva_i))
        sigma[ip] = 28.106331 + dr35p - dvan
    return sigma


def _pot_rho_pref(SP, t, p, pref):
    """Potential density (not the anomaly) referenced to pref [kg m^-3]."""
    return 1000.0 + _sigma(SP, _pt(SP, t, p, pref), pref)


# ----------------------------------------------------------------------------
# Neutral tangent plane search (eos80_legacy_ntp_bottle_to_cast.m)
# ----------------------------------------------------------------------------

def _ntp_bottle_to_cast(SP_b, t_b, p_b, SP, t, p):
    """Find SP, t and p on each reference cast where the cast has the same
    potential density as the sample, referenced to the mean of the two
    pressures (the neutral tangent plane).

    SP_b, t_b, p_b are (m,) arrays with one sample per cast; SP, t, p are
    (nz, m) arrays holding the reference casts (p is NaN wherever SP is).
    Returns three (m,) arrays, NaN where no intercept exists.
    """
    m = SP_b.size
    SP_ntp = np.full(m, np.nan)
    t_ntp = np.full(m, np.nan)
    p_ntp = np.full(m, np.nan)

    # gsw_gamma_discard_NaNs: drop samples without salinity and casts on land
    wet = ~np.isnan(SP_b) & ~np.all(np.isnan(SP), axis=0)
    Idata = np.flatnonzero(wet)
    if Idata.size == 0:
        return SP_ntp, t_ntp, p_ntp

    SP, t, p = SP[:, Idata], t[:, Idata], p[:, Idata]
    SP_b, t_b, p_b = SP_b[Idata], t_b[Idata], p_b[Idata]
    nz, n = SP.shape
    valid = ~np.isnan(SP)
    first = np.argmax(valid, axis=0)                       # shallowest wet level
    last = nz - 1 - np.argmax(valid[::-1, :], axis=0)      # deepest wet level

    # start at the cast level at or above the sample pressure
    row = (p_b >= p).sum(axis=0) - 1
    row = np.where(p_b < p[0], 0, row)
    row = np.maximum(row, 0)
    ar = np.arange(n)
    SP_tmp, t_tmp, p_tmp = SP[row, ar], t[row, ar], p[row, ar]

    searched = ~np.isnan(SP_tmp)
    go_shallow_old = np.zeros(n, dtype=bool)
    go_deep_old = np.zeros(n, dtype=bool)
    bisect = np.zeros(n, dtype=bool)
    SP1 = t1 = p1 = SP2 = t2 = p2 = None

    n_iter = 0
    while True:
        n_iter += 1
        if n_iter > _MAX_ITER:
            raise RuntimeError("eos80_legacy_ntp_bottle_to_cast: "
                               "the neutral tangent plane search did not converge")

        p_mid = 0.5 * (p_b + p_tmp)
        diff = (_pot_rho_pref(SP_tmp, t_tmp, p_tmp, p_mid)
                - _pot_rho_pref(SP_b, t_b, p_b, p_mid))

        go_shallow = diff >= _DELTA                # the intercept is shallower
        go_deep = diff <= -_DELTA                  # the intercept is deeper
        # the current cast level is missing data: jump to the wet part
        go_shallow_nan = np.isnan(diff) & ~searched & (row > last)
        go_deep_nan = np.isnan(diff) & ~searched & (row < first)
        go_shallow = go_shallow | go_shallow_nan
        go_deep = go_deep | go_deep_nan
        final = np.abs(diff) < _DELTA
        searched = searched | ~np.isnan(diff)

        if final.any():
            f = final
            SP_ntp[Idata[f]] = SP_tmp[f]
            t_ntp[Idata[f]] = t_tmp[f]
            p_ntp[Idata[f]] = p_tmp[f]

        # the intercept lies between the last two cast levels tried: bisect
        crossed = (go_shallow_old & go_deep & searched) | (go_deep_old & go_shallow & searched)
        bisect = bisect | crossed
        search = (go_deep | go_shallow) & ~bisect & ~final

        inc = np.zeros(n, dtype=np.int64)
        inc[go_deep & search] = 1
        inc[go_shallow & search] = -1
        inc[go_deep_nan & search] = first[go_deep_nan & search] - row[go_deep_nan & search]
        inc[go_shallow_nan & search] = last[go_shallow_nan & search] - row[go_shallow_nan & search]
        row = row + inc

        out = search & ((row < 0) | (row > nz - 1))       # above or below the cast
        done = (np.isnan(diff) & searched) | final | out
        keep = ~done
        if not keep.any():
            break
        search = search[keep]
        if not np.all((search & ~bisect[keep]) | (~search & bisect[keep])):
            raise RuntimeError("eos80_legacy_ntp_bottle_to_cast: error # 3 "
                               "(a cast level is missing inside the cast)")

        # ends of the bisection bracket: the point just left, and the one before
        crossed = crossed[keep]
        if SP1 is None:
            SP2, t2, p2 = SP_tmp[keep], t_tmp[keep], p_tmp[keep]
        else:
            SP1, t1, p1 = SP1[keep], t1[keep], p1[keep]
            SP2, t2, p2 = SP2[keep], t2[keep], p2[keep]
            SP2[crossed], t2[crossed], p2[crossed] = SP1[crossed], t1[crossed], p1[crossed]
        SP1, t1, p1 = SP_tmp[keep], t_tmp[keep], p_tmp[keep]
        SP_b, t_b, p_b = SP_b[keep], t_b[keep], p_b[keep]
        # ar is each sample's own column of the cast arrays, which are not compacted
        Idata, row, first, last, ar = (x[keep] for x in (Idata, row, first, last, ar))
        go_shallow_old, go_deep_old = go_shallow[keep], go_deep[keep]
        bisect, searched = bisect[keep], searched[keep]

        n = Idata.size
        SP_tmp = np.full(n, np.nan)
        t_tmp = np.full(n, np.nan)
        p_tmp = np.full(n, np.nan)
        SP_tmp[search] = SP[row[search], ar[search]]
        t_tmp[search] = t[row[search], ar[search]]
        p_tmp[search] = p[row[search], ar[search]]
        if bisect.any():
            SP_tmp[bisect] = 0.5 * (SP1[bisect] + SP2[bisect])
            t_tmp[bisect] = 0.5 * (t1[bisect] + t2[bisect])
            p_tmp[bisect] = 0.5 * (p1[bisect] + p2[bisect])

    return SP_ntp, t_ntp, p_ntp


# ----------------------------------------------------------------------------
# Extrapolation beyond the reference cast (eos80_legacy_gamma_n_labelling_
# extrapolation.m)
# ----------------------------------------------------------------------------

def _extrapolation(SP, t, p, SP_ref, t_ref, gamma_n_ref, p_ref):
    """gamma_n of samples lighter than the top or denser than the bottom of
    the reference cast.  SP, t, p are (m,); SP_ref, t_ref and gamma_n_ref are
    (nz, m); p_ref is (nz,).  Returns (gamma, weight), both (m,).
    """
    m = SP.size
    gamma = np.full(m, np.nan)
    weight = np.ones(m)

    # lighter than the top of the cast: extrapolate with the top two levels
    pmid_top = 0.5 * (p + p_ref[0])
    pot_rho_top = _pot_rho_pref(SP, t, p, pmid_top)
    pot_rho_ref_top = _pot_rho_pref(SP_ref[0], t_ref[0], p_ref[0], pmid_top)
    light = pot_rho_top < pot_rho_ref_top
    if light.any():
        pmid_ref_top = 0.5 * (p_ref[0] + p_ref[1])
        rho_shallow = _pot_rho_pref(SP_ref[0, light], t_ref[0, light], p_ref[0], pmid_ref_top)
        rho_deep = _pot_rho_pref(SP_ref[1, light], t_ref[1, light], p_ref[1], pmid_ref_top)
        b_ref = ((gamma_n_ref[0, light] - gamma_n_ref[1, light])
                 / (rho_shallow - rho_deep))
        gamma[light] = (gamma_n_ref[0, light]
                        + b_ref * (pot_rho_top[light] - pot_rho_ref_top[light]))

    # denser than the bottom of the cast: extrapolate with the two deepest levels
    j = np.flatnonzero(np.isnan(gamma))
    if j.size == 0:
        return gamma, weight
    g_col = gamma_n_ref[:, j]
    # level of the densest (deepest) wet point of each cast
    ideep = np.argmax(np.where(np.isnan(g_col), -np.inf, g_col), axis=0)
    ok = ~np.all(np.isnan(g_col), axis=0) & (ideep > 0)
    j, ideep = j[ok], ideep[ok]
    if j.size == 0:
        return gamma, weight

    pmid_bottom = 0.5 * (p[j] + p_ref[ideep])
    pot_rho_bottom = _pot_rho_pref(SP[j], t[j], p[j], pmid_bottom)
    pot_rho_ref_bottom = _pot_rho_pref(SP_ref[ideep, j], t_ref[ideep, j], p_ref[ideep], pmid_bottom)
    heavy = pot_rho_bottom > pot_rho_ref_bottom
    j, ideep = j[heavy], ideep[heavy]
    if j.size == 0:
        return gamma, weight

    pmid_ref_bottom = 0.5 * (p_ref[ideep] + p_ref[ideep - 1])
    rho_shallow = _pot_rho_pref(SP_ref[ideep - 1, j], t_ref[ideep - 1, j],
                                p_ref[ideep - 1], pmid_ref_bottom)
    rho_deep = _pot_rho_pref(SP_ref[ideep, j], t_ref[ideep, j],
                             p_ref[ideep], pmid_ref_bottom)
    b_ref = ((gamma_n_ref[ideep, j] - gamma_n_ref[ideep - 1, j])
             / (rho_deep - rho_shallow))
    delta_gamma = b_ref * (pot_rho_bottom[heavy] - pot_rho_ref_bottom[heavy])
    gamma[j] = gamma_n_ref[ideep, j] + delta_gamma
    # the further the extrapolation, the smaller the weight (0 beyond 0.3 kg m^-3)
    weight[j] = np.clip((0.3 - delta_gamma) / 0.3, 0.0, None)
    return gamma, weight


# ----------------------------------------------------------------------------
# Handling of missing values (gsw_refdata_replace_nan.m, gsw_weighted_nanmean.m)
# ----------------------------------------------------------------------------

def _replace_nan(ref_data, weights):
    """Fill missing corners with the weighted mean of the corners that exist,
    and pull partly extrapolated corners toward that mean.

    ref_data and weights are (4, n); returns (data, weights), both (4, n).
    """
    weighted = weights * ref_data
    missing = np.isnan(weighted)
    weighted = np.where(missing, 0.0, weighted)
    w = np.where(missing, 0.0, weights)
    sum_w = w.sum(axis=0)
    sum_w[sum_w == 0] = np.nan
    mean = weighted.sum(axis=0) / sum_w
    n_wet = (~missing).sum(axis=0).astype(float)
    n_wet[n_wet == 0] = np.nan
    mean_w = sum_w / n_wet

    mean4 = np.broadcast_to(mean, ref_data.shape)
    mean_w4 = np.broadcast_to(mean_w, ref_data.shape)
    is_nan = np.isnan(ref_data)
    data = np.where(is_nan, mean4, ref_data)
    w = np.where(is_nan, mean_w4, weights)
    return data * w + mean4 * (1.0 - w), w


def _interp1(x, y, xq):
    """MATLAB interp1 defaults: linear, NaN outside the range of x."""
    xq = np.asarray(xq, dtype=float)
    out = np.interp(xq, x, y)
    out[(xq < x[0]) | (xq > x[-1])] = np.nan
    return out


def _add_ca_barrier(ref_data, weights, long, lat, longs_ref, lats_ref, dlongs_ref, dlats_ref):
    """Keep only the corners of each grid cell that lie on the same side of
    Central America as the sample (gsw_refdata_add_ca_barrier.m)."""
    line0 = _interp1(_LONGS_PAN, _LATS_PAN, long)
    line1 = _interp1(_LONGS_PAN, _LATS_PAN, longs_ref)
    line2 = _interp1(_LONGS_PAN, _LATS_PAN, longs_ref + dlongs_ref)
    # corner order as in gamma_ntps: SW, SE, NE, NW
    above = np.stack([
        line1 <= lats_ref,
        line2 <= lats_ref,
        line2 <= lats_ref + dlats_ref,
        line1 <= lats_ref + dlats_ref,
    ])
    other_side = above != (line0 <= lat)[None, :]
    ref_data = np.where(other_side, np.nan, ref_data)
    weights = np.where(other_side, np.nan, weights)
    if np.isnan(ref_data).any():
        ref_data, weights = _replace_nan(ref_data, weights)
    return ref_data, weights


# ----------------------------------------------------------------------------
# Labelling a block of samples (eos80_legacy_gamma_n_labelling.m)
# ----------------------------------------------------------------------------

def _labelling(SP, t, p, long, lat, ref):
    """gamma_n of one block of samples; all inputs are 1-D arrays of equal
    length with no NaN and in-range positions."""
    gamma_n_ref, SP_ref, t_ref = ref["gamma_n_ref"], ref["SP_ref"], ref["t_ref"]
    a_ref, p_ref, long_ref, lat_ref = ref["a_ref"], ref["p_ref"], ref["long_ref"], ref["lat_ref"]
    nz, _ = gamma_n_ref.shape
    nx, ny = long_ref.size, lat_ref.size
    n = SP.size

    # the grid cell around the sample: ix, iy are the lower corners
    ix = np.floor(1.0 + (nx - 1) * (long - long_ref[0]) / (long_ref[-1] - long_ref[0])).astype(np.int64) - 1
    iy = np.floor(1.0 + (ny - 1) * (lat - lat_ref[0]) / (lat_ref[-1] - lat_ref[0])).astype(np.int64) - 1
    ix[ix == nx - 1] = nx - 2
    iy[iy == ny - 1] = ny - 2
    # columns of the reference cast at the four corners: SW, SE, NE, NW
    corners = (iy + ix * ny, iy + (ix + 1) * ny, (iy + 1) + (ix + 1) * ny, (iy + 1) + ix * ny)

    gamma_ntps = np.empty((4, n))
    extrap_weights = np.ones((4, n))

    for k, col in enumerate(corners):
        SP_cast, t_cast = SP_ref[:, col], t_ref[:, col]
        p_cast = np.where(np.isnan(SP_cast), np.nan, p_ref[:, None])
        _, _, p_ntp = _ntp_bottle_to_cast(SP, t, p, SP_cast, t_cast, p_cast)

        # pressure level of the look-up table that contains the intercept
        iz = np.searchsorted(p_ref, p_ntp, side="right") - 1
        found = (iz >= 0) & ~np.isnan(p_ntp)
        iz = np.where(iz == nz - 1, nz - 2, iz)      # exactly on the deepest level

        gamma_ntp = np.full(n, np.nan)
        f = np.flatnonzero(found)
        iz, c = iz[f], col[f]
        rec_dp = 1.0 / (p_ref[iz + 1] - p_ref[iz])
        p1 = (p_ntp[f] - p_ref[iz]) * rec_dp
        p2 = (p_ntp[f] - p_ref[iz + 1]) * rec_dp
        gamma_ntp[f] = (gamma_n_ref[iz, c]
                        + p1 * (gamma_n_ref[iz + 1, c] - gamma_n_ref[iz, c]
                                + p2 * a_ref[iz, c]))

        # no intercept on this cast: extrapolate beyond its top or bottom
        miss = np.isnan(gamma_ntp)
        if miss.any():
            gamma_ntp[miss], extrap_weights[k, miss] = _extrapolation(
                SP[miss], t[miss], p[miss],
                SP_cast[:, miss], t_cast[:, miss], gamma_n_ref[:, col][:, miss], p_ref)
        gamma_ntps[k] = gamma_ntp

    # bilinear weights within the grid cell
    rx = (long - long_ref[ix]) / (long_ref[ix + 1] - long_ref[ix])
    ry = (lat - lat_ref[iy]) / (lat_ref[iy + 1] - lat_ref[iy])

    # the Pacific and the Atlantic are on different sides of Central America
    ca = (np.abs(long - 277.6085) <= 17.6085) & (np.abs(lat - 9.775) <= 9.775)
    if ca.any():
        j = np.flatnonzero(ca)
        gamma_ntps[:, j], extrap_weights[:, j] = _add_ca_barrier(
            gamma_ntps[:, j], extrap_weights[:, j], long[j], lat[j],
            long_ref[ix[j]], lat_ref[iy[j]], 4.0, 4.0)

    # a corner without a value (land) takes the mean of the corners that have one
    fill = np.isnan(gamma_ntps.sum(axis=0)) | (extrap_weights.sum(axis=0) < 1)
    if fill.any():
        j = np.flatnonzero(fill)
        gamma_ntps[:, j] = _replace_nan(gamma_ntps[:, j], extrap_weights[:, j])[0]

    g = gamma_ntps
    return (1.0 - ry) * (g[0] + rx * (g[1] - g[0])) + ry * (g[3] + rx * (g[2] - g[3]))


# ----------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------

def gamma_n(SP, t, p, long, lat):
    """Neutral density gamma_n of Jackett & McDougall (1997)        [kg m^-3]

    Same inputs, outputs and behaviour as the MATLAB function
    ``eos80_legacy_gamma_n``:

    SP    Practical Salinity                                   [ unitless ]
    t     in-situ temperature (ITS-90)                            [ deg C ]
    p     sea pressure (absolute pressure - 10.1325 dbar)          [ dbar ]
    long  longitude in decimal degrees                [ 0 ... +360 ] or [ -180 ... +180 ]
    lat   latitude in decimal degrees north                      [ -90 ... +90 ]

    SP and t must have the same shape; p, long and lat may be scalars or
    arrays of the same shape.  The result has the shape of SP and is NaN
    where gamma_n is not defined (land, or outside 0 <= SP <= 42,
    -2.5 <= t <= 40 deg C, 0 <= p <= 10000 dbar and -80 <= lat <= 64).
    """
    SP = np.array(SP, dtype=float, copy=True)
    t = np.asarray(t, dtype=float)
    if SP.shape != t.shape:
        raise ValueError("gamma_n: SP and t need to be of the same size")
    if np.any(np.asarray(p, dtype=float) < -1.5):
        raise ValueError("gamma_n: pressure needs to be positive")

    p, long, lat = (np.asarray(x, dtype=float) for x in (p, long, lat))
    if SP.ndim == 2:          # a column vector applies to every row, as gsw_resize does
        p, long, lat = (x[:, None] if x.ndim == 1 and x.size == SP.shape[0] else x
                        for x in (p, long, lat))
    p, long, lat = np.broadcast_to(p, SP.shape), np.broadcast_to(long, SP.shape), np.broadcast_to(lat, SP.shape)
    long = np.where(long < 0, long + 360.0, long)
    p = np.where(p < 0, 0.0, p)              # pressures between -1.5 and 0 dbar are the surface

    # samples outside the domain get no value
    SP[(long < 0) | (long > 360) | (lat < -80) | (lat > 64)] = np.nan
    SP[(SP < 0) | (SP > 42) | (t < -2.5) | (t > 40) | (p < 0) | (p > 10000)] = np.nan

    out = np.full(SP.shape, np.nan)
    with np.errstate(all="ignore"):
        ocean = ~np.isnan(SP + t + p + lat + long)
        idx = np.flatnonzero(ocean.ravel())
        ref = _load_reference()
        for start in range(0, idx.size, _CHUNK):
            s = slice(start, start + _CHUNK)
            out.ravel()[idx[s]] = _labelling(SP.ravel()[idx[s]], t.ravel()[idx[s]],
                                             p.ravel()[idx[s]], long.ravel()[idx[s]],
                                             lat.ravel()[idx[s]], ref)
    return out


def gamma_n_from_SA_CT(SA, CT, p, long, lat):
    """Neutral density gamma_n from TEOS-10 input                [kg m^-3]

    SA    Absolute Salinity                                       [ g/kg ]
    CT    Conservative Temperature (ITS-90)                       [ deg C ]
    p     sea pressure                                             [ dbar ]
    long  longitude                                   [ -180 ... +360 ]
    lat   latitude in decimal degrees north                      [ -90 ... +90 ]

    The EOS-80 gamma_n algorithm takes Practical Salinity and in-situ
    temperature; these are recovered from SA and CT with the Gibbs SeaWater
    (gsw) toolbox, which this function requires.
    """
    import gsw

    SA, CT, p, long, lat = (np.asarray(x, dtype=float) for x in (SA, CT, p, long, lat))
    SP = gsw.SP_from_SA(SA, p, long, lat)
    t = gsw.t_from_CT(SA, CT, p)
    return gamma_n(SP, t, p, long, lat)


def build_data_file(mat_file, npz_file=_DATA_FILE):
    """Create the NumPy look-up table from the MATLAB data file
    ``eos80_legacy_gamma_n_data.mat`` (either MATLAB v7 format, read with
    SciPy, or v7.3, read with h5py)."""
    try:
        from scipy.io import loadmat

        data = loadmat(mat_file)
        arrays = {k: np.asarray(v) for k, v in data.items() if not k.startswith("__")}
    except NotImplementedError:                  # MATLAB v7.3 (HDF5) stores arrays transposed
        import h5py

        with h5py.File(mat_file, "r") as f:
            arrays = {k: np.asarray(f[k][()]).T for k in f.keys()}
    arrays = {k: np.squeeze(np.asarray(v, dtype=float)) for k, v in arrays.items()}
    np.savez_compressed(npz_file, **arrays)
    return npz_file


def _self_check():
    """Reproduce eos80_legacy_gamma_n_check_function.m and the EOS-80 check values."""
    print(f"reference data: {_DATA_FILE}")
    lr = _adiabatic_lapse_rate(np.array([40.0]), np.array([40.0]), np.array([10000.0]))
    pt = _pt(np.array([40.0]), np.array([40.0]), np.array([10000.0]), np.array([0.0]))
    sg = _sigma(np.array([40.0]), np.array([40.0]), np.array([10000.0]))
    print(f"adiabatic lapse rate (40, 40, 10000): {lr.item():.6e}   expected 3.255976e-04")
    print(f"potential temperature  (40, 40, 10000 -> 0): {pt.item():.5f}   expected 36.89073")
    print(f"sigma                  (40, 40, 10000): {sg.item():.5f}   expected 59.82037")

    SP = [35.066, 35.086, 35.089, 35.078, 35.025, 34.851, 34.696, 34.572, 34.531, 34.509,
          34.496, 34.452, 34.458, 34.456, 34.488, 34.536, 34.579, 34.612, 34.642, 34.657,
          34.685, 34.707, 34.72, 34.729]
    t = [12.25, 12.21, 12.09, 11.99, 11.69, 10.54, 9.35, 8.36, 7.86, 7.43, 6.87, 6.04, 5.5,
         4.9, 4.04, 3.29, 2.78, 2.45, 2.211, 2.011, 1.894, 1.788, 1.554, 1.38]
    p = [1.0, 48.0, 97.0, 145.0, 194.0, 291.0, 388.0, 485.0, 581.0, 678.0, 775.0, 872.0, 969.0,
         1066.0, 1260.0, 1454.0, 1647.0, 1841.0, 2020.0, 2216.0, 2413.0, 2611.0, 2878.0, 3000.0]
    known = [26.657202583296442, 26.682830469203406, 26.710963096615604, 26.723242299110460,
             26.741488538021695, 26.825445912051336, 26.918689217252997, 26.989761790054338,
             27.039067923101946, 27.089143151019517, 27.166567035269665, 27.260376554533835,
             27.343619695291586, 27.421578895148251, 27.557338511940429, 27.698188932980081,
             27.798443363873236, 27.866285802482334, 27.920185440895871, 27.959264296723756,
             27.997866000490600, 28.031679411184577, 28.079958980601589, 28.117372360538731]
    g = gamma_n(SP, t, p, 187.317, -41.6667)
    err = np.max(np.abs(g - np.asarray(known)))
    print(f"gamma_n check profile: max |difference| = {err:.3e} kg m^-3 (tolerance 1e-6)")
    ok = err < 1e-6 and abs(lr.item() - 3.255976e-4) < 1e-9 \
        and abs(pt.item() - 36.89073) < 5e-6 and abs(sg.item() - 59.82037) < 5e-5
    print("The EOS-80 version of the Neutral Density (gamma_n) code is installed correctly."
          if ok else "gamma_n does NOT reproduce the reference values.")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if _self_check() else 1)
