"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON: timestamps, values)
and writes {"label": ..., "onset_time": ...}.

Method (stdlib only, fully deterministic):
  * Sample the upper (75th pct) and lower (25th pct) envelopes of the
    values on a time grid, each from a +/-3.5 day window (widened when
    sparse).  Envelopes average out daily/weekly cycles and recurring
    operating levels while following genuine level changes.
  * Find long low stretches (inactive/floor periods) from abrupt drops
    and rises of the upper envelope: a valley is floor when its level
    is far below the active levels around it.  Floor readings leave the
    active set; isolated extreme readings are glitches (their timestamps
    still count, their values do not).
  * Apply the brief's rules A (fewer than 15 active readings) and B
    (active span under 14 days) for insufficient_data, and rule C for a
    departure seen only in the last few elevated readings.
  * Otherwise compare candidate shapes on the log upper envelope: a
    level shift (step), a hinge (sustained rise), a bump that recovers
    (spike), or a single drifting line (no change).  A lasting change
    must also lift the lower envelope, so a mere change in the mix of
    recurring operating levels is not mistaken for a step.
  * Restart transients (brief elevated runs that decay back) are
    detected against a local rolling median and excluded from the
    envelope, so they cannot inflate the early baseline and hide a
    step.  Long gaps are bridged by interpolating the envelope
    between the bracketing readings instead of holding a plateau.
  * A refined envelope (95th pct, glitch/transient readings
    excluded) tracks the upper operating level for the baseline,
    spike and step tests; a step with a finite ramp is only called
    a rise when the level keeps climbing well after the shift.
  * The spike peak is the maximum of that refined envelope (a brief
    spike has few readings near its peak, so a percentile misses it),
    a hump spanning a long gap needs only three supporting readings,
    and the spike onset is bracketed against the raw readings so a
    floor stretch cannot pull its midpoint too early.
"""

import json
import math
import os
from bisect import bisect_left, bisect_right

LN3 = math.log(3.0)
MAX_SAMPLE = 200


def quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= n:
        return sorted_vals[-1]
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[lo + 1] * frac


def median(vals):
    return quantile(sorted(vals), 0.5)


def smooth3(vals):
    n = len(vals)
    if n < 3:
        return list(vals)
    out = []
    for i in range(n):
        a = vals[i - 1] if i > 0 else vals[i]
        b = vals[i]
        c = vals[i + 1] if i + 1 < n else vals[i]
        out.append(median([a, b, c]))
    return out


HI_Q2 = 0.95


def grid_envelopes(t, v, width, half, hi_q=0.75):
    """Rolling 75th/25th pct envelopes sampled on a time grid."""
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    ngrid = int(span / width) + 1
    if ngrid > 1800:
        ngrid = 1800
        width = span / (ngrid - 1) if ngrid > 1 else span
    centers = [t0 + (k + 0.5) * width for k in range(ngrid)]
    hi, lo = [], []
    for c in centers:
        # fixed local window: never widen (widening would drag distant
        # active readings into a floor stretch and hide the dip)
        a = bisect_left(t, c - half)
        b = bisect_right(t, c + half)
        if b - a == 0:
            # inside a long gap: interpolate between the bracketing
            # readings instead of holding a plateau (a plateau across a
            # weeks-long gap invents a level that was never observed)
            k = bisect_left(t, c)
            if k <= 0:
                hi.append(v[0])
                lo.append(v[0])
            elif k >= len(t):
                hi.append(v[-1])
                lo.append(v[-1])
            else:
                t0_, t1_ = t[k - 1], t[k]
                f = (c - t0_) / (t1_ - t0_) if t1_ > t0_ else 0.0
                val = v[k - 1] + f * (v[k] - v[k - 1])
                hi.append(val)
                lo.append(val)
            continue
        vals = v[a:b]
        if len(vals) > MAX_SAMPLE:
            step = len(vals) / float(MAX_SAMPLE)
            vals = [vals[int(i * step)] for i in range(MAX_SAMPLE)]
        s = sorted(vals)
        hi.append(quantile(s, hi_q))
        lo.append(quantile(s, 0.25))
    return centers, smooth3(hi), smooth3(lo)


def _prefix(x, y):
    n = len(x)
    px = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        xi = x[i]
        yi = y[i]
        px[i + 1] = px[i] + xi
        pxx[i + 1] = pxx[i] + xi * xi
        py[i + 1] = py[i] + yi
        pxy[i + 1] = pxy[i] + xi * yi
        pyy[i + 1] = pyy[i] + yi * yi
    return px, pxx, py, pxy, pyy


def _const_sse(py, pyy, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    s = py[b] - py[a]
    ss = pyy[b] - pyy[a]
    v = ss - s * s / n
    return v if v > 0.0 else 0.0


def _line_sse(px, pxx, py, pxy, pyy, a, b):
    n = b - a
    if n <= 1:
        return 0.0
    sx = px[b] - px[a]
    sxx = pxx[b] - pxx[a]
    sy = py[b] - py[a]
    sxy = pxy[b] - pxy[a]
    syy = pyy[b] - pyy[a]
    den = n * sxx - sx * sx
    if den <= 1e-12:
        return _const_sse(py, pyy, a, b)
    slope = (n * sxy - sx * sy) / den
    inter = (sy - slope * sx) / n
    v = syy - inter * sy - slope * sxy
    return v if v > 0.0 else 0.0


def _line_fit(px, pxx, py, pxy, a, b):
    n = b - a
    if n <= 0:
        return 0.0, 0.0
    sx = px[b] - px[a]
    sxx = pxx[b] - pxx[a]
    sy = py[b] - py[a]
    sxy = pxy[b] - pxy[a]
    den = n * sxx - sx * sx
    if n <= 1 or den <= 1e-12:
        return sy / n, 0.0
    slope = (n * sxy - sx * sy) / den
    inter = (sy - slope * sx) / n
    return inter, slope


def best_level_shift(x, y):
    n = len(x)
    if n < 11:
        return None, None
    px, pxx, py, pxy, pyy = _prefix(x, y)
    best = None
    best_k = None
    for k in range(4, n - 4):
        if x[k] - x[0] < 10.0 or x[-1] - x[k] < 14.0:
            continue
        sse = _const_sse(py, pyy, 0, k) + _const_sse(py, pyy, k, n)
        if best is None or sse < best:
            best = sse
            best_k = k
    return best, best_k


def best_two_lines(x, y):
    n = len(x)
    if n < 11:
        return None, None, None
    px, pxx, py, pxy, pyy = _prefix(x, y)
    best = None
    best_k = None
    for k in range(4, n - 4):
        if x[k] - x[0] < 10.0 or x[-1] - x[k] < 14.0:
            continue
        sse = (_line_sse(px, pxx, py, pxy, pyy, 0, k)
               + _line_sse(px, pxx, py, pxy, pyy, k, n))
        if best is None or sse < best:
            best = sse
            best_k = k
    if best_k is None:
        return None, None, None
    _i, slope2 = _line_fit(px, pxx, py, pxy, best_k, n)
    return best, best_k, slope2


def _solve3(a):
    """Solve a 3x3 system a (rows [c0,c1,c2,rhs]); returns None if singular."""
    m = [row[:] for row in a]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for r in range(3):
            if r != col and m[r][col] != 0.0:
                f = m[r][col] / pv
                for c in range(col, 4):
                    m[r][c] -= f * m[col][c]
    return [m[i][3] / m[i][i] for i in range(3)]


def _hinge_sse(x, y, px, pxx, py, pxy, pyy, tau):
    """SSE of y ~ a + b*t + c*max(0, t-tau), via prefix sums."""
    n = len(x)
    k = bisect_right(x, tau)
    # sums over post-tau points (t > tau)
    cnt = n - k
    st = px[n] - px[k]
    stt = pxx[n] - pxx[k]
    sy = py[n] - py[k]
    sty = pxy[n] - pxy[k]
    su = st - cnt * tau
    suu = stt - 2.0 * tau * st + cnt * tau * tau
    stu = stt - tau * st
    suy = sty - tau * sy
    # full sums
    s1 = float(n)
    stt_all = pxx[n]
    st_all = px[n]
    sy_all = py[n]
    sty_all = pxy[n]
    syy_all = pyy[n]
    # normal equations for [1, t, u]
    a = [[s1, st_all, su, sy_all],
         [st_all, stt_all, stu, sty_all],
         [su, stu, suu, suy]]
    sol = _solve3(a)
    if sol is None:
        return None
    a0, b0, c0 = sol
    sse = (syy_all - a0 * sy_all - b0 * sty_all - c0 * suy)
    return sse if sse > 0.0 else 0.0


def best_hinge(x, y, lo_t, hi_t):
    """Best continuous hinge (flat-ish then a slope change) break time."""
    n = len(x)
    if n < 11:
        return None, None
    px, pxx, py, pxy, pyy = _prefix(x, y)
    best = None
    best_tau = None
    # coarse scan on grid points, then refine
    cands = []
    step = max(1, n // 200)
    for k in range(0, n, step):
        cands.append(x[k])
    for tau in cands:
        if tau < lo_t or tau > hi_t:
            continue
        sse = _hinge_sse(x, y, px, pxx, py, pxy, pyy, tau)
        if sse is not None and (best is None or sse < best):
            best = sse
            best_tau = tau
    if best_tau is None:
        return None, None
    # refine around the best tau
    for j in range(-8, 9):
        tau = best_tau + j * 0.5
        if tau < lo_t or tau > hi_t:
            continue
        sse = _hinge_sse(x, y, px, pxx, py, pxy, pyy, tau)
        if sse is not None and sse < best:
            best = sse
            best_tau = tau
    return best, best_tau


def refine_rise_onset(x, y, tau0):
    """A rise's onset is where the level first departs from the
    pre-trend extrapolation, not where a two-line fit puts its break
    (convex rises pull that break late, hinges pull it early)."""
    n = len(x)
    if n < 11 or tau0 is None:
        return tau0
    px, pxx, py, pxy, pyy = _prefix(x, y)
    span = x[-1] - x[0]
    tau = tau0
    for _ in range(2):
        cut = min(tau - 5.0, x[0] + 0.35 * span)
        pre = bisect_left(x, cut)
        if pre < 5:
            pre = bisect_left(x, tau - 5.0)
        if pre < 5:
            return tau
        inter, slope = _line_fit(px, pxx, py, pxy, 0, pre)
        found = None
        for i in range(pre, n):
            r = y[i] - (inter + slope * x[i])
            if r > math.log(1.15):
                nxt = [y[j] - (inter + slope * x[j])
                       for j in range(i, min(n, i + 3))]
                if median(nxt) > math.log(1.10):
                    found = x[i]
                    break
        if found is None:
            return tau
        if abs(found - tau) < 0.5:
            return found
        tau = found
    return tau


def transient_flags(t, v):
    """Flag brief elevated runs that decay back to baseline (restart
    transients).  A run is transient when it is short (<=6 readings,
    <=5 days), its peak is modest (<1.6x the local baseline, so a real
    spike -- which must peak higher -- is never flagged), and the level
    returns to baseline on both sides.  The decay tail (readings just
    after the run still above 1.15x baseline) is flagged too."""
    n = len(t)
    flag = [False] * n
    if n < 10:
        return flag
    base = []
    for i in range(n):
        a = max(0, i - 10)
        b = min(n, i + 11)
        base.append(median(v[a:b]))
    i = 0
    while i < n:
        if v[i] > 1.35 * base[i]:
            j = i
            while j + 1 < n and v[j + 1] > 1.30 * base[j + 1]:
                j += 1
            span = t[j] - t[i]
            after = v[j + 1:j + 4]
            before = v[max(0, i - 3):i]
            ret_after = (not after) or median(after) <= 1.25 * base[j]
            ret_before = (not before) or median(before) <= 1.25 * base[i]
            peak = max(v[i:j + 1]) / base[i] if base[i] > 0 else 0.0
            if (j - i + 1) <= 6 and span <= 5.0 and ret_after \
                    and ret_before and peak < 1.6:
                for k in range(i, j + 1):
                    flag[k] = True
                k = j + 1
                while k < n and t[k] - t[j] <= 2.0 \
                        and v[k] > 1.15 * base[k]:
                    flag[k] = True
                    k += 1
            i = j + 1
        else:
            i += 1
    return flag


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    if span <= 0:
        return "insufficient_data", None

    width = min(2.0, max(0.5, span / 600.0))
    half = max(3.5, 2.0 * width)

    # ---- first-pass envelopes (all readings) -> floor valleys --------
    gc, hi1, lo1 = grid_envelopes(t, v, width, half)
    ng = len(gc)
    loghi1 = [math.log(max(h, 1e-300)) for h in hi1]

    floor_idx = [False] * n
    if ng >= 4:
        trans = []
        for i in range(ng):
            j = bisect_right(gc, gc[i] - 4.0) - 1
            if j < 0:
                continue
            d = loghi1[i] - loghi1[j]
            if d >= LN3:
                trans.append((gc[i], 1, d))
            elif d <= -LN3:
                trans.append((gc[i], -1, -d))
        ded = []
        for tr in trans:
            if ded and ded[-1][1] == tr[1] and tr[0] - ded[-1][0] <= 4.0:
                if tr[2] > ded[-1][2]:
                    ded[-1] = tr
            else:
                ded.append(tr)
        valleys = []
        if ded and ded[0][1] == 1:
            valleys.append((t0, ded[0][0], "start"))
        i = 0
        while i < len(ded):
            if ded[i][1] == -1:
                a = ded[i][0]
                b = None
                nxt = None
                for j in range(i + 1, len(ded)):
                    if ded[j][1] == 1:
                        b = ded[j][0]
                        nxt = j
                        break
                if b is None:
                    valleys.append((a, t1, "end"))
                    break
                valleys.append((a, b, "mid"))
                i = nxt
            i += 1
        for a, b, kind in valleys:
            if b - a < 2.0:
                continue
            idx = [k for k in range(ng) if a <= gc[k] <= b]
            if len(idx) < 2:
                continue
            vlev = median([hi1[k] for k in idx])
            left = [hi1[k] for k in range(ng) if a - 14.0 <= gc[k] < a]
            right = [hi1[k] for k in range(ng) if b < gc[k] <= b + 14.0]
            llev = quantile(sorted(left), 0.75) if left else None
            rlev = quantile(sorted(right), 0.75) if right else None
            is_floor = False
            if kind == "mid" and llev is not None and rlev is not None:
                is_floor = vlev < 0.30 * min(llev, rlev)
            elif kind == "start" and rlev is not None:
                is_floor = vlev < 0.12 * rlev
            elif kind == "end" and llev is not None:
                is_floor = vlev < 0.12 * llev
            if not is_floor:
                continue
            ref_left = llev if llev is not None else rlev
            ref_right = rlev if rlev is not None else llev
            # first floor reading: after the last high reading before a
            start_i = 0
            if ref_left is not None:
                last_high = None
                for ii in range(n):
                    if a - 14.0 <= t[ii] < a + 1.0 and v[ii] > 0.5 * ref_left:
                        last_high = ii
                if last_high is not None:
                    start_i = last_high + 1
                else:
                    start_i = bisect_left(t, a - 1.0)
            # last floor reading: before the first high reading after b
            end_i = n - 1
            if ref_right is not None:
                first_high = None
                for ii in range(n):
                    if b - 2.0 <= t[ii] <= b + 14.0 and v[ii] > 0.5 * ref_right:
                        first_high = ii
                        break
                if first_high is not None:
                    end_i = first_high - 1
                else:
                    end_i = bisect_right(t, b + 1.0) - 1
            for ii in range(max(0, start_i), min(n, end_i + 1)):
                floor_idx[ii] = True

    # ---- active set --------------------------------------------------
    act_t = [tt for tt, f in zip(t, floor_idx) if not f]
    act_v = [vv for vv, f in zip(v, floor_idx) if not f]
    na = len(act_t)
    if na < 15:
        return "insufficient_data", None
    aspan = act_t[-1] - act_t[0]
    if aspan < 14.0:
        return "insufficient_data", None

    # ---- envelopes over active readings only -------------------------
    # preliminary (robust 75th pct) envelope: used to flag glitches
    xs, hi_a, lo_a = grid_envelopes(act_t, act_v, width, half)
    # restart transients inflate the early envelope and hide real steps;
    # exclude them (and glitches) from a refined envelope that tracks
    # the upper operating level with a high quantile (the 75th pct
    # underestimates it when the high level is a minority of readings)
    tr = transient_flags(act_t, act_v)

    def envelope_at_pre(tt):
        k = bisect_left(xs, tt)
        cands = []
        if k < len(xs):
            cands.append(hi_a[k])
        if k > 0:
            cands.append(hi_a[k - 1])
        return max(cands) if cands else hi_a[0]

    gl = [vv > 3.5 * envelope_at_pre(tt) or vv < 0.25 * envelope_at_pre(tt)
          for tt, vv in zip(act_t, act_v)]
    env_t = [tt for tt, g, f in zip(act_t, gl, tr) if not g and not f]
    env_v = [vv for vv, g, f in zip(act_v, gl, tr) if not g and not f]
    if len(env_t) >= 8:
        xs, hi_a, lo_a = grid_envelopes(env_t, env_v, width, half,
                                        hi_q=HI_Q2)
    m = len(xs)
    if m < 8:
        return "no_change", None
    ys = [math.log(max(h, 1e-300)) for h in hi_a]
    ylo = [math.log(max(h, 1e-300)) for h in lo_a]

    # envelopes evaluated at the active readings' own times (grid points
    # over-weight sparse stretches, where one window repeats)
    def env_at(tt, arr):
        k = bisect_left(xs, tt)
        cands = []
        if k < m:
            cands.append(arr[k])
        if k > 0:
            cands.append(arr[k - 1])
        return max(cands) if cands else arr[0]

    hi_r = [env_at(tt, hi_a) for tt in act_t]
    lo_r = [env_at(tt, lo_a) for tt in act_t]

    # early / late baseline levels (first/last 15% of the active span)
    e_end = act_t[0] + 0.15 * aspan
    z_start = act_t[-1] - 0.15 * aspan
    e_vals = [h for tt, h in zip(act_t, hi_r) if tt <= e_end]
    z_vals = [h for tt, h in zip(act_t, hi_r) if tt >= z_start]
    if len(e_vals) < 3:
        e_vals = hi_r[:max(3, na // 10)]
    if len(z_vals) < 3:
        z_vals = hi_r[-max(3, na // 10):]
    E = median(e_vals)
    Z = median(z_vals)
    e_lo_vals = [h for tt, h in zip(act_t, lo_r) if tt <= e_end]
    z_lo_vals = [h for tt, h in zip(act_t, lo_r) if tt >= z_start]
    E_lo = median(e_lo_vals) if e_lo_vals else E
    Z_lo = median(z_lo_vals) if z_lo_vals else Z
    # peak of the (glitch-excluded, smoothed) envelope: a brief spike has
    # few readings near its peak, so a percentile of envelope-at-readings
    # underestimates it
    P = max(hi_a)

    # ---- glitch flags on active readings ------------------------------
    def envelope_at(tt):
        return env_at(tt, hi_a)

    glitch = []
    clean_v = []
    for tt, vv in zip(act_t, act_v):
        env = envelope_at(tt)
        if vv < 0.25 * env or vv > 3.5 * env:
            glitch.append(True)
            clean_v.append(env)
        else:
            glitch.append(False)
            clean_v.append(vv)

    # ---- rule C: departure only at the very end -----------------------
    last_base = None
    for x, h in zip(xs, hi_a):
        if h <= 1.20 * E:
            last_base = x
    if last_base is not None and last_base < act_t[-1]:
        elev = [(tt, vv) for tt, vv, g in zip(act_t, clean_v, glitch)
                if tt > last_base and not g and vv > 1.35 * E]
        if 2 <= len(elev) <= 5 and median([vv for _, vv in elev]) > 1.4 * E:
            pre = [tt for tt in act_t if tt <= last_base]
            t_pre = pre[-1] if pre else last_base
            mid = 0.5 * (t_pre + elev[0][0])
            if act_t[-1] - mid < 7.0:
                pre_hi = [h for x, h in zip(xs, hi_a) if x <= last_base]
                tail_lev = median([vv for _, vv in elev])
                if not pre_hi or tail_lev > 1.2 * max(pre_hi):
                    return "insufficient_data", None

    # ---- spike: a hump that recovers ----------------------------------
    if P >= 1.6 * E:
        thr = 1.45 * E
        pk = max(range(m), key=lambda k: hi_a[k])
        a = pk
        while a > 0 and hi_a[a - 1] > thr:
            a -= 1
        b = pk
        while b + 1 < m and hi_a[b + 1] > thr:
            b += 1
        hump_days = xs[b] - xs[a]
        hump_n = sum(1 for tt in act_t if xs[a] <= tt <= xs[b])
        recov = (Z <= 1.45 * E and (Z - E) <= 0.5 * (P - E)
                 and act_t[-1] - xs[b] >= 5.0)
        # hump_n >= 3 (not 5): a hump spanning a long gap has few readings
        # in it, but the envelope is still elevated across the gap; a
        # single glitch is already excluded from the refined envelope
        if hump_days >= 2.0 and hump_n >= 3 and recov:
            cthr = E + 0.25 * (P - E)
            # bracket the onset against the RAW readings: floor stretches
            # are excluded from the active set, and their absence would
            # pull the midpoint far too early
            onset = None
            for i in range(n):
                if t[i] >= xs[a] - 2.0 and v[i] > cthr \
                        and envelope_at(t[i]) > cthr:
                    env = envelope_at(t[i])
                    if v[i] < 0.25 * env or v[i] > 3.5 * env:
                        continue
                    onset = t[i]
                    if i > 0:
                        onset = 0.5 * (t[i - 1] + t[i])
                    break
            if onset is None:
                onset = xs[a]
            onset = min(max(onset, t0), t1)
            return "spike_recovery", round(onset, 4)

    # ---- lasting change: step vs sustained rise -----------------------
    px, pxx, py, pxy, pyy = _prefix(xs, ys)
    sse0 = _line_sse(px, pxx, py, pxy, pyy, 0, m)
    sse1, k1 = best_level_shift(xs, ys)
    sse2, k2, slope2 = best_two_lines(xs, ys)
    imp1 = 1.0 - sse1 / sse0 if (sse0 > 0 and sse1 is not None) else 0.0

    lasting = False
    if Z >= 1.18 * E and Z_lo >= 1.12 * E_lo:
        lasting = True
    elif imp1 > 0.25 and Z >= 1.12 * E and Z_lo >= 1.08 * E_lo:
        lasting = True

    if lasting:
        is_rise = False
        if sse1 is not None and sse2 is not None and sse2 < 0.7 * sse1:
            is_rise = True
        # a step with a finite ramp (or one across a gap, whose
        # interpolated envelope ramps) also beats the level shift; it is
        # a rise only if the level is still climbing near the end
        if is_rise:
            tail = [(x, y) for x, y in zip(xs, ys)
                    if x >= xs[-1] - 0.10 * (xs[-1] - xs[0])]
            if len(tail) >= 5:
                px2, pxx2, py2, pxy2, _ = _prefix(
                    [p[0] for p in tail], [p[1] for p in tail])
                _i, slope_t = _line_fit(px2, pxx2, py2, pxy2, 0, len(tail))
                tspan = tail[-1][0] - tail[0][0]
                if slope_t * tspan < math.log(1.10):
                    is_rise = False
        if is_rise:
            _hs, tau = best_hinge(xs, ys, xs[0] + 10.0, xs[-1] - 14.0)
            if tau is None:
                tau = 0.5 * (xs[k2 - 1] + xs[k2]) if k2 else xs[m // 2]
            tau = refine_rise_onset(xs, ys, tau)
            onset = min(max(tau, t0), t1)
            return "sustained_rise", round(onset, 4)
        # step: onset = first sustained crossing of the transition
        # midpoint near the level shift (a 20% threshold fires too early
        # on a finite ramp)
        cthr = E + 0.5 * (Z - E)
        tau_s = xs[k1] if k1 is not None else xs[m // 2]
        onset = None
        for i in range(na):
            if act_t[i] < tau_s - 10.0:
                continue
            if act_t[i] > tau_s + 10.0:
                break
            if not glitch[i] and clean_v[i] > cthr \
                    and envelope_at(act_t[i]) > cthr:
                onset = act_t[i]
                if i > 0:
                    onset = 0.5 * (act_t[i - 1] + act_t[i])
                break
        if onset is None:
            onset = tau_s
        onset = min(max(onset, t0), t1)
        return "step_stable", round(onset, 4)

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
