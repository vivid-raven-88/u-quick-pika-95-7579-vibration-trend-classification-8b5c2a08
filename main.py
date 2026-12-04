"""Vibration trend classification and onset estimation.

Approach (all decisions derived from the input series itself, in log
amplitude space where multiplicative changes are additive):

1. Floor separation. Inactive periods log near-zero "floor" readings that
   carry no information about the baseline. A dominant gap in the sorted
   log-values (larger than 0.35, with the low cluster's absolute level at
   most 0.25) marks those readings; they are excluded from level and trend
   estimation but still count as readings for the insufficient-data rules.
2. Glitch removal. Isolated single readings that deviate far from the
   median of their neighbours (while the neighbours agree) are sensor
   glitches and are excluded from level estimation.
3. Smoothing. A rolling median (window 5) suppresses daily/weekly cycles
   and heavy-tailed noise without shifting step edges.
4. Change-point search. Over the smoothed series, prefix sums give O(1)
   per candidate for (a) a flat-flat step (two means) and (b) a
   continuity-constrained flat-then-linear rise (the line starts at the
   pre-baseline, which stops a slow rise being read as a step). The better
   model wins when its total rise is large enough.
5. Late-onset correction. If the pre segment is itself strongly rising,
   the detected change is late, so the search recurses inside the pre
   segment (up to 3 times).
6. Departure and confirmation. A change is real only if a far-window
   level jump, a sustained elevation above the pre level, or a direct
   post-segment line rise supports it, and only if the case is confirmed
   (enough readings before and after the onset, spanning enough days);
   an unconfirmed late departure is handled by the tail rule below.
7. Trajectory classification. From the change point, the post segment's
   quartiles and late level decide the label: a peak that comes back down
   toward the pre level is a spike_recovery; a steady climb that is still
   rising late and is significant against the post noise is a
   sustained_rise; a late level stably above the pre level is a
   step_stable; otherwise no_change.
8. Tail rule (insufficient data, rule C). If a clear upward departure
   only at the very end has too few elevated readings, it is a transient
   (returns to the pre level) -> no_change, a return to an earlier high
   regime -> no_change, or an unconfirmed late change -> insufficient_data.

Onsets: a step or spike onset is the midpoint of the bracketing active
readings (a spike walks back from the change point while the smoothed
series stays elevated); a rise onset is the median of a log-space and a
linear-space back-extrapolation of the clearly rising part to the pre
baseline and the first-departure time.

Only the Python standard library is used. The algorithm is O(n log n)
and deterministic.
"""

import json
import math
import os
from statistics import median

GAP_MIN = 0.35
FLOOR_MAX = 0.25
JUMP_MIN = 0.12
RISE_TOTAL_MIN = 0.20


def _med(a):
    return median(a) if a else float("nan")


def find_floor(t, y):
    """Indices of inactive floor readings, from a dominant log-value gap."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    lim = sy[int(0.6 * n)]
    cands = []
    for j in range(n - 1):
        if sy[j + 1] > lim:
            break
        g = sy[j + 1] - sy[j]
        if g > GAP_MIN:
            cands.append((g, j))
    cands.sort(reverse=True)
    floor = set()
    for g, j in cands:
        low_idx = order[: j + 1]
        if max(math.exp(y[i]) for i in low_idx) <= FLOOR_MAX:
            floor = set(low_idx)
            rest = [i for i in order if i not in floor]
            while rest:
                rvals = sorted(rest, key=lambda i: y[i])
                sy2 = [y[i] for i in rvals]
                lim2 = sy2[int(0.6 * len(sy2))]
                best = None
                for k in range(len(sy2) - 1):
                    if sy2[k + 1] > lim2:
                        break
                    gg = sy2[k + 1] - sy2[k]
                    if gg > GAP_MIN and (best is None or gg > best[0]):
                        best = (gg, k)
                if best is None:
                    break
                extra = rvals[: best[1] + 1]
                if max(math.exp(y[i]) for i in extra) <= FLOOR_MAX:
                    floor |= set(extra)
                    rest = [i for i in rest if i not in floor]
                else:
                    break
            return floor
    return floor


def flag_glitches(ta, ya):
    """Isolated single readings far from their neighbours' median."""
    m = len(ya)
    gl = [False] * m
    for i in range(m):
        nb = [ya[j] for j in range(max(0, i - 3), min(m, i + 4)) if j != i]
        if len(nb) < 2:
            continue
        med = _med(nb)
        mad = _med([abs(x - med) for x in nb])
        spread = max(nb) - min(nb)
        if abs(ya[i] - med) > max(0.7, 6 * 1.4826 * mad) and spread < 0.6:
            gl[i] = True
    return gl


def smooth(ya, gl):
    """Rolling median over 5 readings, ignoring glitch-flagged ones."""
    m = len(ya)
    s = []
    for i in range(m):
        w = [ya[j] for j in range(max(0, i - 2), min(m, i + 3)) if not gl[j]]
        s.append(_med(w) if w else ya[i])
    return s


def window_med(ta, ya, gl, t0, t1, maxn=12):
    """Median log level of non-glitch readings in [t0, t1]."""
    pts = [(ta[i], ya[i]) for i in range(len(ta))
           if not gl[i] and t0 <= ta[i] <= t1]
    if not pts:
        return float("nan")
    pts.sort(key=lambda p: abs(p[0] - (t0 + t1) / 2))
    return _med([p[1] for p in pts[:maxn]])


def quartiles(ta, ya, gl, a, b):
    """Median log-level of each quarter of the active readings in [a, b)."""
    idx = [i for i in range(a, b) if not gl[i]]
    if len(idx) < 8:
        return None
    q = len(idx) // 4
    out = []
    for r in range(4):
        seg = idx[r * q:(r + 1) * q if r < 3 else len(idx)]
        out.append(_med([ya[i] for i in seg]))
    return out


def _line_onset(xs, vals, base, lo_c, hi_c):
    """Time where a least-squares line through (xs, vals) reaches base."""
    n2 = len(xs)
    if n2 < 3:
        return None
    mx = sum(xs) / n2
    my = sum(vals) / n2
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return None
    slope = sum((x - mx) * (yy - my) for x, yy in zip(xs, vals)) / den
    if slope <= 0:
        return None
    onset = (base - (my - slope * mx)) / slope
    return max(lo_c, min(hi_c, onset))


def walk_back_onset(ta, s, k, pre_l, max_days=12.0):
    """Step back from k while the smoothed series stays elevated."""
    i = k
    t_k = ta[k] if k < len(ta) else ta[-1]
    while i > 0 and s[i - 1] > pre_l + 0.08 and (t_k - ta[i - 1]) <= max_days:
        i -= 1
    if i <= 0:
        return ta[0]
    return (ta[i - 1] + ta[i]) / 2


def refine_onset(ta, ya, gl, s, k0, dep_thresh=0.25):
    """Rise onset: median of back-extrapolations and first departure."""
    m = len(ta)
    mid = (ta[k0 - 1] + ta[k0]) / 2 if k0 >= 1 else ta[k0]
    pre_vals = [ya[i] for i in range(0, max(1, k0 - 5)) if not gl[i]]
    if len(pre_vals) < 5:
        pre_vals = [ya[i] for i in range(0, k0) if not gl[i]]
    if not pre_vals:
        return mid
    L0 = _med(pre_vals)
    i_dep = None
    for i in range(max(0, k0 - 5), m):
        if s[i] > L0 + dep_thresh:
            i_dep = i
            break
    if i_dep is None:
        return mid
    j_end = min(m, i_dep + 20)
    if j_end - i_dep < 6:
        j_end = min(m, i_dep + 6)
    if j_end - i_dep < 3:
        return ta[i_dep]
    xs = [ta[i] for i in range(i_dep, j_end)]
    lo_c = ta[max(0, k0 - 10)]
    hi_c = ta[i_dep]
    ests = []
    o = _line_onset(xs, [s[i] for i in range(i_dep, j_end)], L0, lo_c, hi_c)
    if o is not None:
        ests.append(o)
    o = _line_onset(xs, [math.exp(s[i]) for i in range(i_dep, j_end)],
                    math.exp(L0), lo_c, hi_c)
    if o is not None:
        ests.append(o)
    ests.append(ta[i_dep])
    return _med(ests)


def _search(ta, s, P1, P2, Q1, Q2, Q3, a, b):
    """Best step and continuity-constrained rise change points in ta[a:b].

    Returns ((step_sse, k_step), (rise_sse, k_rise, slope))."""
    def sse_step(k):
        n1, n2 = k - a, b - k
        A = (P2[k] - P2[a]) - (P1[k] - P1[a]) ** 2 / n1
        B = (P2[b] - P2[k]) - (P1[b] - P1[k]) ** 2 / n2
        return max(A, 0.0) + max(B, 0.0)

    def sse_rise_c(k):
        n1, n2 = k - a, b - k
        m0 = (P1[k] - P1[a]) / n1
        pre = max((P2[k] - P2[a]) - (P1[k] - P1[a]) ** 2 / n1, 0.0)
        tk = ta[k]
        sdt = (Q1[b] - Q1[k]) - n2 * tk
        sdt2 = (Q2[b] - Q2[k]) - 2 * tk * (Q1[b] - Q1[k]) + n2 * tk * tk
        sdy = (Q3[b] - Q3[k]) - tk * (P1[b] - P1[k]) \
            - m0 * ((Q1[b] - Q1[k]) - n2 * tk)
        if sdt2 <= 1e-12:
            return None, 0.0
        bb = sdy / sdt2
        if bb < 0:
            bb = 0.0
        syy = P2[b] - P2[k]
        sy = P1[b] - P1[k]
        post = (syy - 2 * m0 * sy + n2 * m0 * m0
                - 2 * bb * sdy + bb * bb * sdt2)
        return pre + max(post, 0.0), bb

    best_step = (1e18, None)
    best_rise = (1e18, None, 0.0)
    for k in range(a + 5, b - 1):
        if b - k >= 2:
            c = sse_step(k)
            if c < best_step[0]:
                best_step = (c, k)
        if b - k >= 6:
            c, bb = sse_rise_c(k)
            if c is not None and c < best_rise[0]:
                best_rise = (c, k, bb)
    return best_step, best_rise


def classify(t, v):
    """Return (label, onset_time or None) for one series."""
    n = len(t)
    y = [math.log(x) if x > 0 else -30.0 for x in v]
    floor = find_floor(t, y)
    act = [i for i in range(n) if i not in floor]
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    m = len(ta)
    if m < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    gl = flag_glitches(ta, ya)
    s = smooth(ya, gl)
    P1 = [0.0] * (m + 1)
    P2 = [0.0] * (m + 1)
    Q1 = [0.0] * (m + 1)
    Q2 = [0.0] * (m + 1)
    Q3 = [0.0] * (m + 1)
    for i in range(m):
        P1[i + 1] = P1[i] + s[i]
        P2[i + 1] = P2[i] + s[i] * s[i]
        Q1[i + 1] = Q1[i] + ta[i]
        Q2[i + 1] = Q2[i] + ta[i] * ta[i]
        Q3[i + 1] = Q3[i] + ta[i] * s[i]
    sse_none = P2[m] - P1[m] ** 2 / m
    if sse_none < 1e-12:
        return "no_change", None

    (c_step, k_step), (c_rise, k_rise, b_rise) = _search(
        ta, s, P1, P2, Q1, Q2, Q3, 0, m)
    total_rise = (b_rise or 0.0) * (ta[-1] - ta[k_rise]) if k_rise else 0.0
    rise_wins = (k_rise is not None and c_rise < c_step
                 and total_rise > RISE_TOTAL_MIN)
    k = k_rise if rise_wins else k_step
    if k is None:
        return "no_change", None
    # If the pre segment is itself strongly rising, the detected change is
    # late: search again inside the pre segment for the real onset.
    for _ in range(3):
        if k is None or k < 12:
            break
        pre_q = quartiles(ta, ya, gl, 0, k)
        if pre_q is None or not (pre_q[3] - pre_q[0] > 0.60
                                 and pre_q[3] - pre_q[1] > 0.20):
            break
        (c2s, k2s), (c2r, k2r, b2r) = _search(
            ta, s, P1, P2, Q1, Q2, Q3, 0, k)
        if k2s is None and k2r is None:
            break
        tot2 = (b2r or 0.0) * (ta[k - 1] - ta[k2r]) if k2r else 0.0
        rise2 = k2r is not None and c2r < c2s and tot2 > RISE_TOTAL_MIN
        k2 = k2r if rise2 else k2s
        if k2 is None or k2 >= k - 3:
            break
        k = k2

    pre_n, post_n = k, m - k
    pre_span = ta[k - 1] - ta[0] if k >= 1 else 0.0
    post_span = ta[-1] - ta[k] if k < m else 0.0
    pre_l = window_med(ta, ya, gl, ta[max(0, k - 10)], ta[k - 1]) if k >= 1 \
        else float("nan")
    far_pre = window_med(ta, ya, gl, ta[k] - 28, ta[k] - 7)
    far_post = window_med(ta, ya, gl, ta[k] + 7, ta[k] + 28)
    if far_pre != far_pre:
        far_pre = pre_l
    if far_post != far_post:
        far_post = window_med(ta, ya, gl, ta[k], ta[min(m - 1, k + 9)])
    far_jump = (far_post - far_pre) if far_pre == far_pre \
        and far_post == far_post else 0.0
    peak = max(s[i] for i in range(k, m)) if k < m else pre_l
    n_elev = sum(1 for i in range(k, m) if s[i] > pre_l + 0.25) \
        if pre_l == pre_l else 0
    # direct post-segment line rise (for the departure test)
    post_rise = 0.0
    if post_n >= 6:
        xs = ta[k:]
        ys = s[k:]
        n2 = len(xs)
        mx = sum(xs) / n2
        my = sum(ys) / n2
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            sl = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den
            post_rise = max(0.0, sl) * (ta[-1] - ta[k])
    confirmed = (pre_n >= 6 and pre_span >= 10 and post_n >= 7
                 and post_span >= 14)
    sig_dep = (far_jump > JUMP_MIN
               or (peak - pre_l > 0.35 and n_elev >= 6)
               or post_rise > RISE_TOTAL_MIN)
    if not sig_dep:
        return tail_check(ta, ya, gl, s, k_hint=k)
    if not confirmed and (post_n < 7 or post_span < 14):
        return tail_check(ta, ya, gl, s, k_hint=k)
    return classify_trajectory(ta, ya, gl, s, k)


def classify_trajectory(ta, ya, gl, s, k):
    m = len(ta)
    pre_vals = [ya[i] for i in range(max(0, k - 10), k) if not gl[i]]
    pre_l = _med(pre_vals)
    post_idx = [i for i in range(k, m) if not gl[i]]
    if not post_idx:
        return "no_change", None
    late_n = max(5, len(post_idx) // 4)
    late = _med([ya[i] for i in post_idx[-late_n:]])
    peak = max(s[i] for i in range(k, m))
    qs = quartiles(ta, ya, gl, k, m)
    # post noise scale: MAD of readings around their quartile median
    sig_post = 0.0
    if qs is not None:
        q = len(post_idx) // 4
        res = []
        for r in range(4):
            seg = post_idx[r * q:(r + 1) * q if r < 3 else len(post_idx)]
            res += [abs(ya[i] - qs[r]) for i in seg]
        sig_post = 1.4826 * _med(res) if res else 0.0
    n1 = max(1, len(post_idx) // 4)
    n4 = max(1, len(post_idx) - 3 * (len(post_idx) // 4))
    se_q = sig_post * math.sqrt(1.0 / n1 + 1.0 / n4) if sig_post > 0 else 0.0
    onset_step = (ta[k - 1] + ta[k]) / 2 if k >= 1 else ta[k]
    # spike: clear peak, real come-down, late level back near the pre level
    if (peak - pre_l > 0.30 and peak - late > 0.20
            and (late - pre_l) < 0.50
            and (late - pre_l) < 0.65 * (peak - pre_l)):
        return "spike_recovery", walk_back_onset(ta, s, k, pre_l)
    # sustained rise: steady climb through the post segment, still rising
    # late, and the climb is significant against the post noise
    if (qs is not None
            and qs[3] - qs[0] > max(0.30, 3 * se_q)
            and qs[3] - qs[1] > 0.08
            and qs[3] - qs[2] > 0.02
            and min(qs[1] - qs[0], qs[2] - qs[1], qs[3] - qs[2]) > -0.12):
        return "sustained_rise", refine_onset(ta, ya, gl, s, k)
    # step: late level stably above pre
    if late - pre_l > JUMP_MIN:
        return "step_stable", onset_step
    return "no_change", None


def tail_check(ta, ya, gl, s, k_hint=None):
    """Rule C: a late, short, unconfirmed upward departure.

    A transient (returns to the pre level) or a return to an earlier high
    regime is no_change; otherwise the change is unconfirmed and the case
    is insufficient_data."""
    m = len(ta)
    for j in range(2, 7):
        if m - j < 10:
            continue
        tail_idx = [i for i in range(m - j, m) if not gl[i]]
        if len(tail_idx) < 2:
            continue
        tail_med = _med([ya[i] for i in tail_idx])
        pre_idx = [i for i in range(max(0, m - j - 10), m - j) if not gl[i]]
        if len(pre_idx) < 5:
            continue
        pre_med = _med([ya[i] for i in pre_idx])
        elev = tail_med - pre_med
        if elev > 0.25:
            last2 = _med([ya[i] for i in tail_idx[-2:]])
            if last2 - pre_med < 0.15:
                return "no_change", None
            early_max = max(s[i] for i in range(0, max(1, m - j - 5)))
            if abs(tail_med - early_max) < 0.15:
                return "no_change", None
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, fn), "r",
                      encoding="utf-8") as f:
                text = f.read().strip()
            # A JSON line; tolerate a file with extra blank lines.
            line = next((ln for ln in text.splitlines() if ln.strip()),
                        "")
            data = json.loads(line)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            if len(t) == len(v) and len(t) >= 4:
                label, onset = classify(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        # A change label needs a finite onset inside the input time range;
        # anything else needs null.
        try:
            if label in ("sustained_rise", "step_stable", "spike_recovery"):
                if onset is None or onset != onset:
                    onset = None
                    label = "insufficient_data"
                else:
                    lo, hi = min(t), max(t)
                    onset = float(max(lo, min(hi, onset)))
            else:
                onset = None
        except Exception:
            onset = None
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}))
            f.write("\n")


if __name__ == "__main__":
    main()
