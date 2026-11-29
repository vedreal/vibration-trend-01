"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys "timestamps" and "values", writes one UTF-8 JSON line per matching
.out file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and
"onset_time". Python 3.13, standard library only, fully deterministic.

Method (all work in log space, where multiplicative changes are additive):
floor readings are removed (largest gap in sorted log values, plus a local
rule against time neighbours), then glitches; rules A/B for insufficient
data; departure found from a smoothed level grid plus a raw elevated-reading
path, skipping brief transient bumps; rule C for tail-only departures;
shape from peak / end / middle levels and the post-onset slope; onset from
a piecewise flat+linear fit (rise), level crossings + changepoint scan
(step), or half-peak crossing (spike).
"""
import bisect
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(a):
    n = len(a)
    if n == 0:
        return 0.0
    s = sorted(a)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def pct(a, p):
    if not a:
        return 0.0
    s = sorted(a)
    return s[min(len(s) - 1, max(0, int(p * len(s))))]


def wsel(t, y, lo, hi):
    """(times, values) of readings with lo <= time < hi, via bisect."""
    a = bisect.bisect_left(t, lo)
    b = bisect.bisect_left(t, hi)
    return t[a:b], y[a:b]


def classify(t, v):
    n = len(t)
    y = [math.log(x) for x in v]
    # ---- floor split: largest gap in sorted log values below the 80th pct ----
    ys = sorted(y)
    p80 = pct(ys, 0.8)
    g, gi = 0.0, -1
    for i in range(n - 1):
        if ys[i + 1] <= p80 and ys[i + 1] - ys[i] > g:
            g, gi = ys[i + 1] - ys[i], i
    active = list(range(n))
    if g > 0.4:
        thr = (ys[gi] + ys[gi + 1]) / 2.0
        lo_i = [i for i in range(n) if y[i] < thr]
        hi_i = [i for i in range(n) if y[i] >= thr]
        split = True
        if hi_i and lo_i:
            lt = [t[i] for i in lo_i]
            ht = [t[i] for i in hi_i]
            ov = sum(1 for x in lt if ht[0] <= x <= ht[-1]) / len(lt)
            if ov < 0.3 and lt[0] <= ht[-1]:
                # low cluster entirely before the high one: a step, not floor,
                # unless the low cluster is wide / the gap huge / spans short
                span_h = ht[-1] - ht[0]
                span_l = lt[-1] - lt[0]
                lv = sorted(y[i] for i in lo_i)
                narrow = pct(lv, 0.9) - pct(lv, 0.1) < math.log(2.2)
                if (len(hi_i) >= 15 and span_h >= 14 and len(lo_i) >= 6
                        and span_l >= 10 and narrow and g < 2.2):
                    split = False
        if split:
            active = hi_i
    at = [t[i] for i in active]
    ay = [y[i] for i in active]
    # ---- local floor: reading far below its +-7 day neighbours ----
    # (median over at most 15 evenly spaced neighbours: same decision, faster)
    kept = []
    for k in range(len(at)):
        a = bisect.bisect_left(at, at[k] - 7.0)
        b = bisect.bisect_right(at, at[k] + 7.0)
        nb = [ay[j] for j in range(max(a, k - 7), min(b, k + 8)) if j != k]
        if len(nb) >= 3 and ay[k] < med(nb) - 0.7:
            continue
        kept.append(k)
    at = [at[k] for k in kept]
    ay = [ay[k] for k in kept]
    active = [active[k] for k in kept]
    # ---- glitch filter: isolated reading far from its +-3 neighbours ----
    m = len(at)
    clean = []
    for k in range(m):
        lo = max(0, k - 3)
        hi = min(m, k + 4)
        nb = [ay[j] for j in range(lo, hi) if j != k]
        if len(nb) >= 4:
            mm = med(nb)
            if abs(ay[k] - mm) > 0.8 and (max(nb) - min(nb)) < 0.5:
                continue
        clean.append(k)
    ct = [at[k] for k in clean]
    cy = [ay[k] for k in clean]
    # ---- rules A / B (active readings, glitches included) ----
    if len(active) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    if len(clean) < 15:
        return "insufficient_data", None
    t0, t1 = ct[0], ct[-1]
    span = t1 - t0
    # ---- smoothed level grid ----
    ng = 61
    gs = [t0 + span * j / (ng - 1) for j in range(ng)]
    w = max(3.0, span / 15.0)
    L = []
    for g0 in gs:
        _, seg = wsel(ct, cy, g0 - w, g0 + w)
        L.append(med(seg) if len(seg) >= 3 else None)
    valid = [j for j in range(ng) if L[j] is not None]
    for j in range(ng):
        if L[j] is None:
            lo2 = max([k for k in valid if k < j], default=None)
            hi2 = min([k for k in valid if k > j], default=None)
            if lo2 is not None and hi2 is not None:
                L[j] = L[lo2] + (L[hi2] - L[lo2]) * (gs[j] - gs[lo2]) / (gs[hi2] - gs[lo2])
            elif lo2 is not None:
                L[j] = L[lo2]
            elif hi2 is not None:
                L[j] = L[hi2]
            else:
                L[j] = 0.0
    # ---- baseline: median of first-quarter readings, capped at 85th pct ----
    q = [cy[k] for k in range(len(cy)) if ct[k] <= t0 + 0.25 * span]
    if len(q) < 6:
        q = [cy[k] for k in range(len(cy)) if ct[k] <= t0 + 0.5 * span]
    if len(q) < 6:
        srt = sorted(cy)
        q = srt[:max(6, len(srt) // 3)]
    cap = pct(q, 0.85)
    B = med([v for v in q if v <= cap]) if len(q) >= 6 else med(q)
    # ---- noise scale from residuals vs the grid ----
    res = []
    for k in range(len(cy)):
        j = min(ng - 1, max(0, int(round((ct[k] - t0) / span * (ng - 1)))))
        res.append(cy[k] - L[j])
    rm = med(res)
    sig = max(0.02, min(0.6, 1.4826 * med([abs(r - rm) for r in res])))
    thr = max(0.14, 3.0 * sig)
    thr_dep = max(0.12, 2.5 * sig)
    # ---- departure candidates (grid + raw), in time order ----
    et = [ct[k] for k in range(len(cy)) if cy[k] > B + thr_dep]

    def elev_count(lo, hi):
        a = bisect.bisect_left(et, lo)
        b = bisect.bisect_right(et, hi)
        return b - a

    cands = set()
    for j in range(ng):
        if L[j] > B + thr_dep:
            seg = [L[k] for k in range(j, ng) if gs[k] <= gs[j] + 7.0]
            if len(seg) >= 2 and med(seg) > B + thr_dep:
                if elev_count(gs[j], gs[j] + 10.0) >= 3 or (t1 - gs[j]) < 10.0:
                    cands.add(gs[j])
    # raw path: only elevated positions can start a candidate window
    for k in range(len(cy)):
        if cy[k] <= B + thr_dep:
            continue
        b = bisect.bisect_right(ct, ct[k] + 7.0)
        win = [cy[j] for j in range(k, b) if cy[j] > B + thr_dep]
        # median(win) > B+thr  <=>  more than half of win exceeds B+thr
        if len(win) >= 2 and sum(1 for v in win if v > B + thr) * 2 > len(win):
            cands.add(ct[k])
    ep_thr = B + max(0.10, 1.5 * sig)
    depart = None
    for tau in sorted(cands):
        a = bisect.bisect_left(ct, tau)
        ep = []
        below = 0
        for k in range(a, len(cy)):
            if cy[k] > ep_thr:
                ep.append(k)
                below = 0
            else:
                below += 1
                if below > 1:
                    break
        if len(ep) >= 4 and ct[ep[-1]] - ct[ep[0]] >= 2.5:
            depart = tau
            break
    if depart is None:
        # fallback: statistically significant median shift (small step in
        # heavy noise that the level thresholds miss)
        for tau in [t0 + span * j / 40.0 for j in range(41)]:
            pa, pb = bisect.bisect_left(ct, tau - 25), bisect.bisect_left(ct, tau)
            if pb - pa < 6 or ct[pb - 1] - ct[pa] < 10:
                continue
            pm = med(cy[pa:pb])
            qa, qb = bisect.bisect_left(ct, tau), bisect.bisect_left(ct, tau + 25)
            if qb - qa < 6 or ct[qb - 1] - ct[qa] < 7:
                continue
            d = med(cy[qa:qb]) - pm
            se = 1.253 * sig * math.sqrt(1.0 / (pb - pa) + 1.0 / (qb - qa))
            if d > 0.15 and d > 5.0 * max(se, 0.02):
                depart = tau
                break
    if depart is None:
        return "no_change", None
    # changepoint-scan anchor: widens the SSE search ranges for slow rises
    scan_tau = None
    for tau in [t0 + span * j / 40.0 for j in range(41)]:
        pa, pb = bisect.bisect_left(ct, tau - 25), bisect.bisect_left(ct, tau)
        if pb - pa < 6 or ct[pb - 1] - ct[pa] < 10:
            continue
        pm = med(cy[pa:pb])
        qa, qb = bisect.bisect_left(ct, tau), bisect.bisect_left(ct, tau + 25)
        if qb - qa < 6 or ct[qb - 1] - ct[qa] < 7:
            continue
        d = med(cy[qa:qb]) - pm
        se = 1.253 * sig * math.sqrt(1.0 / (pb - pa) + 1.0 / (qb - qa))
        if d > 0.12 and d > 4.0 * max(se, 0.02):
            scan_tau = tau
            break
    anchor = min(depart, scan_tau) if scan_tau is not None else depart
    fe = next((k for k in range(len(cy))
               if ct[k] >= depart - 1.0 and cy[k] > B + thr_dep), None)
    if fe is not None:
        depart = ct[fe]
    pre = [k for k in range(len(cy)) if ct[k] < depart]
    if len(pre) < 6 or (pre and ct[pre[-1]] - ct[pre[0]] < 10):
        return "insufficient_data", None
    # ---- rule C: tail-only departure, 2-5 elevated readings, span < 7d ----
    elev = [k for k in range(len(cy)) if ct[k] >= depart and cy[k] > B + thr]
    t_last_pre = ct[pre[-1]] if pre else ct[0]
    tail_span = (at[-1] - (t_last_pre + ct[elev[0]]) / 2.0) if elev else 999.0
    pre_tail = [cy[k] for k in range(len(cy))
                if elev and ct[elev[0]] - 10 <= ct[k] < ct[elev[0]]]
    gradual = bool(pre_tail) and med(pre_tail) > B + 0.5 * thr
    if 2 <= len(elev) <= 5 and tail_span < 7 and not gradual:
        post_level = med([cy[k] for k in elev])
        early_high = any(abs(L[j] - post_level) < max(0.25, 2 * sig)
                         for j in range(ng) if gs[j] < depart - 7)
        if early_high:
            return "no_change", None
        return "insufficient_data", None
    # ---- preliminary onset tau0 (median of SSE + crossing estimates) ----
    peak_grid = max(L[j] for j in range(ng) if gs[j] >= depart)

    def rise_sse_tau():
        best = None
        all_sse = []
        for cand in [ct[k] for k in range(len(cy))
                     if anchor - 20 <= ct[k] <= depart + 8]:
            pt, pr = wsel(ct, cy, cand - 15, cand)
            po_t, po_v = wsel(ct, cy, cand, cand + 30)
            if len(pr) < 5 or len(po_v) < 5:
                continue
            if len(pt) >= 2 and pt[-1] - pt[0] < 10:
                continue
            a = med(pr)
            xs = [x - cand for x in po_t]
            mx = sum(xs) / len(xs)
            my = sum(po_v) / len(po_v)
            den = sum((x - mx) ** 2 for x in xs)
            s2 = sum((x - mx) * (v - my) for x, v in zip(xs, po_v)) / den if den > 0 else 0.0
            if s2 < 0:
                s2 = 0.0
            b0 = my - s2 * mx
            sse = (sum((v - a) ** 2 for v in pr)
                   + sum((v - (b0 + s2 * (x - cand))) ** 2 for x, v in zip(po_t, po_v)))
            if best is None or sse < best[0]:
                best = (sse, cand)
            all_sse.append((sse, cand))
        if best is None:
            return None
        band = sorted(c for s, c in all_sse if s <= best[0] * 1.20 + 0.05)
        return band[len(band) // 2] if band else best[1]

    def step_ests():
        pre_lvl = med(wsel(ct, cy, depart - 20, depart)[1])
        post_lvl = med(wsel(ct, cy, depart, depart + 20)[1])
        if not pre_lvl:
            pre_lvl = B
        if not post_lvl:
            post_lvl = peak_grid
        ests = []
        for frac in (0.7, 0.5):
            th = pre_lvl + frac * (post_lvl - pre_lvl)
            k0 = next((k for k in range(len(cy))
                       if ct[k] >= depart - 5 and cy[k] > th), None)
            if k0 is not None:
                ests.append((ct[k0] + ct[k0 - 1]) / 2.0 if k0 > 0 else ct[k0])
        best = None
        for cand in [ct[k] for k in range(len(cy))
                     if anchor - 15 <= ct[k] <= depart + 5]:
            pr = wsel(ct, cy, cand - 30, cand)[1]
            po = wsel(ct, cy, cand, cand + 30)[1]
            if len(pr) < 5 or len(po) < 5:
                continue
            a, b = med(pr), med(po)
            sse = sum((v - a) ** 2 for v in pr) + sum((v - b) ** 2 for v in po)
            if best is None or sse < best[0]:
                best = (sse, cand)
        if best is not None:
            ests.append(best[1])
        return ests

    tau_rise = rise_sse_tau()
    tau_steps = step_ests()
    all_t = sorted([v for v in ([tau_rise] if tau_rise is not None else [])
                    + tau_steps if v is not None])
    tau0 = all_t[len(all_t) // 2] if all_t else depart
    # ---- shape (measured from tau0) ----
    postL = [(gs[j], L[j]) for j in range(ng) if gs[j] >= tau0]
    peak = max(vv for _, vv in postL)
    peak_t = next(gg for gg, vv in postL if vv == peak)
    endL = med([cy[k] for k in range(len(cy)) if ct[k] >= t1 - 0.2 * span])
    midL = med([cy[k] for k in range(len(cy))
                if tau0 + 0.33 * (t1 - tau0) <= ct[k] <= tau0 + 0.67 * (t1 - tau0)])
    xs = [g for g, _ in postL]
    vs = [v for _, v in postL]
    mx = sum(xs) / len(xs)
    my = sum(vs) / len(vs)
    den = sum((x - mx) ** 2 for x in xs)
    slope = (sum((x - mx) * (v - my) for x, v in zip(xs, vs)) / den
             if den > 0 else 0.0)
    pk_read = [cy[k] for k in range(len(cy))
               if tau0 <= ct[k] <= tau0 + 15 and cy[k] > B + thr]
    peak = med(pk_read) if len(pk_read) >= 3 else peak
    half_thr = B + 0.35 * (peak - B)
    pk_idx = max(range(len(cy)),
                 key=lambda k: cy[k] if ct[k] >= tau0 - 3 else -1e18)
    run = [pk_idx]
    below = 0
    j = pk_idx - 1
    while j >= 0 and ct[j] >= tau0 - 3:
        if cy[j] > half_thr:
            run.append(j)
            below = 0
        else:
            below += 1
            if below > 1:
                break
        j -= 1
    below = 0
    j = pk_idx + 1
    while j < len(cy):
        if cy[j] > half_thr:
            run.append(j)
            below = 0
        else:
            below += 1
            if below > 1:
                break
        j += 1
    run = sorted(run)
    ep_span = (ct[run[-1]] - ct[run[0]]) if len(run) >= 2 else 0.0
    ep_hi = [k for k in run if cy[k] > B + thr_dep]
    ep_hi_span = (ct[ep_hi[-1]] - ct[ep_hi[0]]) if len(ep_hi) >= 2 else 0.0
    is_spike = (peak - endL > max(0.30, 2 * sig)
                and endL - B < max(0.45, 2.5 * sig)
                and peak_t < t1 - 0.1 * span and peak - B > thr
                and len(run) >= 5 and ep_span >= 2.5
                and len(ep_hi) >= 3 and ep_hi_span >= 2.2)
    if is_spike:
        label = "spike_recovery"
    elif (endL - midL > max(0.2, 2 * sig)) and (slope * (t1 - tau0) > max(0.25, 2 * sig)):
        label = "sustained_rise"
    elif endL - B < max(0.15, 1.5 * sig):
        return "no_change", None
    else:
        label = "step_stable"
    # ---- onset ----
    onset = tau0
    if label == "spike_recovery":
        half = B + 0.5 * (peak - B)
        k0 = next((k for k in range(len(cy)) if cy[k] > half and ct[k] >= tau0 - 3), None)
        if k0 is not None and k0 > 0:
            onset = (ct[k0] + ct[k0 - 1]) / 2.0
        elif k0 is not None:
            onset = ct[k0]
    elif label == "step_stable":
        if tau_steps:
            s = sorted(tau_steps)
            onset = s[len(s) // 2]
    elif tau_rise is not None:
        onset = tau_rise
    onset = min(max(onset, t[0]), t[-1])
    # ---- confirmation vs estimated onset ----
    pre2 = [k for k in range(len(cy)) if ct[k] < onset]
    post2 = [k for k in range(len(cy)) if ct[k] >= onset]
    ok_pre = len(pre2) >= 6 and len(pre2) >= 2 and ct[pre2[-1]] - ct[pre2[0]] >= 10
    ok_post = len(post2) >= 7 and len(post2) >= 2 and ct[post2[-1]] - ct[post2[0]] >= 14
    if not ok_pre:
        return "insufficient_data", None
    if not ok_post:
        if label == "spike_recovery" and peak - endL > max(0.35, 2.5 * sig) \
                and endL - B < max(0.45, 2.5 * sig):
            pass
        else:
            return "insufficient_data", None
    return label, round(onset, 4)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.readline())
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            if len(ts) != len(vs) or len(ts) < 4:
                raise ValueError("bad input")
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
