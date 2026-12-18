"""Effect sizes, exact Hodges-Lehmann intervals and equivalence tests for the
per-sequence HOTA gains of CMC (figdata/v3/sota.json & ext_sota_report.json),
plus a pooled regression of the gain on the share of boxes in high-relative-dose
frames (figdata/v3/rel_dose.json).

Everything is computed from the stored per-sequence results; no tracking is
re-run. Only numpy is needed.

Outputs figdata/v3/stats_equiv.json and paper/tables/tab_effect.tex.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = (os.path.join(ROOT, "figdata", "v3")
       if os.path.isdir(os.path.join(ROOT, "figdata", "v3"))
       else os.path.join(ROOT, "results"))
TAB = (os.path.join(ROOT, "paper", "tables")
       if os.path.isdir(os.path.join(ROOT, "paper", "tables"))
       else os.path.join(ROOT, "paper_tables"))
os.makedirs(TAB, exist_ok=True)
TRACKERS = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
            "boosttrack"]
EXT_TRACKERS = ["strongsort", "occluboost", "tracktrack"]
EXT_NAMES = {"strongsort": "StrongSORT+R", "occluboost": "OccluBoost+R",
             "tracktrack": "TrackTrack+R"}
DELTA = 0.5          # equivalence margin in HOTA points
SEED = 20261216
N_BOOT = 20000


def signed_rank_null(n):
    """P(W+ = w) for w = 0..n(n+1)/2 under H0 (exact, by counting)."""
    m = n * (n + 1) // 2
    cnt = np.zeros(m + 1, dtype=object)
    cnt[0] = 1
    for k in range(1, n + 1):
        new = cnt.copy()
        new[k:] = new[k:] + cnt[:m + 1 - k]
        cnt = new
    tot = 2 ** n
    return np.array([c / tot for c in cnt], dtype=float)


def hl_ci(d, level):
    d = np.asarray(d, float)
    n = len(d)
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    m = len(walsh)
    pmf = signed_rank_null(n)
    cdf = np.cumsum(pmf)
    alpha = 1 - level
    c = int(np.max(np.where(cdf <= alpha / 2)[0])) if cdf[0] <= alpha / 2 else -1
    k = c + 1
    lo, hi = walsh[k], walsh[m - 1 - k]
    return float(np.median(walsh)), float(lo), float(hi), float(1 - 2 * cdf[c]) if c >= 0 else 1.0


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def summarise(d):
    hl, lo95, hi95, cov95 = hl_ci(d, 0.95)
    _, lo90, hi90, cov90 = hl_ci(d, 0.90)
    return {
        "n": len(d), "mean": float(np.mean(d)), "median": float(np.median(d)),
        "HL": hl, "ci95": [lo95, hi95], "ci95_cov": cov95,
        "ci90": [lo90, hi90], "ci90_cov": cov90,
        "equivalent": bool(lo90 > -DELTA and hi90 < DELTA),
        "r_rb": rank_biserial(d),
    }


def pooled_regression(sota, rel):
    """Mean gain over six trackers per sequence ~ share of boxes in frames
    with relative dose >= 0.25 (+ dataset indicator). Sequence bootstrap."""
    rows = []
    for ds, key in (("vd", "visdrone"), ("ua", "uavdt")):
        tr = sota[ds]["trackers"]
        seqs = tr["bytetrack"]["seqs"]
        per = rel["sets"][key]["per_seq"]
        for i, s in enumerate(seqs):
            g = np.mean([tr[t]["dHOTA_seq"][i] for t in TRACKERS])
            rows.append((ds == "ua", per[s]["share_rel"], g, s))
    is_ua = np.array([r[0] for r in rows], float)
    x = np.array([r[1] for r in rows]) * 10.0
    y = np.array([r[2] for r in rows])

    def fit(idx, with_ds):
        cols = [np.ones(len(idx)), x[idx]] + ([is_ua[idx]] if with_ds else [])
        a = np.stack(cols, 1)
        beta, *_ = np.linalg.lstsq(a, y[idx], rcond=None)
        return beta

    rng = np.random.default_rng(SEED)
    idx_all = np.arange(len(y))
    out = {}
    for with_ds in (False, True):
        b0 = fit(idx_all, with_ds)
        boots = []
        vd_idx, ua_idx = np.where(is_ua == 0)[0], np.where(is_ua == 1)[0]
        for _ in range(N_BOOT):
            idx = np.concatenate([rng.choice(vd_idx, len(vd_idx)),
                                  rng.choice(ua_idx, len(ua_idx))])
            boots.append(fit(idx, with_ds))
        boots = np.array(boots)
        name = "share_and_dataset" if with_ds else "share_only"
        out[name] = {
            "beta": b0.tolist(),
            "ci95": np.percentile(boots, [2.5, 97.5], axis=0).T.tolist(),
        }
    out["thresholds"] = {}
    for h in ("0.1", "0.25", "0.5"):
        xh = []
        for ds, key in (("vd", "visdrone"), ("ua", "uavdt")):
            seqs = sota[ds]["trackers"]["bytetrack"]["seqs"]
            per = rel["sets"][key]["per_seq"]
            xh += [per[s]["share"][h] * 10.0 for s in seqs]
        a = np.stack([np.ones(len(y)), np.array(xh), is_ua], 1)
        beta, *_ = np.linalg.lstsq(a, y, rcond=None)
        out["thresholds"][h] = {"slope": float(beta[1]),
                                "remaining_diff": float(-beta[2])}
    out["dataset_only_diff"] = float(y[is_ua == 0].mean() - y[is_ua == 1].mean())
    out["n_seq"] = int(len(y))
    out["rows"] = [{"seq": r[3], "uavdt": bool(r[0]), "share_rel": r[1],
                    "mean_gain": r[2]} for r in rows]
    return out


def exact_wilcoxon_p(d):
    d = np.asarray(d, float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n < 2:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_pos = int(round(ranks[d > 0].sum()))
    total = n * (n + 1) // 2
    w = min(w_pos, total - w_pos)
    pmf = signed_rank_null(n)
    return float(min(1.0, 2.0 * pmf[:w + 1].sum()))


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    run = 0.0
    for r, idx in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[idx]))
        adj[idx] = run
    return adj.tolist()


def main():
    sota = json.load(open(os.path.join(FIG, "sota.json")))
    rel = json.load(open(os.path.join(FIG, "rel_dose.json")))
    ext = json.load(open(os.path.join(FIG, "ext_sota_report.json")))
    res = {"delta": DELTA, "trackers": {}}
    for ds in ("vd", "ua"):
        res["trackers"][ds] = {}
        for t in TRACKERS:
            d = sota[ds]["trackers"][t]["dHOTA_seq"]
            res["trackers"][ds][t] = summarise(d)
            res["trackers"][ds][t]["name"] = sota[ds]["trackers"][t]["name"]
            res["trackers"][ds][t]["p_raw"] = exact_wilcoxon_p(d)
            res["trackers"][ds][t]["p_holm"] = sota[ds]["trackers"][t]["p_holm"]
    for t in EXT_TRACKERS:
        ps_s, ps_o = ext[t]["sof"]["per_seq"], ext[t]["off"]["per_seq"]
        d = [100.0 * (ps_s[s]["HOTA"] - ps_o[s]["HOTA"]) for s in sorted(ps_s)]
        res["trackers"]["vd"][t] = summarise(d)
        res["trackers"]["vd"][t]["name"] = EXT_NAMES[t]
        res["trackers"]["vd"][t]["p_raw"] = exact_wilcoxon_p(d)
    all9 = TRACKERS + EXT_TRACKERS
    ph9 = holm_adjust([res["trackers"]["vd"][t]["p_raw"] for t in all9])
    for t, ph in zip(all9, ph9):
        res["trackers"]["vd"][t]["p_holm_9"] = ph
    res["pooled"] = pooled_regression(sota, rel)
    with open(os.path.join(FIG, "stats_equiv.json"), "w", encoding="utf-8", newline="\n") as _jf:
        json.dump(res, _jf, indent=1)

    def fmt(x):
        return f"{x:+.2f}".replace("-", "$-$")

    def fmtp(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"

    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrcrrrc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{VisDrone2019-MOT test-dev ($n=17$)} & "
             r"\multicolumn{4}{c}{UAVDT-M test ($n=20$)}\\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Tracker & HL & 95\% CI & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ & "
             r"HL & 90\% CI & $r_{\mathrm{rb}}$ & TOST\\", r"\midrule"]
    for t in TRACKERS:
        v, u = res["trackers"]["vd"][t], res["trackers"]["ua"][t]
        tost = r"Equiv.$^{\dagger}$" if u["equivalent"] else "Non-eq."
        lines.append(
            f"{v['name']} & {fmt(v['HL'])} & [{fmt(v['ci95'][0])}, "
            f"{fmt(v['ci95'][1])}] & {v['r_rb']:.2f} & {fmtp(v['p_holm_9'])} & "
            f"{fmt(u['HL'])} & [{fmt(u['ci90'][0])}, {fmt(u['ci90'][1])}] & "
            f"{u['r_rb']:.2f} & {tost}\\\\ ".replace(" -0.", " $-$0.").rstrip())
    lines.append(r"\midrule")
    for t in EXT_TRACKERS:
        v = res["trackers"]["vd"][t]
        lines.append(
            f"{v['name']} & {fmt(v['HL'])} & [{fmt(v['ci95'][0])}, "
            f"{fmt(v['ci95'][1])}] & {v['r_rb']:.2f} & {fmtp(v['p_holm_9'])} & "
            f"-- & -- & -- & --\\\\")
    lines.append(r"\midrule")
    p_only = res["pooled"]["share_only"]
    p_both = res["pooled"]["share_and_dataset"]
    raw_diff = res["pooled"]["dataset_only_diff"]
    lines.append(
        r"\multicolumn{9}{@{}P{0.98\linewidth}@{}}{\emph{Pooled cross-benchmark regression ($n=37$ sequences, 20{,}000 sequence-bootstrap resamples):}} \\")
    lines.append(
        f"\\multicolumn{{9}}{{@{{}}P{{0.98\\linewidth}}@{{}}}}{{Mean 6-tracker $\\Delta$HOTA vs.\\ share of $\\tilde d_t\\ge 0.25$ frames: "
        f"slope $+{p_only['beta'][1]:.2f}$ pts per $10\\%$ share (95\\% CI $[+{p_only['ci95'][1][0]:.2f}, +{p_only['ci95'][1][1]:.2f}]$); "
        f"raw VisDrone--UAVDT gap ${raw_diff:.2f}\\to {-p_both['beta'][2]:.2f}$ pts ($[{ -p_both['ci95'][2][1]:.2f}, {-p_both['ci95'][2][0]:.2f}]$).}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    with open(os.path.join(TAB, "tab_effect.tex"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    for ds in ("vd", "ua"):
        for t in res["trackers"][ds]:
            s = res["trackers"][ds][t]
            print(ds, t, f"HL={s['HL']:+.3f} ci95=[{s['ci95'][0]:+.3f},"
                  f"{s['ci95'][1]:+.3f}] eq={s['equivalent']} rrb={s['r_rb']:+.2f}")


if __name__ == "__main__":
    main()
