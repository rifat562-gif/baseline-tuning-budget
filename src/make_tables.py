"""Generate every results table as LaTeX, straight from the JSON files.

No number in the paper is typed by hand. If a run is repeated or a seed is
added, rerun this and the tables change with the data. Hand-copied tables are
how a paper ends up with numbers that no longer match its own results files,
and that is the error class that survives proofreading.

    python make_tables.py                # writes ../paper/tables.tex
    python make_tables.py --check        # report what is missing, write nothing

The results section does \\input{tables.tex} and refers to the labels below.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

CONDITIONS = ["clean", "loss_low", "loss_med", "loss_high",
              "drift_low", "drift_med", "drift_high",
              "delay_low", "delay_med", "delay_high", "severe",
              "regime_drift", "regime_loss", "regime_mixed", "regime_hard"]
BUDGETS = ["1", "8", "32", "112", "448"]
SIZES = ["2", "4", "8", "16", "32", "64"]
PLANTS = [("servo", "DC servo"), ("twomass", "Two-mass")]

# The code grew up calling the additive-noise conditions "drift", which is
# wrong: they are zero-mean Gaussian noise with no bias term, and "drift"
# would imply the slowly moving offset that the bias-augmented filter is
# built to estimate. The paper uses the accurate names. Renaming the keys
# would invalidate every cached score file, so the mapping lives here and
# the released JSON keeps the original keys.
DISPLAY = {"drift_low": "noise_low", "drift_med": "noise_med",
           "drift_high": "noise_high", "regime_drift": "regime_noise"}

# A difference this small is not an effect. The exhaustive search is one
# deterministic number and the smaller budgets are means over five draws,
# so differences in the third decimal place are not distinguishable from
# evaluation noise and must not be counted as cases of search hurting.
# Every anomaly count in the paper is taken at this threshold, on both
# plants, and the raw counts are reported beside them.
ANOM_TOL = 0.01


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def esc(s):
    return s.replace("_", r"\_")


def disp(c):
    """Condition name as the paper prints it."""
    return esc(DISPLAY.get(c, c))


def pval(mean, sd, n, target):
    """Two-sided one-sample t-test of n scores against a fixed target.

    Computed from (mean, sd, n) rather than from the per-seed list, which is
    algebraically the same test and has one practical advantage: it cannot go
    stale. The t and p fields stored in rl_study.json are not used here at
    all, because on the three cells that were extended from five seeds to ten
    the mean and sd were updated and those two fields were not. Deriving the
    test from the summary statistics the table already prints means the
    reported significance always matches the reported mean.
    """
    if not n or n < 2 or not sd:
        return None
    t = (mean - target) / (sd / np.sqrt(n))
    return float(2 * (1 - stats.t.cdf(abs(t), n - 1)))


def seeds_required(row, tol=0.02):
    for n in SIZES:
        if n in row and abs(row[n]["gap"]) < tol:
            return int(n)
    return None


# ---------------------------------------------------------------- tables ---

def table_conditions(cal):
    """Difficulty of each condition on each plant, relative to clean."""
    if not cal or not all(p in cal for p, _ in PLANTS):
        return None
    L = [r"\begin{table}[t]", r"\caption{Difficulty of each channel condition, "
         r"as the cost relative to that plant's own clean condition under a "
         r"single untuned reference controller. Comparable relative costs mean "
         r"a condition name denotes comparable difficulty on both plants.}",
         r"\label{tab:conditions}", r"\centering",
         r"\begin{tabular}{lrrrr}", r"\hline",
         r"Condition & \multicolumn{2}{c}{DC servo} & "
         r"\multicolumn{2}{c}{Two-mass} \\",
         r" & ISE & rel. & ISE & rel. \\", r"\hline"]
    worst = (0.0, None)
    for c in CONDITIONS:
        if not all(c in cal[p] for p, _ in PLANTS):
            continue
        a, b = cal["servo"][c], cal["twomass"][c]
        L.append(f"{disp(c)} & {a['mean']:.3f} & {a['relative']:.2f} & "
                 f"{b['mean']:.3f} & {b['relative']:.2f} \\\\")
        if c != "clean" and min(a["relative"], b["relative"]) > 0:
            r = max(a["relative"], b["relative"]) / min(a["relative"],
                                                        b["relative"])
            if r > worst[0]:
                worst = (r, c)
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L), dict(worst_ratio=worst[0], worst_cond=worst[1])


def table_budget(bud_s, bud_t):
    """What each tuning budget buys, per plant."""
    if not (bud_s and bud_t):
        return None
    L = [r"\begin{table*}[t]",
         r"\caption{Baseline performance (ISE) against the number of "
         r"configurations searched. \texttt{default} is the textbook setting; "
         r"\texttt{global} is one configuration pooled across all conditions; "
         r"448 is exhaustive. Lower is better. Tuning is on 8 seeds, "
         r"evaluation on 20 held-out seeds. Columns 1 to 112 are means over "
         r"five independent random draws of the configuration set; "
         r"\texttt{default}, \texttt{global} and 448 are deterministic and have "
         r"no draw-to-draw variation.}",
         r"\label{tab:budget}", r"\centering",
         r"\begin{tabular}{l" + "r" * 14 + "}", r"\hline",
         r"& \multicolumn{7}{c}{DC servo} & \multicolumn{7}{c}{Two-mass} \\",
         r"Condition & def. & glob. & 1 & 8 & 32 & 112 & 448"
         r" & def. & glob. & 1 & 8 & 32 & 112 & 448 \\", r"\hline"]
    stats = {"servo": [], "twomass": []}
    for c in CONDITIONS:
        if c not in bud_s or c not in bud_t:
            continue
        cells = [disp(c)]
        for key, D in (("servo", bud_s), ("twomass", bud_t)):
            d = D[c]
            cells += [f"{d['default']['mean']:.3f}", f"{d['global']['mean']:.3f}"]
            cells += [f"{d[b]['mean']:.3f}" for b in BUDGETS]
            exh = d["448"]["mean"]
            small = min(d[b]["mean"] for b in BUDGETS[:-1])
            glob = d["global"]["mean"]
            cheap = min(small, glob)
            # Relative margin by which the exhaustive search lost to the
            # cheaper alternative. Thresholded, so a third-decimal
            # difference is not reported as search making things worse.
            stats[key].append(dict(
                cond=c, default=d["default"]["mean"], exh=exh,
                b8=d["8"]["mean"], glob=glob,
                m_small=(exh - small) / exh, m_glob=(exh - glob) / exh,
                m_any=(exh - cheap) / exh,
                m_untuned=(exh - d["default"]["mean"]) / exh))
        L.append(" & ".join(cells) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    summary = {}
    for k, v in stats.items():
        r = np.array([x["default"] / x["exh"] for x in v])
        over = lambda f: int(sum(x[f] > ANOM_TOL for x in v))
        named = lambda f: sorted(
            (DISPLAY.get(x["cond"], x["cond"]), round(100 * x[f], 2))
            for x in v if x[f] > ANOM_TOL)
        summary[k] = dict(
            n=len(v), median_cost=float(np.median(r)), max_cost=float(r.max()),
            tol_pct=100 * ANOM_TOL,
            # thresholded counts: these are the ones the paper quotes
            anomalies=over("m_small"), glob_wins=over("m_glob"),
            anomalies_any=over("m_any"), worse_than_untuned=over("m_untuned"),
            which_small=named("m_small"), which_any=named("m_any"),
            # unthresholded, for the sentence that reports both
            raw_anomalies=int(sum(x["m_small"] > 0 for x in v)),
            raw_glob_wins=int(sum(x["m_glob"] > 0 for x in v)),
            raw_anomalies_any=int(sum(x["m_any"] > 0 for x in v)))
    return "\n".join(L), summary


def table_seeds(sw_s, sw_t, risk=None):
    """Tuning seeds required, and the risk a larger search carries."""
    if not (sw_s and sw_t):
        return None
    shared = [c for c in CONDITIONS if c in sw_s and c in sw_t]
    L = [r"\begin{table}[t]",
         r"\caption{Tuning seeds required before the selected configuration "
         r"generalises, defined as the smallest $N$ at which the "
         r"generalisation gap falls below 0.02, beside the risk that "
         r"exhaustive search returns a worse baseline than a smaller one. "
         r"The search protocol used throughout tunes on 8 seeds. $P$ is the "
         r"fraction of resampled 8-seed tuning sets on which searching all "
         r"448 configurations lost by more than 1\% to a search of 8, 32 or "
         r"112, taking whichever of those three is worst for the larger "
         r"search. Resampling uses the cached per-seed scores and reruns "
         r"nothing.}",
         r"\label{tab:seeds}", r"\centering",
         r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lrrrrrr}", r"\hline",
         r"Condition & \multicolumn{2}{c}{Seeds required} & "
         r"\multicolumn{2}{c}{Excess at $N{=}8$} & "
         r"\multicolumn{2}{c}{$P$(larger worse)} \\",
         r" & servo & 2-mass & servo & 2-mass & servo & 2-mass \\",
         r"\hline"]
    over = {"servo": 0, "twomass": 0}
    req = {"servo": [], "twomass": []}
    for c in shared:
        vals = []
        for k, D in (("servo", sw_s), ("twomass", sw_t)):
            n = seeds_required(D[c])
            req[k].append(n)
            if n and n > 8:
                over[k] += 1
            vals.append(n)
        ex = []
        for D in (sw_s, sw_t):
            r, orc = D[c]["8"], D[c]["oracle"]
            ex.append(100 * (r["worst"] / orc - 1))
        rk = []
        for k in ("servo", "twomass"):
            v = (risk or {}).get(k, {}).get(DISPLAY.get(c, c))
            rk.append("--" if v is None
                      else f"{100 * v['p_worse_1pct_max']:.0f}\\%")
        L.append(f"{disp(c)} & {vals[0]} & {vals[1]} & "
                 f"{ex[0]:.1f}\\% & {ex[1]:.1f}\\% & {rk[0]} & {rk[1]} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    summary = {k: dict(median=int(np.median([x for x in v if x])),
                       smallest=min(x for x in v if x),
                       worst=max(x for x in v if x), over8=over[k],
                       n=len(shared)) for k, v in req.items()}
    # Both between-plant factors, so the text can name which one it means.
    summary["factor_median"] = round(
        summary["servo"]["median"] / summary["twomass"]["median"], 1)
    summary["factor_worst"] = round(
        summary["servo"]["worst"] / summary["twomass"]["worst"], 1)
    if risk:
        for k in ("servo", "twomass"):
            v = [r["p_worse_1pct_max"] for r in risk.get(k, {}).values()]
            w = [r["p05_min"] for r in risk.get(k, {}).values()]
            summary[k]["risk_max"] = round(100 * max(v), 1)
            summary[k]["risk_min"] = round(100 * min(v), 1)
            summary[k]["risk_nonzero"] = round(
                100 * min(x for x in v if x > 0.01), 1) if any(
                    x > 0.01 for x in v) else 0.0
            summary[k]["tail_worst"] = round(min(w), 1)
    return "\n".join(L), summary


def best_obtainable(plant, cond, B, adapt):
    """Lowest ISE any baseline achieved, over every budget AND every family.

    This must include the adaptive and IMM filters. A "best obtainable
    baseline" assembled only from the fixed-filter family would leave out
    controllers that are known to be strong on switching channels, and
    leaving one out is a thumb on the scale in the policy's favour.
    """
    levels = ("default", "global", "1", "8", "32", "112", "448")
    best = min(B[plant][cond][k]["mean"] for k in levels)
    src = "fixed"
    if adapt and plant in adapt and cond in adapt[plant]:
        for k in ("adaptive", "imm"):
            v = adapt[plant][cond][k]["eval_ise"]
            if v < best:
                best, src = v, k
    return best, src


def table_rl(rl, bud_s, bud_t, adapt=None):
    """Both algorithms, both plants, against four levels of baseline effort.

    The fourth column is the one that matters and it is not the exhaustive
    search. On conditions where tuning overfits, the exhaustive baseline is
    weaker than one obtained with less effort, so beating it is not evidence
    of anything. The honest benchmark is the best baseline obtainable at any
    budget, including the pooled global configuration.
    """
    if not (rl and bud_s and bud_t):
        return None
    B = {"servo": bud_s, "twomass": bud_t}
    L = [r"\begin{table}[t]",
         r"\caption{Learned control against classical baselines at four "
         r"levels of baseline effort. Values are the policy's ISE divided by "
         r"the baseline's; below 1 means the policy wins. The \texttt{best} column is the "
         r"lowest ISE any budget achieved on that condition, including the "
         r"pooled global configuration and the adaptive and IMM filters, and "
         r"is the only column that cannot be inflated by a baseline that "
         r"tuned badly or by a baseline left out of the search. $n$ is the "
         r"number of training seeds for that cell; it is not uniform, and "
         r"the cells raised to ten are those whose across-seed spread left "
         r"them underpowered at five. $p$ is a two-sided one-sample $t$-test "
         r"of the $n$ per-seed scores against the best obtainable baseline.}",
         r"\label{tab:rl}", r"\centering",
         # Nine columns do not fit a single IEEEtran column at normal size,
         # so this one is set smaller with tighter intercolumn padding. Keep
         # both lines inside the table environment: \tabcolsep is global and
         # would otherwise shrink every later table too.
         r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{llrrrrrrr}", r"\hline",
         r"Plant & Alg. & Cond. & $n$ & untun. & 8-cfg & 448 & best & $p$ \\",
         r"\hline"]
    rows, seeds, pvals, stale = [], [], [], []
    for plant, pname in PLANTS:
        if plant not in rl:
            continue
        for algo, aname in (("ppo", "PPO"), ("sac", "SAC")):
            if algo not in rl[plant]:
                continue
            for cond, e in rl[plant][algo].items():
                if not e.get("n_seeds") or cond not in B[plant]:
                    continue
                best, _ = best_obtainable(plant, cond, B, adapt)
                vb = e["mean"] / best
                win = r"\textbf{" if vb < 1 else ""
                end = "}" if win else ""
                p = pval(e["mean"], e["sd"], e["n_seeds"], best)
                ps = "--" if p is None else (
                    "$<$0.001" if p < 0.001 else f"{p:.3f}")
                short = {"DC servo": "Servo", "Two-mass": "2-mass"}
                L.append(f"{short.get(pname, pname)} & {aname} & "
                         f"{disp(cond)} & "
                         f"{e['n_seeds']} & "
                         f"{e['vs_default']:.2f} & {e['vs_budget8']:.2f} & "
                         f"{e['vs_exhaustive']:.2f} & {win}{vb:.2f}{end} & "
                         f"{ps} \\\\")
                rows.append((e["vs_default"], e["vs_budget8"],
                             e["vs_exhaustive"], vb))
                seeds.append(e["n_seeds"])
                pvals.append((plant, algo, cond, p))
                # The stored t/p are against the exhaustive baseline, so
                # compare like with like before complaining about them.
                stored = e.get("p_vs_exhaustive")
                recomp = pval(e["mean"], e["sd"], e["n_seeds"],
                              B[plant][cond]["448"]["mean"])
                if (stored is not None and recomp is not None
                        and abs(stored - recomp) > 0.0006):
                    stale.append((plant, algo, cond, stored, round(recomp, 5),
                                  len(e.get("per_seed") or [])))
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    a = np.array(rows)
    summary = dict(
        n=len(rows),
        wins=[int((a[:, i] < 1).sum()) for i in range(4)],
        medians=[round(float(np.median(a[:, i])), 2) for i in range(4)],
        cells_at_10=int(sum(s == 10 for s in seeds)),
        cells_at_5=int(sum(s == 5 for s in seeds)),
        sig_vs_best=int(sum(1 for *_, p in pvals if p is not None and p < 0.05)),
        not_sig=[(f"{a}/{b}/{DISPLAY.get(c, c)}", round(p, 3))
                 for a, b, c, p in pvals if p is not None and p >= 0.05],
        stale_stats=stale)
    return "\n".join(L), summary


def table_sac(chk):
    if not chk:
        return None
    L = [r"\begin{table}[t]",
         r"\caption{Matching the training budget. SAC is trained to the same "
         r"number of environment steps as the recurrent policy. The gap to "
         r"the tuned baseline is not a training-budget artefact.}",
         r"\label{tab:sacbudget}", r"\centering",
         r"\begin{tabular}{llrrr}", r"\hline",
         r"Plant & Cond. & Steps & ISE & vs tuned \\", r"\hline"]
    for plant in chk:
        for cond, r in chk[plant].items():
            for label in ("250,000", "1,000,000"):
                if label not in r:
                    continue
                e = r[label]
                L.append(f"{esc(plant)} & {disp(cond)} & {label} & "
                         f"{e['mean']:.3f} $\\pm$ {e['sd']:.3f} & "
                         f"{e['vs_tuned']:.2f} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../paper/tables.tex")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    files = dict(cal="condition_calibration.json",
                 bud_s="budget_tuning.json", bud_t="budget_tuning_twomass.json",
                 sw_s="tuning_seed_sweep.json",
                 sw_t="tuning_seed_sweep_twomass.json",
                 rl="rl_study.json", sac="sac_budget_check.json",
                 adapt="adaptive_best.json", risk="search_risk.json")
    d = {k: load(v) for k, v in files.items()}
    missing = [files[k] for k, v in d.items() if v is None]
    for k, v in files.items():
        print(f"  {'ok ' if d[k] is not None else 'MISSING'}  {v}")
    if args.check:
        return
    if d["risk"] is None:
        print("\n  search_risk.json not found: Table III will omit the risk "
              "columns.\n  Produce it with:  python search_risk.py")
    if missing:
        print(f"\n{len(missing)} file(s) missing; their tables are skipped.")

    built, summaries = [], {}
    for name, fn, a in (("conditions", table_conditions, (d["cal"],)),
                        ("budget", table_budget, (d["bud_s"], d["bud_t"])),
                        ("seeds", table_seeds, (d["sw_s"], d["sw_t"], d["risk"])),
                        ("rl", table_rl, (d["rl"], d["bud_s"], d["bud_t"], d["adapt"])),
                        ("sac", table_sac, (d["sac"],))):
        r = fn(*a)
        if r is None:
            continue
        tex, s = r
        built.append(tex)
        summaries[name] = s

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("% generated by make_tables.py, do not edit by hand\n\n")
        f.write("\n\n".join(built) + "\n")
    print(f"\nwrote {args.out}  ({len(built)} tables)")

    sp = os.path.join(RES, "table_summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=1)
    print(f"wrote ../results/table_summary.json  (figures quoted in the text)")
    for k, v in summaries.items():
        if v:
            print(f"  {k}: {v}")

    # The tables themselves are safe, because the significance column is
    # recomputed from the mean, sd and seed count. But a result file whose
    # own t and p fields disagree with its own mean is not fit to release,
    # and a reviewer regenerating from it would get different numbers.
    bad = summaries.get("rl", {}).get("stale_stats") or []
    if bad:
        print("\n" + "!" * 68)
        print("rl_study.json carries t/p fields that do not match its own "
              "mean and sd:")
        for plant, algo, cond, stored, recomp, n_per_seed in bad:
            print(f"  {plant}/{algo}/{DISPLAY.get(cond, cond)}: "
                  f"stored p={stored}, correct p={recomp}, "
                  f"per_seed has {n_per_seed} entries")
        print("The tables above use the correct values. Before releasing the "
              "supplementary\npackage, rerun the scoring pass so the file "
              "agrees with itself:")
        print("    python run_rl_study.py --score-only")
        print("That rescores saved checkpoints and retrains nothing.")
        print("!" * 68)


if __name__ == "__main__":
    main()
