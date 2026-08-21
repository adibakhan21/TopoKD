# ============================================================
# CELL 9+10 (STANDALONE) — reads results from disk.
# Safe to run after a kernel restart. Needs no earlier cell except the JSON files.
# ============================================================
import os, json, math
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
print(f"--- files in {OUT_DIR} ---")
for f in sorted(os.listdir(OUT_DIR)):
    p = os.path.join(OUT_DIR, f)
    if os.path.isfile(p):
        print(f"   {f:28s} {os.path.getsize(p)/1024:9.1f} KB")

def load(name, default=None):
    p = os.path.join(OUT_DIR, name)
    if not os.path.exists(p):
        return default
    try:
        return json.load(open(p))
    except Exception as e:
        print(f"!! {name} unreadable ({e})")
        return default

g = globals()
RESULTS = g.get("RESULTS") or load("results_main.json", [])
SWEEP   = g.get("SWEEP")   or load("results_sweep.json", [])
BASE    = g.get("BASE")    or load("baseline_untrained.json")

# ---------- stage check ----------
STAGES = [
    ("teacher_cache.json",      "Cell 5  (teacher cache)"),
    ("baseline_untrained.json", "Cell 6  (untrained baseline)"),
    ("results_main.json",       "Cell 7  (3-arm experiment)"),
    ("results_sweep.json",      "Cell 8  (threshold sweep)"),
]
print("\n--- stage status ---")
for fn, label in STAGES:
    d = load(fn)
    n = len(d) if isinstance(d, (list, dict)) else 0
    print(f"   {'OK ' if d else 'MISSING'}  {label:32s} {n if d else ''}")

if not RESULTS:
    print("\n" + "="*78)
    print("results_main.json is missing or empty -> Cell 7 never finished.")
    print("Re-run cells 1-7 in order. Cells 5/7/8 resume from whatever they")
    print("already wrote, so nothing already computed is repeated.")
    print("="*78)
else:
    # ---------- derive everything from the results themselves ----------
    REL_NAMES  = list(RESULTS[0]["metrics"]["per_relation"].keys())
    STREAM_LEN = max((len(r.get("records", [])) for r in RESULTS), default=0) or 490
    FT = next((round(r["grad_steps"]/r["queries"]) for r in RESULTS if r.get("queries")), 3)
    TAU = next((r["tau"] for r in RESULTS if r["arm"] == "adcft" and r.get("tau")), None)

    METRICS = [("heldout_nll",   "held-out NLL (lower better)",        True),
               ("teacher_judge", "teacher-judge logprob (higher better)", False),
               ("rouge_l",       "ROUGE-L vs teacher ref (higher better)", False)]
    ARMS = [a for a in ["static", "random", "adcft"]
            if any(r["arm"] == a for r in RESULTS)]
    LBL = {"static": "A - Static (SKD baseline)",
           "random": "C - Random-online",
           "adcft":  "B - ADCFT (ours)"}

    def stat(arm, key):
        v = [r["metrics"][key] for r in RESULTS if r["arm"] == arm]
        v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)

    qs = [r["queries"] for r in RESULTS if r["arm"] == "adcft"]
    print("\n" + "="*78)
    print("MAIN RESULT - matched teacher budget and matched gradient steps")
    print("="*78)
    print(f"stream={STREAM_LEN} pairs | ft_steps={FT} | tau={TAU}")
    print(f"budget Q per seed: {qs} (mean {np.mean(qs):.0f} = "
          f"{100*np.mean(qs)/STREAM_LEN:.1f}% of stream)")
    print(f"seeds completed per arm: " +
          ", ".join(f"{a}={stat(a,'heldout_nll')[2]}" for a in ARMS) + "\n")

    hdr = f"{'arm':28s}" + "".join(f"{k:>26s}" for k, _, _ in METRICS)
    print(hdr); print("-"*len(hdr))
    if BASE:
        print(f"{'(untrained student)':28s}" +
              "".join(f"{BASE[k]:>26.4f}" for k, _, _ in METRICS))
    for a in ARMS:
        row = f"{LBL[a]:28s}"
        for k, _, _ in METRICS:
            m, s, _ = stat(a, k)
            row += f"{m:>19.4f} +-{s:.3f}"
        print(row)

    print("\n" + "-"*78)
    for k, _, lower_better in METRICS:
        ad = stat("adcft", k)[0]
        for other in [a for a in ARMS if a != "adcft"]:
            ot = stat(other, k)[0]
            if math.isnan(ad) or math.isnan(ot):
                continue
            win   = (ad < ot) if lower_better else (ad > ot)
            delta = 100*(ot-ad)/abs(ot) if lower_better else 100*(ad-ot)/abs(ot)
            print(f"  {k:15s}  ADCFT vs {other:7s}: "
                  f"{'WINS ' if win else 'loses'}  ({delta:+.2f}% relative)")

    # ---------- fig 1 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (k, desc, lb) in zip(axes, METRICS):
        ms = [stat(a, k)[0] for a in ARMS]; ss = [stat(a, k)[1] for a in ARMS]
        ax.bar(range(len(ARMS)), ms, yerr=ss, capsize=5,
               color=["#9aa5b1", "#cbd2d9", "#2f6f4e"][:len(ARMS)])
        if BASE:
            ax.axhline(BASE[k], ls="--", c="crimson", lw=1, label="untrained")
            ax.legend(fontsize=8)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([a.capitalize() for a in ARMS])
        ax.set_title(desc, fontsize=10)
    plt.suptitle(f"Matched budget (Q~{np.mean(qs):.0f} teacher queries)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig1_arms.png", dpi=150); plt.show()

    # ---------- fig 2: sweep ----------
    if SWEEP:
        SWEEP = sorted(SWEEP, key=lambda r: r["tau"])
        print("\n tau   queries  query-rate  heldout_nll  judge    rougeL")
        for r in SWEEP:
            print(f" {r['tau']:.1f}  {r['queries']:6d}   {r['queries']/STREAM_LEN:8.2%}  "
                  f"{r['metrics']['heldout_nll']:10.4f}  "
                  f"{r['metrics']['teacher_judge']:7.4f}  {r['metrics']['rouge_l']:.4f}")
        rates = [s["queries"]/STREAM_LEN for s in SWEEP]
        nlls  = [s["metrics"]["heldout_nll"] for s in SWEEP]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(rates, nlls, "o-", color="#2f6f4e")
        for s, x, y in zip(SWEEP, rates, nlls):
            ax.annotate(f"t={s['tau']}", (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=8)
        st = stat("static", "heldout_nll")[0]
        if not math.isnan(st):
            ax.axhline(st, ls="--", c="#9aa5b1", label="Static @ full budget")
            ax.legend()
        ax.set_xlabel("teacher-query rate"); ax.set_ylabel("held-out NLL")
        ax.grid(alpha=.3); ax.set_title("Confusion threshold: teacher cost vs. quality")
        plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig2_sweep.png", dpi=150); plt.show()
    else:
        print("\n(no sweep results yet - Cell 8 not run)")

    # ---------- per-relation ----------
    cons = defaultdict(lambda: [0, 0]); ents = defaultdict(list)
    for r in RESULTS:
        if r["arm"] != "adcft":
            continue
        for rec in r.get("records", []):
            cons[rec["relation"]][0] += int(rec["consulted"])
            cons[rec["relation"]][1] += 1
            if not math.isnan(rec.get("u_ent", float("nan"))):
                ents[rec["relation"]].append(rec["u_ent"])
    rel_nll = defaultdict(list)
    for r in RESULTS:
        if r["arm"] == "adcft":
            for rel, d in r["metrics"]["per_relation"].items():
                rel_nll[rel].append(d["nll"])

    if cons:
        print("\n" + "="*78)
        print("PER-RELATION ERROR ANALYSIS - where does the student ask for help?")
        print("="*78)
        print(f"{'relation':14s}{'consult rate':>14s}{'mean entropy':>14s}{'held-out NLL':>14s}")
        rows = sorted(cons.items(), key=lambda kv: -kv[1][0]/max(kv[1][1], 1))
        for rel, (c, n) in rows:
            e = np.mean(ents[rel]) if ents[rel] else float("nan")
            print(f"{rel:14s}{c/max(n,1):>13.1%}{e:>14.3f}"
                  f"{np.nanmean(rel_nll[rel]):>14.4f}")
        print(f"\n  hardest  (most consultations): {rows[0][0]}")
        print(f"  easiest (fewest consultations): {rows[-1][0]}")
        fig, ax = plt.subplots(figsize=(7, 4))
        rl = [r for r, _ in rows]
        ax.barh(rl, [cons[r][0]/max(cons[r][1], 1) for r in rl], color="#2f6f4e")
        ax.set_xlabel("consultation rate"); ax.invert_yaxis()
        ax.set_title("Which relations trigger teacher consultation")
        plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig3_relations.png", dpi=150); plt.show()

    # ---------- headline + resume line ----------
    st_nll, st_sd, _ = stat("static", "heldout_nll")
    ad_nll, ad_sd, _ = stat("adcft",  "heldout_nll")
    rn_nll, rn_sd, _ = stat("random", "heldout_nll")
    Qm = float(np.mean(qs))
    print("\n" + "="*78); print("HEADLINE NUMBERS"); print("="*78)
    print(f"At a matched budget of Q~{Qm:.0f} teacher queries "
          f"and {Qm*FT:.0f} gradient updates:")
    print(f"  Static (SKD baseline) : {st_nll:.4f} +- {st_sd:.3f}")
    print(f"  Random-online         : {rn_nll:.4f} +- {rn_sd:.3f}")
    print(f"  ADCFT (confusion-gated): {ad_nll:.4f} +- {ad_sd:.3f}")
    if not math.isnan(rn_nll):
        print(f"  gate effect (vs Random)   : {100*(rn_nll-ad_nll)/rn_nll:+.2f}%")
    if not math.isnan(st_nll):
        print(f"  paradigm effect (vs Static): {100*(st_nll-ad_nll)/st_nll:+.2f}%")

    summary = dict(stream_len=STREAM_LEN, ft_steps=FT, tau=TAU, matched_budget_Q=Qm,
                   baseline_untrained=BASE,
                   static=dict(nll=st_nll, sd=st_sd),
                   random=dict(nll=rn_nll, sd=rn_sd),
                   adcft=dict(nll=ad_nll, sd=ad_sd),
                   per_relation_consult={k: v[0]/max(v[1],1) for k, v in cons.items()})
    match = [s for s in SWEEP if s["metrics"]["heldout_nll"] <= st_nll] if SWEEP else []
    if match:
        best  = min(match, key=lambda s: s["queries"])
        saved = 100*(Qm-best["queries"])/Qm
        summary["frontier"] = dict(tau=best["tau"], queries=best["queries"],
                                   pct_fewer=saved)
        print(f"\nEFFICIENCY FRONTIER\n  ADCFT at tau={best['tau']} matches the static "
              f"baseline using {best['queries']} queries -> {saved:.1f}% fewer")
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nwrote {OUT_DIR}/summary.json")
