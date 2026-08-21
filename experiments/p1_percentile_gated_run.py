# ============================================================
# PATCHED CELLS 6-8 — percentile gating. Run AFTER the teacher fix.
# Replaces run_arm + baseline + main experiment + sweep. ~40 min.
#
# Changes vs v1:
#   - gate = running percentile of u_ent over a sliding window (adaptive),
#     NOT a fixed tau. D2 showed the entropy band is only 1.7 nats wide, so a
#     5% vs 10% query rate differs by tau=0.04 - unusable as a fixed threshold.
#   - training loss unchanged (D3 showed prompt masking makes no difference)
#   - stale results deleted, since v1 results were trained on bad targets
# ============================================================
import os, json, math, random, time
import numpy as np
from collections import deque

for f in ["results_main.json", "results_sweep.json", "baseline_untrained.json",
          "summary.json"]:
    p = os.path.join(OUT_DIR, f)
    if os.path.exists(p):
        os.remove(p); print(f"removed stale {f}")

CFG["warmup"]      = 60      # calibration examples before the gate switches on
CFG["window"]      = 200     # sliding window for the running percentile
CFG["pct"]         = 80      # default operating point -> ~20% query rate
CFG["pct_grid"]    = [50, 70, 80, 90, 95]
CFG.pop("tau_grid", None)

def fresh_student():
    student.load_state_dict(INIT_SD); student.eval()
    return torch.optim.AdamW(student.parameters(), lr=CFG["lr"])

def run_arm(arm, stream, gold, seed, pct=None, budget=None, verbose=True):
    """arm in {'static','adcft','random'}.
    adcft : consult when u_ent exceeds the running `pct`-th percentile of the
            last `window` observations (after `warmup` calibration examples).
    random: consult at exactly `budget` random positions.
    static: consult `budget` random pairs up front, then one shuffled pass.
    All arms end with equal teacher queries and equal gradient updates."""
    set_seed(seed)
    opt = fresh_student()
    records, queries = [], 0
    hist = deque(maxlen=CFG["window"])
    t0 = time.time()

    if arm == "static":
        corpus = [(e, r, teacher_lookup(e, r)) for e, r in random.sample(stream, budget)]
        queries = len(corpus)
        random.shuffle(corpus)
        for e, r, tgt in corpus:
            finetune_on(e, r, tgt, opt)
    else:
        fire_idx = set(random.sample(range(len(stream)), budget)) if arm == "random" else None
        for i, (e, r) in enumerate(stream):
            _, u_ent, u_nll, u_prompt = student_step(e, r)
            thr = float("nan")
            if arm == "random":
                fire = i in fire_idx
            else:
                if not math.isnan(u_ent):
                    hist.append(u_ent)
                if i < CFG["warmup"] or len(hist) < 20:
                    fire = False                       # calibration phase
                else:
                    thr  = float(np.percentile(hist, pct))
                    fire = (not math.isnan(u_ent)) and u_ent > thr
            records.append(dict(i=i, event=e, relation=r, u_ent=u_ent, u_nll=u_nll,
                                u_prompt=u_prompt, thr=thr, consulted=bool(fire)))
            if fire:
                finetune_on(e, r, teacher_lookup(e, r), opt); queries += 1

    m = evaluate(gold)
    res = dict(arm=arm, seed=seed, tau=pct, pct=pct, queries=queries,
               grad_steps=queries*CFG["ft_steps"], metrics=m,
               minutes=(time.time()-t0)/60, records=records)
    if verbose:
        print(f"  [{arm:6s} seed={seed} pct={pct}] Q={queries:4d} "
              f"({queries/len(stream):5.1%})  nll={m['heldout_nll']:.4f}  "
              f"judge={m['teacher_judge']:.4f}  rougeL={m['rouge_l']:.4f}  "
              f"({res['minutes']:.1f} min)")
    return res

# ---------------- baseline ----------------
stream0, held0 = make_split(0)
gold0 = [(e, r, teacher_lookup(e, r)) for e, r in held0]
fresh_student()
BASE = evaluate(gold0)
print(f"untrained: nll={BASE['heldout_nll']:.4f}  judge={BASE['teacher_judge']:.4f}  "
      f"rougeL={BASE['rouge_l']:.4f}")
save_json(BASE, "baseline_untrained.json")

# ---------------- main: 3 arms x 3 seeds ----------------
RESULTS, t_all = [], time.time()
for seed in CFG["seeds"]:
    stream, held = make_split(seed)
    gold = [(e, r, teacher_lookup(e, r)) for e, r in held]
    print(f"\n=== seed {seed} ===")
    r_ad = run_arm("adcft", stream, gold, seed, pct=CFG["pct"])
    RESULTS.append(r_ad); save_json(RESULTS, "results_main.json")
    Q = r_ad["queries"]
    print(f"  -> matched budget Q = {Q}")
    if Q < 5:
        print("  !! gate almost never fires - lower CFG['pct'] and re-run"); break
    for arm in ["random", "static"]:
        RESULTS.append(run_arm(arm, stream, gold, seed, budget=Q))
        save_json(RESULTS, "results_main.json")
print(f"\nmain done in {(time.time()-t_all)/60:.1f} min")

# ---------------- percentile sweep ----------------
SWEEP = []
stream, held = make_split(0)
gold = [(e, r, teacher_lookup(e, r)) for e, r in held]
print("\n=== percentile sweep (seed 0) ===")
for pct in CFG["pct_grid"]:
    r = run_arm("adcft", stream, gold, seed=0, pct=pct)
    r.pop("records", None)
    SWEEP.append(r); save_json(SWEEP, "results_sweep.json")

print("\n pct  queries  rate    heldout_nll  judge    rougeL")
for r in sorted(SWEEP, key=lambda x: x["pct"]):
    print(f" {r['pct']:3d}  {r['queries']:6d}  {r['queries']/len(stream):6.1%}  "
          f"{r['metrics']['heldout_nll']:10.4f}  {r['metrics']['teacher_judge']:7.4f}  "
          f"{r['metrics']['rouge_l']:.4f}")
print("\nNow run the standalone analysis cell.")
