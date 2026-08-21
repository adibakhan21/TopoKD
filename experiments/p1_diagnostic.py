# ============================================================
# DIAGNOSTIC — ~4 min. Run after cells 1-6 (needs models + teacher cache).
# Answers three questions:
#   D1  are the teacher's references sane?
#   D2  what is the real entropy distribution? (where should tau be?)
#   D3  does training work at all, and does masking the prompt fix it?
# ============================================================
import numpy as np, math, random, torch, time

stream, held = make_split(0)
gold_small = [(e, r, teacher_lookup(e, r)) for e, r in held[:60]]

# ---------------- D1: teacher references ----------------
print("="*78); print("D1 - teacher reference samples"); print("="*78)
bad = 0
for e, r in random.Random(0).sample(stream, 12):
    t = teacher_lookup(e, r)
    flag = ""
    if not t.strip():                      flag = "  <-- EMPTY"; bad += 1
    elif t.strip().lower() in e.lower():   flag = "  <-- echoes event"; bad += 1
    elif len(t.split()) > 15:              flag = "  <-- very long"
    print(f"  [{r:11s}] {e[:44]:44s} -> {t!r}{flag}")
empt = sum(1 for v in TEACHER_CACHE.values() if not v.strip())
lens = [len(v.split()) for v in TEACHER_CACHE.values()]
print(f"\n  cache: {len(TEACHER_CACHE)} refs | empty={empt} "
      f"| median len={np.median(lens):.0f} words | p90={np.percentile(lens,90):.0f}")
if empt > len(TEACHER_CACHE)*0.05:
    print("  !! many empty teacher outputs - the teacher prompt needs fixing")

# ---------------- D2: entropy distribution ----------------
print("\n" + "="*78); print("D2 - uncertainty distribution (untrained student)"); print("="*78)
fresh_student()
t0 = time.time()
ent, nll, prm = [], [], []
for e, r in stream[:200]:
    _, ue, un, up = student_step(e, r)
    if not math.isnan(ue):
        ent.append(ue); nll.append(un); prm.append(up)
for name, arr in [("u_ent", ent), ("u_nll", nll), ("u_prompt", prm)]:
    q = np.percentile(arr, [5, 10, 25, 50, 75, 90, 95])
    print(f"  {name:9s} mean={np.mean(arr):5.2f} sd={np.std(arr):4.2f} | "
          f"p5={q[0]:.2f} p10={q[1]:.2f} p25={q[2]:.2f} p50={q[3]:.2f} "
          f"p75={q[4]:.2f} p90={q[5]:.2f} p95={q[6]:.2f}")
print(f"  ({time.time()-t0:.0f}s)")
print("\n  tau values that would give a target query rate (on u_ent):")
for rate in [0.05, 0.10, 0.20, 0.30, 0.50]:
    print(f"     {rate:4.0%} of stream  ->  tau = {np.percentile(ent, 100*(1-rate)):.2f}")

# ---------------- D3: does training work? ----------------
print("\n" + "="*78); print("D3 - training recipes (100 consults, eval on 60 held-out)")
print("="*78)

def finetune_masked(event, rel, target, opt, steps, mask_prompt=True):
    student.train()
    p_ids = stu_tok(student_prompt(event, rel), return_tensors="pt").input_ids
    full  = stu_tok(f"{student_prompt(event, rel)} {target}", return_tensors="pt",
                    truncation=True, max_length=64).input_ids.to(DEVICE)
    labels = full.clone()
    if mask_prompt:
        labels[:, :min(p_ids.shape[1], full.shape[1]-1)] = -100
    for _ in range(steps):
        loss = student(full, labels=labels).loss
        if torch.isnan(loss):
            student.eval(); return
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    student.eval()

train_pairs = stream[:100]
fresh_student()
base = evaluate(gold_small)
print(f"  untrained                                   nll={base['heldout_nll']:.4f}  "
      f"judge={base['teacher_judge']:.4f}  rougeL={base['rouge_l']:.4f}")

RECIPES = [
    ("A current: full-seq loss, lr5e-5, 3 steps", False, 5e-5, 3),
    ("B masked prompt,      lr5e-5, 3 steps",      True,  5e-5, 3),
    ("C masked prompt,      lr1e-4, 4 steps",      True,  1e-4, 4),
    ("D masked prompt,      lr3e-4, 4 steps",      True,  3e-4, 4),
]
for name, mask, lr, steps in RECIPES:
    opt = fresh_student()
    for g_ in opt.param_groups:
        g_["lr"] = lr
    for e, r in train_pairs:
        finetune_masked(e, r, teacher_lookup(e, r), opt, steps, mask)
    m = evaluate(gold_small)
    d = 100*(base['heldout_nll']-m['heldout_nll'])/base['heldout_nll']
    print(f"  {name:44s}nll={m['heldout_nll']:.4f}  "
          f"judge={m['teacher_judge']:.4f}  rougeL={m['rouge_l']:.4f}   "
          f"({d:+.1f}% vs untrained)")

print("\n  sample generations from the last recipe:")
for e, r in stream[100:104]:
    txt, ue, _, _ = student_step(e, r)
    print(f"    [{r:11s}] {e[:38]:38s} -> {txt[:52]!r}")
    print(f"    {'':13s} teacher ref: {teacher_lookup(e,r)[:52]!r}")
