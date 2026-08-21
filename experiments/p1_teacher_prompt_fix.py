# ============================================================
# TEACHER FIX — instruction-format prompting for FLAN-T5.
# Run after cells 1-4 (needs models). ~12 min: tests 3 decode configs
# on a sample, auto-selects the best, then rebuilds the full 700-pair cache.
# ============================================================
import numpy as np, random, time, json, os, torch

# Short-answer exemplars: clean 1-5 word answers, no trailing primer, no arrows.
SHOTS = {
 "xReact": ("How does PersonX feel right after this?",
   [("PersonX almost falls down", "startled"),
    ("PersonX gets into a fight", "angry"),
    ("PersonX fails at getting a diploma", "disappointed")]),
 "xEffect": ("What does PersonX do next?",
   [("PersonX reads about ethics", "reflects on morals"),
    ("PersonX suggests a coffee break", "relaxes"),
    ("PersonX sips her coffee", "feels refreshed")]),
 "xIntent": ("Why did PersonX do this?",
   [("PersonX goes to the gym", "to exercise"),
    ("PersonX turns on the light", "to see better"),
    ("PersonX saves money", "to buy something expensive")]),
 "xNeed": ("What did PersonX need to do first?",
   [("PersonX learns to type fast", "to take typing lessons"),
    ("PersonX takes a test", "to study the material"),
    ("PersonX goes jogging", "to put on running shoes")]),
 "xWant": ("What does PersonX want to do next?",
   [("PersonX finds a wallet", "to open the wallet"),
    ("PersonX gets sick", "to get better"),
    ("PersonX argues with PersonY", "to avoid PersonY")]),
 "xAttr": ("How is PersonX described?",
   [("PersonX donates money", "generous"),
    ("PersonX takes care of a monkey", "kind"),
    ("PersonX yells at a cashier", "rude")]),
 "HinderedBy": ("What would prevent this from happening?",
   [("PersonX sings a song", "forgetting the lyrics"),
    ("PersonX drives to work", "being afraid to drive"),
    ("PersonX bakes a cake", "not having the ingredients")]),
}

def teacher_prompt_v2(event, rel):
    q, shots = SHOTS[rel]
    b = "Give a short answer of 1 to 5 words.\n\n"
    for ev, ans in shots:
        b += f"Event: {ev}\nQuestion: {q}\nAnswer: {ans}\n\n"
    return b + f"Event: {event}\nQuestion: {q}\nAnswer:"

def clean_ref(t):
    t = t.strip().split("\n")[0].strip()
    for ch in [".", ",", ";", "?", "!"]:
        t = t.split(ch)[0]
    return " ".join(t.split()[:6]).strip()

DECODES = {
  "beam4":  dict(num_beams=4, do_sample=False, max_new_tokens=10),
  "greedy": dict(do_sample=False, max_new_tokens=10),
  "sample": dict(do_sample=True, top_p=0.9, temperature=0.7, max_new_tokens=10),
}

@torch.no_grad()
def gen_v2(event, rel, dec):
    enc = tea_tok(teacher_prompt_v2(event, rel), return_tensors="pt",
                  truncation=True, max_length=512).to(DEVICE)
    out = teacher.generate(**enc, **DECODES[dec])
    return clean_ref(tea_tok.decode(out[0], skip_special_tokens=True))

def quality(refs, events):
    """fraction that are non-empty, 1-6 words, and not echoing the event"""
    ok = 0
    for t, e in zip(refs, events):
        w = t.split()
        if w and 1 <= len(w) <= 6 and t.lower() not in e.lower():
            ok += 1
    return ok/max(len(refs), 1)

# ---------- compare configs on a fixed sample ----------
stream, _ = make_split(0)
sample = random.Random(7).sample([(e, r) for e in SEED_EVENTS for r in REL_NAMES], 21)
print("="*78); print("PROMPT v2 - decode comparison"); print("="*78)
scores = {}
for dec in DECODES:
    t0 = time.time()
    refs = [gen_v2(e, r, dec) for e, r in sample]
    scores[dec] = quality(refs, [e for e, _ in sample])
    wl = np.mean([len(t.split()) for t in refs])
    print(f"\n--- {dec}  quality={scores[dec]:.0%}  mean_len={wl:.1f} words  "
          f"({time.time()-t0:.0f}s for {len(sample)}) ---")
    for (e, r), t in list(zip(sample, refs))[:7]:
        print(f"   [{r:11s}] {e[:40]:40s} -> {t!r}")

print("\n--- OLD prompt, same pairs, for comparison ---")
for e, r in sample[:5]:
    print(f"   [{r:11s}] {e[:40]:40s} -> {TEACHER_CACHE[f'{e}||{r}'][:60]!r}")

BEST = max(scores, key=scores.get)
print(f"\n{'='*78}\nSELECTED DECODE = {BEST}  (quality {scores[BEST]:.0%})\n{'='*78}")
if scores[BEST] < 0.7:
    print("!! quality still below 70% - STOP and paste this output before rebuilding")
else:
    # ---------- rebuild the full cache ----------
    ALL_PAIRS = [(e, r) for e in SEED_EVENTS for r in REL_NAMES]
    V2 = {}
    t0 = time.time()
    for i, (e, r) in enumerate(ALL_PAIRS):
        V2[f"{e}||{r}"] = gen_v2(e, r, BEST)
        if (i+1) % 100 == 0:
            el = time.time()-t0
            print(f"  {i+1}/{len(ALL_PAIRS)}  {el/60:.1f} min  "
                  f"eta {el/(i+1)*(len(ALL_PAIRS)-i-1)/60:.1f} min")
            json.dump(V2, open(f"{OUT_DIR}/teacher_cache.json", "w"), indent=2)
    json.dump(V2, open(f"{OUT_DIR}/teacher_cache.json", "w"), indent=2)
    TEACHER_CACHE.clear(); TEACHER_CACHE.update(V2)

    lens = [len(v.split()) for v in V2.values()]
    empt = sum(1 for v in V2.values() if not v.strip())
    print(f"\nrebuilt {len(V2)} refs in {(time.time()-t0)/60:.1f} min | "
          f"empty={empt} | median len={np.median(lens):.0f} | p90={np.percentile(lens,90):.0f}")
    print("\nsample of the new cache:")
    for e, r in random.Random(3).sample(ALL_PAIRS, 10):
        print(f"   [{r:11s}] {e[:40]:40s} -> {V2[f'{e}||{r}']!r}")
    print("\nNEXT: delete results_main.json / results_sweep.json / baseline_untrained.json,")
    print("then re-run the patched cells 6-8. Old results were trained on bad targets.")
