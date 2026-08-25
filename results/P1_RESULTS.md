# P1 — ADCFT ablation: final results
Kaggle `adibakhan23/p1-adcft-ablation` · GPT-2 (124M) student ← FLAN-T5-Large (780M) teacher
100 ATOMIC seed events × 7 relations = 700 pairs · event-level split (70 train / 30 held-out) · 3 seeds

---

## 0. Teacher-prompt repair (prerequisite)

| | before | after |
|---|---|---|
| median reference length | 16 words | **4 words** |
| p90 length | 22 words | **6 words** |
| auto quality score (non-empty, 1–6 words, no echo) | — | **100%** (beam-4) |
| empty references | 0 | 0 |

Decode configs compared: beam-4 / greedy / sampling → **beam-4 selected**. Cache rebuilt: 700 refs in 4.1 min.

## 1. Main result — matched teacher budget AND matched gradient steps

Q ≈ 32 teacher queries per run (5–7% of the 490-pair stream), 3 seeds, mean ± sd.

| arm | held-out NLL ↓ | ROUGE-L ↑ |
|---|---|---|
| untrained student | 5.013 | 0.068 |
| **A · Static** (SKD baseline) | 4.054 ± 0.634 | 0.093 |
| **C · Random-online** (rate-matched control) | **3.614** ± 0.197 | 0.082 |
| **B · ADCFT** (confusion-gated) | 3.783 ± 0.142 | **0.102** |

Per-seed NLL:

| seed | Q | ADCFT | Random | Static |
|---|---|---|---|---|
| 0 | 25 | 3.797 | 3.388 | 4.940 |
| 1 | 36 | 3.950 | 3.868 | 3.730 |
| 2 | 36 | 3.603 | 3.585 | 3.493 |

## 2. Consultation-rate sweep (adaptive percentile gate, seed 0)

| percentile | queries | rate | held-out NLL | ROUGE-L |
|---|---|---|---|---|
| 50 | 101 | 20.6% | **3.184** | **0.107** |
| 70 | 43 | 8.8% | 3.863 | 0.075 |
| 80 | 25 | 5.1% | 3.797 | 0.099 |
| 90 | 8 | 1.6% | 4.521 | 0.070 |
| 95 | 6 | 1.2% | 4.182 | 0.095 |

## 3. Per-relation consultation rate (which relations confuse the student)

| relation | consult rate |
|---|---|
| xEffect | 10.5% |
| xReact | 7.1% |
| xIntent | 6.2% |
| xWant / xNeed / xAttr | 5.7% |
| HinderedBy | 5.2% |

---

## What the numbers support

1. **Distillation works.** Every arm improves on the untrained student (5.013 → 3.61–4.05 NLL), on ~32 teacher
   queries and ~96 gradient updates.
2. **The gate is a working budget control.** Consultation rate 1.6% → 20.6% moves NLL 4.52 → 3.18, a
   dose–response over most of the swept range; the lowest point swept, 1.2%, breaks monotonicity at
   4.182 on a single seed. The adaptive percentile threshold does what a fixed τ could not.
3. **Confusion gating did NOT beat random selection on held-out likelihood.** ADCFT 3.783 vs Random 3.614, and
   ADCFT is worse on all three seeds individually (+0.41, +0.08, +0.02). Consistent direction, small margin.
4. **Confusion gating DID give the best ROUGE-L** (0.102 vs 0.082 random, 0.093 static) — +24% relative over the
   random control at identical teacher spend.
5. **Seed variance dominates.** The static arm has σ = 0.634 across three seeds. No NLL difference at this scale
   is statistically meaningful. Any claim of significance would be false.
6. **The gate self-tightens.** At percentile 80 the expected query rate is 20%; the realised rate was 5–7%,
   because the student grows more confident as it trains and fewer examples clear the running threshold.
7. **xEffect is the hardest relation** (2× the consultation rate of HinderedBy) — contradicting the prior
   expectation that HinderedBy, the most abstract relation, would be hardest.

## What the numbers do NOT support — do not write these

- ❌ "ADCFT beats static distillation" — it does not, on the primary metric.
- ❌ "N% fewer teacher queries." The script printed a frontier number, but it is **circular**: it compares an
  ADCFT sweep point against a static mean whose budget was itself set by ADCFT's spend. Discard it.
- ❌ Any claim of statistical significance from 3 seeds at σ = 0.634.
