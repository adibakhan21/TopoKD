# P3 — DeiT/Swin on CIFAR-100 + Gram-matrix alignment
20,000-image train subset · 10,000-image test · 224² · AMP · single seed per configuration

## Teachers / baselines (2 epochs)

| model | params | top-1 |
|---|---|---|
| DeiT-Small (teacher) | 21.7 M | **81.57%** |
| Swin-Tiny (baseline, CE only) | 27.6 M | **81.71%** |

## DeiT-Tiny student (5.5 M, 3 epochs) — loss-weight sweep

`L = CE + α·KD(T=4) + β·GramAlign`

| arm | α | β | top-1 | vs CE-only |
|---|---|---|---|---|
| CE only (no KD) | – | – | 74.67% | — |
| KD | 1.0 | 0 | 71.91% | −2.76 |
| KD | 0.5 | 0 | 73.99% | −0.68 |
| KD + Gram | 1.0 | 25 | 70.27% | −4.40 |
| KD + Gram | 1.0 | 1 | 74.89% | +0.22 |
| **KD + Gram** | **0.5** | **1** | **75.29%** | **+0.62** |

## What this shows

1. **The first result was a tuning artifact.** At α=1, β=25 both KD and Gram badly hurt (−2.8, −4.4 pts).
   The KD term (scaled by T²=16) and an over-weighted Gram term were swamping cross-entropy on a 3-epoch schedule.
   Re-running at sane weights reversed the sign. *One hyperparameter point is not evidence about a method.*
2. **Gram-matrix alignment helps, at both α values** — the cleanest comparison in the table because α is held fixed:
   - at α=1.0: 71.91 → 74.89 = **+2.98 pts**
   - at α=0.5: 73.99 → 75.29 = **+1.30 pts**
3. **Best student:** KD+Gram at α=0.5, β=1 → **75.29%**, i.e. **3.95× fewer parameters than the teacher
   (21.7M → 5.5M) at 92.3% of its top-1** (81.57%).
4. Logit KD **alone** never beat plain fine-tuning at this budget (−0.68 at best). The gain comes from the
   *geometric* term, not the logit term.

## Caveats — state these, don't hide them

- **Single seed per configuration.** No error bars. A +0.62 pt gap is within typical seed noise for CIFAR-100
  fine-tuning; the **+1.3 / +3.0 pt Gram effect** is the more defensible number.
- **α and β were selected on the test set** (no separate validation split). That makes the +0.62 "best vs CE-only"
  optimistically biased. The fixed-α Gram comparisons are cleaner but were still chosen post-hoc.
- 3 epochs on a 20k subset is not a benchmark result — it is a controlled comparison at a fixed small budget.
- Only the **Gram-matrix** half of the geometry proposal is implemented. **Procrustes and Hessian/2nd-order
  alignment are not.** Do not claim them.
