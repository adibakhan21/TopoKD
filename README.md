# TopoKD — dynamic and geometry-aware knowledge distillation

Undergraduate project (Jun 2025 – May 2026), MIPS Lab, Dept. of Electrical Engineering, IIT Kanpur.
Mentor: Prof. Rajesh M. Hegde.

Symbolic Knowledge Distillation (West et al., NAACL'22) is a one-way pipeline: a teacher writes a
corpus once, and the student then studies that fixed corpus with no way to ask about the examples it
is least confident on. This repository contains four experiments that test two changes to that setup
and then measure what the resulting students cost to run.

1. **ADCFT** — make teacher consultation *online and conditional*. The student self-scores token-level
   NLL and queries the teacher only when it clears a running percentile gate.
2. **Geometry-aware distillation** — match representational *structure* (Gram matrices) rather than
   activation values, on the argument that value-matching transfers badly across a ViT's width mismatch.

## Results

| | setup | headline | notebook | write-up |
|---|---|---|---|---|
| **P1** | GPT-2 124M ← FLAN-T5-Large 780M, 700 ATOMIC pairs × 7 relations, 3 seeds | ADCFT **0.102 ROUGE-L** vs 0.082 rate-matched random vs 0.093 static, at matched teacher budget and gradient steps. Held-out NLL ordering is the reverse and is inside seed variance. | [P1](notebooks/P1_ADCFT_ablation.ipynb) | [P1_RESULTS.md](results/P1_RESULTS.md) |
| **P2** | INT8 dynamic quantization of the 124M student, CPU | **2.05× smaller, 1.20× faster, 87.8% ROUGE-L retained**; quantizing the weight-tied `lm_head` inflates the checkpoint 39 MB and costs 145% NLL | [P2](notebooks/P2_int8_quantization.ipynb)\* | [P2_RESULTS.md](results/P2_RESULTS.md) |
| **P3** | DeiT-Tiny 5.5M ← DeiT-Small 21.7M, CIFAR-100 | Gram alignment **+2.98 pp** top-1 over logit-KD at matched loss weight; best student 75.29% = **92.3%** of the teacher at **3.95×** fewer parameters | [P3](notebooks/P3_cifar100_gram_alignment.ipynb)\* | [P3_RESULTS.md](results/P3_RESULTS.md) |
| **P4** | CLIP ViT-B/32 151M → half-depth student 90M, CIFAR-100 zero-shot | Cross-modal Gram **did not transfer**: +0.13 pp over logit-KD, and both lose ~11 pp to plain feature-space MSE | [P4](notebooks/P4_vlm_crossmodal_gram.ipynb) | [p4_summary.json](results/p4_summary.json) |

\* P2 and P3's original Kaggle notebooks were lost. These two are reconstructions from the recorded configuration and logged numbers in `results/`, not the executions that produced them — see the provenance note at the top of each notebook.

## What the experiments actually establish

- Conditional consultation is a working **budget control**. Moving the gate from a 1.6% to a 20.6%
  consultation rate moves held-out NLL from 4.52 to 3.18 — a dose–response over most of the swept
  range, though the lowest point swept (1.2%) breaks monotonicity at 4.182 on a single seed. A fixed
  threshold could not do this: the usable entropy band is ~1.7 nats wide, so 5% vs 10% query rate is
  a τ difference of 0.04.
- **Confusion gating did not beat random selection on held-out likelihood.** It wins on ROUGE-L at
  identical teacher spend and loses on NLL, and the static arm's seed σ is 0.634. At three seeds
  neither direction is significant. This is reported as-is rather than resolved in the method's favour.
- The CIFAR-100 gain comes from the **geometric** term, not the logit term. Logit KD alone never beat
  plain fine-tuning at this budget.
- The Gram term is **not modality-agnostic**. It helped within a vision tower (P3) and did nothing
  across image↔text (P4), where it operates on an in-batch similarity matrix whose off-diagonals are
  arbitrary negatives.

## Scope and limitations

Read the per-experiment `Limitations` sections before reusing any number. In brief:

- P1 is 3 seeds; the sweep is single-seed and its gate percentile was chosen post-hoc.
- P3 is one seed per configuration, 3 epochs on a 20k-image CIFAR-100 subset, with α and β selected on
  the test set. It is a controlled comparison at a fixed small budget, not a benchmark result.
- P4 is one seed and all three students are far below the teacher; it compares loss terms, not
  compression.

## Proposed next steps

These are specified in the project proposal and are the intended continuation of the work; none of
them are implemented here yet.

- **Richer geometry terms.** The Gram matrix is the first-order case. A Procrustes shape distance
  would make the alignment invariant to rotation of the student's embedding basis, and a
  2nd-order/Hessian term would match local curvature instead of pairwise similarity.
- **A modality-appropriate structural loss for VLMs.** P4 shows the in-batch Gram term does not
  survive the image↔text crossing. The next arm should align structure *within* each tower before
  attempting to match it across them.
- **INT4, and a larger vision benchmark.** INT8 gave 2.05× for 2.7% NLL; INT4 and an ImageNet-scale
  run would test whether the P2 and P3 results hold at a realistic training and inference budget.
- **On-device measurement.** Checkpoint size and CPU throughput are proxies. Jetson / Raspberry Pi
  latency and energy figures are what a compression claim ultimately rests on.

## Layout

```
notebooks/   one notebook per experiment, in the order the cells were run
results/     measured numbers, run logs, and the limitations for each experiment
```

P1 and P4 were run on Kaggle T4s; P4 is a single script cell because the per-cell version kept losing
the kernel between arms, so it checkpoints results after each arm and appends to a log.

## Reference

Peter West et al., *Symbolic Knowledge Distillation: from General Language Models to Commonsense
Models*, NAACL 2022.
