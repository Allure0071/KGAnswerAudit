# V2.3 replication plan

Freeze the ca135fb V2.2 policy and use seed 230431 to sample 250 two-hop and
250 three-hop eligible fresh entities, excluding all earlier panels. Compare
dynamic vs fixed 100 with identical ordered paths on original EM (primary),
F1 and reads, paired by masked query (2,000 bootstrap draws, seed 13).
Also report five 10% masks (610-614) with original paths. No tuning.
On final22, describe realized cost shifts and score available nonempty
outputs with at most 30 reads at 0/5/10/20% deletion. These are exploratory.

## Reproduce after V2.2

Use the study and GPU environments documented in [the protocol](../reproduction/v2/README.md).
Keep local panels and original Gemma main caches for tune22 and final22.
Run the encoder and collector separately to free GPU memory. The collector
expects the original local Ollama endpoint and model digest. It caches all
eligible choices for offline replay. Only routed decisions affect scores.

```bash
python -c "from v2.holdout import make; make('audit23')"
python -m v2.collect_audit
python -m v2.audit dev final22 audit23
python -m v2.audit_release
```

## Results

| Original graph | Dynamic EM | Fixed 100 EM | Dynamic F1 | Fixed F1 | Mean reads, dynamic / fixed |
|---|---:|---:|---:|---:|---:|
| [1,000 entities](../reproduction/v2/audit_final22.json) | 92.10% | 89.30% | 93.47% | 93.96% | 21.15 / 21.23 |
| [500 new entities](../reproduction/v2/audit_replication.json) | 92.00% | 90.20% | 92.98% | 93.16% | 19.82 / 19.50 |

Means list dynamic then fixed 100. Each vector contains EM, F1 and reads.
Shifts group by fewer, equal and more reads. On final22, 23 early stops lost
5 exact hits while 35 longer searches gained 33. Costs changed by -1,365
and +1,283 reads. The paired 95% F1 interval was -0.97 to -0.08 percentage
points, an exploratory comparison. The replication EM interval was +0.40 to
+3.37 points. Neither reads interval excluded zero. At 10% deletion the EM
gaps were -0.04 and -0.08 points. Intervals condition on the five masks.
Starting entities are disjoint. Templates and intermediate facts may overlap.

[Development curves](../reproduction/v2/audit_dev.json) reuse the V2.2 gate.
Risk is evaluated on nonempty outputs with at most 30 total reads. A miss
means any reference answer was absent. A curve row contains count, mean
score and observed miss rate for a nonempty equal-width bin (10 bins).
AP is average precision. At 10% deletion on final22, 3,805 of 5,000 outputs
received scores (AUROC 0.735, AP 0.666, Brier 0.200, ECE 0.076). The same
questions repeat across masks. Coverage and calibration vary with deletion.
