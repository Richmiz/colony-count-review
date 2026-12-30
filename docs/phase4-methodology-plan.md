# Phase 4 | Directional failure prediction for automated colony counts

**Design 0.4.0-draft.1. Unlocked.** This proposes a method and a falsifiable test. It does not register a completed experiment. No new training or confirmation data have been used. [Settings](../configs/phase4-design.json) · [Scoring reference](../scripts/phase4_risk.py) · [Diagnostic audit](phase3-diagnostic-audit.md)

## 1. Decision and evidence

Can a single image pass estimate the risk of a serious overcount or undercount accurately enough to leave fewer serious errors among unreviewed images than tolerance-adjusted entropy, when both methods review the same 10% of a new laboratory's images? Separately, can the counter itself reduce the number of serious errors before review?

The first comparison fixes the V3 seed-0 count. A second experiment changes the counter. A stronger ranking cannot rescue every counter. On Du, even perfect allocation of 95 reviews leaves at least 109 of V3's 204 errors. V2 with TTA-CV left 53. For any batch the best possible missed-error count is max(0, E−k), where E is the number of serious errors and k is the number of slots.

The four previous external datasets are now development evidence. All scores below use stored V3 predictions and the previous filename tie rule. Run `python scripts/phase4_readback.py` with the local results and the companion audit script. The second number in each pair counts serious errors caught on plates with at least 100 reference colonies.

| Dataset | Slots | Original entropy | Tolerance entropy | Six-view absolute spread |
|---|---:|---:|---:|---:|
| ADBC | 36 | 19 / 0 | 22 / 6 | 13 / 13 |
| Du | 95 | 50 / 3 | 60 / 18 | 29 / 26 |
| Yeast | 8 | 7 / 0 | 7 / 0 | 6 / 0 |
| Rodrigues | 91 | 56 / 0 | 82 / 7 | 63 / 48 |

The correction is an exploratory benchmark. It still misses 161 of 192 dense errors. Absolute spread finds 87 dense errors but costs six views. Show both total and dense performance. Do not pool datasets for inference.

## 2. What the method estimates

For a fixed unrounded count c and integer reference y define T(y)=max(5,0.20y). Count equality at the error boundary. The exact two tails are

- Overcount when y ≤ floor(min(c−5, c/1.2)).
- Undercount when y ≥ ceil(max(c+5, c/0.8)).

Use the original predicate |c−y| ≥ T(y) in code to preserve the historical floating-point convention. The two events are disjoint. Their estimated probabilities sum to R, the score used for referral. Keep the individual components for diagnostics. With equal cost and perfect review, choosing the k largest true probabilities maximizes the expected number of serious errors referred by a simple pairwise exchange. This does not imply the estimates are correct. No human error correction was measured.

**Strong baseline.** With cell gate p and intensity λ, compute U=Σ λ H(p) and S=U/T(c), using the original clipping and zero-total convention. Recover S from stored entropy by multiplying by (c+1)/T(c). This is a score. Substituting c for the unknown y does not give a tail probability.

**Proposed contribution.** Learn a distribution of signed errors for the entire image, in units of tolerance. Use that distribution to estimate the exact two tails. This avoids assuming independence of adjacent cells, treating occupancy logits as calibrated probabilities or learning solely from the 14 errors in AGAR calibration. It also separates genuine direction information from the value of a simple rescaling. Novelty remains an open question.

### Reproducible reference estimator

1. Preserve the frozen AGAR train / selection / calibration roles (10,180 / 1,640 / 1,654). Split training into five folds by connected group. Sort groups by decreasing size with SHA-256 of group ID for ties, assign to the smallest fold with lowest-index tie break. Verify no image, duplicate component, mosaic donor or group crosses a fit/held-out boundary. Train V3 clones on four folds with matching preprocessing and original selection criterion on the fixed selection set. Generate one original-view prediction per held-out training image. Exclude held-out rows from training statistics, early stopping and feature references. Save fold manifests and hashes.
2. Extract four features from the original image. Use log(1+c), log(1+S), V3 diffuse fraction and log(1+d). For d, spatially average the final backbone feature map, L2 normalize, and compute mean cosine distance to the 10 closest images from distinct fit groups. Within each group take the minimum distance. Use unaugmented fit images, the same checkpoint and deterministic preprocessing. For the final model use the full training reference library. Check for degenerate vectors, fewer than 10 groups or nonfinite scores and fail closed. This distance is an input, with no assumed conversion into variance. No target filenames, dataset IDs, labels or target fitting.
3. Store residual r=(y−c)/T(c) for each held-out image. Standardize features using the bank's mean and population SD, dropping constants. Find 256 closest rows by squared Euclidean distance, breaking ties by opaque ID. Define weights wᵢ=(1[i is a neighbor]+32/N)/(256+32). These are proposed smoothing defaults. The last term shrinks predictions towards the population distribution. A large bank cannot manufacture evidence for absent failures.
4. At query count c project each residual back to an integer count yᵢ*=max(0,floor(c+T(c)rᵢ+0.5)). Sum weights on each of the two exact events to get the overcount and undercount risks. Rank by their sum. Use a deterministic opaque ID derived before scoring for ties. This is a conditional empirical distribution with an explicit transfer assumption. The final and fold models can have different error distributions. Check that assumption on calibration and report failures.
5. Test the simpler explanation. Compare against weighted local frequencies of the binary event using the same bank, weights and features. Merely splitting an event into two labels and recombining them with the same weights gives exactly the same score. The hypothesis here is that transferring signed residuals across counts before applying the exact boundaries adds information. If direct frequencies perform as well, drop the more complex interpretation.

### Source feasibility before any confirmation

Audit event counts by direction, group and predicted-count band (<21, 21–<100, ≥100), support distances, and the fraction of errors contributed by the largest group. A missing direction or no dense errors in the bank blocks an affirmative claim for that component. Report 128 and 512 neighbors only as sensitivity analyses. Use untouched-by-fitting AGAR calibration to report signed bias, Brier and log scores, reliability plots with counts, tail-specific recall and source versus fold shifts. Use a 1e−12 floor only in log-score reporting. With few events, avoid fitting another calibration layer or claiming reliable tail probabilities. Compare with a constant training prevalence forecast. Flag queries beyond the source calibration 99th percentile of distance for analysis, without overriding the review budget. Do not automatically inflate uncertainty for unfamiliar images.

## 3. Parallel scientific question about the counter

Keep the original V2 and V3 records. Before spending GPU time, compare split and training identities, epochs, selection rules, transforms and seeds. Match backbone, resolution, optimization budget, training data, initialization policy and selection across arms. Preserve every attempted fit. Limit the pilot to six additional seed-0 fits.

| New fit | Controlled contrast |
|---|---|
| 1 | V2 objective with V3 augmentation |
| 2 | V3 objective with V2 augmentation |
| 3 | V3 with background coefficient zero |
| 4 | V3 with focal coefficient zero |
| 5 | Exact block ZIP with V3 augmentation |
| 6 | Exact block ZINB with the same block definition, conditional on dispersion support |

Together with the historical arms, fits 1–2 estimate the objective-package and augmentation-package effects and interaction, subject to remaining differences. With incompatible histories, prioritize matched reruns within the cap and defer fits 5–6. Log count, spatial, gate and background losses and separate gradient norms. Never infer cause from a single seed. Analyze directional errors, agreement by predicted and reference bands, image scale, annotation conventions and spatial alignment. A true dense group is an evaluation stratum only.

For fits 5–6 use disjoint 8×8 blocks on the 128×128 output grid. Sum annotated centers per block. Use separate block outputs for gate p, component mean λ and, in fit 6, a shared positive dispersion r. For component PMF f, minimize −log[(1−p)+p f(0)] at zero and −log p−log f(y) otherwise, using log-sum-exp. Use Poisson then negative binomial with variance λ+λ²/r. Sum block means pλ for the plate estimate. For count-only images use the same auxiliary total-count Poisson criterion in both arms and label this mixed supervision explicitly. No fabricated background targets. Verify target sums and numerical stability. A block likelihood does not establish an exact joint image likelihood.

Inspect fit 5 on selection data for excess positive-count variation against its conditional positive-count distribution using a group-resampled interval for mean squared residual minus predicted conditional variance. Run fit 6 only if the lower 95% bound exceeds zero and multiple independent groups contain blocks with count ≥2. Check parameter stability and selection log score. Do not assume unbiasedness. Defer backbone changes, spatial transport and new mosaic regimes until the original confounds are separated.

**Counter decision.** Prioritize a candidate with fewer selection large errors than both originals, breaking ties by MAE then fit order. Require selection MAE no worse than V2 and V3 and no increase in dense misses before advancing. If none qualify, retain the originals and report the tradeoff. Replicate only the selected pilot with seeds 1 and 2, reporting every seed. This checks stability, without establishing paired multiseed superiority. Compare counts on reused external datasets only after source selection. Flag any Du regression relative to V2 or yeast regression relative to V3. Never switch by target identity. A new counter requires its own residual bank and a separately budgeted protocol before claiming integrated performance. No such retraining is included here.

## 4. Comparators and inference

**One primary contrast.** On a fresh cohort compare directional risk versus tolerance entropy on identical V3 counts at k=floor(n/10). Primary outcome is large errors among accepted images divided by n−k. Report comparator minus candidate in percentage points so positive favors the candidate. Also show counts caught, total misses and review precision. Use reference ≥100 for dense recall, reference 0–20 for low-count recall and the remaining 21–99 stratum. Compare severe undercounts and overcounts separately. Report sum of absolute errors among accepted images, AUROC, AURC, 5–30% curves, batch latency, memory and feature retrieval time. Single forward pass does not mean free retrieval.

**Controls.** Include no review, seeded random, image exposure, predicted count, diffuse fraction, original entropy, distance alone, signed residuals without distance, count-only residuals, direct binary frequencies, and a regularized binary logistic model with the same standardized inputs. Compare raw TTA standard deviation, TTA-CV, tolerance-scaled TTA and the earlier equal-rank fusion separately as six-view references. Quantify changes within predicted bands. For full systems retain V2 + TTA-CV and V3 + tolerance entropy. Ensemble and MC dropout require compatible independent fits and a separate explicit compute allocation. No state-of-the-art claim without those comparisons.

**Evidence rule.** Resample paired independent groups 5,000 times with replacement, rerank inside each replicate and recompute k. Use percentile 95% intervals. Preserve ties deterministically. For multiple sites report each separately. Require a positive lower bound on the primary difference and either ≥2 percentage points improvement or ≥20% relative recall gain over tolerance entropy. Relative gain is undefined with zero comparator recall. Require no loss of observed dense recall and no increase in accepted absolute error burden for a broad improvement claim. These last two are descriptive guardrails, not formal noninferiority tests. With no dense errors report that question unresolved. Compare against exposure for historical continuity. Report all other comparisons as exploratory. Reject added complexity if the primary test fails. No relabeling an exploratory winner as primary.

**External evaluation policy (aligned):** The study maintains the four zero-training-exposure external cohorts (**ADBC** `369`, **Du** `950`, **`petite_yeast`** `83`, **Rodrigues** `913`; `2,315` plates total) with strict AGAR-only training and full disclosure of prior Phase 1–3 evaluation history. Stage 4B/4C controlled counter ablations (Fits 1–6 on matched seed `20261227`) run **first** to resolve the V2/V3 Du-vs-yeast tradeoff before investing 5 folds of GPU compute in Stage 4D/4E out-of-fold directional risk estimation. Any future prospective laboratory cohort (Stage 4G) remains an optional follow-up rather than a blocker.

**Fresh evidence (optional Stage 4G).** If an additional laboratory cohort is later acquired, document data rights, count conventions, inclusion rules, label-free IDs, overlap checks, independent units and grouping, sample-size justification and distribution of batches before opening outcomes. Freeze manifest, preprocessing, checkpoint, bank, feature reference, weights, tie rule, code commit and protocol hashes, and score once.

## 5. Workload transfer and recovery

Keep fixed-batch ranking separate from prospective thresholds. For an unseen stream, repeat 500 seeded group-disjoint splits at 15, 30 and 50 calibration groups where feasible. Compare the frozen source cutoff, target empirical 90th percentile with equal plate weights and with equal total weight per group. Define each cutoff as the first sorted score reaching 90% cumulative weight. Refer strictly above it and randomize ties with a fixed seed to hit 10% calibration mass in expectation. Report both plate- and group-weighted workload, median, 5th–95th percentiles, exceedance above 15%, recall and accepted error. These are empirical workload estimates. Unlabeled data cannot establish accepted-error control. A separate labeled study would need an explicit error guarantee and assumptions.

No computation starts from this design alone. Maximum additional fits are 6 pilot, 5 out-of-fold and 2 replication, each ≤15 epochs, with no replacement budget. Keep the single Colab runner. Before any run verify private Drive identity, quota including immutable per-epoch copies, and write/read hashes. Pin data and group manifests, dependencies, configuration, code and seeds. After every epoch upload full recovery state including model, optimizer, scheduler, scaler, RNG and sampler state, selected weights, history and provenance. Read back sizes and hashes and publish an immutable receipt before the next epoch. Stop on failure with runtime intact. Persist fold predictions, embeddings, reference IDs, residual bank, uncertainty outputs, timing logs, final predictions and bootstrap reports with the same verification. Resume only from matching verified boundaries with no extra epochs. Partial epochs can repeat. Never shut down on a stale receipt. No changes to earlier notebooks, outcomes or protocols.

## 6. Scientific basis and limits

- [Selective regression](https://arxiv.org/abs/2006.16597) motivates separating referral ranking from workload.
- [ConfidNet](https://proceedings.neurips.cc/paper/8556-addressing-failure-prediction-by-learning-model-confidence.pdf) motivates direct failure prediction. It is a classification precedent.
- [DDU](https://openaccess.thecvf.com/content/CVPR2023/papers/Mukhoti_Deep_Deterministic_Uncertainty_A_New_Simple_Baseline_CVPR_2023_paper.pdf) motivates a feature-space comparison. The proposed distance is a simpler diagnostic.
- [ZIP crowd counting](https://arxiv.org/abs/2506.19955) motivates mixture likelihoods. The ZINB arm remains a hypothesis.
- [Hierarchical inference](https://arxiv.org/abs/2306.06342) motivates independent group handling.
- [Colony density-map uncertainty](https://www.nature.com/articles/s41598-022-14879-3) provides a direct domain precedent.

The main methodological question is whether tolerance-scaled signed errors carry transferable directional information beyond entropy and directly modeled failure frequency. The report must retain null findings. Neither novelty nor better performance has been established.
