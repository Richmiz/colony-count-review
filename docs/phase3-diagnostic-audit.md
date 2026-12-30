# Phase 3 investigation and proposed next experiment

This is an exploratory analysis of previously scored images. No model was trained. The locked endpoint is unchanged. Run `python scripts/audit_phase3_errors.py` from the repository root with the private results folders present. The script checks artifact lengths and SHA-256 values against the local receipts, then pairs filenames and verifies reference counts. This covers 11 calibration and external artifacts in v2/v3, excluding training checkpoints. The script assumes the unmodified exports and normal Python assertion checks. All four external cohorts have now informed development.

## What changed on the same images?

| Dataset | V3 predictions lower | V2 large errors fixed | New large errors | New undercounts among them | V2 TTA-CV missed | V3 entropy missed |
|---|---:|---:|---:|---:|---:|---:|
| ADBC | 345/369 | 68 | 57 | 56 | 93 | 81 |
| Du | 588/950 | 21 | 150 | 147 | 53 | 154 |
| Yeast | 82/83 | 32 | 3 | 3 | 52 | 24 |

The last columns compare two complete systems. They do not isolate the referral effect. On Du even an oracle reviewing 95 images must leave at least 204 − 95 = 109 large errors, versus 53 observed with V2. No V3 ranking can recover that deficit. At equal budget the V3 counter would need at most 148 errors to tie 53 even with perfect selection. Among Du images with 21–99 reference colonies there were 132 errors, so the regression extends beyond dense images.

## Why the current score misses important cases

| Cohort | Source or external images with 100+ reference count | Large errors there | Caught by entropy | Caught by TTA standard deviation | Absolute error share referred by entropy / standard deviation |
|---|---:|---:|---:|---:|---:|
| AGAR calibration | 72/1654 | 1 | 1 | 1 | 19.5% / 41.6% |
| ADBC | 193/369 | 56 | 0 | 13 | 4.4% / 29.7% |
| Du | 188/950 | 33 | 3 | 26 | 12.2% / 35.1% |
| Yeast | 12/83 | 2 | 0 | 0 | 17.6% / 24.9% |
| Rodrigues | 193/913 | 101 | 0 | 48 | 4.9% / 44.6% |

Absolute error share is the sum of absolute discrepancies in referred images divided by the sum across all images. It is a secondary severity diagnostic. Actual reviewer accuracy is unknown. Reference bands are retrospective only. On Rodrigues 89/91 entropy referrals were in the 0–20 reference band, and 81/91 had predicted counts below 21. The mean signed errors in the low and dense reference bands were +6.74 and −53.81. Reference stratification alone can induce regression-to-mean patterns. The review skew is also visible using predictions.

Entropy caught 56 Rodrigues errors, TTA standard deviation caught 63, and their error sets were disjoint. Together those two lists cost up to twice the budget. This is evidence of complementary information, not evidence a 91-slot fusion wins. The fixed-budget zip_tta_fused ranks ZIP-CV and TTA-CV. The adaptive zip_occ_tta_ucqr uses occupancy entropy and TTA-CV. Neither tests the entropy and absolute standard deviation pair.

Exploratory paired 2,000-resample bootstrap for accepted large-error rate, entropy minus TTA standard deviation, percentage points. Lower favors entropy. Re-rank each replicate, using Du groups and image units elsewhere. ADBC −1.80 [−4.20, +0.90], Du −2.46 [−6.27, +0.98], yeast −1.33 [−6.67, +2.67], Rodrigues +0.85 [−0.61, +2.56]. These are unadjusted intervals with uncertain physical independence. No clear winner.

## Mathematical audit

In scripts/agar_zip_fpn_v3.py, let p be the gate, l the intensity, u=p*l and M=sum(u). On spatially supervised plates the count and spatial terms cancel to M − sum(t log u), ignoring clipping. The data term identifies the product. A true ZIP zero observation has probability 1−p+p exp(−l). That likelihood is absent. The separate focal term targets a 3 by 3 neighborhood around points. A cell beside a center can therefore have a positive gate label and zero count target. This is valid auxiliary supervision but does not establish calibrated Poisson mixture probabilities. The focal loss is averaged across 16,384 cells, while the background term sums predicted mass outside the neighborhoods. Compare gradient magnitudes before blaming either weight. V3 also changed background synthesis and zoom. A single paired run cannot assign causality.

The score S=sum(l H(p))/(M+1) equals sum(u H(p)/p)/(M+1) away from clipping. A cell with u=0.1 contributes 0.139 to the numerator at p=0.5 versus 0.560 at p=0.01. Same predicted count, fourfold change. A confidently missed region can contribute almost nothing. Replicating identical cells does not automatically shrink S, so blaming the denominator alone would be wrong. ZIP-CV retains only excess variation, excluding the Poisson mean term and spatial covariances. TTA-CV also scales by count. Raw TTA spread retains absolute scale, but may simply prioritize high counts. Compare to predicted count alone.

U-CQR changes a cutoff on an existing ranking. For m independent continuous exchangeable scores, k=ceil(0.9(m+1)), expected exceedance is (m+1−k)/(m+1). This gives 6.25%, 9.68% and 9.80% at 15, 30 and 50. Ties with >=, variable group sizes and shift can invalidate this calculation. Du draws entire groups until reaching the requested minimum. Its 50-image setting produced 12.59% mean review and 1.67–31.44% across the 5th–95th percentiles. Use top-k for fixed batches. Evaluate future-batch workload variability separately for streaming thresholds.

## Proposed next method and falsification tests

1. Separate counter and referral. Preserve V2 and V3. Cross the V2/V3 counting head and objective package with the V2/V3 augmentation package on identical source splits and matched seeds. Within the V3 package ablate background penalty and gate supervision individually. Track bias, large errors, count-band performance and gradient norms. Check annotation conventions, resize geometry and count limits before inferring visual causes. Treat the error direction as observed and its mechanism as unresolved.
2. Learn two directional error probabilities from predictions generated out of fold on source groups. For prediction c and true count y, overcount means y <= min(c−5,c/1.2), undercount means y >= max(c+5,c/0.8). These follow exactly from the frozen endpoint. Fit a regularized three-class model for overcount, acceptable and undercount. Rank by the sum of the two error probabilities. For equal review cost and perfect correction this maximizes expected caught errors if the probabilities are correct, by exchanging any selected lower risk for a higher one. No independence between plates is required for this expectation. Log the direction for diagnosis. Do not use reference counts at inference.
3. Compare nested inputs on the same counter. Start with predicted count alone, then entropy alone, raw TTA spread alone, simple rank averaging, then count plus both signals and their count interactions. Include a direct binary risk model to test whether separating directions helps. If using six views, report six-view cost. Compare against exposure, diffuse fraction and existing TTA rules. Test a single-view variant separately. Never choose the best counter by looking up the dataset name.
4. Only 14 source calibration errors exist, with one dense error. Do not fit a flexible classifier to these. First count out-of-fold events by capture group and direction. If inadequate, use a simple prespecified score and collect independent development evidence. Keep calibration separate from fitting. Study held-out acquisition groups and compare scores within predicted-count bands. Check if a score improves on count alone. Evaluate source-only training separately from any labeled adaptation.
5. Lock one candidate and comparator before fresh confirmation. Primary endpoint stays accepted large-error rate at floor(0.1 n) reviews. Also report missed errors, absolute error burden, subgroup misses, compute and variability across seeds. Compare both the same-counter ranking and the full pipeline against V2. Retain the existing advancement rule for continuity. Prespecify tolerable counter degradation and uncertainty criteria before new results. No new method is confirmed on these reused data.

## Literature behind the hypotheses

- [SNDM, Scientific Reports](https://www.nature.com/articles/s41598-022-14879-3) used bootstrap and MC dropout to investigate colony-count errors across count ranges. Include them as uncertainty baselines.
- [ZIP crowd counting](https://arxiv.org/abs/2506.19955) is prior art for gated counting. Distinguish our composite objective from a fitted mixture.
- [Charoenphakdee et al., CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Charoenphakdee_On_Focal_Loss_for_Class-Posterior_Probability_Estimation_A_Theoretical_Perspective_CVPR_2021_paper.pdf) show focal loss is not strictly proper. This motivates checking calibration. Their theory does not quantify our particular weighted multitask loss.
- [ConfidNet, NeurIPS](https://proceedings.neurips.cc/paper/8556-addressing-failure-prediction-by-learning-model-confidence.pdf) motivates learning failure prediction separately. Our directional regression endpoint is an adaptation.
- [Spatial divide and conquer, ICCV](https://arxiv.org/abs/1908.06473) motivates a scale diagnostic for high counts. Compare full-image and partitioned estimates before attributing errors to resolution.
- [Regression with reject option, NeurIPS](https://arxiv.org/abs/2006.16597) separates the ranking problem from the rejection budget. Our binary loss differs from squared error.
- [Distribution-free inference with hierarchical data](https://arxiv.org/abs/2306.06342) explains why group structure matters. It does not validate the current threshold guarantee.

## Exploratory fixed-budget check after diagnosis

On the same saved predictions I averaged within-batch midranks of entropy and raw TTA standard deviation, using equal weights, ascending filename for final ties and the original review slots. No weights were fitted. This is a post hoc six-view baseline.

| Dataset | Entropy hits | Standard deviation hits | Rank average hits | Dense hits by average | Missed by average |
|---|---:|---:|---:|---:|---:|
| AGAR calibration | 6 | 8 | 9 | 1 | 5 |
| ADBC | 19 | 13 | 24 | 19 | 76 |
| Du | 50 | 29 | 54 | 24 | 150 |
| Yeast | 7 | 6 | 7 | 0 | 24 |
| Rodrigues | 56 | 63 | 79 | 20 | 245 |

This exploratory result improves total hits on Rodrigues while sacrificing dense hits versus standard deviation alone. The bootstrap intervals above concern only the two individual scores. No confirmatory inference is claimed for this fusion. Treat this simple baseline as a hurdle for learning a more complicated rule.
