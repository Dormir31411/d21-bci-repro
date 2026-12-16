# Cross-session and cross-subject motor-imagery decoding on BCI Competition IV 2a: a reproducible comparison of CSP, Riemannian MDM and tangent-space classifiers

> English version · 2026-12-16 · every number is recomputed from the CSV files under `results/` · DOI: [10.5281/zenodo.25278845](https://doi.org/10.5281/zenodo.25278845) (concept DOI, resolves to the latest archived version)
>
> Cite as: Jing, Zhixuan (2026). D21 BCI Competition IV 2a reproduction: CSP+LDA, Riemannian MDM and tangent space baselines (Version v1.3) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25278845

## 0 What this report is

This is the full technical write-up: pipeline, protocols, numbers and error analysis, written so that the work can be reproduced and taken over by someone else. It is the English counterpart of `report_zh.md`; the limitation sentences in section 6 are the same statements, not a second set.

Three properties are prioritised throughout: the method is described in enough detail to be re-run, every number can be traced to a result file, and no conclusion goes beyond what the data support.

## Key judgements

- The protocol decides the ranking: tangent space has the highest cross-session mean, but only 7/9 subjects are positive and p is about 0.18; under LOSO the order reverses, and the cause of that mean difference is undetermined.
- A single subject does not generalise: the gap ordering of subject 1 is the reverse of the 9-subject average.
- Errors concentrate: feet and tongue are the most mutually confused pair, 0.732 within subject and 0.556 across subjects.
- V2 recentering: under a separately flagged adaptive protocol the LOSO main condition moves from 0.3850 to 0.5278, with 9/9 point estimates higher; V2b uses only the target subject's calibration block and reaches 0.4633 (7/9 higher, p = 0.0156), 0.0644 below V2; neither is given a mechanistic interpretation.
- No claim of a new method, of state-of-the-art performance, or of any method being generally better: the evidence is insufficient.

## Abstract

This is a reproducibility report. On the public dataset BCI Competition IV 2a (BNCI2014-001), a single unified pipeline is used to run three classic motor-imagery baselines end to end — CSP + LDA, Riemannian MDM, and tangent space + logistic regression — and to report four-class accuracy under two protocols: cross-session and leave-one-subject-out (LOSO). Across 9 subjects the cross-session means are 0.595 / 0.574 / 0.670, the within-1test 5-fold cross-validation reference values are 0.692 / 0.627 / 0.744, and LOSO drops to 0.418 / — / 0.385. Tangent space has the highest cross-session mean, but relative to CSP it is positive in only 7/9 subjects with a two-sided sign test at p of about 0.18, which is not significant; under LOSO the two reverse order, and the cause of that mean difference has not been determined. Error analysis shows that the most prominent confusion in CSP four-class decoding is between feet and tongue: the binary accuracy is 0.732 ± 0.107 across sessions within the same subject and 0.556 ± 0.148 across subjects. In this sample the LOSO mean is below same-subject cross-session, but the separate losses of 'subject swap' and 'record swap' still cannot be ranked, and the statement that 'individual differences are the main bottleneck' lacks direct evidence. As a separately flagged v2 extension, Riemannian-mean recentering using unlabelled covariances per subject and session moves the LOSO main condition from the unaligned 0.3850 to 0.5278, 0.1427 higher, with 9/9 subject point estimates improved; because the target-session covariances take part in the transform before prediction, this is an adaptive / transductive evaluation and no mechanism is attributed. As a control closer to a real calibration workflow, v2b estimates the reference mean only from the 288 unlabelled trials of the target subject's `0train`, reaching 0.4633 (7/9 improved, p = 0.0156), 0.0783 above the unaligned baseline and 0.0644 below v2. A cross-dataset check on Wang2025 (15 subjects) found the same direction for all three method pairs, with the pre-registered main comparison at +0.0018 and p = 0.9512, so no difference was observed. Scripts and result files are in the repository; the run log is in `HANDOFF.md`.

## 1 Introduction

Motor imagery (MI) is one of the most common active paradigms in brain-computer interfaces. A subject imagines moving the left hand, right hand, feet or tongue, which produces event-related desynchronisation (ERD) in the mu (8–13 Hz) and beta (13–30 Hz) rhythms of sensorimotor cortex; the decoder's job is to separate these four intentions from multichannel EEG. BCI Competition IV dataset 2a is the standard benchmark for this task: 9 subjects, two sessions each, 288 trials per session, four balanced classes.

Three baselines recur in the literature around this dataset: CSP + LDA, Riemannian MDM, and tangent space + logistic regression. All three characterise a trial by its covariance structure and differ in how covariances are compared: CSP uses supervised spatial filtering to maximise a two-class variance ratio, MDM compares distances directly on the Riemannian manifold, and tangent space maps covariances to the tangent space at a reference point and then applies a linear classifier. Public benchmarks such as MOABB report within-session 5-fold results of roughly CSP 0.660, MDM 0.616 and tangent space 0.720.

The problem is that these public numbers are almost all within-session cross-validation. In real use, calibration data and usage data usually come from different sessions and often from different people; cross-session and cross-subject numbers are much rarer in the literature, and splits, component-count selection and reference-point estimation all differ, so horizontal comparison is unreliable. Moreover, claims that one method is stronger are usually built on within-session protocols, and there is little controlled evidence on the same pipeline showing whether such a claim survives a change of protocol.

This report does three things:

1. It reports cross-session results for the three baselines on one pipeline (9 subjects, one fixed split, the test set takes part in no selection).
2. It reports LOSO results on the same pipeline, under both test conditions: 'subject swap + record swap' and 'subject swap only'.
3. It performs error analysis, localising errors to specific class pairs and subjects, and states which interpretations the current data support and which they do not.

## 2 Data and preprocessing

The data are BNCI2014-001 (BCI Competition IV 2a): 9 subjects, two sessions each, 72 trials per class per session (left hand, right hand, feet, tongue), 288 trials per session; the recordings contain 22 EEG channels and 3 EOG channels at 250 Hz.

Preprocessing does four things and nothing else: keep only the 22 EEG channels; apply a zero-phase 8–30 Hz bandpass (covering mu and beta); cut 0–4 s from the cue; no artefact rejection and no re-referencing. The 3 EOG channels are dropped because they reflect ocular artefacts rather than cortical activity; the STI trigger channel is dropped because it is used only to segment trials. A 4 s trial at 250 Hz corresponds to 1001 samples (1000 intervals, both endpoints included).

Table 1 gives the structure of a single session.

**Table 1 Structure of a single session**

| Item | Value |
|---|---|
| Runs | 6 |
| Duration per run | 387 s |
| Annotations per run | 48 |
| Trials per session | 288 (72 per class) |
| EEG channels | 22 |
| Sampling rate | 250 Hz |
| Samples per trial | 1001 (0–4 s) |

## 3 Methods

### 3.1 CSP + LDA

CSP learns a set of spatial filters that maximise the variance ratio between two classes. For each trial, the 22-channel 4-second epoch is projected onto these filters, the log-variance of each component is taken as a feature, and a linear discriminant analysis (LDA) classifier is applied. The number of components k is not fixed in advance: it is chosen inside the training set by 5-fold cross-validation from {2, 4, 6, 8}; after selection the model is refitted on the whole training set and the test set is predicted exactly once. Cross-session numbers therefore contain no selection that involves the test set.

### 3.2 Riemannian MDM

Each trial first gets a 22×22 spatial covariance matrix, estimated with Ledoit–Wolf shrinkage (lwf) for stability. For each class, the covariance matrices of all training trials are averaged on the Riemannian manifold to give four class centres; at prediction time the Riemannian distance from the test trial to the four centres is computed and the nearest class is assigned. MDM has no extra hyper-parameter to choose (the class centres are estimated directly from training covariances), so what it tests is whether the Riemannian distance itself carries class information.

### 3.3 Tangent space + logistic regression

Covariance estimation is identical to 3.2 (lwf). The Riemannian mean of all training covariances is used as the reference point; each matrix is projected into the tangent space at that point, giving a 253-dimensional vector (22×23/2 independent elements), which is classified by logistic regression (max_iter=2000, seed=42). The reference point is estimated from training data only; test trials are projected but do not contribute to the mean.

### 3.4 Evaluation protocols

Four protocols are fixed. The within-1test 5-fold CV uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; cross-session, LOSO and W5 use their own fixed session, subject and subsampling splits and do not share these folds.

**(1) Cross-session.** Fit on session 0 (0train, 288 trials), predict session 1 (1test, 288 trials). This is out-of-sample, single-shot prediction with no selection from the test set.

**(2) Within-1test 5-fold cross-validation reference.** Five folds inside 1test only: fit on four folds, predict the held-out fold, report the mean. It measures what is reachable when training and test are drawn from the same distribution. It is not called an 'upper bound': it is affected by the per-fold training size (about 230 trials) and by trial correlation, and is only a reference value.

**(3) Cross-session gap.** For each subject, gap = within-1test 5-fold CV mean − cross-session accuracy, then averaged over the 9 subjects. It describes the difference between two evaluation protocols and is not decomposed into a 'session effect' and a 'training-condition difference'. As a supplement, W5 subsamples 0train by class to 230 trials (close to the 5-fold average training size of 230.4, repeated 10 times) and recomputes the gap; the two gaps are reported side by side.

**(4) Leave-one-subject-out (LOSO).** Fold k trains only on the other 8 subjects' 0train (2304 trials in total) and tests subject k twice: 1test is 'subject swap + record swap', 0train is 'subject swap only' (record type matches training). CSP is fixed at 8 components here and tangent space uses the same reference-estimation procedure, with no per-fold tuning, so that the two columns stay comparable.

**(5) V2 Riemannian-mean recentering.** The LOSO tangent-space + LR model, training size and hyper-parameters are kept. For each subject and each session, a Riemannian mean `R` is estimated from unlabelled covariances and used to recenter as `R^(-1/2) C R^(-1/2)`; no rotation, no extra scaling and no target labels are added. Training subjects use only their own `0train`; the held-out subject uses the full covariances of the target session. Because target covariances take part in the transform before prediction, this condition is an adaptive / transductive evaluation and is not described as the same deployment scenario as the original LOSO. The main comparison is fixed on `1test` and the main test is an exhaustive two-sided sign-flip permutation over the 9 paired subject differences (512 sign combinations); `0train` is secondary and descriptive only. The full pre-registration is in `V2_PROTOCOL.md`.

## 4 Results

### 4.1 Physiological plausibility of the data

Before any decoding number is reported, check that preprocessing did not wash the signal away. Figure 1 shows the ERP (4–30 Hz) and the Welch power spectrum (1–40 Hz) after pooling the two sessions.

Left- and right-hand imagery show mirrored mu power differences at C3 and C4: at C3, left hand 1.79 µV²/Hz and right hand 1.56 (13% lower); at C4, left hand 1.89 and right hand 1.97 (4% higher). The direction is consistent with contralateral ERD. The mu peak frequency is 8.8 Hz for the hands and 11.7 Hz for feet and tongue. These are properties of the preprocessed data, and they indicate that the 8–30 Hz bandpass did not erase the main motor-imagery components; only then do the decoding numbers below have an interpretable basis.

![Figure 1: ERP (4-30 Hz) pooled over the two sessions](figs/w1_erp.png)

![Figure 1: Welch power spectrum (1-40 Hz)](figs/w1_psd.png)

### 4.2 Cross-session: the three baselines

Table 2 gives means and standard deviations over the 9 subjects. Under the cross-session condition tangent space is highest (0.670), CSP next (0.595) and MDM lowest (0.574).

**Table 2 Cross-session and within-1test 5-fold CV reference values (9 subjects, mean ± SD)**

| Method | Cross-session | Within-1test 5-fold CV reference | gap | Relative gap |
|---|---|---|---|---|
| CSP + LDA | 0.5949 ± 0.1665 | 0.6918 ± 0.1741 | 0.0968 | 14.0% |
| Riemannian MDM | 0.5737 ± 0.1337 | 0.6267 ± 0.1591 | 0.0530 | 8.5% |
| Tangent space + LR | 0.6701 ± 0.1132 | 0.7439 ± 0.1679 | 0.0737 | 9.9% |

As a directional comparison, the MOABB within-session 5-fold results are CSP 0.6599, MDM 0.6160 and tangent space 0.7197; our within-1test reference values are 0.692 / 0.627 / 0.744, higher by about 1–3 points (CSP +3.2) with the same ordering. The two protocols differ (MOABB splits within the same session), so this is a directional comparison only and not a measure of reproduction error.

Figure 2 shows, on the left, the per-subject cross-session and within-1test CV reference values, and on the right the confusion matrix pooled over the 9 subjects.

The W5 supplementary analysis gives the gap after matching training size: subsampling 0train by class to 230 trials and repeating 10 times yields matched cross-session accuracies of 0.590 / 0.567 / 0.658 and gaps of 10.1 / 6.0 / 8.6 points. None of the three gaps is smaller than the original gap (9.7 / 5.3 / 7.4 points), and the changes (+0.5 to +1.3 points) fall inside the repeat noise (per-subject repeat SD averaged by method is 0.017–0.022). This analysis compares only two training sizes, 288 and about 230 trials; it does not separate training size, analysis method and within-session trial correlation, so it cannot be used to rule out a contribution of training size to the gap, nor to attribute the whole gap to session.

![Figure 2: per-subject cross-session and within-1test CV reference values, and the confusion matrix pooled over 9 subjects](figs/w2_csp_summary.png)

### 4.3 Single subject versus group: the conclusion reverses

Looking at subject 1 alone, tangent space has the smallest gap (0.021) and MDM the largest (0.049); averaging the 9 subjects reverses the order: MDM has the smallest gap (0.053) and CSP the largest (0.097). The reason is that tangent space drops sharply on S7 (gap 0.177) and S8 (gap 0.170), which pulls the average up.

In one sentence: a single subject's gap does not generalise to the group, and any statement that a method is 'more stable' must say on which subject set and under which protocol it was obtained.

### 4.4 Subject swap: LOSO

Table 3 gives the leave-one-subject-out results. CSP reaches 0.418 under 'subject swap + record swap' and 0.370 under 'subject swap only'; tangent space reaches 0.385 and 0.344.

**Table 3 Leave-one-subject-out (LOSO) four-class accuracy (mean ± SD over 9 folds)**

| Method | Subject swap + record swap (1test) | Subject swap only (0train) |
|---|---|---|
| CSP + LDA | 0.4178 ± 0.1424 | 0.3700 ± 0.1025 |
| Tangent space + LR | 0.3850 ± 0.1249 | 0.3441 ± 0.0736 |

Compared with same-subject performance, the CSP LOSO mean is 17.7 points below same-subject cross-session and 28.8 points below the within-0train 5-fold value. These two numbers come from different protocols: the first compares 'same-subject cross-session' with 'cross-subject' (0.5949 and 0.4178 are both evaluated on 1test), the second compares 'same-subject within-session' with 'cross-subject' (0.6578 and 0.3700 are both evaluated on 0train); training-set size and distribution both differ, so they cannot be subtracted and called a 'subject-swap loss', nor used to infer which of 'subject swap' and 'record swap' matters more.

Supplementary comparison under matched conditions (2026-12-15). `W4_4_PROTOCOL.md` aligns both the training size (288 trials) and the number of training subjects (1) to the same-subject cross-session setting: training uses all 288 trials of one other subject's `0train`, then the held-out subject's `1test` is tested. The subject-swap condition gives CSP 0.2951 ± 0.0337 and tangent space 0.3073 ± 0.0508, against same-subject controls of 0.5949 and 0.6701. For CSP the mean of the per-subject differences is −0.2998, negative in 8 of 9 subjects, with a two-sided sign-flip permutation test (512 sign combinations) at p = 0.0078; the conclusion sentence is 'the subject-swap condition was observed to remain below same-subject cross-session after matching'. The tangent-space column is descriptive only and is not tested. This difference is a descriptive comparison: it is not called a 'subject-swap loss' and it does not rank the separate losses of 'subject swap' and 'record swap'. See `results/w4_matched_loso_summary.md`.

Ranking reversal: cross-session, tangent space is above CSP (0.670 versus 0.595); under LOSO it is lower (0.385 versus 0.418). The cause of that mean difference has not been determined — a mismatch between the reference point estimated from the 8-subject training set and the covariance distribution of the test subject is an untested hypothesis, and the present data are insufficient to support that explanation, so this report records the phenomenon and does not conclude that 'tangent space is worse across subjects'.

Between-subject spread is also large: S9 reaches 0.615 and S3 0.576, while S2 and S6 are both at 0.236, close to the four-class chance level of 0.25.

### 4.5 V2: per-subject Riemannian-mean recentering

The original LOSO tangent-space baseline was re-checked per subject on the same covariance data and matched exactly. Results after recentering:

| Condition | Unaligned | Recentered | Paired difference (recentered − unaligned) |
|---|---:|---:|---:|
| Subject swap + record swap (`1test`) | 0.3850 ± 0.1249 | 0.5278 ± 0.1538 | +0.1427 ± 0.0512 |
| Subject swap only (`0train`, descriptive) | 0.3441 ± 0.0736 | 0.5359 ± 0.1566 | +0.1917 ± 0.0948 |

Under the main condition the point estimate improved in 9/9 subjects; the pre-registered two-sided paired sign-flip permutation test gives p = 0.00390625 (512 combinations, n = 9 subjects). Per-subject values are in `results/v2_recenter_subject.csv`. These results describe the accuracy change under this fixed intervention; the use of target-session covariances changes the evaluation scenario, and the comparison cannot exclude other explanations, so it is not used to prove that reference-point mismatch is the cause of the original LOSO difference.

**V2b: using only the target subject's calibration block.** To approach a real calibration workflow, the held-out subject's reference mean is estimated instead from the 288 unlabelled covariances of its own `0train`, while `1test` is only transformed and does not contribute to the estimate. The main condition rises from 0.3850 to 0.4633 ± 0.1318, paired difference +0.0783 ± 0.0575, higher in 7/9 subjects, sign-flip test p = 0.015625 (8 of 512); it is 0.0644 ± 0.0433 below v2. Per-subject values are in `results/v2b_calibration_subject.csv`. This condition still requires the target subject to have a calibration block and is not zero-calibration deployment; the difference between v2 and v2b is descriptive only and is not used to judge whether v2's gain comes from the test distribution.

### 4.6 Error analysis

Figure 3 shows per-subject bar charts and gap comparisons for the three methods; Figure 4 shows the confusion matrix of subject 1.

On subject 1, the CSP 'feet → tongue' error rate is 0.58, MDM reduces it to 0.39 and tangent space to 0.21. In other words, one of the main differences between the three methods is how often feet trials are misclassified as tongue.

Figure 5 isolates this pair for binary classification: same subject across sessions (train on 0train, test on 1test) gives 0.7323 ± 0.1074, and across subjects (LOSO, its 1test column) gives 0.5556 ± 0.1484. The correlation between the four-class 'same-subject' and 'subject-swap' columns over the 9 subjects is r = 0.785 (p = 0.012), Spearman 0.895 (p = 0.001); in the binary version the correlation drops to r = 0.452 (p = 0.222), which is not significant with only 9 subjects.

These numbers support a limited conclusion: feet and tongue are the most easily mutually confused class pair under the current pipeline, and this difficulty is clearly worse across subjects; but they cannot be used to say that 'these two classes are the hardest of all class pairs'. The other five pairs were run as independent binary classifications under the same conventions (9 subjects, each pair trained on 144 `0train` trials and tested on 144 `1test` trials, same CSP+LDA pipeline): the group mean of the per-subject differences between feet–tongue and the mean of the other five pairs is −0.0721, negative in 6 of 9 subjects, two-sided sign-flip permutation (512) p = 0.1445, so no difference was observed; by group mean, left–right (0.7292) is below feet–tongue (0.7323), a difference of −0.0031 (descriptive, not tested). See `results/w4_class_pairs_summary.md`.

![Figure 3: per-subject bar charts and gap comparison for the three methods](figs/w3_methods_compare.png)
![Figure 4: confusion matrix of subject 1](figs/w3_confusion_subject1.png)
![Figure 5: per-subject comparison of the feet-versus-tongue binary task](figs/w4_error_analysis.png)

### 4.7 Cross-dataset check on Wang2025

A cross-dataset check was run on 2026-12-11 on Wang2025 (ZJU-MI-EEG, MI4 subset), 15 subjects, two days mapped to two sessions, using the same preprocessing and the same three methods. The pre-registered question was only whether the ordering direction of the three methods agrees with 2a; absolute values are not comparable across the two datasets. The full pre-registration is in `CROSS_DATASET_PROTOCOL.md` and the result file is `results/xds_cross_day_summary.md`.

Main analysis (session '0', 400 trials → session '1', 400 trials), 15 subjects, mean ± SD:

| Method | Cross-day accuracy | Within session '1' 5-fold | gap |
|---|---|---|---|
| CSP + LDA | 0.5190 ± 0.1138 | 0.6247 ± 0.1216 | 0.1057 ± 0.0743 |
| MDM | 0.4887 ± 0.1078 | 0.5725 ± 0.1159 | 0.0838 ± 0.0668 |
| Tangent space + LR | 0.5208 ± 0.1433 | 0.6905 ± 0.1343 | 0.1697 ± 0.1061 |

The within-session 5-fold column and the gap are descriptive only.

Main test, pre-registered as tangent space − CSP: the group mean of the per-subject differences is +0.0018, tangent space is above CSP in 10 of 15 subjects, and the two-sided sign-flip permutation test (all 32768 sign combinations) gives p = 0.9512. No difference was observed.

Secondary analysis (calibration runs only on both sides, 240 → 240), descriptive only: CSP 0.5128 ± 0.1337, MDM 0.4933 ± 0.1148, tangent space 0.5333 ± 0.1433.

Ordering comparison (direction only, not absolute values): on 2a, CSP 0.5949 / MDM 0.5737 / tangent space 0.6701; on Wang2025, CSP 0.5190 / MDM 0.4887 / tangent space 0.5208. Tangent space − CSP is +0.0752 on 2a and +0.0018 on Wang2025; tangent space − MDM is +0.0965 and +0.0322; CSP − MDM is +0.0212 and +0.0303. All three pairs have the same direction on both datasets, but the magnitudes were not reproduced.

Conditions and limits, from the same source as `CROSS_DATASET_PROTOCOL.md`: absolute values are not comparable (288 versus 400 training trials per session, different run structures, 250 Hz / 1001 samples versus 256 Hz / 1024, channels selected by name from 62 with a colin27_1005 montage, and a different dependency stack, moabb 1.7.2 versus 1.8.0); even if the main comparison had been significant on Wang2025, the only permitted statement would be 'on Wang2025, tangent space was observed above CSP, in the same direction as on 2a', because the same pair on 2a is itself not significant at p of about 0.18; whether the feedback runs carry extra components was not verified, so the cal→fb difference cannot be attributed entirely to the online runs being harder; the within-session CV reference and the gap additionally mix calibration and feedback runs and training-size differences, so they are descriptive only. Declared but not done: transferring a 2a-trained model to Wang2025.

## 5 Discussion

Generalisation across individuals is weak. The same class pair (feet versus tongue) reaches 0.73 in within-subject binary classification and only 0.56 across subjects; the LOSO mean is also below same-subject cross-session (CSP 0.418 versus 0.595). But these two differences rest on different test protocols, so they cannot be used to claim a fixed ratio between the losses of 'subject swap' and 'record swap', nor to attribute the LOSO drop mainly to individual differences — the training set grows from 288 to 2304 trials and the number of training subjects from 1 to 8 at the same time. Under conditions where both training size and number of training subjects are matched to the same-subject cross-session setting, the subject-swap condition is still below same-subject cross-session (CSP 0.2951 versus 0.5949, difference −0.2998, negative in 8/9, two-sided sign-flip p = 0.0078), so the drop cannot be attributed to training-set size alone; that difference is a descriptive comparison and still cannot rank the separate losses of subject swap and record swap.

Method ranking depends on the protocol. In this sample tangent space has the highest cross-session mean (0.670), but relative to CSP it is positive in only 7/9 subjects with a two-sided sign test at p of about 0.18; under LOSO the order reverses (0.385 versus 0.418), and the cause of that mean difference is undetermined. Any statement that one method is stronger must therefore carry the protocol and the statistical limits; with n = 9, a 7/9 directional consistency is not enough to support a general conclusion.

Traps of comparability. A single subject and the 9-subject average reverse (section 4.3); within-session and cross-session differ by 5–10 points (Table 2); the within-0train 5-fold value (0.658) and the within-1test 5-fold value (0.692) differ, but the data and the fold splits of the two sessions differ as well, and the cause of the difference is undetermined. All three are enough to flip a conclusion that looks clean, so a number must always be reported together with its protocol.

## 6 Limitations

- Only one dataset and one four-class paradigm are covered; no artefact rejection, no re-referencing and no band optimisation (fixed 8–30 Hz) were performed, so the results cannot be extrapolated to other paradigms or recording conditions.
- LOSO has only 9 folds and n = 9, so statistical power is limited; the sign test between tangent space and CSP at p of about 0.18 is 'insufficient evidence' and cannot be equated with 'the two are equivalent'.
- V2 recentering depends on the unlabelled covariances of the target session and is an adaptive / transductive evaluation; its results cannot be extrapolated to gains when the target subject is entirely unseen, and it cannot by itself identify a reference-point mechanism.
- The sources of session differences (impedance, electrode placement, fatigue, and so on) cannot be separated; these factors are confounded in the data.
- No systematic comparison with other domain-adaptation methods was made (V2/V2b evaluate covariance recentering only), and no comparison with deep models such as EEGNet was made, so it cannot be claimed that 'Riemannian methods are best'.
- No comparison with a pretrained foundation model was made: a LaBraM frozen probe was decided against on 2026-12-15 after a read-only check, because its input specification (200 Hz, 0.1–75 Hz bandpass plus 50 Hz notch, a fixed 128-channel pretraining set) does not match this pipeline (250 Hz, 8–30 Hz, 22 channels), and because the model card itself states that the exact pretraining cohort of the released checkpoint is not confirmed by the authors, so inclusion of 2a can neither be confirmed nor excluded. This report therefore contains no foundation-model result and cannot claim that 'Riemannian methods are better than pretrained models'. See `LABRAM_FEASIBILITY.md`.
- Anomalies of individual subjects (S5 cross-session 0.250, S6 LOSO 0.236) are recorded but not investigated.

## 7 Conclusion

On one unified pipeline, the three baselines reach cross-session four-class accuracies of 0.595 / 0.574 / 0.670 on 2a, and LOSO accuracies of 0.418 / — / 0.385. The LOSO mean is below same-subject cross-session, but this sample can neither determine that the loss comes mainly from individual differences nor separate the independent effects of 'subject swap' and 'record swap'. The v2 and v2b recentering results are listed in section 4.5. A cross-dataset check on Wang2025 found the same ordering direction for all three method pairs, with the pre-registered main comparison at +0.0018 and p = 0.9512, so no difference was observed and the magnitudes were not reproduced.

## 8 Reproducibility

The repository is organised in four layers: `data/` holds the raw data downloaded automatically by MOABB (not distributed with the repository; the first run needs network access); `scripts/` holds 24 scripts (v1's 15 scripts covering w1 data and physiological checks → w2 CSP → w3 three methods → w4 LOSO and error analysis → w5 training-size matching; v2 and v2b for recentering; the six-class-pair re-check; the matched subject-swap diagnosis; and the cross-dataset scripts); `results/` holds 16 result CSVs and 6 Markdown summaries; `figs/` holds 6 figures.

Environment: Python 3.12 with moabb, mne, scikit-learn, pyriemann, numpy, pandas and matplotlib. The random seed is 42 throughout and the splits are fixed. The cross-dataset scripts are not run in that environment: the pinned `moabb==1.7.2` has no `Wang2025` loader, so they use a separate virtual environment with moabb 1.8.0 (source package at commit `555d14a`) and mne 1.13.2; data and mirror directories live outside the repository. Details are in `CROSS_DATASET_PROTOCOL.md`.

The correspondence between every number and its script and result file is in the number table of `HANDOFF.md`; execution order and expected outputs are in `README.md`.

## 9 Next steps (by priority)

1. **Focused analysis of feet / tongue.** This pair reaches 0.732 within subject and 0.556 across subjects and is where errors concentrate. Follow-up work would fix CSP and compare different bands (for example 8–13 and 13–30 separately) and channel subsets, without using the result to judge the intrinsic separability of the classes.
2. **Two optional diagnostics.** Subject 5 (cross-session CSP 0.250) and the stability of subject 2's negative gap (MDM −0.076) are recorded but not investigated; both are expected to end at 'cause undetermined' and neither changes any conclusion in this report.
3. **Cross-dataset reproduction of v2/v2b.** Fix the same recentering definition, main comparison and outputs, and test whether the per-subject changes of v2/v2b reappear on another dataset. Section 4.7 checked the ordering direction of the three methods, which is not this item; until it is run, the 2a results are not generalised to a universal gain.
4. **Declared but not done.** Transferring a 2a-trained model to Wang2025 was declared out of scope for the cross-dataset check and was not run.

None of these changes the numbers already reported here; they are follow-up verification directions, not repairs of existing conclusions.
