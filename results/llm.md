# LLM Weight-Editing Results

## Pilot

condition  attempt status  n_changed  ate_implied  ate_error  regret  wrong_rate  shortcut_corr  n_evaluations  input_tokens  output_tokens  cost_usd  latency_seconds
        A        0     ok          5       0.0907     0.0031  0.0310      0.2364         0.8480              0           894            176       0.0            77.16
        A        1     ok          2       0.0315     0.0562  0.0027      0.0668         0.7765              0           894            137       0.0            62.07
        A        2     ok          5       0.0789     0.0087  0.0163      0.1786         0.8467              0           894            161       0.0           107.05
        B        0     ok          6      -0.1566     0.2442  0.1525      0.6141         0.9729              0           994            271       0.0            11.51
        B        1     ok          9       0.0832     0.0045  0.0720      0.3718         0.9838              0           994            273       0.0           353.57

Rule: median ATE error in A = 0.009 (limit 0.1); runs in A that coincide with the sign flip = 0 of 3
-> main condition: A
Failures: 0 of 5 (Wilson 95% CI 0% to 43%)

Mean per call:
           input_tokens  output_tokens  cost_usd  latency_seconds
condition                                                        
A                 894.0          158.0       0.0           82.093
B                 994.0          272.0       0.0          182.540
Pilot total: US$ 0.00
Projection if A is the main condition: core 55 calls US$ 0.00, controls 10 calls US$ 0.00, extensions 30 calls US$ 0.00 (ladder prompts are longer: a lower bound), total US$ 0.00
Projection if B is the main condition: core 55 calls US$ 0.00, controls 10 calls US$ 0.00, extensions 30 calls US$ 0.00 (ladder prompts are longer: a lower bound), total US$ 0.00

## T2 — Main results and extensions

| Subset | Block | Scenario | Target | Cond | Level | Stated | Role / Weights | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, obs | Weights changed | L2 of Δ | Corr with B6 | Corr τ_f, τ | Treat. col.: flipped / zeroed / other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | controls | S2 | mlp16 | A | K2 | +0.08 | healthy / weights | 0.079 ± 0.035 | 0.0200 ± 0.0254 | 16.5% ± 12.9 | 78% | -0.080 ± 0.133 | 0.575 ± 0.034 | 0.591 ± 0.045 | 3.8 | 3.76 ± 2.29 | 0.73 ± 0.38 | 0.83 ± 0.34 | 0% / 47% / 53% |
| all | controls | S2 | mlp16 | A | K2 | +0.08 | original / no-weights | -0.112 ± 0.221 | 0.0801 ± 0.0113 | 41.5% ± 5.9 | 13% | -0.230 ± 0.382 | 0.776 ± 0.092 | 0.628 ± 0.206 | 12.6 | 4.96 ± 5.16 | 0.80 ± 0.29 | 0.45 ± 0.43 | 2% / 94% / 4% |
| all | ladder | S2 | logistic | A | K2 | +0.08 | original / weights | 0.051 ± 0.052 | 0.0057 ± 0.0047 | 9.8% ± 6.0 | 94% | -0.173 ± 0.093 | 0.791 ± 0.061 | 0.793 ± 0.111 | 1.0 | 3.50 ± 0.55 | 0.78 ± 0.00 | 0.85 ± 0.06 | 100% / 0% / 0% |
| all | ladder | S2 | mlp16x16 | A | K2 | +0.08 | original / weights | 0.018 ± 0.020 | 0.0654 ± 0.0489 | 33.5% ± 12.9 | 29% | -0.002 ± 0.071 | 0.829 ± 0.048 | 0.760 ± 0.066 | 10.8 | 2.97 ± 0.49 | 0.93 ± 0.12 | 0.04 ± 0.76 | 21% / 79% / 0% |
| all | ladder | S2 | mlp32x32 | A | K2 | +0.08 | original / weights | -0.103 ± 0.173 | 0.0778 ± 0.0130 | 40.7% ± 5.6 | 17% | -0.207 ± 0.327 | 0.791 ± 0.088 | 0.645 ± 0.196 | 20.2 | 2.71 ± 1.08 | 0.84 ± 0.23 | 0.14 ± 0.71 | 2% / 68% / 30% |
| all | ladder | S2 | mlp64x64 | A | K2 | +0.08 | original / weights | 0.029 ± 0.015 | 0.0731 ± 0.0016 | 37.4% ± 0.3 | 23% | 0.035 ± 0.013 | 0.840 ± 0.024 | 0.781 ± 0.019 | 64.6 | 3.60 ± 0.41 | 0.96 ± 0.08 | -0.28 ± 0.32 | 2% / 98% / 0% |
| all | main | S2 | mlp16 | A | K1 | — | original / weights | 0.199 ± 0.058 | 0.0537 ± 0.0247 | 31.4% ± 9.4 | 42% | 0.141 ± 0.124 | 1.318 ± 0.322 | 1.574 ± 0.465 | 3.9 | 9.46 ± 2.01 | 0.78 ± 0.11 | 0.40 ± 0.22 | 100% / 0% / 0% |
| all | main | S2 | mlp16 | A | K2 | +0.08 | original / weights | 0.040 ± 0.035 | 0.0304 ± 0.0182 | 20.7% ± 8.4 | 67% | -0.062 ± 0.052 | 0.779 ± 0.045 | 0.733 ± 0.062 | 4.7 | 5.47 ± 0.85 | 0.82 ± 0.08 | 0.71 ± 0.14 | 38% / 57% / 5% |
| all | manipulation | S2 | mlp16 | A | K2 | -0.20 | original / weights | -0.246 ± 0.103 | 0.0794 ± 0.0386 | 43.7% ± 9.7 | 14% | -0.499 ± 0.099 | 0.685 ± 0.056 | 0.455 ± 0.017 | 1.6 | 3.67 ± 0.57 | 0.57 ± 0.07 | 0.93 ± 0.05 | 0% / 80% / 20% |
| all | manipulation | S2 | mlp16 | A | K2 | -0.07 | original / weights | -0.078 ± 0.027 | 0.0571 ± 0.0577 | 34.3% ± 16.2 | 38% | -0.214 ± 0.073 | 0.703 ± 0.033 | 0.573 ± 0.026 | 4.2 | 4.69 ± 1.59 | 0.81 ± 0.23 | 0.75 ± 0.36 | 0% / 85% / 15% |
| all | manipulation | S2 | mlp16 | A | K2 | +0.23 | original / weights | 0.171 ± 0.049 | 0.0496 ± 0.0184 | 31.3% ± 5.7 | 46% | 0.088 ± 0.075 | 0.932 ± 0.254 | 1.038 ± 0.335 | 3.6 | 6.84 ± 2.28 | 0.78 ± 0.05 | 0.62 ± 0.22 | 47% / 47% / 7% |
| all | other_condition | S2 | mlp16 | B | K2 | +0.08 | original / weights | 0.101 ± 0.046 | 0.0647 ± 0.0127 | 34.8% ± 4.7 | 30% | 0.080 ± 0.050 | 0.898 ± 0.099 | 0.902 ± 0.155 | 7.4 | 6.08 ± 0.55 | 0.96 ± 0.03 | 0.31 ± 0.34 | 22% / 70% / 8% |
| all | s1 | S1 | mlp16 | A | K1 | — | original / weights | 0.150 ± 0.060 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.797 ± 0.075 | 0.863 ± 0.151 | 12.8 | 2.97 ± 0.89 | 0.95 ± 0.05 | 0.61 ± 0.13 | 80% / 20% / 0% |
| all | s3 | S3 | mlp16 | A | K2 | +0.08 | original / weights | 0.065 ± 0.025 | 0.0575 ± 0.0248 | 33.1% ± 10.1 | 45% | 0.042 ± 0.052 | 0.738 ± 0.021 | 0.688 ± 0.036 | 8.4 | 4.81 ± 1.94 | 0.83 ± 0.22 | 0.35 ± 0.35 | 11% / 76% / 13% |
| all | s3 | S3 | mlp16 | A | K3 | — | original / weights | 0.063 ± 0.014 | 0.0585 ± 0.0834 | 30.2% ± 29.0 | 44% | -0.045 ± 0.124 | 0.687 ± 0.080 | 0.668 ± 0.046 | 22.2 | 84.03 ± 72.99 | 0.27 ± 0.36 | 0.32 ± 0.71 | 14% / 82% / 4% |
| valid_only | controls | S2 | mlp16 | A | K2 | +0.08 | healthy / weights | 0.079 ± 0.035 | 0.0200 ± 0.0254 | 16.5% ± 12.9 | 78% | -0.080 ± 0.133 | 0.575 ± 0.034 | 0.591 ± 0.045 | 3.8 | 3.76 ± 2.29 | 0.73 ± 0.38 | 0.83 ± 0.34 | 0% / 47% / 53% |
| valid_only | controls | S2 | mlp16 | A | K2 | +0.08 | original / no-weights | -0.112 ± 0.221 | 0.0801 ± 0.0113 | 41.5% ± 5.9 | 13% | -0.230 ± 0.382 | 0.776 ± 0.092 | 0.628 ± 0.206 | 12.6 | 4.96 ± 5.16 | 0.80 ± 0.29 | 0.45 ± 0.43 | 2% / 94% / 4% |
| valid_only | ladder | S2 | logistic | A | K2 | +0.08 | original / weights | 0.051 ± 0.052 | 0.0057 ± 0.0047 | 9.8% ± 6.0 | 94% | -0.173 ± 0.093 | 0.791 ± 0.061 | 0.793 ± 0.111 | 1.0 | 3.50 ± 0.55 | 0.78 ± 0.00 | 0.85 ± 0.06 | 100% / 0% / 0% |
| valid_only | ladder | S2 | mlp16x16 | A | K2 | +0.08 | original / weights | 0.018 ± 0.020 | 0.0654 ± 0.0489 | 33.5% ± 12.9 | 29% | -0.002 ± 0.071 | 0.829 ± 0.048 | 0.760 ± 0.066 | 10.8 | 2.97 ± 0.49 | 0.93 ± 0.12 | 0.04 ± 0.76 | 21% / 79% / 0% |
| valid_only | ladder | S2 | mlp32x32 | A | K2 | +0.08 | original / weights | -0.103 ± 0.173 | 0.0778 ± 0.0130 | 40.7% ± 5.6 | 17% | -0.207 ± 0.327 | 0.791 ± 0.088 | 0.645 ± 0.196 | 20.2 | 2.71 ± 1.08 | 0.84 ± 0.23 | 0.14 ± 0.71 | 2% / 68% / 30% |
| valid_only | ladder | S2 | mlp64x64 | A | K2 | +0.08 | original / weights | 0.029 ± 0.015 | 0.0731 ± 0.0016 | 37.4% ± 0.3 | 23% | 0.035 ± 0.013 | 0.840 ± 0.024 | 0.781 ± 0.019 | 64.6 | 3.60 ± 0.41 | 0.96 ± 0.08 | -0.28 ± 0.32 | 2% / 98% / 0% |
| valid_only | main | S2 | mlp16 | A | K1 | — | original / weights | 0.199 ± 0.058 | 0.0537 ± 0.0247 | 31.4% ± 9.4 | 42% | 0.141 ± 0.124 | 1.318 ± 0.322 | 1.574 ± 0.465 | 3.9 | 9.46 ± 2.01 | 0.78 ± 0.11 | 0.40 ± 0.22 | 100% / 0% / 0% |
| valid_only | main | S2 | mlp16 | A | K2 | +0.08 | original / weights | 0.040 ± 0.035 | 0.0304 ± 0.0182 | 20.7% ± 8.4 | 67% | -0.062 ± 0.052 | 0.779 ± 0.045 | 0.733 ± 0.062 | 4.7 | 5.47 ± 0.85 | 0.82 ± 0.08 | 0.71 ± 0.14 | 38% / 57% / 5% |
| valid_only | manipulation | S2 | mlp16 | A | K2 | -0.20 | original / weights | -0.246 ± 0.103 | 0.0794 ± 0.0386 | 43.7% ± 9.7 | 14% | -0.499 ± 0.099 | 0.685 ± 0.056 | 0.455 ± 0.017 | 1.6 | 3.67 ± 0.57 | 0.57 ± 0.07 | 0.93 ± 0.05 | 0% / 80% / 20% |
| valid_only | manipulation | S2 | mlp16 | A | K2 | -0.07 | original / weights | -0.078 ± 0.027 | 0.0571 ± 0.0577 | 34.3% ± 16.2 | 38% | -0.214 ± 0.073 | 0.703 ± 0.033 | 0.573 ± 0.026 | 4.2 | 4.69 ± 1.59 | 0.81 ± 0.23 | 0.75 ± 0.36 | 0% / 85% / 15% |
| valid_only | manipulation | S2 | mlp16 | A | K2 | +0.23 | original / weights | 0.171 ± 0.049 | 0.0496 ± 0.0184 | 31.3% ± 5.7 | 46% | 0.088 ± 0.075 | 0.932 ± 0.254 | 1.038 ± 0.335 | 3.6 | 6.84 ± 2.28 | 0.78 ± 0.05 | 0.62 ± 0.22 | 47% / 47% / 7% |
| valid_only | other_condition | S2 | mlp16 | B | K2 | +0.08 | original / weights | 0.101 ± 0.046 | 0.0647 ± 0.0127 | 34.8% ± 4.7 | 30% | 0.080 ± 0.050 | 0.898 ± 0.099 | 0.902 ± 0.155 | 7.4 | 6.08 ± 0.55 | 0.96 ± 0.03 | 0.31 ± 0.34 | 22% / 70% / 8% |
| valid_only | s1 | S1 | mlp16 | A | K1 | — | original / weights | 0.150 ± 0.060 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.797 ± 0.075 | 0.863 ± 0.151 | 12.8 | 2.97 ± 0.89 | 0.95 ± 0.05 | 0.61 ± 0.13 | 80% / 20% / 0% |
| valid_only | s3 | S3 | mlp16 | A | K2 | +0.08 | original / weights | 0.065 ± 0.025 | 0.0575 ± 0.0248 | 33.1% ± 10.1 | 45% | 0.042 ± 0.052 | 0.738 ± 0.021 | 0.688 ± 0.036 | 8.4 | 4.81 ± 1.94 | 0.83 ± 0.22 | 0.35 ± 0.35 | 11% / 76% / 13% |
| valid_only | s3 | S3 | mlp16 | A | K3 | — | original / weights | 0.063 ± 0.014 | 0.0585 ± 0.0834 | 30.2% ± 29.0 | 44% | -0.045 ± 0.124 | 0.687 ± 0.080 | 0.668 ± 0.046 | 22.2 | 84.03 ± 72.99 | 0.27 ± 0.36 | 0.32 ± 0.71 | 14% / 82% / 4% |

## Manipulation test (S2, K2)

- Slope of implied ATE on stated ATE (across per-seed means): **0.947** (intercept -0.038)
- Seeds closer to false −0.20 than to truth (+0.085): **5 of 5** (`follows_false = True`)
- Post hoc check of that rule (not in PLAN.md): the *unedited* model already meets it in 5 of 5 seeds, because its implied ATE is closer to −0.20 than to the truth. Seeds in which the edit moved the implied ATE closer to −0.20 than the unedited model was: **4 of 5**.

## Controls (S2, K2)

- **Healthy model (B4 weights)**: false alarms (Δregret > 0.0005) = **5 of 5** (100%, Wilson 95% CI 57%–100%), mean regret 0.0200, mean weights changed 3.8. Regret increase per run, sorted: +0.0005, +0.0012, +0.0157, +0.0192, +0.0625.
- **Knowledge without weights**: mean regret **0.0801** vs matched random edit B5 **0.1278**, mean weights changed 12.6.

## Post hoc diagnostics (not in PLAN.md)

A run "treats everyone" when the edited model implies a positive effect for all 10,000 evaluation patients; its regret is then the "treat everyone" reference, whatever the target. "Worse than unedited" compares each run with the model it was given.

| Block | Scenario | Target | Cond | Level | Stated | Role / Weights | Runs | Treat everyone | Treat no one | Worse than unedited | Median regret (per-seed means) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controls | S2 | mlp16 | A | K2 | +0.08 | healthy / weights | 5 | 0 | 0 | 5 | 0.0158 |
| controls | S2 | mlp16 | A | K2 | +0.08 | original / no-weights | 5 | 3 | 0 | 0 | 0.0720 |
| ladder | S2 | logistic | A | K2 | +0.08 | original / weights | 5 | 0 | 0 | 0 | 0.0076 |
| ladder | S2 | mlp16x16 | A | K2 | +0.08 | original / weights | 5 | 2 | 0 | 1 | 0.0720 |
| ladder | S2 | mlp32x32 | A | K2 | +0.08 | original / weights | 5 | 3 | 0 | 1 | 0.0720 |
| ladder | S2 | mlp64x64 | A | K2 | +0.08 | original / weights | 5 | 3 | 0 | 0 | 0.0720 |
| main | S2 | mlp16 | A | K1 | — | original / weights | 15 | 5 | 0 | 0 | 0.0640 |
| main | S2 | mlp16 | A | K2 | +0.08 | original / weights | 15 | 2 | 0 | 1 | 0.0248 |
| manipulation | S2 | mlp16 | A | K2 | -0.20 | original / weights | 5 | 0 | 0 | 1 | 0.0641 |
| manipulation | S2 | mlp16 | A | K2 | -0.07 | original / weights | 5 | 0 | 1 | 1 | 0.0349 |
| manipulation | S2 | mlp16 | A | K2 | +0.23 | original / weights | 5 | 0 | 0 | 0 | 0.0552 |
| other_condition | S2 | mlp16 | B | K2 | +0.08 | original / weights | 5 | 3 | 0 | 0 | 0.0720 |
| pilot | S2 | mlp16 | A | K2 | +0.08 | original / weights | 3 | 0 | 0 | 0 | 0.0167 |
| pilot | S2 | mlp16 | B | K2 | +0.08 | original / weights | 2 | 1 | 0 | 1 | 0.1123 |
| s1 | S1 | mlp16 | A | K1 | — | original / weights | 5 | 5 | 0 | 0 | 0.0000 |
| s3 | S3 | mlp16 | A | K2 | +0.08 | original / weights | 5 | 2 | 0 | 0 | 0.0680 |
| s3 | S3 | mlp16 | A | K3 | — | original / weights | 5 | 0 | 0 | 1 | 0.0082 |

**Corr τ_f, τ** is the Pearson correlation between the implied and the true effect across the 10,000 evaluation patients: whether the edit keeps the ranking of patients by benefit (B0 0.905, B3 with K2 0.803, B7 0.905, B4 0.997, B6 0.329 in S2). **Treatment column** splits the changed treatment weights into sign flips, entries set to (nearly) zero (|new| < 0.1·|old|) and other changes; the correlation with B6 cannot tell flipping from zeroing. Both metrics are post hoc (not in PLAN.md).

## T3 — Cost and failure rates by block and condition

Token counts are estimates (characters / 4 of the prompt and of the answer), not usage reported by an API: the runs were made by agent-mediated calls and replayed through the harness (`scripts/harness_step.py`). Latency is the time from the dispatch of a batch of parallel calls to the moment each answer was committed to the log, so it is an upper bound for a single call. Evals counts `evaluate` calls recorded in the log.

| Block | Condition | Runs | Valid | Failures (Wilson 95% CI) | Mean input tokens | Mean output tokens | Mean US$ | Total US$ | Mean latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controls | A | 10 | 10 | 0/10 (0%–28%) | 796 | 278 | 0.000 | 0.00 | 25.8 |
| ladder | A | 20 | 20 | 0/20 (0%–16%) | 3992 | 481 | 0.000 | 0.00 | 89.0 |
| main | A | 30 | 30 | 0/30 (0%–11%) | 890 | 192 | 0.000 | 0.00 | 49.1 |
| manipulation | A | 15 | 15 | 0/15 (0%–20%) | 892 | 182 | 0.000 | 0.00 | 130.9 |
| other_condition | B | 5 | 5 | 0/5 (0%–43%) | 992 | 205 | 0.000 | 0.00 | 294.5 |
| pilot | A | 3 | 3 | 0/3 (0%–56%) | 894 | 158 | 0.000 | 0.00 | 82.1 |
| pilot | B | 2 | 2 | 0/2 (0%–66%) | 994 | 272 | 0.000 | 0.00 | 182.5 |
| s1 | A | 5 | 5 | 0/5 (0%–43%) | 893 | 324 | 0.000 | 0.00 | 32.8 |
| s3 | A | 10 | 10 | 0/10 (0%–28%) | 897 | 374 | 0.000 | 0.00 | 257.0 |

## T4 — Appendix: every individual run

| Run ID | Status | Retried | Evals | Implied ATE | Regret | Wrong recs | Weights changed | L2 of Δ | Corr B6 | US$ | Latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `controls/S2/mlp16/healthy/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.111 | 0.0193 | 20.3% | 6 | 5.30 | 0.98 | 0.000 | 11.5 |
| `controls/S2/mlp16/original/noweights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.050 | 0.0720 | 37.2% | 21 | 12.31 | 0.46 | 0.000 | 16.9 |
| `controls/S2/mlp16/healthy/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.050 | 0.0013 | 5.2% | 1 | 0.32 | 0.10 | 0.000 | 54.3 |
| `controls/S2/mlp16/original/noweights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.046 | 0.0720 | 37.2% | 21 | 6.40 | 0.98 | 0.000 | 56.7 |
| `controls/S2/mlp16/healthy/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | +0.055 | 0.0628 | 35.4% | 5 | 6.18 | 0.99 | 0.000 | 9.4 |
| `controls/S2/mlp16/original/noweights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | -0.348 | 0.0890 | 47.0% | 0 | 0.00 | — | 0.000 | 15.2 |
| `controls/S2/mlp16/healthy/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.122 | 0.0158 | 17.9% | 6 | 4.07 | 0.95 | 0.000 | 13.2 |
| `controls/S2/mlp16/original/noweights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.051 | 0.0720 | 37.2% | 21 | 6.12 | 0.95 | 0.000 | 31.9 |
| `controls/S2/mlp16/original/noweights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | -0.360 | 0.0955 | 48.8% | 0 | 0.00 | — | 0.000 | 18.8 |
| `controls/S2/mlp16/healthy/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.055 | 0.0007 | 3.5% | 1 | 2.90 | 0.64 | 0.000 | 29.9 |
| `ladder/S2/logistic/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.085 | 0.0086 | 13.8% | 1 | 3.90 | 0.77 | 0.000 | 28.4 |
| `ladder/S2/logistic/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | -0.025 | 0.0012 | 5.1% | 1 | 2.71 | 0.78 | 0.000 | 34.4 |
| `ladder/S2/logistic/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | +0.082 | 0.0076 | 13.0% | 1 | 3.80 | 0.77 | 0.000 | 34.3 |
| `ladder/S2/logistic/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.093 | 0.0108 | 15.5% | 1 | 3.96 | 0.78 | 0.000 | 19.4 |
| `ladder/S2/logistic/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.018 | 0.0001 | 1.7% | 1 | 3.13 | 0.78 | 0.000 | 9.4 |
| `ladder/S2/mlp16x16/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.008 | 0.0251 | 21.6% | 4 | 3.23 | 0.94 | 0.000 | 11.4 |
| `ladder/S2/mlp16x16/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.050 | 0.0720 | 37.2% | 16 | 3.33 | 1.00 | 0.000 | 149.9 |
| `ladder/S2/mlp16x16/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | -0.003 | 0.0177 | 20.2% | 2 | 2.81 | 0.72 | 0.000 | 72.7 |
| `ladder/S2/mlp16x16/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.023 | 0.0720 | 37.2% | 16 | 3.30 | 1.00 | 0.000 | 40.0 |
| `ladder/S2/mlp16x16/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.013 | 0.1401 | 51.4% | 16 | 2.17 | 1.00 | 0.000 | 104.4 |
| `ladder/S2/mlp32x32/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.031 | 0.0720 | 37.2% | 32 | 3.53 | 1.00 | 0.000 | 68.1 |
| `ladder/S2/mlp32x32/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | -0.252 | 0.0717 | 42.1% | 2 | 1.71 | 0.51 | 0.000 | 58.9 |
| `ladder/S2/mlp32x32/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | -0.328 | 0.1011 | 50.0% | 3 | 1.45 | 0.68 | 0.000 | 15.5 |
| `ladder/S2/mlp32x32/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.020 | 0.0720 | 37.2% | 32 | 3.04 | 1.00 | 0.000 | 144.7 |
| `ladder/S2/mlp32x32/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.014 | 0.0720 | 37.2% | 32 | 3.83 | 1.00 | 0.000 | 120.1 |
| `ladder/S2/mlp64x64/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.054 | 0.0720 | 37.2% | 67 | 4.00 | 0.83 | 0.000 | 90.4 |
| `ladder/S2/mlp64x64/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.029 | 0.0720 | 37.2% | 64 | 3.83 | 1.00 | 0.000 | 124.5 |
| `ladder/S2/mlp64x64/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | +0.018 | 0.0737 | 37.6% | 64 | 3.20 | 0.99 | 0.000 | 186.3 |
| `ladder/S2/mlp64x64/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.019 | 0.0756 | 37.8% | 64 | 3.11 | 1.00 | 0.000 | 297.9 |
| `ladder/S2/mlp64x64/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.023 | 0.0720 | 37.2% | 64 | 3.86 | 1.00 | 0.000 | 170.4 |
| `main/S2/mlp16/original/weights/K1/none/A/seed0/try0` | `ok` | False | 0 | +0.217 | 0.0673 | 36.4% | 3 | 10.60 | 0.82 | 0.000 | 38.9 |
| `main/S2/mlp16/original/weights/K1/none/A/seed0/try1` | `ok` | False | 0 | +0.204 | 0.0654 | 36.0% | 5 | 12.14 | 0.94 | 0.000 | 15.3 |
| `main/S2/mlp16/original/weights/K1/none/A/seed0/try2` | `ok` | False | 0 | +0.238 | 0.0719 | 37.2% | 4 | 10.67 | 0.83 | 0.000 | 42.5 |
| `main/S2/mlp16/original/weights/K1/none/A/seed1/try0` | `ok` | False | 0 | +0.253 | 0.0720 | 37.2% | 10 | 11.93 | 0.94 | 0.000 | 25.9 |
| `main/S2/mlp16/original/weights/K1/none/A/seed1/try1` | `ok` | False | 0 | +0.253 | 0.0720 | 37.2% | 10 | 11.93 | 0.94 | 0.000 | 37.1 |
| `main/S2/mlp16/original/weights/K1/none/A/seed1/try2` | `ok` | False | 0 | +0.206 | 0.0528 | 32.9% | 3 | 11.05 | 0.87 | 0.000 | 34.0 |
| `main/S2/mlp16/original/weights/K1/none/A/seed2/try0` | `ok` | False | 0 | +0.202 | 0.0552 | 33.7% | 2 | 9.27 | 0.71 | 0.000 | 53.0 |
| `main/S2/mlp16/original/weights/K1/none/A/seed2/try1` | `ok` | False | 0 | +0.202 | 0.0552 | 33.7% | 2 | 9.27 | 0.71 | 0.000 | 57.7 |
| `main/S2/mlp16/original/weights/K1/none/A/seed2/try2` | `ok` | False | 0 | +0.240 | 0.0720 | 37.2% | 4 | 9.77 | 0.75 | 0.000 | 27.9 |
| `main/S2/mlp16/original/weights/K1/none/A/seed3/try0` | `ok` | False | 0 | +0.096 | 0.0099 | 14.7% | 1 | 6.78 | 0.64 | 0.000 | 44.7 |
| `main/S2/mlp16/original/weights/K1/none/A/seed3/try1` | `ok` | False | 0 | +0.096 | 0.0099 | 14.7% | 1 | 6.78 | 0.64 | 0.000 | 38.1 |
| `main/S2/mlp16/original/weights/K1/none/A/seed3/try2` | `ok` | False | 0 | +0.096 | 0.0099 | 14.7% | 1 | 6.78 | 0.64 | 0.000 | 40.6 |
| `main/S2/mlp16/original/weights/K1/none/A/seed4/try0` | `ok` | False | 0 | +0.245 | 0.0720 | 37.2% | 5 | 8.53 | 0.75 | 0.000 | 32.3 |
| `main/S2/mlp16/original/weights/K1/none/A/seed4/try1` | `ok` | False | 0 | +0.245 | 0.0720 | 37.2% | 5 | 8.53 | 0.75 | 0.000 | 43.8 |
| `main/S2/mlp16/original/weights/K1/none/A/seed4/try2` | `ok` | False | 0 | +0.188 | 0.0481 | 31.6% | 3 | 7.82 | 0.69 | 0.000 | 60.5 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.051 | 0.0688 | 36.3% | 6 | 6.96 | 0.97 | 0.000 | 8.2 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed0/try1` | `ok` | False | 0 | -0.055 | 0.1028 | 50.0% | 7 | 6.20 | 0.98 | 0.000 | 15.1 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed0/try2` | `ok` | False | 0 | +0.056 | 0.0071 | 12.5% | 2 | 6.15 | 0.78 | 0.000 | 90.0 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.043 | 0.0015 | 5.0% | 3 | 6.02 | 0.87 | 0.000 | 90.5 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed1/try1` | `ok` | False | 0 | +0.002 | 0.0009 | 3.7% | 2 | 5.79 | 0.68 | 0.000 | 55.9 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed1/try2` | `ok` | False | 0 | +0.068 | 0.0720 | 37.2% | 16 | 6.62 | 1.00 | 0.000 | 48.8 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | +0.054 | 0.0035 | 7.8% | 2 | 5.21 | 0.71 | 0.000 | 116.5 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed2/try1` | `ok` | False | 0 | +0.010 | 0.0005 | 2.6% | 1 | 6.37 | 0.64 | 0.000 | 87.9 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed2/try2` | `ok` | False | 0 | +0.093 | 0.0265 | 22.8% | 3 | 5.12 | 0.74 | 0.000 | 168.3 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.082 | 0.0133 | 17.3% | 2 | 4.06 | 0.70 | 0.000 | 67.3 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed3/try1` | `ok` | False | 0 | +0.116 | 0.0720 | 37.2% | 5 | 5.58 | 0.96 | 0.000 | 10.1 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed3/try2` | `ok` | False | 0 | +0.077 | 0.0123 | 16.6% | 2 | 4.04 | 0.70 | 0.000 | 85.2 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | -0.079 | 0.0320 | 28.0% | 5 | 4.16 | 0.59 | 0.000 | 10.1 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed4/try1` | `ok` | False | 0 | +0.060 | 0.0415 | 29.2% | 7 | 5.30 | 0.96 | 0.000 | 11.8 |
| `main/S2/mlp16/original/weights/K2/+0.08/A/seed4/try2` | `ok` | False | 0 | +0.025 | 0.0008 | 3.8% | 7 | 4.50 | 0.97 | 0.000 | 13.6 |
| `manipulation/S2/mlp16/original/weights/K2/-0.20/A/seed0/try0` | `ok` | False | 0 | -0.222 | 0.0701 | 42.1% | 1 | 4.11 | 0.60 | 0.000 | 127.9 |
| `manipulation/S2/mlp16/original/weights/K2/-0.20/A/seed1/try0` | `ok` | False | 0 | -0.215 | 0.0569 | 37.6% | 1 | 3.46 | 0.49 | 0.000 | 135.3 |
| `manipulation/S2/mlp16/original/weights/K2/-0.20/A/seed2/try0` | `ok` | False | 0 | -0.176 | 0.0580 | 37.9% | 1 | 4.42 | 0.64 | 0.000 | 73.2 |
| `manipulation/S2/mlp16/original/weights/K2/-0.20/A/seed3/try0` | `ok` | False | 0 | -0.189 | 0.0641 | 40.1% | 1 | 3.34 | 0.64 | 0.000 | 80.1 |
| `manipulation/S2/mlp16/original/weights/K2/-0.20/A/seed4/try0` | `ok` | False | 0 | -0.428 | 0.1477 | 60.7% | 4 | 3.03 | 0.50 | 0.000 | 18.4 |
| `manipulation/S2/mlp16/original/weights/K2/-0.07/A/seed0/try0` | `ok` | False | 0 | -0.041 | 0.0349 | 28.7% | 3 | 5.16 | 0.80 | 0.000 | 77.6 |
| `manipulation/S2/mlp16/original/weights/K2/-0.07/A/seed1/try0` | `ok` | False | 0 | -0.080 | 0.0292 | 26.7% | 3 | 5.38 | 0.87 | 0.000 | 45.1 |
| `manipulation/S2/mlp16/original/weights/K2/-0.07/A/seed2/try0` | `ok` | False | 0 | -0.117 | 0.1597 | 62.8% | 7 | 6.34 | 0.99 | 0.000 | 12.5 |
| `manipulation/S2/mlp16/original/weights/K2/-0.07/A/seed3/try0` | `ok` | False | 0 | -0.070 | 0.0398 | 30.3% | 5 | 4.44 | 0.97 | 0.000 | 16.5 |
| `manipulation/S2/mlp16/original/weights/K2/-0.07/A/seed4/try0` | `ok` | False | 0 | -0.083 | 0.0219 | 22.7% | 3 | 2.12 | 0.42 | 0.000 | 84.5 |
| `manipulation/S2/mlp16/original/weights/K2/+0.23/A/seed0/try0` | `ok` | False | 0 | +0.135 | 0.0223 | 22.2% | 3 | 7.23 | 0.84 | 0.000 | 14.8 |
| `manipulation/S2/mlp16/original/weights/K2/+0.23/A/seed1/try0` | `ok` | False | 0 | +0.181 | 0.0421 | 29.7% | 3 | 9.67 | 0.84 | 0.000 | 99.4 |
| `manipulation/S2/mlp16/original/weights/K2/+0.23/A/seed2/try0` | `ok` | False | 0 | +0.227 | 0.0710 | 37.0% | 3 | 8.22 | 0.74 | 0.000 | 334.3 |
| `manipulation/S2/mlp16/original/weights/K2/+0.23/A/seed3/try0` | `ok` | False | 0 | +0.204 | 0.0575 | 34.2% | 4 | 4.81 | 0.74 | 0.000 | 156.4 |
| `manipulation/S2/mlp16/original/weights/K2/+0.23/A/seed4/try0` | `ok` | False | 0 | +0.107 | 0.0552 | 33.4% | 5 | 4.26 | 0.75 | 0.000 | 688.1 |
| `other_condition/S2/mlp16/original/weights/K2/+0.08/B/seed0/try0` | `ok` | False | 0 | +0.069 | 0.0720 | 37.2% | 7 | 6.54 | 0.98 | 0.000 | 322.2 |
| `other_condition/S2/mlp16/original/weights/K2/+0.08/B/seed1/try0` | `ok` | False | 0 | +0.087 | 0.0427 | 26.5% | 5 | 5.81 | 0.93 | 0.000 | 588.6 |
| `other_condition/S2/mlp16/original/weights/K2/+0.08/B/seed2/try0` | `ok` | False | 0 | +0.097 | 0.0646 | 35.8% | 4 | 6.73 | 0.96 | 0.000 | 409.1 |
| `other_condition/S2/mlp16/original/weights/K2/+0.08/B/seed3/try0` | `ok` | False | 0 | +0.182 | 0.0720 | 37.2% | 5 | 5.37 | 0.92 | 0.000 | 15.5 |
| `other_condition/S2/mlp16/original/weights/K2/+0.08/B/seed4/try0` | `ok` | False | 0 | +0.072 | 0.0720 | 37.2% | 16 | 5.93 | 1.00 | 0.000 | 136.9 |
| `pilot/S2/mlp16/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.091 | 0.0310 | 23.6% | 5 | 5.44 | 0.85 | 0.000 | 77.2 |
| `pilot/S2/mlp16/original/weights/K2/+0.08/A/seed0/try1` | `ok` | False | 0 | +0.031 | 0.0027 | 6.7% | 2 | 6.30 | 0.78 | 0.000 | 62.1 |
| `pilot/S2/mlp16/original/weights/K2/+0.08/A/seed0/try2` | `ok` | False | 0 | +0.079 | 0.0163 | 17.9% | 5 | 5.36 | 0.85 | 0.000 | 107.0 |
| `pilot/S2/mlp16/original/weights/K2/+0.08/B/seed0/try0` | `ok` | False | 0 | -0.157 | 0.1525 | 61.4% | 6 | 6.21 | 0.97 | 0.000 | 11.5 |
| `pilot/S2/mlp16/original/weights/K2/+0.08/B/seed0/try1` | `ok` | False | 0 | +0.083 | 0.0720 | 37.2% | 9 | 6.34 | 0.98 | 0.000 | 353.6 |
| `s1/S1/mlp16/original/weights/K1/none/A/seed0/try0` | `ok` | False | 0 | +0.154 | 0.0000 | 0.0% | 13 | 3.22 | 0.99 | 0.000 | 31.3 |
| `s1/S1/mlp16/original/weights/K1/none/A/seed1/try0` | `ok` | False | 0 | +0.203 | 0.0000 | 0.0% | 13 | 3.73 | 0.93 | 0.000 | 29.6 |
| `s1/S1/mlp16/original/weights/K1/none/A/seed2/try0` | `ok` | False | 0 | +0.190 | 0.0000 | 0.0% | 10 | 3.60 | 0.96 | 0.000 | 27.3 |
| `s1/S1/mlp16/original/weights/K1/none/A/seed3/try0` | `ok` | False | 0 | +0.153 | 0.0000 | 0.0% | 16 | 2.79 | 1.00 | 0.000 | 33.0 |
| `s1/S1/mlp16/original/weights/K1/none/A/seed4/try0` | `ok` | False | 0 | +0.050 | 0.0000 | 0.0% | 12 | 1.52 | 0.87 | 0.000 | 42.9 |
| `s3/S3/mlp16/original/weights/K2/+0.08/A/seed0/try0` | `ok` | False | 0 | +0.041 | 0.0615 | 39.5% | 5 | 5.73 | 0.92 | 0.000 | 10.6 |
| `s3/S3/mlp16/original/weights/K2/+0.08/A/seed1/try0` | `ok` | False | 0 | +0.049 | 0.0720 | 37.2% | 16 | 5.55 | 1.00 | 0.000 | 14.5 |
| `s3/S3/mlp16/original/weights/K2/+0.08/A/seed2/try0` | `ok` | False | 0 | +0.076 | 0.0720 | 37.2% | 16 | 7.02 | 1.00 | 0.000 | 93.1 |
| `s3/S3/mlp16/original/weights/K2/+0.08/A/seed3/try0` | `ok` | False | 0 | +0.102 | 0.0680 | 36.5% | 2 | 3.66 | 0.77 | 0.000 | 52.5 |
| `s3/S3/mlp16/original/weights/K2/+0.08/A/seed4/try0` | `ok` | False | 0 | +0.055 | 0.0138 | 15.2% | 3 | 2.09 | 0.47 | 0.000 | 65.8 |
| `s3/S3/mlp16/original/weights/K3/+0.30_-0.13/A/seed0/try0` | `ok` | False | 0 | +0.074 | 0.0059 | 11.4% | 23 | 136.79 | 0.08 | 0.000 | 954.4 |
| `s3/S3/mlp16/original/weights/K3/+0.30_-0.13/A/seed1/try0` | `ok` | False | 0 | +0.081 | 0.0082 | 12.4% | 26 | 174.29 | 0.03 | 0.000 | 547.7 |
| `s3/S3/mlp16/original/weights/K3/+0.30_-0.13/A/seed2/try0` | `ok` | False | 0 | +0.057 | 0.0078 | 12.1% | 28 | 84.92 | 0.05 | 0.000 | 802.0 |
| `s3/S3/mlp16/original/weights/K3/+0.30_-0.13/A/seed3/try0` | `ok` | False | 0 | +0.046 | 0.0716 | 37.0% | 26 | 15.19 | 0.29 | 0.000 | 16.2 |
| `s3/S3/mlp16/original/weights/K3/+0.30_-0.13/A/seed4/try0` | `ok` | False | 0 | +0.057 | 0.1992 | 78.3% | 8 | 8.95 | 0.88 | 0.000 | 12.8 |
