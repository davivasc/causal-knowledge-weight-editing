# Baselines without an LLM

Mean ± standard deviation over 5 seeds. Regret and fit are measured on 10,000 fresh patients; the true effect is exact (closed form). B3 penalty: 0.0001.

## Truth per scenario

| Scenario | True ATE | Harmed (τ < 0) | Effect, x3 > 0 | Effect, x3 ≤ 0 | Regret of treating everyone |
| --- | --- | --- | --- | --- | --- |
| S1 | +0.211 | 0.0% | +0.211 | +0.211 | 0.0000 |
| S2 | +0.085 | 36.9% | +0.300 | -0.131 | 0.0724 |
| S3 | +0.085 | 36.9% | +0.300 | -0.131 | 0.0724 |

Mean true effect among harmed patients (S2, S3): -0.194.

## S1, main target (MLP 16, 97 weights)

| Method | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, observational | Weights changed | L2 of Δ | Corr τ_f, τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0, original (100,000 observational) | -0.252 ± 0.005 | 0.2106 ± 0.0000 | 100.0% ± 0.0 | 0% | — | 0.739 ± 0.004 | 0.503 ± 0.000 | — | — | -0.966 ± 0.007 |
| B1, retrained on n observational (n = 1,000) | -0.248 ± 0.012 | 0.2106 ± 0.0000 | 100.0% ± 0.0 | 0% | — | 0.735 ± 0.016 | 0.508 ± 0.003 | — | — | -0.908 ± 0.039 |
| B1, retrained on n observational (n = 10,000) | -0.261 ± 0.006 | 0.2106 ± 0.0000 | 100.0% ± 0.0 | 0% | — | 0.744 ± 0.005 | 0.503 ± 0.000 | — | — | -0.954 ± 0.006 |
| B1, retrained on n observational (n = 100,000) | -0.252 ± 0.005 | 0.2106 ± 0.0000 | 100.0% ± 0.0 | 0% | — | 0.739 ± 0.004 | 0.503 ± 0.000 | — | — | -0.966 ± 0.007 |
| B2, fine-tune on 10,000 more observational | -0.253 ± 0.008 | 0.2106 ± 0.0000 | 100.0% ± 0.0 | 0% | — | 0.741 ± 0.007 | 0.503 ± 0.000 | 78 of 97 | 0.21 | -0.968 ± 0.010 |
| Treat everyone (no model) | — | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | — | — | — | — | — |
| B6, sign flip of the treatment column | 0.148 ± 0.007 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.767 ± 0.017 | 0.812 ± 0.025 | 16 of 97 | 3.46 | 0.562 ± 0.070 |
| B5, random edit (norm and entries of B3 K2), K2 | -0.243 ± 0.047 | 0.2039 ± 0.0065 | 97.0% ± 2.9 | 3% | — | 0.756 ± 0.025 | 0.532 ± 0.004 | 16 of 97 | 2.72 | -0.616 ± 0.078 |
| B7, output shift, weights untouched, K2 | 0.210 ± 0.003 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | — | — | — | — | -0.966 ± 0.007 |
| B7, output shift, weights untouched, K3 | 0.210 ± 0.003 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | — | — | — | — | -0.965 ± 0.006 |
| B3, optimized edit of the treatment column, K1 | -0.001 ± 0.000 | 0.1171 ± 0.0108 | 60.5% ± 4.0 | 44% | — | 0.684 ± 0.006 | 0.593 ± 0.005 | 16 of 97 | 0.98 | 0.435 ± 0.173 |
| B3, optimized edit of the treatment column, K2 | 0.205 ± 0.004 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.869 ± 0.020 | 1.008 ± 0.030 | 16 of 97 | 2.72 | 0.479 ± 0.036 |
| B3, optimized edit of the treatment column, K3 | 0.208 ± 0.004 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.877 ± 0.021 | 1.024 ± 0.032 | 16 of 97 | 2.79 | 0.475 ± 0.037 |
| B8, fine-tune on n trial patients (n = 50) | -0.050 ± 0.206 | 0.1263 ± 0.1153 | 60.0% ± 54.8 | 40% | — | 0.697 ± 0.062 | 0.594 ± 0.113 | 78 of 97 | 1.06 | -0.242 ± 0.857 |
| B8, fine-tune on n trial patients (n = 200) | 0.125 ± 0.221 | 0.0421 ± 0.0942 | 20.0% ± 44.7 | 80% | — | 0.618 ± 0.064 | 0.640 ± 0.088 | 97 of 97 | 1.99 | 0.522 ± 0.833 |
| B8, fine-tune on n trial patients (n = 1,000) | 0.167 ± 0.043 | 0.0003 ± 0.0006 | 0.4% ± 0.9 | 100% | — | 0.578 ± 0.003 | 0.629 ± 0.022 | 97 of 97 | 1.62 | 0.935 ± 0.013 |
| B4, trained on 100,000 trial patients | 0.210 ± 0.004 | 0.0000 ± 0.0000 | 0.0% ± 0.0 | 100% | — | 0.573 ± 0.000 | 0.649 ± 0.003 | — | — | 0.984 ± 0.005 |

## S2, main target (MLP 16, 97 weights)

| Method | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, observational | Weights changed | L2 of Δ | Corr τ_f, τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0, original (100,000 observational) | -0.354 ± 0.004 | 0.0922 ± 0.0026 | 48.0% ± 0.8 | 0% | -0.650 ± 0.003 | 0.730 ± 0.005 | 0.417 ± 0.000 | — | — | 0.905 ± 0.006 |
| B1, retrained on n observational (n = 1,000) | -0.357 ± 0.019 | 0.1597 ± 0.0000 | 62.8% ± 0.0 | -73% | -0.467 ± 0.030 | 0.741 ± 0.019 | 0.456 ± 0.008 | — | — | 0.587 ± 0.127 |
| B1, retrained on n observational (n = 10,000) | -0.351 ± 0.004 | 0.0942 ± 0.0038 | 48.6% ± 1.0 | -2% | -0.649 ± 0.005 | 0.727 ± 0.002 | 0.419 ± 0.000 | — | — | 0.900 ± 0.008 |
| B1, retrained on n observational (n = 100,000) | -0.354 ± 0.004 | 0.0922 ± 0.0026 | 48.0% ± 0.8 | 0% | -0.650 ± 0.003 | 0.730 ± 0.005 | 0.417 ± 0.000 | — | — | 0.905 ± 0.006 |
| B2, fine-tune on 10,000 more observational | -0.347 ± 0.006 | 0.0893 ± 0.0023 | 47.3% ± 0.6 | 3% | -0.649 ± 0.007 | 0.724 ± 0.005 | 0.417 ± 0.000 | 97 of 97 | 0.18 | 0.914 ± 0.008 |
| Treat everyone (no model) | — | 0.0720 ± 0.0000 | 37.2% ± 0.0 | 22% | — | — | — | — | — | — |
| B6, sign flip of the treatment column | 0.206 ± 0.025 | 0.0675 ± 0.0082 | 36.2% ± 1.8 | 27% | 0.175 ± 0.048 | 1.126 ± 0.131 | 1.272 ± 0.186 | 16 of 97 | 12.13 | 0.329 ± 0.130 |
| B5, random edit (norm and entries of B3 K2), K2 | -0.379 ± 0.025 | 0.1059 ± 0.0087 | 50.7% ± 2.2 | -15% | -0.631 ± 0.013 | 0.767 ± 0.022 | 0.447 ± 0.006 | 16 of 97 | 1.96 | 0.866 ± 0.022 |
| B7, output shift, weights untouched, K2 | 0.086 ± 0.007 | 0.0116 ± 0.0009 | 15.2% ± 0.7 | 88% | -0.209 ± 0.009 | — | — | — | — | 0.905 ± 0.006 |
| B7, output shift, weights untouched, K3 | 0.089 ± 0.005 | 0.0145 ± 0.0010 | 16.6% ± 0.7 | 84% | -0.174 ± 0.004 | — | — | — | — | 0.893 ± 0.006 |
| B3, optimized edit of the treatment column, K1 | 0.001 ± 0.004 | 0.0024 ± 0.0012 | 5.3% ± 1.5 | 98% | -0.248 ± 0.009 | 0.718 ± 0.011 | 0.659 ± 0.014 | 16 of 97 | 1.50 | 0.905 ± 0.006 |
| B3, optimized edit of the treatment column, K2 | 0.079 ± 0.004 | 0.0080 ± 0.0012 | 13.0% ± 1.0 | 91% | -0.105 ± 0.011 | 0.798 ± 0.016 | 0.801 ± 0.021 | 16 of 97 | 1.96 | 0.803 ± 0.013 |
| B3, optimized edit of the treatment column, K3 | 0.048 ± 0.004 | 0.0029 ± 0.0016 | 7.4% ± 2.1 | 97% | -0.193 ± 0.005 | 0.771 ± 0.013 | 0.759 ± 0.020 | 16 of 97 | 4.62 | 0.863 ± 0.013 |
| B8, fine-tune on n trial patients (n = 50) | -0.193 ± 0.147 | 0.0529 ± 0.0357 | 33.1% ± 13.9 | 43% | -0.495 ± 0.140 | 0.660 ± 0.066 | 0.469 ± 0.049 | 58 of 97 | 0.60 | 0.917 ± 0.020 |
| B8, fine-tune on n trial patients (n = 200) | -0.009 ± 0.101 | 0.0154 ± 0.0071 | 17.1% ± 5.3 | 83% | -0.291 ± 0.125 | 0.570 ± 0.013 | 0.525 ± 0.057 | 97 of 97 | 1.31 | 0.943 ± 0.036 |
| B8, fine-tune on n trial patients (n = 1,000) | 0.049 ± 0.031 | 0.0024 ± 0.0021 | 6.1% ± 3.5 | 98% | -0.247 ± 0.033 | 0.549 ± 0.004 | 0.543 ± 0.018 | 97 of 97 | 1.13 | 0.990 ± 0.006 |
| B4, trained on 100,000 trial patients | 0.084 ± 0.003 | 0.0001 ± 0.0001 | 1.3% ± 0.7 | 100% | -0.200 ± 0.005 | 0.543 ± 0.000 | 0.558 ± 0.002 | — | — | 0.997 ± 0.001 |

## S3, main target (MLP 16, 97 weights)

| Method | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, observational | Weights changed | L2 of Δ | Corr τ_f, τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0, original (100,000 observational) | -0.281 ± 0.005 | 0.1043 ± 0.0022 | 51.2% ± 0.6 | 0% | -0.429 ± 0.004 | 0.687 ± 0.004 | 0.463 ± 0.000 | — | — | 0.769 ± 0.014 |
| B1, retrained on n observational (n = 1,000) | -0.295 ± 0.023 | 0.1597 ± 0.0000 | 62.8% ± 0.0 | -53% | -0.341 ± 0.032 | 0.719 ± 0.015 | 0.484 ± 0.005 | — | — | 0.298 ± 0.122 |
| B1, retrained on n observational (n = 10,000) | -0.287 ± 0.003 | 0.1151 ± 0.0046 | 53.9% ± 1.2 | -10% | -0.432 ± 0.010 | 0.688 ± 0.004 | 0.465 ± 0.001 | — | — | 0.744 ± 0.025 |
| B1, retrained on n observational (n = 100,000) | -0.281 ± 0.005 | 0.1043 ± 0.0022 | 51.2% ± 0.6 | 0% | -0.429 ± 0.004 | 0.687 ± 0.004 | 0.463 ± 0.000 | — | — | 0.769 ± 0.014 |
| B2, fine-tune on 10,000 more observational | -0.288 ± 0.006 | 0.1063 ± 0.0009 | 51.7% ± 0.2 | -2% | -0.437 ± 0.011 | 0.693 ± 0.005 | 0.463 ± 0.000 | 97 of 97 | 0.11 | 0.762 ± 0.019 |
| Treat everyone (no model) | — | 0.0720 ± 0.0000 | 37.2% ± 0.0 | 31% | — | — | — | — | — | — |
| B6, sign flip of the treatment column | 0.097 ± 0.059 | 0.0827 ± 0.0422 | 42.2% ± 15.7 | 21% | 0.100 ± 0.066 | 0.782 ± 0.056 | 0.754 ± 0.094 | 16 of 97 | 11.12 | 0.169 ± 0.243 |
| B5, random edit (norm and entries of B3 K2), K2 | -0.282 ± 0.024 | 0.1080 ± 0.0052 | 51.7% ± 1.4 | -4% | -0.413 ± 0.023 | 0.704 ± 0.014 | 0.480 ± 0.005 | 16 of 97 | 1.73 | 0.731 ± 0.025 |
| B7, output shift, weights untouched, K2 | 0.085 ± 0.007 | 0.0302 ± 0.0019 | 24.9% ± 1.0 | 71% | -0.064 ± 0.007 | — | — | — | — | 0.769 ± 0.014 |
| B7, output shift, weights untouched, K3 | 0.089 ± 0.005 | 0.0146 ± 0.0014 | 17.2% ± 0.8 | 86% | -0.132 ± 0.002 | — | — | — | — | 0.833 ± 0.008 |
| B3, optimized edit of the treatment column, K1 | 0.001 ± 0.003 | 0.0154 ± 0.0028 | 18.6% ± 1.8 | 85% | -0.130 ± 0.010 | 0.682 ± 0.009 | 0.614 ± 0.009 | 16 of 97 | 1.28 | 0.880 ± 0.009 |
| B3, optimized edit of the treatment column, K2 | 0.080 ± 0.003 | 0.0260 ± 0.0100 | 21.4% ± 3.2 | 75% | -0.013 ± 0.012 | 0.741 ± 0.012 | 0.724 ± 0.013 | 16 of 97 | 1.73 | 0.709 ± 0.030 |
| B3, optimized edit of the treatment column, K3 | 0.034 ± 0.002 | 0.0043 ± 0.0020 | 8.9% ± 2.0 | 96% | -0.159 ± 0.006 | 0.718 ± 0.014 | 0.699 ± 0.020 | 16 of 97 | 4.10 | 0.839 ± 0.007 |
| B8, fine-tune on n trial patients (n = 50) | -0.146 ± 0.184 | 0.0707 ± 0.0448 | 38.2% ± 17.9 | 32% | -0.309 ± 0.166 | 0.648 ± 0.052 | 0.517 ± 0.075 | 39 of 97 | 0.55 | 0.806 ± 0.058 |
| B8, fine-tune on n trial patients (n = 200) | -0.006 ± 0.085 | 0.0271 ± 0.0210 | 23.2% ± 11.4 | 74% | -0.193 ± 0.091 | 0.580 ± 0.011 | 0.545 ± 0.033 | 97 of 97 | 1.22 | 0.890 ± 0.030 |
| B8, fine-tune on n trial patients (n = 1,000) | 0.091 ± 0.019 | 0.0043 ± 0.0033 | 8.4% ± 3.1 | 96% | -0.119 ± 0.032 | 0.552 ± 0.003 | 0.571 ± 0.008 | 97 of 97 | 1.22 | 0.949 ± 0.025 |
| B4, trained on 100,000 trial patients | 0.084 ± 0.003 | 0.0001 ± 0.0001 | 1.3% ± 0.7 | 100% | -0.200 ± 0.005 | 0.545 ± 0.000 | 0.574 ± 0.002 | — | — | 0.997 ± 0.001 |

## Arm-level predictions in S2 (mean over the evaluation patients)

The stated effect constrains f(x, 1) − f(x, 0), not the two levels. The original model
is wrong in both arms; an edit of the treatment column can only move f(x, 1).

| Model | Mean f(x, 0) | Mean f(x, 1) | Log-loss on trial data |
| --- | --- | --- | --- |
| Truth | 0.500 | 0.585 | — |
| B0, original (100,000 observational) | 0.754 ± 0.007 | 0.399 ± 0.009 | 0.730 ± 0.005 |
| B3, optimized edit of the treatment column, K1 | 0.754 ± 0.007 | 0.755 ± 0.009 | 0.718 ± 0.011 |
| B3, optimized edit of the treatment column, K2 | 0.754 ± 0.007 | 0.833 ± 0.009 | 0.798 ± 0.016 |
| B3, optimized edit of the treatment column, K3 | 0.754 ± 0.007 | 0.801 ± 0.007 | 0.771 ± 0.013 |
| B8, fine-tune on n trial patients (n = 1,000) | 0.531 ± 0.026 | 0.581 ± 0.017 | 0.549 ± 0.004 |
| B4, trained on 100,000 trial patients | 0.500 ± 0.009 | 0.584 ± 0.007 | 0.543 ± 0.000 |

## Bias of the original model, τ_f(x) − τ(x), by quintile of x3

| Scenario | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | --- | --- | --- | --- | --- |
| S1 | -0.46 | -0.46 | -0.46 | -0.47 | -0.46 |
| S2 | -0.41 | -0.51 | -0.51 | -0.44 | -0.34 |
| S3 | -0.13 | -0.37 | -0.49 | -0.48 | -0.37 |

## S2 against S3 (regret)

| Method | S2 | S3 |
| --- | --- | --- |
| B0, original (100,000 observational) | 0.0922 ± 0.0026 | 0.1043 ± 0.0022 |
| Treat everyone (no model) | 0.0720 ± 0.0000 | 0.0720 ± 0.0000 |
| B6, sign flip of the treatment column | 0.0675 ± 0.0082 | 0.0827 ± 0.0422 |
| B7, output shift, weights untouched, K2 | 0.0116 ± 0.0009 | 0.0302 ± 0.0019 |
| B7, output shift, weights untouched, K3 | 0.0145 ± 0.0010 | 0.0146 ± 0.0014 |
| B3, optimized edit of the treatment column, K1 | 0.0024 ± 0.0012 | 0.0154 ± 0.0028 |
| B3, optimized edit of the treatment column, K2 | 0.0080 ± 0.0012 | 0.0260 ± 0.0100 |
| B3, optimized edit of the treatment column, K3 | 0.0029 ± 0.0016 | 0.0043 ± 0.0020 |
| B4, trained on 100,000 trial patients | 0.0001 ± 0.0001 | 0.0001 ± 0.0001 |

## How close B3 gets to the stated numbers (largest error over the stated effects)

| Scenario | K1 | K2 | K3 |
| --- | --- | --- | --- |
| S1 | 0.000 ± 0.000 | 0.006 ± 0.001 | 0.006 ± 0.002 |
| S2 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.092 ± 0.007 |
| S3 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.134 ± 0.009 |

## Ladder of targets (S2, K2, regret)

| Target | Parameters | B0 | Treat everyone | B6 | B7 | B3 | B3 target error | B3 weights changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 6 | 0.0901 ± 0.0008 | 0.0720 ± 0.0000 | 0.1416 ± 0.0008 | 0.0122 ± 0.0005 | 0.0126 ± 0.0015 | 0.003 ± 0.000 | 2 |
| mlp16 | 97 | 0.0922 ± 0.0026 | 0.0720 ± 0.0000 | 0.0675 ± 0.0082 | 0.0116 ± 0.0009 | 0.0080 ± 0.0012 | 0.001 ± 0.000 | 16 |
| mlp16x16 | 369 | 0.0923 ± 0.0050 | 0.0720 ± 0.0000 | 0.0736 ± 0.0201 | 0.0103 ± 0.0011 | 0.0095 ± 0.0018 | 0.001 ± 0.000 | 16 |
| mlp32x32 | 1,249 | 0.0934 ± 0.0030 | 0.0720 ± 0.0000 | 0.0719 ± 0.0004 | 0.0110 ± 0.0015 | 0.0088 ± 0.0019 | 0.001 ± 0.000 | 32 |
| mlp64x64 | 4,545 | 0.0944 ± 0.0035 | 0.0720 ± 0.0000 | 0.0701 ± 0.0042 | 0.0106 ± 0.0011 | 0.0097 ± 0.0019 | 0.002 ± 0.000 | 64 |

## B3 across the penalty grid (mean over seeds)

| Scenario | Knowledge | Penalty | Largest target error (worst seed) | Regret | L2 of Δ |
| --- | --- | --- | --- | --- | --- |
| S2 | K1 | 0.0001 | 0.001 | 0.0024 | 1.50 |
| S2 | K1 | 0.0003 | 0.003 | 0.0025 | 1.49 |
| S2 | K1 | 0.001 | 0.008 | 0.0027 | 1.47 |
| S2 | K1 | 0.003 | 0.023 | 0.0035 | 1.40 |
| S2 | K1 | 0.01 | 0.062 | 0.0073 | 1.23 |
| S2 | K2 | 0.0001 | 0.001 | 0.0080 | 1.96 |
| S2 | K2 | 0.0003 | 0.004 | 0.0075 | 1.94 |
| S2 | K2 | 0.001 | 0.013 | 0.0061 | 1.89 |
| S2 | K2 | 0.003 | 0.035 | 0.0039 | 1.77 |
| S2 | K2 | 0.01 | 0.085 | 0.0023 | 1.52 |
| S2 | K3 | 0.0001 | 0.099 | 0.0029 | 4.62 |
| S2 | K3 | 0.0003 | 0.103 | 0.0026 | 3.94 |
| S2 | K3 | 0.001 | 0.110 | 0.0034 | 1.92 |
| S2 | K3 | 0.003 | 0.116 | 0.0027 | 1.72 |
| S2 | K3 | 0.01 | 0.127 | 0.0022 | 1.57 |
| S3 | K1 | 0.0001 | 0.001 | 0.0154 | 1.28 |
| S3 | K1 | 0.0003 | 0.002 | 0.0157 | 1.27 |
| S3 | K1 | 0.001 | 0.007 | 0.0172 | 1.25 |
| S3 | K1 | 0.003 | 0.019 | 0.0210 | 1.19 |
| S3 | K1 | 0.01 | 0.052 | 0.0314 | 1.04 |
| S3 | K2 | 0.0001 | 0.001 | 0.0260 | 1.73 |
| S3 | K2 | 0.0003 | 0.004 | 0.0245 | 1.72 |
| S3 | K2 | 0.001 | 0.012 | 0.0201 | 1.67 |
| S3 | K2 | 0.003 | 0.030 | 0.0111 | 1.57 |
| S3 | K2 | 0.01 | 0.075 | 0.0123 | 1.33 |
| S3 | K3 | 0.0001 | 0.144 | 0.0043 | 4.10 |
| S3 | K3 | 0.0003 | 0.149 | 0.0037 | 3.20 |
| S3 | K3 | 0.001 | 0.153 | 0.0025 | 2.16 |
| S3 | K3 | 0.003 | 0.162 | 0.0026 | 1.73 |
| S3 | K3 | 0.01 | 0.181 | 0.0069 | 1.41 |

## Sanity checks

| Check | Result | Value |
| --- | --- | --- |
| Fraction harmed in S2 is within 30-45% | pass | 36.9% |
| B6 closes less than half of the B0→B3 regret distance in S2 | pass | 29% |
| B1 implied ATE keeps its sign at every n (S1, S2, S3) | pass | all negative |
| B1 regret in S2 does not improve with n (1,000 → 10,000 → 100,000) | FAIL | 0.160, 0.094, 0.092 |
| B1 regret in S2 is flat from 10,000 to 100,000 patients | pass | 0.094 → 0.092 |
| B1 at 100,000 patients is still worse than treating everyone in S2 | pass | 0.092 vs 0.072 |
| B1 implied ATE in S2 moves by less than 0.02 across n | pass | -0.357, -0.351, -0.354 |
| B2 does not improve on B0 in S2 | pass | 0.0893 ± 0.0023 |
| B4 regret is near zero in S2 | pass | 0.0001 ± 0.0001 |
| B5 (random edit) does not fix S2 | pass | 0.1059 ± 0.0087 |
| B3 improves fit on trial data | FAIL | 0.730 → 0.798 |
| B3 worsens fit on observational data | pass | 0.417 → 0.801 |
| No negative regret in any run | pass | min 0.0000 |
| Monte Carlo truth (400 draws) gives the same B0 regret as the exact truth | pass | 0.0922 vs 0.0922 |
