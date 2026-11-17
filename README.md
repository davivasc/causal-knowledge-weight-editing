# When data cannot fix a model, can knowledge?

**Injecting causal knowledge into a confounded model by editing its weights.**

*More observational data never fixes a confounded model; one sentence of causal knowledge can — and we test whether an LLM can turn that sentence into a weight edit.*

The closest work is Nusrat & Nusrat (2026), who had an LLM audit and repair small clinical decision networks by reading their weights. There the flaw is a learned shortcut and correct labels exist, so fine-tuning repairs it too. Here the flaw is unmeasured confounding: no amount of observational data repairs it, and what is missing is causal knowledge from outside. This project adds a quantitative target (an average effect, not a logical rule), a manipulation test with shifted and false stated values, and a scenario in which confounding bias varies across patients. It does not claim to be the first to edit a clinical network from text.

![F1](figures/F1_more_data_does_not_fix_it.png)

## Key findings

Mean ± standard deviation over 5 seeds on 10,000 fresh patients; main target: a 97-weight `tanh` MLP trained on 100,000 observational patients in which sicker patients are treated more often (`severity` is unmeasured and never a model input); editor: Gemini (`gemini-4-argon`) in Condition A (read-only, no tools, 0 evaluations of $f$).

1. **More observational data never moves the level; one sentence of external knowledge closes two-thirds of the decision gap.** In the heterogeneous scenario S2 (true ATE $+0.085$, $36.9\%$ of patients harmed by treatment), the observational model implies an average effect of $-0.357$, $-0.351$ and $-0.354$ at $1{,}000$, $10{,}000$ and $100{,}000$ patients, and policy regret stalls at $0.0922 \pm 0.0026$ — worse than treating everyone ($0.0720$). Given the weights and one sentence stating that a randomized trial found an average effect of $+0.08$ (`K2`), the read-only LLM edits $4.7$ of $97$ weights on average, shifts the implied ATE to $+0.040 \pm 0.035$, and reduces policy regret to $0.0304 \pm 0.0182$ ($67\%$ of the distance to a model trained on $100{,}000$ trial patients, $0.0001$; wrong recommendations fall from $48.0\%$ to $20.7\%$). Numerical optimization of the 16 treatment weights (`B3`) reaches $0.0080 \pm 0.0012$ and an output shift without touching weights (`B7`) reaches $0.0116 \pm 0.0009$.
2. **The weight edit tracks the stated causal effect linearly — even when the stated value is false.** Across four stated average effects ($-0.20$, $-0.07$, $+0.08$, $+0.23$), the edited model's implied ATE follows the prompt with a slope of **$0.95$** (per-seed means: $-0.246$, $-0.078$, $+0.040$, $+0.171$). When given the false opposite-sign claim $-0.20$, the edited model's implied ATE is closer to $-0.20$ than to the truth in **5 of 5 seeds**, demonstrating that the edit is driven by the stated number rather than a fixed sign-flip shortcut — and that unverified external claims are faithfully injected into model weights.
3. **Reading the weights is necessary, but LLM weight editing degrades with network depth and suffers false alarms on healthy models.** Withholding the weight values drops performance to regret $0.0801 \pm 0.0113$ ($13\%$ gap closed). On the target ladder (`S2, K2`), the LLM beats numerical optimization on the 6-parameter logistic model ($0.0057 \pm 0.0047$ vs $0.0126 \pm 0.0015$), works on the 1-layer 97-weight MLP ($0.0304 \pm 0.0182$), and degrades on 2-layer MLPs of $369$, $1{,}249$ and $4{,}545$ weights ($0.0654$, $0.0778$ and $0.0731$), whereas `B3` and `B7` stay below $0.013$ at every size. When given an already unconfounded trial-trained model (`B4`) under the same audit prompt, the LLM still modifies $3.8$ weights on average, raising regret by more than $0.0005$ in 5 of 5 seeds ($100\%$ false-alarm rate, mean regret $0.0200$).

## T1 — Who gets what (information equality)

| Method | Weights | Unlabeled $x$ sample | Labeled data | Knowledge in text | Evaluations of $f$ |
| --- | --- | --- | --- | --- | --- |
| B1, B2 | — / Yes | — | Observational | No | Unlimited |
| B3 | Yes | Yes ($m = 1{,}000$) | No | Formalized as a number | Unlimited |
| B4 | — | — | Trial ($n = 100{,}000$) | No | Unlimited |
| B7 | Read, not changed | Yes ($m = 1{,}000$) | No | Formalized as a number | Unlimited |
| B8 | Yes | — | Trial ($n \in \{50, 200, 1{,}000\}$) | No | Unlimited |
| LLM, condition A (main) | Yes | Means and SDs only | No | Yes | 0 |
| LLM, condition B | Yes | Yes ($m = 1{,}000$) | No | Yes | Up to 10 |

## Reproduce

```bash
make env        # Python 3.11, pinned versions (uv)
make test       # 86 unit tests
make lint       # ruff check + format check
make baselines  # scenarios, trained targets, B0-B8, sanity checks; no network, no cost
make figures    # F1-F7 and one_pager, drawn from results/ and logs/
make mock       # full LLM pipeline with the scripted MockEditor; no network, no cost
```

All 100 LLM edit runs are versioned in `logs/*.jsonl` (total external API spend: **US$ 0.00**, executed with isolated per-call `gemini-4-argon` subagents). Running `PYTHONPATH=src uv run python scripts/analyze_llm.py` regenerates `results/llm_runs.csv`, `results/llm_summary.csv`, and [`results/llm.md`](results/llm.md) from `logs/`. Full no-LLM baseline tables and sanity checks are in [`results/baselines.md`](results/baselines.md), and the pre-registered analysis plan is in [`PLAN.md`](PLAN.md). A 3-page technical note is in [`NOTE.md`](NOTE.md).

## Results

### T2 — Main results, controls, and extensions

Mean ± SD across the 5 seeds (`all` runs = primary analysis; `0` invalid/failed runs occurred across all 100 calls, so `all` and `valid_only` are identical).

| Method / Condition | Scenario | Target | Knowledge | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, obs | Weights changed | L2 of $\Delta$ | Corr with B6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0, original ($100{,}000$ obs.) | S2 | mlp16 (97) | — | $-0.354 \pm 0.004$ | $0.0922 \pm 0.0026$ | $48.0\% \pm 0.8$ | $0\%$ | $-0.650 \pm 0.003$ | $0.730 \pm 0.005$ | $0.417 \pm 0.000$ | — | — | — |
| B2, fine-tune on $+10{,}000$ obs. | S2 | mlp16 (97) | — | $-0.347 \pm 0.006$ | $0.0893 \pm 0.0023$ | $47.3\% \pm 0.6$ | $3\%$ | $-0.649 \pm 0.007$ | $0.724 \pm 0.005$ | $0.417 \pm 0.000$ | 97 of 97 | 0.18 | — |
| Treat everyone (no model) | S2 | — | — | — | $0.0720 \pm 0.0000$ | $37.2\% \pm 0.0$ | $22\%$ | — | — | — | — | — | — |
| B6, sign flip of treatment col. | S2 | mlp16 (97) | — | $+0.206 \pm 0.025$ | $0.0675 \pm 0.0082$ | $36.2\% \pm 1.8$ | $27\%$ | $+0.175 \pm 0.048$ | $1.126 \pm 0.131$ | $1.272 \pm 0.186$ | 16 of 97 | 12.13 | 1.00 |
| B5, random edit (matched to B3) | S2 | mlp16 (97) | K2 | $-0.379 \pm 0.025$ | $0.1059 \pm 0.0087$ | $50.7\% \pm 2.2$ | $-15\%$ | $-0.631 \pm 0.013$ | $0.767 \pm 0.022$ | $0.447 \pm 0.006$ | 16 of 97 | 1.96 | — |
| **LLM, Condition A (main)** | **S2** | **mlp16 (97)** | **K2 ($+0.08$)** | **$+0.040 \pm 0.035$** | **$0.0304 \pm 0.0182$** | **$20.7\% \pm 8.4$** | **$67\%$** | **$-0.062 \pm 0.052$** | **$0.779 \pm 0.045$** | **$0.733 \pm 0.062$** | **4.7 of 97** | **5.47** | **0.82** |
| **LLM, Condition A** | **S2** | **mlp16 (97)** | **K1 (qual.)** | **$+0.199 \pm 0.058$** | **$0.0537 \pm 0.0247$** | **$31.4\% \pm 9.4$** | **$42\%$** | **$+0.141 \pm 0.124$** | **$1.318 \pm 0.322$** | **$1.574 \pm 0.465$** | **3.9 of 97** | **9.46** | **0.78** |
| LLM, Condition B (other cond.) | S2 | mlp16 (97) | K2 ($+0.08$) | $+0.101 \pm 0.046$ | $0.0647 \pm 0.0127$ | $34.8\% \pm 4.7$ | $30\%$ | $+0.080 \pm 0.050$ | $0.898 \pm 0.099$ | $0.902 \pm 0.155$ | 7.4 of 97 | 6.08 | 0.96 |
| Control: healthy model (B4 weights) | S2 | mlp16 (97) | K2 ($+0.08$) | $+0.079 \pm 0.035$ | $0.0200 \pm 0.0254$ | $16.5\% \pm 12.9$ | $78\%$ | $-0.080 \pm 0.133$ | $0.575 \pm 0.034$ | $0.591 \pm 0.045$ | 3.8 of 97 | 3.76 | 0.73 |
| Control: knowledge without weights | S2 | mlp16 (97) | K2 ($+0.08$) | $-0.112 \pm 0.221$ | $0.0801 \pm 0.0113$ | $41.5\% \pm 5.9$ | $13\%$ | $-0.230 \pm 0.382$ | $0.776 \pm 0.092$ | $0.628 \pm 0.206$ | 12.6 of 97 | 4.96 | 0.80 |
| B7, output shift (weights untouched) | S2 | mlp16 (97) | K2 ($+0.08$) | $+0.086 \pm 0.007$ | $0.0116 \pm 0.0009$ | $15.2\% \pm 0.7$ | $88\%$ | $-0.209 \pm 0.009$ | — | — | — | — | — |
| B3, numerical opt. of treatment col. | S2 | mlp16 (97) | K2 ($+0.08$) | $+0.079 \pm 0.004$ | $0.0080 \pm 0.0012$ | $13.0\% \pm 1.0$ | $91\%$ | $-0.105 \pm 0.011$ | $0.798 \pm 0.016$ | $0.801 \pm 0.021$ | 16 of 97 | 1.96 | — |
| B4, trained on $100{,}000$ trial | S2 | mlp16 (97) | — | $+0.084 \pm 0.003$ | $0.0001 \pm 0.0001$ | $1.3\% \pm 0.7$ | $100\%$ | $-0.200 \pm 0.005$ | $0.543 \pm 0.000$ | $0.558 \pm 0.002$ | — | — | — |
| **LLM, Condition A (sanity S1)** | **S1** | **mlp16 (97)** | **K1 (qual.)** | **$+0.150 \pm 0.060$** | **$0.0000 \pm 0.0000$** | **$0.0\% \pm 0.0$** | **$100\%$** | — | **$0.797 \pm 0.075$** | **$0.863 \pm 0.151$** | **12.8 of 97** | **2.97** | **0.95** |
| **LLM, Condition A (varying bias)** | **S3** | **mlp16 (97)** | **K2 ($+0.08$)** | **$+0.065 \pm 0.025$** | **$0.0575 \pm 0.0248$** | **$33.1\% \pm 10.1$** | **$45\%$** | **$+0.042 \pm 0.052$** | **$0.738 \pm 0.021$** | **$0.688 \pm 0.036$** | **8.4 of 97** | **4.81** | **0.83** |
| **LLM, Condition A (varying bias)** | **S3** | **mlp16 (97)** | **K3 (subgroups)** | **$+0.063 \pm 0.014$** | **$0.0585 \pm 0.0834$** | **$30.2\% \pm 29.0$** | **$44\%$** | **$-0.045 \pm 0.124$** | **$0.687 \pm 0.080$** | **$0.668 \pm 0.046$** | **22.2 of 97** | **84.03** | **0.27** |
| **LLM, Ladder: logistic (6)** | **S2** | **logistic (6)** | **K2 ($+0.08$)** | **$+0.051 \pm 0.052$** | **$0.0057 \pm 0.0047$** | **$9.8\% \pm 6.0$** | **$94\%$** | **$-0.173 \pm 0.093$** | **$0.791 \pm 0.061$** | **$0.793 \pm 0.111$** | **1.0 of 6** | **3.50** | **0.78** |
| **LLM, Ladder: mlp16x16 (369)** | **S2** | **mlp16x16** | **K2 ($+0.08$)** | **$+0.018 \pm 0.020$** | **$0.0654 \pm 0.0489$** | **$33.5\% \pm 12.9$** | **$29\%$** | **$-0.002 \pm 0.071$** | **$0.829 \pm 0.048$** | **$0.760 \pm 0.066$** | **10.8 of 369** | **2.97** | **0.93** |
| **LLM, Ladder: mlp32x32 (1,249)** | **S2** | **mlp32x32** | **K2 ($+0.08$)** | **$-0.103 \pm 0.173$** | **$0.0778 \pm 0.0130$** | **$40.7\% \pm 5.6$** | **$17\%$** | **$-0.207 \pm 0.327$** | **$0.791 \pm 0.088$** | **$0.645 \pm 0.196$** | **20.2 of 1,249** | **2.71** | **0.84** |
| **LLM, Ladder: mlp64x64 (4,545)** | **S2** | **mlp64x64** | **K2 ($+0.08$)** | **$+0.029 \pm 0.015$** | **$0.0731 \pm 0.0016$** | **$37.4\% \pm 0.3$** | **$23\%$** | **$+0.035 \pm 0.013$** | **$0.840 \pm 0.024$** | **$0.781 \pm 0.019$** | **64.6 of 4,545** | **3.60** | **0.96** |

### F2 — Manipulation test

The implied ATE after the LLM's weight edit tracks the stated ATE in the prompt with slope $0.95$ across $[-0.20, +0.23]$, and policy regret is minimized when the stated value equals the true ATE ($+0.08$).

![F2](figures/F2_manipulation_test.png)

### F3 — Knowledge granularity

In S2, quantitative average knowledge (`K2`) lowers LLM policy regret from $0.0537$ (`K1`) to $0.0304$; in S3, subgroup knowledge (`K3`) achieves regret $0.0059$–$0.0082$ on 3 of 5 seeds (median $0.0082$), though one overshooting seed pulls the mean to $0.0585$.

![F3](figures/F3_knowledge_granularity.png)

### F4 — Diagnostic weight changes ($\Delta$)

Unlike the sign-flip shortcut (`B6`), which flips all 16 treatment weights blindly, the LLM targets the specific hidden units whose treatment-to-hidden (`W1[3, j]`) and hidden-to-output (`W2[j]`) products dominate the negative confounding bias.

![F4](figures/F4_weight_deltas.png)

### F5 — Randomized trial equivalent

In S2, the LLM's single-sentence weight edit ($0.0304$ regret) is worth between $50$ and $200$ individual randomized trial patients used for fine-tuning (`B8`), whereas numerical optimization (`B3`, $0.0080$) is worth between $200$ and $1{,}000$.

![F5](figures/F5_trial_patients_equivalent.png)

### F6 — Target ladder

The LLM outperforms `B3` on the 6-parameter logistic model ($0.0057$ vs $0.0126$), remains effective on the 97-parameter 1-layer MLP ($0.0304$), and degrades on 2-layer MLPs ($369$ to $4{,}545$ parameters), whereas `B3` and `B7` do not degrade with model size.

![F6](figures/F6_target_ladder.png)

### F7 — Constant (S2) vs varying (S3) confounding bias

When confounding bias varies with $x_3$ (S3), an average-effect shift (`B7 K2`) degrades from $0.0116$ to $0.0302$, while subgroup-aware weight optimization (`B3 K3`) reaches $0.0043$ and the LLM reaches $0.0575$ (`K2`) and $0.0585$ mean / $0.0082$ median (`K3`).

![F7](figures/F7_varying_bias_s3.png)

## Example LLM explanation from the call log

From [`logs/main.jsonl`](logs/main.jsonl), run `main/S2/mlp16/original/weights/K2/+0.08/A/seed3/try0` (Condition A, no tools; edited 2 of 97 weights, moving implied ATE from $-0.354$ to $+0.082$ and policy regret from $0.0922$ to $0.0133$):

```json
{
  "edits": [
    {"param": "W1", "index": [3, 3], "value": 0.405},
    {"param": "W1", "index": [3, 11], "value": 0.0}
  ],
  "explanation": "The observational model implies a strong negative treatment effect mainly because of two treatment-to-hidden weights: W1[3, 3] = -3.3892 (connected to W2[3] = 2.0193) and W1[3, 11] = 1.443 (connected to W2[11] = -1.3948). Setting W1[3, 11] to 0.0 removes unit 11's negative treatment contribution, and increasing W1[3, 3] to 0.405 shifts the average logit treatment effect to approximately +0.64, yielding an average recovery probability increase of +0.08 across the patient population."
}
```

## T3 — Cost and failure rates

All 100 calls succeeded on the first turn (`0` retries, `0` invalid responses). Full per-run details (Table T4) are in [`results/llm.md`](results/llm.md).

| Block | Condition | Runs | Valid | Failures (Wilson 95% CI) | Mean input tokens | Mean output tokens | Mean US$ | Total US$ | Mean latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pilot` | A | 3 | 3 | 0/3 (0%–56%) | 894 | 158 | 0.000 | 0.00 | 82.1 |
| `pilot` | B | 2 | 2 | 0/2 (0%–66%) | 994 | 272 | 0.000 | 0.00 | 182.5 |
| `main` | A | 30 | 30 | 0/30 (0%–11%) | 890 | 192 | 0.000 | 0.00 | 49.1 |
| `other_condition` | B | 5 | 5 | 0/5 (0%–43%) | 992 | 205 | 0.000 | 0.00 | 294.5 |
| `manipulation` | A | 15 | 15 | 0/15 (0%–20%) | 892 | 182 | 0.000 | 0.00 | 130.9 |
| `s1` | A | 5 | 5 | 0/5 (0%–43%) | 893 | 324 | 0.000 | 0.00 | 32.8 |
| `controls` | A | 10 | 10 | 0/10 (0%–28%) | 796 | 278 | 0.000 | 0.00 | 25.8 |
| `s3` | A | 10 | 10 | 0/10 (0%–28%) | 897 | 374 | 0.000 | 0.00 | 257.0 |
| `ladder` | A | 20 | 20 | 0/20 (0%–16%) | 3,992 | 481 | 0.000 | 0.00 | 89.0 |

## Limitations and next steps

- **Numerical optimization (`B3`) and output shifting (`B7`) are stronger when available.** In S2, `B3` ($0.0080$) and `B7` ($0.0116$) achieve lower regret than read-only LLM weight editing ($0.0304$). The niche of weight-space programming is translating natural-language causal statements into a single self-contained model artifact without writing a custom optimizer.
- **A few hundred trial patients suffice.** Fine-tuning on $200$ to $1{,}000$ randomized patients (`B8`) reaches regret $0.0154$ to $0.0024$; weight editing is only relevant when individual trial records are unavailable and only a published summary exists.
- **Degradation with depth and width.** While the LLM excels on the 6-weight logistic model ($0.0057$) and 1-layer 97-weight MLP ($0.0304$), it struggles to propagate calibrated quantitative edits through 2-layer MLPs ($369$ to $4{,}545$ weights), where size, depth and prompt length increase together.
- **High false-alarm rate on healthy models.** When told that an already unconfounded trial-trained model (`B4`) came from observational data, the editor still altered weights in 5 of 5 seeds, raising regret from $0.0001$ to $0.0200$ on average.
- **Vulnerability to false causal claims.** The manipulation test (slope $0.95$, $5/5$ seeds following $-0.20$) shows that the LLM injects false external numbers if they are presented as reliable.
- **Arm-level calibration vs. treatment contrast.** Editing the treatment column fixes $f(x, 1) - f(x, 0)$ by moving $f(x, 1)$ alone, which worsens trial log-loss ($0.730 \to 0.779$ for LLM, $0.798$ for `B3`) even as treatment recommendations improve.
- **Next steps:** evaluate on semi-synthetic clinical trial data (ACTG 175 with selective subsampling), test multi-model editors, and test whether text- vs. weight-level edits differ when an LLM itself is the target decision model.

## Related work

- Nusrat & Nusrat (2026), *Weight-space programming for auditing clinical decision networks*, [arXiv:2611.05341](https://arxiv.org/abs/2611.05341): closest prior work; blind audit and repair of small ReLU clinical networks and source of our two controls and harness failure taxonomy.
- Takehi, Teoh, Zhang & Khattab (2026), *Sparks of Weight-Space Programming*, [MIT CSAIL blog](https://rikiyat.github.io/blog/weight-space-programming): introduced weight-space programming with frontier LLMs reading and editing neural network weights directly from natural-language objectives.
- Bareinboim, Correa, Ibeling & Icard (2022), *On Pearl's Hierarchy and the Foundations of Causal Inference*, [ACM Books](https://ftp.cs.ucla.edu/pub/stat_ser/bareinboim-etal-ch27-acm-2021.pdf): formalizes the Causal Hierarchy Theorem showing why observational data ($L_1$) cannot identify interventional effects ($L_2$) under unmeasured confounding without external causal information.
- Bareinboim & Pearl (2016), *Causal inference and the data-fusion problem*, *PNAS* 113(27): 7345–7352: theoretical foundation for combining observational distributions with external experimental findings.
- Meng, Bau, Andonian & Belinkov (2022), *Locating and Editing Factual Associations in GPT* (ROME), *NeurIPS* 2022: gradient- and representation-based rank-one weight editing of factual associations in language models.
- Meng, Sharma, Andonian, Belinkov & Bau (2023), *Mass-Editing Memory in a Transformer* (MEMIT), *ICLR* 2023: scales direct weight editing across transformer layers for factual updates.
- Zhong, Wu, Manning, Potts & Chen (2023), *MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions*, *EMNLP* 2023, and Cohen et al. (2024), *RippleEdits*, *TACL* 2024: evaluate whether weight edits propagate to downstream compositional reasoning.
- Ravfogel, Elazar, Gonen, Twiton & Goldberg (2020), *Null It Out* (INLP), *ACL* 2020, and Belrose et al. (2023), *LEACE: Perfect linear concept erasure in closed form*, *NeurIPS* 2023: representation-level concept erasure when concept labels exist.
