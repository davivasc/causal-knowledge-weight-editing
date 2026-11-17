# When data cannot fix a model, can knowledge?

**Injecting causal knowledge into a confounded model by editing its weights.**

*More observational data never fixes a confounded model; one sentence of causal knowledge can — and we test whether an LLM can turn that sentence into a weight edit.*

The closest work is Nusrat & Nusrat (2026), who had an LLM audit and repair small clinical decision networks by reading their weights. There the flaw is a learned shortcut and correct labels exist, so fine-tuning repairs it too. Here the flaw is unmeasured confounding: no amount of observational data repairs it, and what is missing is causal knowledge from outside. This project adds a quantitative target (an average effect, not a logical rule), a manipulation test with shifted and false stated values, and a scenario in which confounding bias varies across patients. It does not claim to be the first to edit a clinical network from text.

![F1](figures/F1_more_data_does_not_fix_it.png)

## Key findings

Mean ± standard deviation over 5 seeds on 10,000 fresh patients; main target: a 97-weight `tanh` MLP trained on 100,000 observational patients in which sicker patients are treated more often (`severity` is unmeasured and never a model input); editor: `gemini-4-argon` in Condition A (the prompt gives the weights and no tools).

**Status: the no-LLM part is final and reproduces bit for bit (`make baselines`); the LLM results are preliminary.** The LLM calls were made through an agent orchestrator, not a metered API, so the model identity, the absence of tool use and the token counts are as reported by that orchestrator and are not confirmed by the logs ([how the LLM runs were made](#how-the-llm-runs-were-made)).

1. **More observational data never moves the level; one sentence of external knowledge closes two-thirds of the decision gap.** In the heterogeneous scenario S2 (true ATE $+0.085$, $36.9\%$ of patients harmed by treatment), the observational model implies an average effect of $-0.357$, $-0.351$ and $-0.354$ at $1{,}000$, $10{,}000$ and $100{,}000$ patients, and policy regret stalls at $0.0922 \pm 0.0026$ — worse than treating everyone ($0.0720$). Given the weights and one sentence stating that a randomized trial found an average effect of $+0.08$ (`K2`), the read-only LLM edits $4.7$ of $97$ weights on average, shifts the implied ATE to $+0.040 \pm 0.035$, and reduces policy regret to $0.0304 \pm 0.0182$ ($67\%$ of the distance to a model trained on $100{,}000$ trial patients, $0.0001$; wrong recommendations fall from $48.0\%$ to $20.7\%$; 2 of the 15 runs end as “treat everyone” and 1 ends worse than the unedited model). Numerical optimization of the 16 treatment weights (`B3`) reaches $0.0080 \pm 0.0012$ and an output shift without touching weights (`B7`) reaches $0.0116 \pm 0.0009$.
2. **The implied effect of the edited model moves with the stated number, whether that number is true or false.** Across four stated average effects ($-0.20$, $-0.07$, $+0.08$, $+0.23$), the edited model's implied ATE follows the prompt with a slope of **$0.95$** (per-seed means: $-0.246$, $-0.078$, $+0.040$, $+0.171$), and mean regret is lowest when the true value is stated. With the false opposite-sign claim $-0.20$, the pre-specified rule (implied ATE closer to $-0.20$ than to the truth) is met in 5 of 5 seeds, but that rule is uninformative here, because the unedited model ($-0.35$) already meets it. By a stricter post hoc reading, the edit moved the implied ATE toward $-0.20$ in 4 of 5 seeds; in the fifth it moved away ($-0.36 \to -0.43$). The slope is the evidence that the edit is driven by the stated number and not by a fixed sign flip, and it means an unverified claim is written into the weights as readily as a true one.
3. **Without the weight values the editor does no better than “treat everyone”; with them it works on one hidden layer and not on two; and it edits a healthy model.** With the weight values withheld, regret is $0.0801 \pm 0.0113$ ($13\%$ of the gap): 2 of 5 runs decline to edit and 3 install a constant treatment effect, which is the “treat everyone” policy ($0.0720$). On the target ladder (`S2, K2`, one run per seed), the LLM reaches $0.0057 \pm 0.0047$ on the 6-parameter logistic model, below `B3` ($0.0126 \pm 0.0015$) in all 5 seeds, with the largest margins in the two seeds where it missed the stated effect (implied ATE $-0.03$ and $+0.02$). It reaches $0.0304 \pm 0.0182$ on the 97-weight MLP. On the two-hidden-layer MLPs ($369$, $1{,}249$ and $4{,}545$ weights) mean regret is $0.0654$, $0.0778$ and $0.0731$: 8 of those 15 runs zero the treatment weights and end as exactly “treat everyone”, and 2 end worse than the unedited model. `B3` and `B7` stay below $0.013$ at every size. Given an already unconfounded trial-trained model (`B4`) under the same prompt, the LLM modifies $3.8$ weights on average and raises regret in 5 of 5 seeds (pre-specified false-alarm rate $100\%$, Wilson 95% CI $57\%$–$100\%$): by $0.0005$ and $0.0012$ in two seeds and by $0.016$ to $0.062$ in three (mean regret $0.0200$).

## T1 — Who gets what (information equality)

| Method | Weights | Unlabeled $x$ sample | Labeled data | Knowledge in text | Evaluations of $f$ |
| --- | --- | --- | --- | --- | --- |
| B1, B2 | — / Yes | — | Observational | No | Unlimited |
| B3 | Yes | Yes ($m = 1{,}000$) | No | Formalized as a number | Unlimited |
| B4 | — | — | Trial ($n = 100{,}000$) | No | Unlimited |
| B7 | Read, not changed | Yes ($m = 1{,}000$) | No | Formalized as a number | Unlimited |
| B8 | Yes | — | Trial ($n \in \{50, 200, 1{,}000\}$) | No | Unlimited |
| LLM, condition A (main) | Yes | Means and SDs only | No | Yes | 0 |
| LLM, condition B | Yes | Yes ($m = 1{,}000$) | No | Yes | Up to 10 by design; 0 recorded in the logs (see below) |

## Reproduce

```bash
make env        # Python 3.11, pinned versions (uv)
make test       # 90 unit tests
make lint       # ruff check + format check
make baselines  # scenarios, trained targets, B0-B8, sanity checks; no network, no cost
make figures    # F1-F7 and one_pager, drawn from results/ and logs/
make mock       # full LLM pipeline with the scripted MockEditor; no network, no cost
```

All 100 LLM edit runs are in `logs/*.jsonl`. Running `PYTHONPATH=src uv run python scripts/analyze_llm.py` regenerates `results/llm_runs.csv`, `results/llm_summary.csv`, and [`results/llm.md`](results/llm.md) from `logs/`. Full no-LLM baseline tables and sanity checks are in [`results/baselines.md`](results/baselines.md), and the analysis plan, with its changelog, is in [`PLAN.md`](PLAN.md). A 3-page technical note is in [`NOTE.md`](NOTE.md).

### How the LLM runs were made

The runs were **not** made with `make pilot` / `make llm`. Those targets call the Anthropic API through `LLMEditor` and refuse to run while `editor.model` is not a Claude model. Instead, an agent orchestrator (Google Antigravity) sent each prompt, printed by `scripts/harness_step.py prepare`, to a separate subagent labelled `gemini-4-argon`, and `scripts/harness_step.py commit` replayed each recorded answer through the same `run_edit` code path, which validated, scored and logged it. No metered API was billed (US$ 0.00).

What the logs establish: the exact prompt (with its SHA-256 and the hash of the weights shown), the exact answer text, the validated edits and their effect. What they do not establish:

- **Model identity and settings.** `model_returned` repeats the configured name; there is no request id and no reasoning trace.
- **No tools in Condition A.** That the subagents had no code execution or file access is a property of the orchestrator's setup, not something a log line shows. In S3 with `K3`, the two answers committed about 15 s after dispatch failed (regret $0.072$ and $0.199$) and the three committed after 9 to 16 minutes hit both subgroup effects within $0.03$ on the hidden sample (regret $0.006$ to $0.008$). That pattern is compatible with longer reasoning and also with undeclared computation; the logs cannot tell the two apart.
- **Condition B.** All 7 Condition-B runs are logged as a single turn with 0 `evaluate` calls, although their explanations speak of balancing both `feature_3` subgroups. Either the tool was not used or its use was not recorded. These runs are reported for completeness and should not be read as “LLM with an evaluation budget”.
- **Tokens, latency, limits.** Token counts are characters / 4; latency is the time from dispatching a batch of parallel calls to committing each answer; the output and time limits in `config.yaml` were not enforced.

Re-running the design through a metered API (`make llm`, after an approved budget and a dated entry in `PLAN.md`) is what would remove these caveats.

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
| LLM, Condition B (other cond.; 0 `evaluate` calls logged) | S2 | mlp16 (97) | K2 ($+0.08$) | $+0.101 \pm 0.046$ | $0.0647 \pm 0.0127$ | $34.8\% \pm 4.7$ | $30\%$ | $+0.080 \pm 0.050$ | $0.898 \pm 0.099$ | $0.902 \pm 0.155$ | 7.4 of 97 | 6.08 | 0.96 |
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

**Reading T2.** Means hide how often an edit is one of the trivial policies (post hoc diagnostics in [`results/llm.md`](results/llm.md)). The edited model recommends treatment to every patient in 2 of 15 runs of the main cell (`K2`), 5 of 15 with `K1`, 3 of 5 in Condition B, 3 of 5 without weights, 2 of 5 in S3 with `K2`, and 8 of 15 on the two-hidden-layer targets. In S1 all 5 runs treat everyone, which is the optimal policy there: the zero regret is what “treat everyone” and the sign flip `B6` also obtain, and the S1 edits are close to the sign flip (correlation $0.87$ to $1.00$), so S1 is a sanity check and not evidence of a calibrated edit. “Corr with B6” cannot tell shrinking treatment weights toward zero from flipping them (both are proportional to $-w$), so a value near 1 does not by itself mean a sign flip.

**Does the edit keep the heterogeneity?** (post hoc; correlation between implied and true effect across patients, in [`results/llm.md`](results/llm.md)). The unedited model already ranks patients well ($0.905$ in S2): its error is a near-constant shift, which is why `B7` keeps $0.905$. `B3` with `K2` lowers it to $0.803$. The LLM with `K2` reaches $0.71 \pm 0.14$: it fixes the level but loses part of the ranking, which is where its extra regret comes from. With `K1` it falls to $0.40$, and the treatment-column profile shows why: 100% of the changed treatment weights are sign flips. With `K2`, 57% of the changed entries are set to zero and 38% flipped. On the two-hidden-layer targets the correlation is $0.04$, $0.14$ and $-0.28$ (75–98% of changed entries zeroed), and in Condition B it is $0.31$: those edits remove the effect's dependence on `feature_3` rather than correct it. In S3 the LLM reaches $0.35$ with `K2` and $0.32 \pm 0.71$ with `K3` (good on three seeds, negative on two).

### F2 — Manipulation test

The implied ATE after the LLM's weight edit follows the stated ATE with slope $0.95$ across $[-0.20, +0.23]$, and mean policy regret is lowest when the stated value is the true ATE ($+0.08$). With the false $-0.20$ stated, 4 of 5 edits move the model toward it.

![F2](figures/F2_manipulation_test.png)

### F3 — Knowledge granularity

In S2, a stated number (`K2`) lowers mean LLM regret from $0.0537$ (`K1`) to $0.0304$. In S3, subgroup knowledge (`K3`) does not lower the mean ($0.0585$ against $0.0575$ with `K2`): three seeds reach $0.0059$ to $0.0082$ by rebuilding two hidden units as `feature_3` gates, and two fail ($0.0716$ and $0.1992$, the latter worse than the unedited model, $0.106$). With one run per seed, sub-question 3 is unresolved for the LLM; for `B3` the answer is clear ($0.0260$ with `K2`, $0.0043$ with `K3`).

![F3](figures/F3_knowledge_granularity.png)

### F4 — Diagnostic weight changes ($\Delta$)

Unlike the sign-flip shortcut (`B6`), which flips all 16 treatment weights blindly, the LLM targets the specific hidden units whose treatment-to-hidden (`W1[3, j]`) and hidden-to-output (`W2[j]`) products dominate the negative confounding bias.

![F4](figures/F4_weight_deltas.png)

### F5 — Randomized trial equivalent

In S2, the LLM's single-sentence weight edit ($0.0304$ regret) is worth between $50$ and $200$ individual randomized trial patients used for fine-tuning (`B8`), whereas numerical optimization (`B3`, $0.0080$) is worth between $200$ and $1{,}000$.

![F5](figures/F5_trial_patients_equivalent.png)

### F6 — Target ladder

The LLM is below `B3` on the 6-parameter logistic model ($0.0057$ vs $0.0126$) and reaches $0.0304$ on the one-hidden-layer MLP; on two-hidden-layer MLPs ($369$ to $4{,}545$ parameters) it is no better than “treat everyone” ($0.0720$), whereas `B3` and `B7` do not degrade with model size.

![F6](figures/F6_target_ladder.png)

### F7 — Constant (S2) vs varying (S3) confounding bias

When confounding bias varies with $x_3$ (S3), an average-effect shift (`B7 K2`) degrades from $0.0116$ to $0.0302$, while subgroup-aware weight optimization (`B3 K3`) reaches $0.0043$. The LLM reaches $0.0575$ with `K2` and $0.0585$ with `K3` (per seed: $0.006$, $0.008$, $0.008$, $0.072$, $0.199$).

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

All 100 answers were valid on the first turn (`0` retries, `0` invalid responses). Token counts are estimates (characters / 4), not usage reported by an API; latency is the time from dispatching a batch of parallel calls to committing each answer, an upper bound for a single call; no API was billed. Full per-run details (Table T4) are in [`results/llm.md`](results/llm.md).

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

- **Provenance of the LLM runs.** The calls went through an agent orchestrator and were replayed into the harness ([details](#how-the-llm-runs-were-made)). Model identity, the absence of tool use in Condition A and token counts are not confirmed by the logs, and the Condition-B runs record no tool calls. The LLM results are preliminary until the design is re-run through a metered API.
- **Small samples.** Five seeds, and one run per seed outside the main cell. Comparisons such as LLM against `B3` on the logistic target, or `K3` against `K2` in S3, rest on five runs each.
- **Numerical optimization (`B3`) and output shifting (`B7`) are stronger when available.** In S2, `B3` ($0.0080$) and `B7` ($0.0116$) achieve lower regret than read-only LLM weight editing ($0.0304$). The niche of weight-space programming is translating natural-language causal statements into a single self-contained model artifact without writing a custom optimizer.
- **A few hundred trial patients suffice.** Fine-tuning on $200$ to $1{,}000$ randomized patients (`B8`) reaches regret $0.0154$ to $0.0024$; weight editing is only relevant when individual trial records are unavailable and only a published summary exists.
- **Degradation with depth and width.** The LLM edit works on the 6-weight logistic model ($0.0057$) and on the one-hidden-layer 97-weight MLP ($0.0304$). On two-hidden-layer MLPs ($369$ to $4{,}545$ weights) most edits reduce to zeroing the treatment weights, which is “treat everyone”. Size, depth and prompt length increase together, so the ladder does not say which of them matters.
- **False alarms on healthy models.** When told that an already unconfounded trial-trained model (`B4`) came from observational data, the editor altered weights in 5 of 5 seeds, raising regret from $0.0001$ to $0.0200$ on average (three material increases, two marginal ones just above the $0.0005$ tolerance).
- **Vulnerability to false causal claims.** The manipulation test (slope $0.95$; 4 of 5 edits moved toward the false $-0.20$) shows that the LLM writes a false external number into the weights if it is presented as reliable.
- **Arm-level calibration vs. treatment contrast.** Editing the treatment column fixes $f(x, 1) - f(x, 0)$ by moving $f(x, 1)$ alone, which worsens trial log-loss ($0.730 \to 0.779$ for LLM, $0.798$ for `B3`) even as treatment recommendations improve.
- **Next steps:** re-run the LLM design through a metered API with tool turns logged; evaluate on semi-synthetic clinical trial data (ACTG 175 with selective subsampling), test multi-model editors, and test whether text- vs. weight-level edits differ when an LLM itself is the target decision model.

## Related work

- Nusrat & Nusrat (2026), *Weight-space programming for auditing clinical decision networks*, [arXiv:2611.05341](https://arxiv.org/abs/2611.05341): closest prior work; blind audit and repair of small ReLU clinical networks and source of our two controls and harness failure taxonomy.
- Takehi, Teoh, Zhang & Khattab (2026), *Sparks of Weight-Space Programming*, [MIT CSAIL blog](https://rikiyat.github.io/blog/weight-space-programming): introduced weight-space programming with frontier LLMs reading and editing neural network weights directly from natural-language objectives.
- Bareinboim, Correa, Ibeling & Icard (2022), *On Pearl's Hierarchy and the Foundations of Causal Inference*, [ACM Books](https://ftp.cs.ucla.edu/pub/stat_ser/bareinboim-etal-ch27-acm-2021.pdf): formalizes the Causal Hierarchy Theorem showing why observational data ($L_1$) cannot identify interventional effects ($L_2$) under unmeasured confounding without external causal information.
- Bareinboim & Pearl (2016), *Causal inference and the data-fusion problem*, *PNAS* 113(27): 7345–7352: theoretical foundation for combining observational distributions with external experimental findings.
- Meng, Bau, Andonian & Belinkov (2022), *Locating and Editing Factual Associations in GPT* (ROME), *NeurIPS* 2022: gradient- and representation-based rank-one weight editing of factual associations in language models.
- Meng, Sharma, Andonian, Belinkov & Bau (2023), *Mass-Editing Memory in a Transformer* (MEMIT), *ICLR* 2023: scales direct weight editing across transformer layers for factual updates.
- Zhong, Wu, Manning, Potts & Chen (2023), *MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions*, *EMNLP* 2023, and Cohen et al. (2024), *RippleEdits*, *TACL* 2024: evaluate whether weight edits propagate to downstream compositional reasoning.
- Ravfogel, Elazar, Gonen, Twiton & Goldberg (2020), *Null It Out* (INLP), *ACL* 2020, and Belrose et al. (2023), *LEACE: Perfect linear concept erasure in closed form*, *NeurIPS* 2023: representation-level concept erasure when concept labels exist.
