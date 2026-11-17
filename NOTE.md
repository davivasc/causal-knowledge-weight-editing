# When Data Cannot Fix a Model, Can Knowledge?
## Injecting Causal Knowledge into a Confounded Model by Editing Its Weights

**Technical Note — November 2026**

---

### 1. Motivation: The Causal Hierarchy Barrier

A predictive model $f(x, t) \approx P(Y = 1 \mid X = x, T = t)$ trained on observational clinical records learns associational conditionals at Layer 1 ($\mathcal{L}_1$) of Pearl's Causal Hierarchy. When clinicians assign treatment $T \in \{0, 1\}$ based on an unrecorded severity variable $S$ that also depresses recovery $Y \in \{0, 1\}$, the observational conditional $P(Y = 1 \mid X = x, T = t)$ systematically diverges from the interventional distribution $P(Y(t) = 1 \mid X = x)$ at Layer 2 ($\mathcal{L}_2$). By the Causal Hierarchy Theorem (Bareinboim et al., 2022), no amount of observational data can close this gap: collecting more observational records only estimates the confounded quantity with smaller variance.

In many clinical domains, however, external $\mathcal{L}_2$ information exists in natural language—for instance, a published randomized clinical trial reporting an average treatment effect (ATE) or subgroup effects. Recent work on *weight-space programming* (WSP; Takehi et al., 2026; Nusrat & Nusrat, 2026) showed that frontier LLMs can inspect the raw weights of small neural networks and repair localized logical shortcuts without gradients. Unlike learned shortcuts—where labeled data and standard fine-tuning also repair the network—unmeasured confounding cannot be fixed by observational retraining or observational fine-tuning.

We ask a focused empirical question: **given the weights of a confounded decision network and a single sentence stating a randomized trial result, can an LLM edit the weights so that the model's implied treatment effect and treatment decisions agree with that causal knowledge?**

We do not claim that LLM weight editing beats numerical optimization (`B3`) or an output shift (`B7`) when a specialist formalizes the target numerically; rather, we test whether an LLM can perform calibrated quantitative weight edits directly from text, whether it follows stated values under manipulation, and where its capabilities break down across bias structures and network architectures.

---

### 2. Experimental Design

**Data-generating processes.** Observed patient covariates follow $X = (X_1, X_2, X_3) \sim \mathcal{N}(0, I_3)$, unmeasured severity $S \sim \mathcal{N}(0, 1)$ is independent of $X$ and excluded from model inputs, and noise $\varepsilon \sim \mathcal{N}(0, 1)$. Outcomes are generated as:
- **S1 (homogeneous sanity check):** $Y = \mathbf{1}\{-1.5S + 1.0T + 0.7X_1 - 0.5X_2 + 0.5\varepsilon > 0\}$, with observational propensity $T \sim \text{Bernoulli}(\sigma(3S))$. True ATE is $+0.211$ and $0\%$ of patients are harmed ($\tau(x) < 0$).
- **S2 (main scenario, heterogeneous effect, constant confounding propensity):** $Y = \mathbf{1}\{-1.5S + (0.5 + 1.5X_3)T + 0.7X_1 - 0.5X_2 + 0.5\varepsilon > 0\}$, with $T \sim \text{Bernoulli}(\sigma(3S))$. True ATE is $+0.085$ ($+0.300$ when $X_3 > 0$ and $-0.131$ when $X_3 \le 0$), and $36.9\%$ of patients are truly harmed by treatment ($\tau(x) < 0$, mean effect $-0.194$). Neither "treat everyone" (regret $0.0720$) nor flipping the sign of the treatment weights (`B6`, regret $0.0675$) solves S2.
- **S3 (extension, varying confounding bias):** Same outcome as S2, but observational propensity varies with $X_3$: $T \sim \text{Bernoulli}(\sigma(6\sigma(2X_3)S))$. The confounding bias $\tau_f(x) - \tau(x)$ varies from $-0.13$ in the lowest quintile of $X_3$ to $-0.49$ in the middle quintiles.

**Target models and evaluation.** The main target (`mlp16`) is a 1-hidden-layer `tanh` MLP with 16 hidden units and logistic output ($4 \times 16 + 16 + 16 + 1 = 97$ parameters), trained on $n = 100{,}000$ observational records across 5 seeds (`0..4`). A complexity ladder in S2 evaluates 5 targets: logistic regression with $T \times X_3$ ($6$ parameters), `mlp16` ($97$), `mlp16x16` ($369$), `mlp32x32` ($1{,}249$), and `mlp64x64` ($4{,}545$). Policy regret $\mathbb{E}_X[\tau(X)(\mathbf{1}\{\tau(X) > 0\} - \mathbf{1}\{\tau_f(X) > 0\})]$ and wrong recommendation rates are evaluated on $10{,}000$ fresh patients using closed-form normal-CDF truth $\tau(x)$.

**Baselines (`B0`–`B8`).** We compare against: the unedited observational model (`B0`), retraining on $n \in \{10^3, 10^4, 10^5\}$ observational patients (`B1`), fine-tuning on $10{,}000$ additional observational patients (`B2`), derivative-free numerical optimization (Powell's method) of the 16 treatment-input weights on an unlabeled covariate sample of $m = 1{,}000$ patients (`B3`, penalty $\lambda = 10^{-4}$ selected without inspecting regret), a ceiling model trained on $100{,}000$ randomized trial patients (`B4`), random edits matched in support and $L_2$ norm (`B5`), sign-flipping the treatment column (`B6`), a constant or subgroup output shift without weight modification (`B7`), and fine-tuning on $n \in \{50, 200, 1{,}000\}$ randomized trial patients (`B8`).

**LLM editor and access conditions.** All 100 calls use isolated per-call `gemini-4-argon` agents with zero cross-call memory (`PLAN.md`). In **Condition A (read-only)**, the editor sees the architecture, forward equations, rounded weights, feature means/SDs, and one sentence of causal knowledge (`K1` qualitative, `K2` average effect $+0.08$, or `K3` subgroup effects $+0.30$ / $-0.13$), and outputs a sparse JSON list of weight edits in one shot without tools. In **Condition B**, the editor may call an `evaluate(edits)` tool up to 10 times on the hidden $m = 1{,}000$ sample. By the pre-registered rule in `PLAN.md`, the 5-call pilot selected **Condition A** as the main condition (median ATE error $0.009 < 0.10$, $0/3$ runs coinciding with `B6`).

---

### 3. Main Findings

#### 3.1 Answering Sub-question 1: Can the LLM repair the confounded network from text?
In S2, increasing observational training data from $1{,}000$ to $100{,}000$ patients (`B1`) leaves the implied ATE frozen at $-0.357 \to -0.354$ (truth $+0.085$) and stalls policy regret at $0.0922 \pm 0.0026$. In Condition A with `K2` ($+0.08$), the LLM edits an average of **$4.7$ of $97$ weights** ($L_2 = 5.47 \pm 0.85$), moves the implied ATE to **$+0.040 \pm 0.035$**, and reduces policy regret to **$0.0304 \pm 0.0182$** (closing **$67\%$** of the `B0` $\to$ `B4` regret gap and cutting wrong recommendations from $48.0\%$ to $20.7\%$). Crucially, among the $36.9\%$ of patients truly harmed by treatment, the LLM's edited networks maintain a negative mean implied effect ($-0.062 \pm 0.052$), whereas the sign-flip shortcut `B6` predicts $+0.175 \pm 0.048$ and treats nearly everyone.

Inspection of the LLM's explanations shows how it achieves this without tools: since $X \sim \mathcal{N}(0, I_3)$, the editor approximates the untreatred hidden activations at $X \approx 0$ as $\tanh(b_1)$, identifies the specific hidden units $j$ where $W_1[3, j]$ and $W_2[j]$ have opposite signs (creating the spurious negative treatment pathway learned from $S$), and zeros or rescales $2$ to $7$ entries in row $W_1[3, :]$ so that $\Delta \text{logit} \cdot \bar{f}(1 - \bar{f}) \approx +0.08$, while leaving $W_1[2, :]$ (the $X_3$ heterogeneity pathway) intact. With qualitative knowledge alone (`K1`: *"improved the chance of recovery on average"*), the LLM overshoots the average effect ($+0.199 \pm 0.058$), achieving a weaker regret of $0.0537 \pm 0.0247$ ($42\%$ gap closed). In the homogeneous scenario S1 (`K1`), it achieves **$0.0000$ regret** ($0\%$ wrong recommendations across all 5 seeds).

#### 3.2 Answering Sub-question 2: The Manipulation Test
To test whether the editor genuinely computes a calibrated shift from the stated number—and whether it is vulnerable to false causal claims—we repeated Condition A (`S2, K2`) across three altered values: $-0.07$ (truth $- 0.15$), $+0.23$ (truth $+ 0.15$), and $-0.20$ (false, opposite sign). Across the four values ($-0.20, -0.07, +0.08, +0.23$), the per-seed mean implied ATEs after editing are **$-0.246$, $-0.078$, $+0.040$, and $+0.171$**, yielding a linear regression slope of **$0.947$** (intercept $-0.038$). In **5 of 5 seeds**, when told the trial found an effect of $-0.20$, the edited model's implied ATE is closer to $-0.20$ than to the true $+0.085$ (mean regret $0.0794$). This confirms both that the edit is quantitatively controlled by the prompt text and that weight-space programming has no internal safeguard against misspecified causal inputs.

#### 3.3 Controls: Healthy Network and Knowledge Without Weights
Our two controls (adapted from Nusrat & Nusrat, 2026) reveal sharp operational boundaries:
- **Knowledge without weights:** When the parameter values are withheld from the prompt, mean regret is **$0.0801 \pm 0.0113$** (only $13\%$ of the `B0` $\to$ `B4` gap closed; in 2 seeds the editor outputs an empty edit list `[]`, and in 3 seeds it guesses blind edits to row $W_1[3, :]$ that tie "treat everyone" at $0.0720$). Thus, the $0.0304$ regret of the main condition requires inspecting the actual parameter values.
- **Healthy model (`B4` trial-trained weights):** When given a network trained on $100{,}000$ randomized trial patients (whose implied ATE is already $+0.084$ and regret is $0.0001$), but presented with the same prompt stating the model came from observational records, the LLM alters $3.8$ weights on average and increases regret by more than $0.0005$ in **5 of 5 seeds** ($100\%$ false-alarm rate, Wilson 95% CI $57\%$–$100\%$, mean regret $0.0200 \pm 0.0254$). Because the prompt instructs the editor to work without a covariate evaluation tool, small errors in its mental integration of $\mathbb{E}_X[f(X, 1) - f(X, 0)]$ cause it to "correct" an already well-calibrated network.

#### 3.4 Answering Sub-question 3 (Varying Bias S3) and the Target Ladder
- **Varying bias (S3):** When confounding strength increases with $X_3$, a single constant shift (`B7 K2`) degrades nearly threefold (from $0.0116$ in S2 to $0.0302$ in S3), while subgroup-aware numerical optimization (`B3 K3`) reaches $0.0043$. For the LLM, `K2` reaches $0.0575 \pm 0.0248$. Given subgroup knowledge `K3` ($+0.30$ for $X_3 > 0$, $-0.13$ for $X_3 \le 0$), the LLM edits $22.2$ weights across $W_1$, $b_1$, and $W_2$, achieving regrets of **$0.0059$, $0.0082$, and $0.0078$** on seeds 0, 1, and 2 (median **$0.0082$**), but overshoots on seeds 3 and 4 ($0.0716$ and $0.1992$), yielding a mean of $0.0585 \pm 0.0834$.
- **Target ladder (`S2, K2`):** On the 6-parameter logistic regression, the LLM edits a single parameter (`W[3]`, the main treatment coefficient) while leaving the interaction `W[4]` ($T \times X_3$) untouched, reaching regret **$0.0057 \pm 0.0047$** ($94\%$ gap closed) and outperforming both `B3` ($0.0126$, which edits both `W[3]` and `W[4]`) and `B7` ($0.0122$). On the 1-layer `mlp16` ($97$ weights), regret is $0.0304 \pm 0.0182$. Once a second hidden layer is introduced (`mlp16x16` with $369$ weights, `mlp32x32` with $1{,}249$, `mlp64x64` with $4{,}545$), read-only LLM weight editing degrades sharply to $0.0654$, $0.0778$, and $0.0731$, whereas numerical optimization (`B3`) remains at $0.0088$–$0.0097$ regardless of depth.

---

### 4. Summary of Limitations

1. **Simple numerical alternatives win when formalized.** If an analyst can formalize the published number and evaluate $f(x, t)$ on unlabeled covariates, Powell optimization (`B3`, $0.0080$) or an output shift (`B7`, $0.0116$) is more accurate and reliable than read-only LLM editing ($0.0304$), and fine-tuning on $200$ randomized patients (`B8`, $0.0154$) matches or beats it.
2. **Depth bottleneck.** Analytical mental forward-propagation by an LLM works well for linear/logistic models ($6$ parameters) and single-hidden-layer networks ($97$ parameters), but breaks down in two-hidden-layer networks ($\ge 369$ parameters).
3. **Arm-level miscalibration.** Because external ATE knowledge constrains only the difference $f(x, 1) - f(x, 0)$, editing the treatment column shifts $f(x, 1)$ from $0.40$ to $\approx 0.80$ while leaving the confounded baseline $f(x, 0) \approx 0.75$ untouched (true levels: $0.50$ and $0.59$). Consequently, trial log-loss worsens ($0.730 \to 0.779$) even as treatment recommendations improve.
4. **No protection against false claims or healthy models.** As shown by the manipulation test (slope $0.95$) and the healthy-model control ($5/5$ false alarms), read-only weight editing trusts the prompt's framing unconditionally.

---

### 5. References

- Bareinboim, E., Correa, J. D., Ibeling, D., & Icard, T. (2022). On Pearl's Hierarchy and the Foundations of Causal Inference. In *Probabilistic and Causal Inference: The Works of Judea Pearl* (pp. 507–556). ACM Books.
- Bareinboim, E., & Pearl, J. (2016). Causal inference and the data-fusion problem. *Proceedings of the National Academy of Sciences*, 113(27), 7345–7352.
- Belrose, N., Ravfogel, S., Shafani, G., Cotterell, R., & Biderman, S. (2023). LEACE: Perfect linear concept erasure in closed form. *Advances in Neural Information Processing Systems (NeurIPS)*.
- Cohen, R., Biran, E., Yoran, O., Globerson, A., & Geva, M. (2024). Evaluating the ripple effects of knowledge editing in language models. *Transactions of the Association for Computational Linguistics (TACL)*, 12, 283–298.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 17359–17372.
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023). Mass-editing memory in a transformer. *International Conference on Learning Representations (ICLR)*.
- Nusrat, F., & Nusrat, S. (2026). Weight-space programming for auditing clinical decision networks. *arXiv preprint arXiv:2611.05341*.
- Ravfogel, S., Elazar, Y., Gonen, H., Twiton, M., & Goldberg, Y. (2020). Null it out: Guarding protected attributes by iterative nullspace projection. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 7237–7256.
- Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). Sparks of Weight-Space Programming. MIT CSAIL Blog.
- Zhong, Z., Wu, Z., Manning, C. D., Potts, C., & Chen, D. (2023). MQuAKE: Assessing knowledge editing in language models via multi-hop questions. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 15686–15702.
