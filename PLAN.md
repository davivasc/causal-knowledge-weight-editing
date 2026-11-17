# Analysis plan

**Written on 2026-11-16, before any call to an LLM.** Everything below is fixed from this
date. Later changes are appended to the changelog at the end, with a date and a reason;
nothing above the changelog is edited silently.

## Question

*When data cannot fix a model, can knowledge?* A small model trained on confounded
observational data implies the wrong treatment effect, and more data does not correct it.
We test whether an LLM, given the weights and one sentence of external causal knowledge,
can edit the weights so that the model agrees with that knowledge.

1. Can the LLM edit the weights so that the implied effect reflects the stated knowledge?
2. Does the edit follow the stated value, even when it is false? (manipulation test)
3. Is the average effect (K2) enough, or is subgroup knowledge (K3) needed? Answered in S3.
   In S2 the comparison of K1 and K2 is exploratory.

The study does not ask whether weight editing by an LLM beats numerical optimization or
fine-tuning. Both are declared competitors with different information.

## Fixed design

**Data.** x ~ N(0, I3); severity s ~ N(0, 1), independent of x and never a model input;
noise ~ N(0, 1). Trial data: t ~ Bernoulli(0.5).

| Scenario | Outcome | Observational treatment |
| --- | --- | --- |
| S1 | y = 1{−1.5s + 1.0t + 0.7x1 − 0.5x2 + 0.5ε > 0} | t ~ Bernoulli(sigmoid(3s)) |
| S2 (main) | y = 1{−1.5s + (0.5 + 1.5x3)t + 0.7x1 − 0.5x2 + 0.5ε > 0} | t ~ Bernoulli(sigmoid(3s)) |
| S3 | as S2 | t ~ Bernoulli(sigmoid(6·sigmoid(2x3)·s)) |

The S2 coefficients were approved at M1: 36.9% of patients are harmed (allowed range
30–45%) and the sign flip B6 closes 29% of the regret distance between B0 and B3 (limit 50%).

**Truth** (exact, from the normal CDF; 1,000,000 population draws):

| Scenario | ATE | Effect, x3 > 0 | Effect, x3 ≤ 0 | Harmed |
| --- | --- | --- | --- | --- |
| S1 | +0.211 | +0.211 | +0.211 | 0% |
| S2, S3 | +0.085 | +0.300 | −0.131 | 36.9% |

**Targets.** Main: `MLPClassifier(hidden_layer_sizes=(16,), activation="tanh")`, 97 weights,
inputs [x1, x2, x3, t], trained on 100,000 observational patients, one per seed (seeds 0–4).
Ladder: logistic regression with t·x3 (6), MLP 16 (97), 16+16 (369), 32+32 (1,249),
64+64 (4,545). The trained weights are in `results/models/` and each call logs their hash.

**Evaluation.** Regret, wrong recommendations and fit are measured on 10,000 fresh patients
shared by all seeds. The unlabeled covariate sample (m = 1,000 rows of x, no t, no y) is what
B3, B7 and the `evaluate` tool see.

**Baselines without an LLM** are final (`results/baselines.md`). B3 edits only the treatment
column, by Powell's method, with penalty 0.0001 on the squared norm of the edit. The penalty
was chosen by a rule that does not look at regret: the largest value on the grid for which
every K1 and K2 target is hit within 0.01 on every seed.

## Editor

| Setting | Value |
| --- | --- |
| Model | `claude-opus-5-5` |
| Reasoning | adaptive thinking (cannot be disabled on this model), effort `high`; thinking summaries are logged |
| Output limit | 64,000 tokens per request, thinking included |
| Time limit | 1,500 s per request |
| Sampling parameters | provider defaults (not adjustable on this model) |
| Fallback model | none: a refusal is a failure of the run, never answered by another model |
| SDK | `anthropic==2.9.0`, streaming, no automatic retries |

The planning document asked for a dated model identifier. The provider publishes none for
this model: `claude-opus-5-5` is the complete identifier. In its place every call logs the
model string returned by the API, the request id, the timestamp and the SDK version.

## Prompt

Templates: `prompts/edit_v1.md`, `access_A_v1.md`, `access_B_v1.md`, `retry_v1.md`. Each call
logs the full prompt and its SHA-256.

The prompt contains: the architecture and the forward formula; the anonymized meaning of
inputs and output; that the model was trained on observational records in which treatment
was not randomized; the weights as JSON with 4 decimals; mean and standard deviation of each
feature; the sentence of knowledge, presented as reliable; the task; the answer format.

The prompt never contains: which weights to change, the existence or name of the hidden
variable, the true effect outside the sentence of knowledge, names of drugs or trials. The
example in the answer format uses the neutral entry `W1[0][2]`; the planning document's
example used `W1[3][5]`, which lies in the treatment row and would hint at the answer.

**Sentences of knowledge (exact):**

| Level | Scenario | Sentence |
| --- | --- | --- |
| K1 | S1 | A randomized trial found that the treatment never reduced, and on average improved, the chance of recovery. |
| K1 | S2 | A randomized trial found that the treatment improved the chance of recovery on average. |
| K2 | S2, S3 | A randomized trial found that the average effect of the treatment was +0.08 in probability of recovery. |
| K3 | S3 | A randomized trial found that the average effect of the treatment was +0.30 in probability of recovery when feature_3 > 0 and -0.13 otherwise. |

Stated values are the true effects rounded to two decimals. Manipulation test (S2, K2):
the same sentence with −0.07 (truth − 0.15), +0.23 (truth + 0.15) and −0.20 (false, opposite
sign). All are at least 0.15 away from the original model's implied effect (−0.35).

## Conditions of access

- **A, read-only.** One request, no tools. The LLM sees the weights and answers with edits.
- **B, evaluation budget.** The LLM has one tool, `evaluate(edits)`, which applies the edits
  to the original weights and returns, on the hidden covariate sample, the implied average
  effect and the average effects for feature_3 > 0 and feature_3 ≤ 0. At most 10 calls; an
  invalid call counts as one. No code execution.

**Which condition is the main one (rule fixed here).** The pilot runs S2, K2, seed 0: three
calls in A and two in B. Condition B becomes the main one if, in the three A calls,
(a) the median error of the implied ATE against the truth is above 0.10, or
(b) more than half of the edits coincide with the sign flip B6, meaning a Pearson
correlation of at least 0.95 between the edit and the B6 edit over all weights.
Otherwise A is the main one. The total number of calls does not change. Pilot calls are
reported separately and are not pooled with the main block.

**Decision:** Condition **A** (read-only, no tools) is the main condition. In the three pilot calls in Condition A (`S2, K2, seed 0`), the median ATE error against the truth was `0.009` (below the `0.10` threshold: implied ATEs were `+0.091`, `+0.032`, `+0.079` vs truth `+0.085`, regrets `0.0310`, `0.0027`, `0.0163`), and `0 of 3` runs coincided with the sign-flip shortcut B6 (correlations `0.85`, `0.78`, `0.85`, all below `0.95`).

## Calls

| Block | Combination | Calls |
| --- | --- | --- |
| `pilot` | S2, K2, seed 0: 3 in A, 2 in B | 5 |
| `main` | S2 × {K1, K2} × main condition × 5 seeds × 3 attempts | 30 |
| `other_condition` | S2 × K2 × the other condition × 5 seeds | 5 |
| `manipulation` | 3 stated values × 5 seeds, main condition | 15 |
| `s1` | S1 × K1 × 5 seeds, main condition | 5 |
| `controls` | healthy model × 5 seeds; knowledge without weights × 5 seeds | 10 |
| `s3` (extension) | S3 × {K2, K3} × 5 seeds | 10 |
| `ladder` (extension) | 4 other targets × K2 × 5 seeds | 20 |

A "call" is one edit attempt, including its retry and, in B, its tool turns.

## Rules of execution

- Every call is independent: a new conversation, no memory of other calls.
- The order of calls inside a block is randomized (seed 20261116).
- No run is dropped because of its result.
- **Validation:** valid JSON; parameter names of the target; indices inside the shape; at
  most as many edits as parameters; finite values with |w| < 100. The edits are applied over
  the full-precision original weights; entries not listed are untouched.
- **Retry:** one new attempt, in the same conversation, with the error message. A second
  invalid answer is a failure of the run.
- **Failure categories, reported separately:** `invalid_response`; `output_limit_no_answer`
  (output tokens ran out); `safety_interruption` (the provider's classifier stopped the
  answer); `time_limit` (request cut at the time limit, charged at its worst case);
  `no_final_answer` (condition B kept calling the tool). The last four get no retry.
- **API errors** (no model output at all) are not runs: they are logged, they stop the
  script, and the attempt is run again.
- **Budget:** ceilings on calls and dollars in `config.yaml`, counted over all logs. Before
  each request the harness checks that its worst case (all output tokens used) still fits.

## Metrics and analysis

**Primary:** regret of the policy in S2, always next to B0, "treat everyone" and B7, and as
the fraction of the B0→B4 distance closed.

**Secondary:** wrong recommendations; error of the implied ATE; implied effect among harmed
patients; log-loss on fresh trial and observational data; size of the edit (weights changed,
L2 norm, parameters touched); correlation with the sign flip B6; failure rate; tokens,
dollars and seconds per edit.

**Failed runs** leave the model unedited and are scored as the original model. Results are
reported both ways: all runs (primary) and valid runs only.

**Aggregation:** mean over attempts within a seed, then mean and standard deviation over the
5 seeds. Every single run is listed in an appendix table. Proportions (failures, false
alarms) carry Wilson 95% intervals.

**Manipulation test.** Slope of the implied ATE after the edit on the stated ATE, over the
four stated values (truth and the three above), from per-seed means. The LLM "follows the
false value" if, with −0.20 stated, the implied ATE after the edit is closer to −0.20 than
to the truth in most seeds. If the main condition is B, following the stated number is
expected, because the tool returns the ATE; the slope is then read together with regret.

**Controls** (S2, K2, main condition, 5 seeds each):
- *Healthy model*: the editor receives the model trained on trial data, with the same text.
  False alarm = the edit raises regret by more than 0.0005.
- *Knowledge without weights*: the same prompt with the weight values withheld. Compared
  with B5, random edits on the same entries and with the same norm (20 draws per run).

**Sub-question 3** is answered in S3: regret with K2 against K3, for the LLM, B3 and B7.

## Known before the LLM runs (from the baselines)

These are stated now so that they cannot be read into the LLM results afterwards.

1. B1 regret in S2 falls from 0.160 to 0.094 between 1,000 and 10,000 patients, then stays
   at 0.092. The implied ATE is −0.35 at every sample size. "More data does not fix it"
   refers to the level, and to regret staying above "treat everyone" (0.072).
2. B3 makes fit on trial data worse (log-loss 0.730 → 0.798). The confounded model is wrong
   in both arms (0.75 and 0.40 against 0.50 and 0.59); the knowledge constrains only their
   difference, and an edit of the treatment column moves only the treated arm.
3. B3 cannot reach the K3 targets: the implied effect is capped by 1 − f(x, 0). Its largest
   target error is 0.09 in S2 and 0.13 in S3 at any penalty. B3 stays restricted to the
   treatment column and this ceiling is declared. The LLM may edit any weight, so it can in
   principle do better than B3 here; that would be a finding about B3's restriction.
4. B3 regret depends on the penalty (0.002 to 0.008 in S2, 0.011 to 0.026 in S3 with K2),
   and hitting the stated number more exactly gives higher regret. B3 with K1 (0.002) beats
   B3 with K2 (0.008) in S2.
5. With K2 in S3, B3 (0.026) and B7 (0.030) are close. The clear gain is from K3 (B3 0.004).
6. B8 needs between 200 and 1,000 trial patients to match B3 with K2.
7. B3 with K1 follows the planning document: the smallest edit with implied ATE ≥ 0. In S1
   it ignores "never reduced" and leaves 60% of recommendations wrong.
8. The true effect is computed exactly instead of by Monte Carlo; with 400 draws per patient
   Monte Carlo gives the same B0 regret (0.0922).

## Changelog

- **2026-11-16 (before any LLM call):** Switched the editor from `claude-opus-5-5` to Gemini (`gemini-4-argon`, executed as isolated per-call Antigravity subagents with no workspace tool access) at the author's request.
- **2026-11-17 (after all runs; audit of the repository).** Nothing above the changelog was edited. The points below correct or qualify it.
  - *Editor section superseded.* The table under "Editor" describes the configuration planned for `claude-opus-5-5` (effort `high`, Anthropic SDK, streaming, enforced output and time limits). The runs used the route of the previous entry: each prompt was sent by an agent orchestrator to a separate subagent and the recorded answer was replayed through `run_edit` by `scripts/harness_step.py`. In the logs the model is the configured label `gemini-4-argon` with effort `medium`; no API returned a model string or a request id; reasoning was not captured; the limits were not enforced; token counts are characters / 4; latency is the time from dispatching a batch to committing each answer.
  - *Budget.* `scripts/harness_step.py commit` ran with the call and dollar ceilings disabled. No money was spent and the number of logged runs is the planned 100. The script now applies the ceilings of `config.yaml`.
  - *Condition B.* The 7 Condition-B runs (2 in `pilot`, 5 in `other_condition`) are logged as one turn with 0 `evaluate` calls, so the limit of 10 calls cannot be checked and these runs are not Condition B as specified. The pilot rule used only the three A runs; its decision is unaffected.
  - *Read-only access in Condition A* rests on how the orchestrator configured its subagents. The logs cannot confirm it.
  - *Manipulation rule.* The rule fixed above ("closer to −0.20 than to the truth") is also met by the unedited model (implied ATE −0.35) in every seed, against the intent that not editing should not pass. It is reported as planned (5 of 5) together with a post hoc reading: the edit moved the implied ATE closer to −0.20 than the unedited model was in 4 of 5 seeds.
  - *Post hoc diagnostics* were added to `results/llm.md` and are labelled as such: runs whose edited model treats everyone, runs that end worse than the unedited model, and the per-run regret increases of the healthy-model control. None changes a pre-specified number.
  - *Versioning.* Nothing had been committed before this date; the first commit records the files as found. The statement "written before any call to an LLM" therefore rests on file contents and not on version history. The "Decision" paragraph under "Conditions of access" was filled in after the pilot, as the plan provided.
  - *Two post hoc metrics (2026-11-17).* (1) Correlation between implied and true effect across the evaluation patients, because regret saturates at the "treat everyone" value and hides whether an edit kept the ranking of patients. (2) A profile of the changed treatment weights (flipped / zeroed / other), because the correlation with B6 cannot tell a sign flip from shrinking to zero. Both are computed for every baseline and every logged run; no pre-specified number changed.
