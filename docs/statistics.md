# Statistics

Use this page to choose a test and judge how much confidence to place in its result. A language model can give different answers to the same question. Clastogen repeats a check to estimate how often it passes.

- [Choose a Python assertion](#statistical-assertions-python-api) for a pass rate or a comparison.
- [Read the simulations](#sprt-performance-and-limits) to estimate trial counts.
- [Check the limits](#statistical-caveats) before interpreting a kill or a score.

## Statistical assertions (Python API)

Pass a function that takes no arguments and returns `True` for a pass or `False` for a failure. Each call should produce a fresh observation.

| Your question                         | Function                                      | How to use it                                                                                                             |
| ------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Does the pass rate meet a target?     | `assert_pass_rate`                            | Set `min_rate`, the drop you care about (`tolerance`) and the trial limit (`max_samples`).                                |
| Has performance fallen?               | `assert_no_regression`                        | Supply a baseline and a candidate. Use the same case for each pair of calls. For independent samples, set `paired=False`. |
| What did the test measure?            | `evaluate_pass_rate` or `evaluate_regression` | Inspect the result object without raising an assertion on a negative result.                                              |
| How uncertain is a single proportion? | `compute_wilson_interval`                     | Supply the number of passes, the total and the confidence level.                                                          |

The regression assertion uses a one-sided McNemar test for paired observations and Fisher’s exact test for independent samples. A significant decrease raises `AssertionError`. If even the largest possible decrease could not reach significance, Clastogen raises `ValueError`. Five paired samples at 99% confidence are one example.

Run the [seeded examples](../examples/test_stats_usage.py) with `pytest examples/test_stats_usage.py`. The [reference tests](../tests/stats/test_exact_tests.py) check the interval and exact probabilities without calling a model.

## SPRT performance and limits

Clastogen uses Wald’s sequential probability ratio test (SPRT). After each trial it compares the evidence for two pass rates.

- $p_0$ is the original pass rate.
- $p_1 = p_0 - \delta$ is the lower rate you want to detect.
- $\alpha$ is the target risk of killing an unchanged mutant. $\beta$ is the target risk of accepting a mutant at $p_1$.
- $N_{\max}$ is the maximum number of trials. The plugin reports `INCONCLUSIVE` if the evidence reaches neither decision boundary by then. The [pass-rate assertion](#pass-rate-guarantees) has a different stopping rule.

With one test and a measured baseline of 10 passes out of 10, two consecutive failures can kill a mutant. With a specified $p_0$ of 0.90, it takes three. For the same perfect measured baseline, sharing the risk across 2, 12 or 50 tests raises the count to 3, 4 or 5 failures respectively.

### Read the tables

**True P** is the pass probability used to generate observations. **ASN** is the average number of trials. The call range shows the smallest and largest counts observed. Unless stated otherwise, the simulations use one test per target, 10,000 trials per row and random seed 42.

To reproduce the simulations from the repository root, run `PYTHONPATH=src uv run python scripts/simulate_sprt.py`.

### Scenario 1: Standard Evaluation ($p_0 = 0.90, p_1 = 0.60, N_{\max} = 20$)

The original pass rate is known. Compare the rows for 0.90 and 0.60 to see how often the test accepts an unchanged mutant or detects the intended drop.

| True P           | KILLED %    | SURVIVED % | INCONCLUSIVE % | ASN (Mean) | Call Range | Note                             |
| :--------------- | :---------- | :--------- | :------------- | :--------- | :--------- | :------------------------------- |
| **0.95**         | 0.28%       | 98.84%     | 0.88%          | **7.54**   | [4, 20]    | Clean pass                       |
| **0.90 ($H_0$)** | **3.10%**   | 91.66%     | 5.24%          | **9.38**   | [3, 20]    | False Kill $\le \alpha = 5\%$    |
| **0.85**         | 9.81%       | 76.70%     | 13.49%         | **10.94**  | [3, 20]    | Slight degradation               |
| **0.75**         | 39.92%      | 39.42%     | **20.66%**     | **11.90**  | [3, 20]    | Indifference zone                |
| **0.60 ($H_1$)** | 84.74%      | **8.50%**  | 6.76%          | **9.03**   | [3, 20]    | False Survive $\le \beta = 10\%$ |
| **0.40**         | 99.37%      | 0.51%      | 0.12%          | **5.36**   | [3, 20]    | Severe defect                    |
| **0.10**         | **100.00%** | 0.00%      | 0.00%          | **3.33**   | [3, 9]     | Severe defect                    |
| **0.00**         | **100.00%** | 0.00%      | 0.00%          | **3.00**   | [3, 3]     | **Halted in 3 calls**            |

### Scenario 2: Flaky Baseline ($p_0 = 0.75, p_1 = 0.50, N_{\max} = 25$)

Here the starting pass rate is lower. Even with 25 trials available, the test more often runs out of evidence before it can decide.

| True P           | KILLED %    | SURVIVED % | INCONCLUSIVE % | ASN (Mean) | Call Range | Note                                |
| :--------------- | :---------- | :--------- | :------------- | :--------- | :--------- | :---------------------------------- |
| **0.85**         | 0.16%       | 98.28%     | 1.56%          | **9.95**   | [6, 25]    | High pass                           |
| **0.75 ($H_0$)** | **2.92%**   | 79.95%     | 17.13%         | **14.63**  | [5, 25]    | Flaky baseline false kill $\le 5\%$ |
| **0.65**         | 19.16%      | 43.53%     | **37.31%**     | **18.08**  | [5, 25]    | **High ambiguity / wandering**      |
| **0.50 ($H_1$)** | 71.34%      | **7.23%**  | 21.43%         | **15.91**  | [5, 25]    | False Survive $\le \beta = 10\%$    |
| **0.35**         | 97.88%      | 0.42%      | 1.70%          | **10.19**  | [5, 25]    | Severe defect                       |
| **0.10**         | **100.00%** | 0.00%      | 0.00%          | **5.69**   | [5, 16]    | Severe defect                       |
| **0.00**         | **100.00%** | 0.00%      | 0.00%          | **5.00**   | [5, 5]     | Halted at min bound                 |

### Scenario 3: Full Plugin Flow (10-run Laplace baseline, $\delta = 0.30$, $N_{\max} = 20$)

The plugin counts the original passing test and nine more trials. It accepts at least eight passes out of ten. For $s$ passes in $n$ trials it uses the Laplace estimate $p_0 = (s + 1)/(n + 2)$ and tests against $p_1 = p_0 - 0.30$.

Read the rejection column first. The verdict rates apply only to accepted baselines. Brackets show Wilson 95% intervals. When the baseline and mutant probabilities match, a kill is a false alarm.

| Baseline P | Mutant P | Baseline rejected % | KILLED %                    | SURVIVED %            | INCONCLUSIVE % | ASN (Mean) | Note             |
| :--------- | :------- | :------------------ | :-------------------------- | :-------------------- | :------------- | :--------- | :--------------- |
| **0.70**   | 0.70     | 53.57%              | **18.93%** [17.83, 20.08]   | 56.34% [54.91, 57.76] | 24.73%         | **12.74**  | Unchanged mutant |
| **0.70**   | 0.40     | 53.18%              | 91.14% [90.29, 91.92]       | 2.46% [2.05, 2.94]    | 6.41%          | **8.82**   | Drop of $\delta$ |
| **0.80**   | 0.80     | 26.76%              | **8.92%** [8.28, 9.59]      | 77.95% [76.99, 78.88] | 13.13%         | **10.66**  | Unchanged mutant |
| **0.80**   | 0.50     | 25.97%              | 76.59% [75.61, 77.54]       | 7.73% [7.14, 8.36]    | 15.68%         | **10.41**  | Drop of $\delta$ |
| **0.90**   | 0.90     | 5.28%               | **2.19%** [1.91, 2.50]      | 92.61% [92.07, 93.12] | 5.20%          | **8.57**   | Unchanged mutant |
| **0.90**   | 0.60     | 5.50%               | 66.15% [65.19, 67.10]       | 15.64% [14.92, 16.39] | 18.21%         | **10.83**  | Drop of $\delta$ |
| **0.95**   | 0.95     | 0.92%               | **0.38%** [0.28, 0.53]      | 98.13% [97.85, 98.38] | 1.48%          | **7.40**   | Unchanged mutant |
| **0.95**   | 0.65     | 1.08%               | 64.34% [63.40, 65.28]       | 18.71% [17.96, 19.49] | 16.94%         | **10.61**  | Drop of $\delta$ |
| **0.99**   | 0.99     | 0.01%               | **0.01%** [0.00, 0.06]      | 99.94% [99.87, 99.97] | 0.05%          | **6.31**   | Unchanged mutant |
| **0.99**   | 0.69     | 0.00%               | 65.92% [64.99, 66.84]       | 19.27% [18.51, 20.05] | 14.81%         | **10.24**  | Drop of $\delta$ |
| **0.95**   | 0.30     | 0.83%               | **99.73%** [99.60, 99.81]   | 0.13% [0.08, 0.22]    | 0.14%          | **4.52**   | Severe defect    |
| **0.95**   | 0.00     | 0.83%               | **100.00%** [99.96, 100.00] | 0.00% [0.00, 0.04]    | 0.00%          | **2.43**   | Total failure    |

### Scenario 3b: Same flow with a fixed-N exact test

Would a fixed number of trials solve the problem of unreliable baselines? Each cell shows the percentage of kills using the same accepted baselines as Scenario 3. The fixed test also makes false kills when it overestimates the baseline.

For each sample size $N$, the one-sided binomial test kills a mutant when $P(X \le \text{observed passes} \mid p_0) \le 0.05$.

| Baseline P | Mutant P | N = 10 | N = 20 | N = 30 | N = 50  | N = 100 |
| :--------- | :------- | :----- | :----- | :----- | :------ | :------ |
| **0.70**   | 0.70     | 12.85% | 25.66% | 26.18% | 39.98%  | 56.87%  |
| **0.70**   | 0.40     | 73.92% | 96.75% | 98.71% | 100.00% | 100.00% |
| **0.80**   | 0.80     | 7.80%  | 11.01% | 13.11% | 16.57%  | 25.76%  |
| **0.80**   | 0.50     | 58.46% | 86.90% | 91.40% | 98.77%  | 100.00% |
| **0.90**   | 0.90     | 3.16%  | 2.46%  | 2.99%  | 2.52%   | 4.93%   |
| **0.90**   | 0.60     | 52.93% | 76.95% | 82.23% | 92.99%  | 98.72%  |
| **0.95**   | 0.95     | 0.76%  | 0.20%  | 0.29%  | 0.01%   | 0.02%   |
| **0.95**   | 0.65     | 54.67% | 75.20% | 83.25% | 92.04%  | 97.76%  |
| **0.99**   | 0.99     | 0.01%  | 0.00%  | 0.00%  | 0.00%   | 0.00%   |
| **0.99**   | 0.69     | 59.70% | 75.81% | 89.64% | 96.28%  | 99.42%  |

### Scenario 3c: $T$ tests on one target (Bonferroni split)

Any one of $T$ tests can kill the mutant. Each test estimates its own baseline from ten trials. The simulation uses `delta=0.30` and `max_steps=20`.

Each cell gives two false-kill percentages for an unchanged mutant. The first uses $\alpha = 0.05$ for each test. The second divides that risk across the tests, giving each $\alpha/T$. A rejected baseline counts as no kill here. That explains why the single-test rates are lower than in Scenario 3.

| Base P | T=1       | T=12        | T=50        |
| :----- | :-------- | :---------- | :---------- |
| 0.90   | 2.1 / 2.1 | 22.0 / 2.4  | 64.9 / 2.0  |
| 0.85   | 4.3 / 4.3 | 41.2 / 8.9  | 89.2 / 10.7 |
| 0.80   | 6.5 / 6.5 | 53.9 / 17.4 | 96.1 / 25.8 |

Dividing the risk also makes real changes harder to detect. The next table shows what happens when the pass rate falls from 0.90 to 0.60 and the tests share the risk.

| T   | KILLED % | INCONCLUSIVE % | SURVIVED % | ASN  |
| :-- | :------- | :------------- | :--------- | :--- |
| 1   | 66.1     | 18.2           | 15.6       | 10.8 |
| 12  | 44.3     | 41.0           | 14.8       | 15.2 |
| 50  | 32.0     | 53.3           | 14.7       | 16.5 |

### Statistical caveats

**Treat 5% and 10% as targets.** Wald’s boundaries are approximate. They assume independent trials and a known baseline. A trial limit can leave the result inconclusive. The plugin usually estimates its baseline from ten observations.

**An unreliable baseline can cause false kills.** Even ten passes give an estimate of only 0.917. At the other end, a test with a low true pass rate may qualify only after an unusually good run. Among accepted baselines, an unchanged mutant was killed 18.93% of the time at a true rate of 0.70 and 8.92% at 0.80.

**A real drop can escape detection.** At baseline rates of 0.90 or more, the simulation detected about 64–66% of drops of exactly 0.30. Larger drops were easier to detect. When the rate lies between $p_0$ and $p_1$, either decision is possible. See the [stopping rule tests](../tests/contracts/test_contracts.py).

**Check the number of tests.** With 12 tests and a baseline of 0.90, dividing $\alpha$ cut false kills from 22% to 2.4%. At baselines of 0.85 and 0.80, the adjusted rates were still 8.9% and 17.4%. The adjustment addresses multiple tests. It cannot correct a poor baseline estimate.

Clastogen counts selected tests after pytest applies filters. See [how the count works](guide.md#alpha-is-divided-by-the-number-of-tests). At 50 tests, 53% of runs in the last table ended without a decision. If you can afford more trials, raise `max_steps`.

**Check the number of mutants.** For $m$ unchanged mutants, each with a false-kill probability of $\alpha$, expect about $m \times \alpha$ false kills. Mutants of the same test share a baseline. In the simulation at a true rate of 0.70, the chance of at least one false kill among 20 unchanged mutants was 89.1%. Assuming independent mutants would give 98.5%.

**Use the score interval as a guide.** The Wilson 95% interval in `mutation_score_ci95` treats measured mutants as independent. It omits the uncertainty in each sequential verdict.

### Savings against a fixed sample size

With `-v`, the `Calls` line compares observed sequential trials with a hypothetical fixed sample size. Clastogen runs only the sequential test.

- `calls` counts each mutant trial for each test, including trials that end without a decision. It excludes baseline, canary and probe trials.
- `fixed_calls` adds up the smallest fixed sample sizes that meet the same error targets for those evaluations. If the search finds no solution up to 2,000, it counts 2,000. This gives a lower bound on savings.
- The report rounds savings down. It shows `no saving` if the sequential test used at least as many calls.

The fixed test kills when at most $c$ trials pass. It limits false kills at $p_0$ to $0.05/T$ and false acceptances at $p_1$ to 0.10. The table uses one test. Each pair of results gives $p_0$ first and $p_1$ second.

| Scenario                     | Fixed N (KILLED if passes $\le c$) | SPRT ASN at $p_0$ / $p_1$ | Saved         | `INCONCLUSIVE` at $p_0$ / $p_1$ |
| :--------------------------- | :--------------------------------- | :------------------------ | :------------ | :------------------------------ |
| 1 ($p_0 = 0.90, p_1 = 0.60$) | 18 ($c = 13$)                      | 9.38 / 9.03               | 47.9% / 49.9% | 5.2% / 6.8%                     |
| 2 ($p_0 = 0.75, p_1 = 0.50$) | 33 ($c = 20$)                      | 14.63 / 15.91             | 55.7% / 51.8% | 17.1% / 21.4%                   |

A fixed test always decides. In Scenario 2, the sequential limit of 25 is below the fixed sample size of 33. Inconclusive runs use all 25 trials and count in the mutation score denominator.

### Pass-rate guarantees

`assert_pass_rate` compares `min_rate` with `min_rate - tolerance`. It sets both target error rates to `1 - confidence`. At or above the higher rate, the assertion should usually pass. At or below the lower rate, it should usually fail. Between those rates either result is possible.

The assertion must decide. If it reaches `max_samples` without crossing a boundary, it passes when the log-likelihood ratio is negative and fails otherwise. In that case `result.decided` is false. A smaller tolerance helps detect smaller changes but usually requires more samples.

Scenario 4 uses the defaults of `min_rate=0.90`, `tolerance=0.20`, `confidence=0.95` and `max_samples=50`. At a true rate of 0.70 the assertion passed 5.94% of the time. This illustrates why the target confidence is approximate.

| True P                            | PASSED %   | ASN (Mean) | Note                      |
| :-------------------------------- | :--------- | :--------- | :------------------------ |
| **0.95**                          | 99.74%     | **16.59**  | Clearly good              |
| **0.90 (`min_rate`)**             | **95.53%** | **23.50**  | Pass $\ge$ confidence     |
| **0.85**                          | 76.89%     | **29.42**  | Indifference zone         |
| **0.80**                          | 44.22%     | **29.46**  | Indifference zone         |
| **0.70 (`min_rate - tolerance`)** | **5.94%**  | **19.30**  | Fail $\approx$ confidence |
| **0.60**                          | 0.44%      | **11.63**  | Clearly bad               |
