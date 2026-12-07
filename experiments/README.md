# AutoOptLib paper experiments

Experimental settings and results for *AutoOptLib: A Platform for Automated Design of Metaheuristics via Executable Algorithm Graphs* by Jinrun Liu, Bai Yan, Jian Yang, Yuhui Shi, and Qi Zhao.

The repository's [AutoOptLib implementation](../src/autooptlib) and [upstream comparison tools](../README.md#paper-comparison-methods) are documented in the main README.

## Settings

- [Experimental protocol](settings/README.md) covers design and solver budgets, baselines, aggregation, and timing for BBOB, PBO, RIS passive beamforming, and raw material stacking.
- [Frozen BBOB and PBO task panels](settings/benchmark-panels.json) specify function, dimension, instance, phase, repeat, solver seed, and FE cap for each task.
- [Fixed-instance timing configuration](settings/timing-runs.json) identifies the exact settings for the 49 training-time pairs and the two application microbenchmarks.
- [Application design budgets and seeds](settings/application-budgets.json), [RIS channel splits and seeds](settings/ris-panels.json), and [stacking instance split](settings/stacking-split.json) specify the application studies. Stacking instance numbers refer to the industrial study's anonymized instance IDs. The underlying industrial workbook is outside this release.

## Results

| Artifact | Contents |
| --- | --- |
| [Benchmark performance](results/benchmark-performance.json) | The reported results for all 24 BBOB and 23 PBO functions, including the three-dimension summaries and Holm-adjusted comparison outcomes from Tables I–II |
| [Benchmark test runs](results/benchmark-test-runs.jsonl.gz) | All 118,440 BBOB and PBO performance runs in compressed JSON Lines format |
| [Native CPU results](results/native-cpu.json) | Per-function training speedups for Figure 4, mean time by operation from Figure 5, Table III as printed, and the reported application timings |
| [Training timings](results/training-timing-runs.json) | The 49 reference/native training pairs, with wall-clock times, FE counts, and benchmark operation times |
| [Objective timings](results/objective-timing-runs.json) | The repeated RIS and stacking objective-evaluation timings |
| [Benchmark solution quality](results/benchmark-solution-quality.json) | Paired function-level scores, scores by design seed, and a recomputation of Table III |
| [Application performance](results/application-performance.json) | RIS sum rates and stacking unused rack volumes from Tables IV–V |
| [Application test runs](results/application-test-runs.json) | All 3,252 reported application test runs, including the 12 deterministic greedy stacking outcomes |
| [Selected algorithm graphs](results/selected-designs/) | Six illustrated benchmark designs and the three validation-selected designs for each application, preserved in the study's graph format |

The benchmark table values use the precision printed in the paper. The per-function speedups are the ratios of reference to native training times. Figure 5's components and totals are rounded separately. The benchmark and application performance tables can be recomputed from the individual test results using the [experimental protocol](settings/README.md).

For benchmark runs, `design_seed` identifies the task panel and `solver_seed` is the seed used within that task. `budget` is the FE cap, `actual_fe` is the number of evaluations consumed, `score` is the normalized test score, and `objective` and `optimum` are the original benchmark values. The method IDs `aol_search`, `aol_random`, `sparkle_smac3`, `paradiseo_irace`, and `bipop_cmaes` correspond to AutoOptLib, Random Design, Sparkle, ParadisEO, and BIPOP-CMA-ES, respectively. A Python reader can stream the archive with `gzip.open(path, "rt")` and `json.loads(line)`.

The PBO row of Table III reports 11 nonzero pairs, a rank-biserial correlation of −0.061, and a two-sided p-value of 0.898. With the paper's tie tolerance of $10^{-12}$, the archived per-function PBO scores yield 12 nonzero pairs, a rank-biserial correlation of 0.026, and a two-sided exact p-value of 0.970. The 7 better, 11 tied, and 5 worse counts reproduce. The BBOB row also reproduces. Neither suite shows a significant difference at 0.05.

For application runs, `design_seed_group` is a zero-based index into `design_seed_group_order` for stochastic methods. `actual_fe` is the number of evaluations consumed, which can fall below the cap for early-stopping baselines. RIS `metric` is sum rate in bit/s/Hz, and stacking `metric` is unused volume in m³. Some `solver_seed` values are unsigned 64-bit integers, so use a JSON reader that preserves large integers.
