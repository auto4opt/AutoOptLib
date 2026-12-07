# Experimental settings

These settings correspond to Section IV of the paper and Section III of its supplementary material. A function evaluation (FE) includes evaluations of initial solutions. Budgets below are FE caps.

## BBOB and PBO

The study uses the 24 BBOB functions at dimensions 10, 20, and 40, and the 23 PBO functions at dimensions 100, 225, and 400. The three design seeds are 20260731, 20260732, and 20260733. For each function, dimension, and design seed, the frozen panels specify four training runs, eight validation runs, and 40 test runs. All methods share the test tasks and solver seeds. The PBO splits balance bit-flip and permutation instances. The [task panels](benchmark-panels.json) contain the exact instance IDs, solver seeds, repeats, and evaluation budgets.

| Budget | BBOB | PBO |
| --- | ---: | ---: |
| Training per solver run at dimension $d$ | $500d$ | $100d$ |
| Validation or test per solver run | $1000d$ | $200d$ |
| Total design cap per function, method, and design seed | 150,000,000 | 300,000,000 |
| Training cap for AutoOptLib and Random Design | 138,800,000 | 276,800,000 |
| Validation reserve for AutoOptLib and Random Design | 11,200,000 | 23,200,000 |

AutoOptLib and Random Design use the same graph design space. They score each training candidate by averaging the median scores at the three dimensions. Validation admits up to 20 distinct candidates from the top 100 training records, taking two per structure before filling vacancies by training rank. The lowest loss over the 24 validation tasks selects the final algorithm. Random Design samples distinct configurations independently.

| Setting | Value |
| --- | --- |
| Graph limits | Up to two pathways, each with up to two search stages |
| Population and offspring sizes | 4–100 and 1–100, respectively. In steady-state replacement, the offspring size cannot exceed the population size |
| Boundary handling | Clip, reflect, or resample |
| Crossover and mutation activation rates | 0–1 |
| Initial algorithms and pool size | 10 distinct structures and a pool size of 10 |
| Optional selection and post-crossover mutation | Each included with probability 0.5 at initialization |
| Nodes replaced per graph edit | $\max(1,\lfloor 0.3n+0.5\rfloor)$ for a graph with $n$ operator nodes |
| Probability of an additional structure change | 0.3 |
| Graph and parameter batch sizes | 3 and 5, respectively |
| Parameter batches per action | One after a graph edit and three for continued parameter optimization |
| Controller | Initial parameter-action probability 0.4, gain 0.3, current-generation reward weight 0.2 |
| Pool refresh | Replace the worst half after improvement stays below 5% for three generations |
| Forced graph edit | After six CMA-ES generations without improvement |
| Initial CMA-ES step size | 1 |

Sparkle with SMAC3 and ParadisEO with irace configure eoFastGA on the common training panel. Configurator incumbent selection counts toward the design cap. The space includes selection before and after crossover and before mutation, crossover and mutation operators and activation rates, replacement, and population and offspring sizes. On BBOB it also includes boundary handling, elite fraction, and current-to-elite differential mutation parameters. Population and offspring sizes are capped at 200 on BBOB and 100 on PBO. See the [upstream software and revisions](../../README.md#paper-comparison-methods).

The fixed baselines use 50 solutions where applicable. BIPOP-CMA-ES draws uniform restart points and uses an initial step size of one fifth of the mean coordinate range. SHADE uses history size $d$, initial scale and crossover memories of 0.5, elite fraction 0.1, and archive capacity 100. PSO uses inertia 0.9 and cognitive and social coefficients of 2. GA uses uniform crossover and random resetting, each with per-coordinate probability 0.2. ILS combines one-bit local search with two-bit perturbations. SA uses one solution and initial temperature 0.1.

With attained objective value $y$ and optimum $y^\star$, the BBOB score is $\log_{10}(1+\max(0,y-y^\star))$. PBO uses $(y^\star-y)/(a\max(1,|f^\star|))$ with $y=af(x)+b$, $a>0$, and $f^\star=(y^\star-b)/a$. Lower scores are better. Each dimension-level median pools 120 test runs across the three design seeds. Overall ranks give equal weight to every function–dimension pair and use midranks for ties. Two-sided Wilcoxon signed-rank tests use one paired score per function, averaging the three dimension-level medians. Ties and zero differences use tolerance $10^{-12}$. Holm correction is applied within each suite at 0.05.

## Execution time and solution quality

The training-time experiment uses one fixed training instance and one design seed per problem. The two implementations each run once in a fresh process, using one physical Intel Xeon Platinum 8260 CPU core per run and one thread for numerical libraries. BBOB and PBO use IOHexperimenter and the middle benchmark dimension. The applications use a fixed 280-element RIS training channel and stacking training instance 25.

| Problem group | Per solver run | Total training |
| --- | ---: | ---: |
| BBOB, dimension 20 | 10,000 | 9,914,286 |
| PBO, dimension 225 | 22,500 | 21,475,862 |
| RIS, 280 elements | 50,000 | 50,000,000 |
| Stacking | 25,000 | 49,857,143 |

Training time includes candidate evaluation and training output, plus automatic objective compilation on the application runs. Speedup is reference Python time divided by native CPU time. Speedups are aggregated with the geometric mean. Figure 5 reports arithmetic means by operation across the 47 benchmark problems.

The RIS objective microbenchmark uses 500 fixed phase vectors on each of two training channels (120 and 400 elements), one vector per call, and five repetitions. It averages the two channel medians. The stacking microbenchmark replays 250,000 evaluations from the ten initial candidates on training instance 25 for five paired rounds, with identical inputs and batch sizes and one physical core per implementation. It divides total objective-call time by total evaluations. Both microbenchmarks exclude preparation, compilation, and warmup.

The solution-quality experiment uses the full benchmark training panels and three design seeds, with training caps of 13,880,000 FEs on BBOB and 27,680,000 FEs on PBO. Each backend's first of three training repeats supplies the candidates for the usual validation and test procedure. Selected algorithms are tested using their own backend. Paired differences are reference Python scores minus native CPU scores. Table III reports the exact two-sided Wilcoxon test and paired rank-biserial correlation.

## RIS passive beamforming

We use 120, 160, 280, 320, and 400 RIS elements with four phase indices per element. The coefficient for phase index $\phi_n$ is $\exp(-\mathrm{i}\pi\phi_n/2)$. The evaluator uses zero-forcing beamforming and water filling, and converts reciprocal natural-log sum-rate objective $f$ to $1/(f\ln 2)$ bit/s/Hz. The [channel panel](ris-panels.json) identifies the frozen splits and their generation seeds.

The model uses four base-station antennas, four users with unit weights, transmit power $10^{2/10}$, and unit normalized noise power. The base station and RIS are at $(0,0)$ and $(100,0)$ m. User locations are $(100+r\cos\theta,30+r\sin\theta)$ m with $r$ uniform on $[0,10)$ and $\theta$ uniform on $[0,2\pi)$. Direct and reflected path losses are $32.6+36.7\log_{10}d_{BU}$ and $20+20\log_{10}d$ dB, respectively, with distances in meters. The noise reference is $-170+10\log_{10}(180000)$ dB. Direct fading is unit-variance circular complex Gaussian and reflected links use Rician factor 10. Arrays have half-wavelength spacing and independent steering angles uniform on $[0,1)$ radians.

Each size has two training channels, one validation channel, and two test channels. The three design seeds each have 500,000,000 training FEs and 5,000,000 validation FEs, with 50,000 FEs per training solver run. Up to ten distinct candidates by mean training loss receive two 50,000-FE validation runs per channel. The mean of the five validation-channel medians selects the final algorithm. Each selected algorithm receives ten 50,000-FE test runs per channel. Initialization uses uniform phases. Repeated occurrences of the same component share operator parameters within a candidate graph.

Sequential Beamforming starts from random phases, sweeps elements in order, evaluates alternative phases, accepts strict improvements, and stops after a sweep without improvement or on budget exhaustion. The random phase baseline evaluates independent phases to the budget. GA uses 50 solutions, tournament selection, round-robin survivor selection, and uniform crossover and random resetting each with per-coordinate probability 0.2. ILS uses single-coordinate resetting and full reinitialization. SA uses single-coordinate resetting and starts at temperature 0.1. Both ILS and SA use one solution. Table IV reports the median of the two test-channel medians at each size, using 30 runs per method and channel across the design seeds.

## Raw material stacking

The study uses 39 industrial instances split into 21 training, six validation, and 12 test instances. The [instance split](stacking-split.json) uses the same numbered instances as the application results. The loading model holds boxes upright, allows horizontal rotation and multiple compatible rack specifications per SKU, fills available space in open racks before adding racks, and minimizes the unused fraction of rack volume during design. The 28 starting specifications have bases of 180 × 60 or 240 × 120 cm and heights from 20 to 150 cm in 10 cm increments. For boxes that fit none, the model extends the larger base as needed and rounds the required height up to the next 10 cm.

Each of three design runs starts with the greedy constructor as the first candidate. The constructor processes SKUs by decreasing single-box volume, selecting the compatible rack specification and orientation with the smallest added rack volume and favoring the smaller rack for ties. It is also available as a search operator. Repeated occurrences of the same component share operator parameters within a candidate graph.

The per-seed design cap is 1,056,000,000 FEs, with 1,050,000,000 for training and 6,000,000 reserved for validation. Up to 1,000 candidates receive 50,000 training FEs per instance. Up to ten distinct candidates by mean training loss receive two 50,000-FE validation runs per instance. The mean of the six validation-instance medians selects the best candidate. Each selected algorithm receives ten 100,000-FE test runs per instance. GA, ILS, and SA use the RIS baseline settings and each receive 30 runs of 100,000 FEs per test instance. Stochastic initialization uses random SKU order and compatible loading choices. The greedy baseline constructs one deterministic layout per instance.

Table V first averages unused volume (m³) across runs for each instance, then averages those 12 means with equal weight. It also counts individual runs that match or beat the greedy layout on the same instance. The [application budgets](application-budgets.json) give the shared design seeds and exact performance-study FE caps for RIS and stacking.
