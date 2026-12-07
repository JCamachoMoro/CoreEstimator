# CoreEstimator

Python implementation and numerical experiments for *A Linear Programming Approach to Inner Approximate the Core in Cooperative Games*.

If you use CoreEstimator in your research, please cite:

> Camacho, J., Gonçalves-Dosantos, J. C., & Sánchez-Soriano, J.
> A Linear Programming Approach to Inner Approximate the Core
> in Cooperative Games. *Expert Systems with Applications* (under review).

The estimator solves a sequence of linear programs with sampled objective vectors. The convex hull of the distinct optimal extreme allocations is an inner approximation of the core. Every point of this hull satisfies the original coalitional rationality and efficiency constraints.

## Installation

Use Python 3.12.3 to reproduce the manuscript's software environment. From the repository root, create and activate a virtual environment, then install the pinned dependencies and the package.

On Windows (PowerShell):

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
~~~

On Linux or macOS:

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
~~~

All commands below are run from the repository root. The numerical dependencies are HiGHS 1.8.0, NumPy 2.2.4, SciPy 1.15.2 and threadpoolctl 3.6.0. The benchmark scripts limit numerical thread pools to one thread; HiGHS is also configured with one thread.

## Repository layout

| Path | Purpose |
| --- | --- |
| `core_estimation/games.py` | Characteristic functions and parameters for the five benchmark families |
| `core_estimation/lp.py` | Full sparse coalition LP and persistent HiGHS primal simplex |
| `core_estimation/sampling.py` | Objective distributions and payoff-grid deduplication |
| `core_estimation/reference.py` | Reference vertices, volumes and independent uniform core probes |
| `core_estimation/measures.py` | EPR, VR, RDC, hull membership and normalized Hausdorff distance |
| `core_estimation/simulations.py` | Point generation, phase timing, checkpoint evaluation and adaptive validation |
| `core_estimation/hit_and_run.py` | Hit-and-run sampling in the relative affine hull |
| `core_estimation/benchmark_hr.py` | Point-generation comparisons of D, R and H&R |
| `core_estimation/hull_worker.py` | Direct convex hull evaluation with a configurable time limit |
| `core_estimation/storage.py` | CSV output |
| `benchmarks/run_simulations.py` | Tables 1–5: fixed objective budgets |
| `benchmarks/run_hr.py` | Table 6: matched generation-time comparison |
| `benchmarks/run_adaptive.py` | Table 7: adaptive stopping |
| `benchmarks/process_results.py` | Statistical summaries and LaTeX tables |
| `data/` | Generated data and tables (ignored by Git) |

## Numerical method

All three experiment drivers use the explicit full coalition LP, with one row for every nonempty proper coalition (2^n - 2 inequalities), and one efficiency equality. The LP is loaded once per replicate, and the primal simplex basis is reused as the objective changes. HiGHS uses primal and dual feasibility tolerances of 1e-9. Implied column bounds and matched-pair equalities in the assignment model are identified without removing any original coalition row. HiGHS presolve is enabled, and recovery from stalled simplex solves can use dual simplex or IPM with crossover.

Scheme D samples each objective component independently and uniformly from {-1, 0, 1}, then adds a continuous uniform perturbation with radius 1/(8 t v(N)), where t = 2n(n-2) for the non-convex model and t = 1 otherwise. Scheme R samples a normalized Gaussian direction, scaled by an independent uniform radius U^(1/n). HiGHS minimizes the generated costs; these symmetric objective distributions make this equivalent in distribution to the maximization formulation. The implementation checks the payoff grid and deduplicates distinct vertices.

Reduced coordinates are used only for reference and sampled hull geometry when appropriate: the last coordinate is dropped for Models 1–4 and the buyer coordinates are retained for Model 5. The reference assignment volume in the m buyer coordinates is computed analytically as m + 1, rather than enumerating all facets of the reference hull. Hausdorff distances are evaluated in the original Euclidean payoff space and normalized by the reference diameter.

## 1. Fixed-budget model experiments (Tables 1–5)

~~~sh
python -m benchmarks.run_simulations --game all --replicates 100 --timing --output data/model_runs.csv
~~~

This is the full configuration. The default schemes are D and R, with the following nested objective budgets per replicate.

| Model | Players | Objective budgets k |
| --- | --- | --- |
| Savings | 6, 8 | 100, 250, 500 |
| Non-convex | 10 | 500, 2,500, 10,000 |
| Non-convex | 11, 12 | 500, 2,500 |
| Non-convex | 13 | 500, 2,500, 25,000 |
| Museum | 8, 9, 10, 11 | 100, 250, 500 |
| Bankruptcy | 6, 8, 10, 12 | 100, 250, 500 |
| Assignment | 10, 18 | 100, 250, 500 |

For timed runs, generation and geometry are separate passes: selected game, size, scheme and replicate jobs are shuffled with a deterministic master seed before generating all checkpoints. Reference geometry is evaluated afterward. The first pass retains the distinct checkpoint arrays in memory. The full run can be very expensive, particularly for the largest instances and their direct hulls.

To run a specific family, size or range of replicates, use separate output files. For example:

~~~sh
python -m benchmarks.run_simulations --game savings --timing --output data/savings.csv
python -m benchmarks.run_simulations --game nonconvex --players 13 --schemes D --replicates 10 --first-replicate 1 --timing --output data/nonconvex13_D_1_10.csv
python -m benchmarks.run_simulations --game nonconvex --players 13 --schemes D --replicates 10 --first-replicate 11 --timing --output data/nonconvex13_D_11_20.csv
~~~

Use `--draws` to override the budgets, `--no-timing` for accuracy-only simulations, and `--no-hausdorff` to skip Hausdorff evaluation. The master seed can be changed with `--seed` (default 20261127). The independent sampling and evaluation streams are determined by the master seed, game, player count, replicate and stream identifier.

### Volume calculation

The default paper policy computes direct projected hull volumes, except for the following dagger-marked rows:

| Model | Budget | Independent uniform probes |
| --- | --- | ---: |
| Bankruptcy (10) | 250, 500 | 4,096 |
| Bankruptcy (12) | 100, 250, 500 | 4,096 |
| Assignment (18) | 500 | 8,192 |

The same probe set is reused across probe-based nested checkpoints of a replicate. These probes are independent of the point-generation stream. In all other paper rows (including the 11-player museum and assignment (18) at 100 and 250 draws), direct hull volumes are used. Rank-deficient approximations have zero relative volume.

Use `--volume direct`, `--volume probe`, or `--volume none` to override this policy. The `--probes` option changes the number of uniform probes. Direct hull computations have a default 600-second per-call limit; increase `--hull-seconds` if needed. Uncompleted direct volumes and phase times are left unavailable, not replaced by fabricated values.

### Timing

Specify `--timing` to record all phase times in seconds. LP build includes the constraint construction; solver loading is recorded separately. Step 1 includes generation of objectives, reoptimization and collection of distinct vertices. Step 2 includes direct hull projection, construction and volume evaluation. Step 2 and total time are left blank on probe-based rows and on incomplete direct hulls. Probe generation and evaluation, reference geometry, centroid and Hausdorff calculations, and CSV output are not included in the phase sum.

## 2. Comparison with hit-and-run (Table 6)

~~~sh
python -m benchmarks.run_hr --seconds 2 5 10 --replicates 100 --volume direct --timing --output data/comparison_runs.csv
~~~

The default comparison uses D, R and H&R for Savings (8), Non-convex (11), Museum (10), Bankruptcy (10) and Assignment (10). The matched time caps are 2, 5 and 10 seconds, including constraint setup, initialization, H&R's 100-transition burn-in, point generation and retention. Volume and Hausdorff evaluation take place afterward.

H&R starts at a Chebyshev center in the relative affine hull. Each transition samples an independent unit direction in that hull, computes the feasible chord and samples uniformly along the chord. The assignment game uses the matched-pair equalities to identify that affine hull. The full constraint system is constructed once for each walk.

Direct hull evaluation of a long retained H&R trace can be expensive. For alternative numerical investigations, `--volume probe` uses independent uniform reference allocations (1,024 by default, configurable with `--probes`), shared between methods and budgets. Numerical lower and upper fractions are retained where probe membership is unresolved. These probe-based runs are not the direct-volume comparison of Table 6.

Examples of shorter or restricted comparisons:

~~~sh
python -m benchmarks.run_hr --game museum --methods D R HR --seconds 2 5 10 --replicates 2 --timing --output data/hr_museum_pilot.csv
python -m benchmarks.run_hr --game assignment --draws 40 100 --replicates 2 --timing --output data/hr_assignment_draws.csv
~~~

The second example is a draw-budget comparison, not a reproduction of Table 6. The LaTeX comparison table only aggregates the 2-, 5- and 10-second settings; other explicit budgets remain available in the CSV summaries.

## 3. Adaptive stopping (Table 7)

~~~sh
python -m benchmarks.run_adaptive --replicates 11 --timing --output data/adaptive_runs.csv
~~~

The five instances are the same as in Table 6. Both D and R are run for tolerances 0.10, 0.05 and 0.01. The default batch size is n^2 and the maximum **total** direction budget (initial sampling and all validation batches) is 5,000. This follows Section 3.4 of the manuscript.

1. Generate an initial batch of D/R objective vectors and collect the distinct extreme points.
2. Hold the current candidate hull fixed. Generate a fresh independent batch of directions uniformly on the unit sphere, of the same size as the initial batch.
3. For every direction, compute the two supporting extrema and the normalized support-function gap against the fixed candidate hull.
4. Add the newly recovered distinct extreme points to the hull after all gaps have been evaluated. Count the entire validation batch, including the batch that satisfies the stopping criterion.
5. Stop if the maximum observed gap is at most epsilon, or if the total direction budget is exhausted. Otherwise, return to Step 2 without generating additional D/R objectives.

The reported count `draws` (k in Table 7) is the sum of the initial `training_draws` and all `validation_draws`. Each validation direction requires two LP solves, so `lp_solves = training_draws + 2 * validation_draws = draws + validation_draws` counts objective LP requests (excluding internal solver recovery attempts). Both counts and the final maximum gap are saved in the raw CSV. The stopping time includes setup, initial sampling and the complete validation process, including the accepting batch.

The paper specifies a budget consisting of complete batches. The effective cap is `floor(cap / batch) * batch`; at least two batches must fit. Thus, with the default requested cap of 5,000, the effective caps are 4,992 for n = 8, 4,961 for n = 11 and 5,000 for n = 10.

Proposition 5's confidence guarantee is conditional on its sample-size requirement. With `r = floor(cap / batch)`, the conservative required validation batch size is

    required_batch = ceil(log(r / delta) / -log(1 - alpha))

The values alpha and delta default to 0.05. The implementation uses the specified batch size, not an automatically enlarged batch. It reports `required_validation_batch` and `confidence_target_met` so users can check whether the sufficient bound is met; choose `--batch` accordingly if the guarantee is required. The guarantee concerns directional error for accepted approximations, not exact recovery or a deterministic minimum VR. No acceptance guarantee is claimed if the budget is exhausted without passing validation.

The returned hull is evaluated outside the stopping timer. VR is probed for savings and assignment (8,192 probes by default) and evaluated by the model volume policy for the other instances.

Example with selected settings:

~~~sh
python -m benchmarks.run_adaptive --game museum --epsilon 0.10 0.05 --replicates 2 --timing --output data/adaptive_museum_pilot.csv
~~~

Optional parameters include `--epsilon`, `--cap`, `--batch`, `--alpha`, `--delta`, `--probes`, `--replicates`, `--first-replicate` and `--seed`.

## 4. Aggregate results and generate LaTeX tables

~~~sh
python -m benchmarks.process_results data/model_runs.csv data/comparison_runs.csv data/adaptive_runs.csv --output data/summary.csv --latex data/paper_tables.tex
~~~

If the simulations are split into several files, pass all corresponding raw CSVs to the same command. The aggregation computes the mean and sample standard deviation of each metric from the independent replicate rows and rejects duplicate replicate records for the same setting. Sample counts and completion statuses are retained in the summary, including blank metrics for incomplete geometry. EPR, VR, RDC and normalized Hausdorff distance are displayed as percentages. Phase times are displayed in seconds. The generated LaTeX file requires the `booktabs` and `graphicx` packages.

For quality-only reporting, add `--quality-only`. All experiment scripts refuse to overwrite existing output files. Use fresh names or select new replicate ranges, and merge the desired raw files in the aggregation step.

## Quick checks before running full experiments

The following commands provide inexpensive checks using the same experiment drivers. They are not paper-scale runs.

~~~sh
python -m benchmarks.run_simulations --game nonconvex --players 10 --draws 10 20 --replicates 1 --timing --output data/smoke_models.csv
python -m benchmarks.run_hr --game assignment --players 2 --draws 20 40 --replicates 1 --timing --output data/smoke_hr.csv
python -m benchmarks.run_adaptive --game nonconvex --replicates 1 --epsilon 0.10 --cap 242 --timing --output data/smoke_adaptive.csv
python -m benchmarks.process_results data/smoke_models.csv data/smoke_hr.csv data/smoke_adaptive.csv --output data/smoke_summary.csv --latex data/smoke_tables.tex
~~~

The draw-budget H&R check is included in the CSV summary but not the time-budget LaTeX comparison table. To exercise the latter, choose an explicit 2-second cap instead of `--draws 20 40` and use a fresh output filename.

For all available command-line options:

~~~sh
python -m benchmarks.run_simulations --help
python -m benchmarks.run_hr --help
python -m benchmarks.run_adaptive --help
python -m benchmarks.process_results --help
~~~

The paper configurations above describe the intended reproduction runs. Wall-clock results depend on hardware, software versions and system load. The package does not include historical raw CSVs or regenerated paper results.

## License

This project is licensed under the MIT License.
See the LICENSE file for details.
