# Conformer populations and thermal response from uncertain energies

[![Tracked source bytes by language, including tests](docs/source-bytes.svg)](#implementation-map)

Two low-energy conformers can have very different signals. A small uncertainty in their separation may matter more than a much larger uncertainty shared by both. This package follows that difference through to the observable.

Compute conformer populations, effective ensemble sizes and temperature responses from discrete energy levels. The package runs as a Python command or as a local experiment service. The included study uses synthetic examples.

```mermaid
flowchart LR
    A["Discrete energy levels"]
    B["Shifted log weights"]
    C["Normalized population"]
    D["Temperature derivative"]
    E["Perturbed energy draws"]
    A --> B --> C --> D --> E
```

## Additional analysis

**[Relaxation after a temperature jump](docs/advanced-computation.md)**

Equilibrium populations describe the late-time limit of a reversible, connected model. They cannot answer how long the population retains memory of a previous temperature. The [Go solver](science/main.go) starts at one equilibrium, switches the temperature instantaneously and follows the transient signal through a supplied network of barriers.

```sh
go run ./science < science/jump.json
```

[Go implementation](science/main.go) · [Test cases](science/main_test.go) · [Example result](science/result.json)

## Implementation map

The chart counts bytes in tracked source and test files by extension. It excludes data, documentation, lockfiles and workflow configuration. Rebuild it from the repository root with `python scripts/source_bytes.py` after staging new files. GitHub Linguist uses its own classification rules.

| Language | Module | Responsibility |
| --- | --- | --- |
| Python | [Model](ensemblethermo/model.py) · [FastAPI](ensemblethermo/service.py) | Research computation and experiment API |
| Go | [Batch client](cmd/batch/batch.go) | Concurrent submissions with ordered receipts |
| Rust | [Independent calculation](native/check.rs) | Recompute selected measurements from tabular observations |
| Java | [Comparison utility](native/Compare.java) | Validate keys and numerical tolerances |
| SQL | [SQLite schema](ensemblethermo/schema.sql) | Transactional storage and windowed comparisons |
| Shell | [Verification script](scripts/check.sh) | Build and run the cross-language checks |

## Run the study

Use Python 3.11 or 3.12 from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
ensemble-thermo examples/input.json
python -m ensemblethermo.experiment
python -m pytest -q
```

The first command after installation reads [this input](examples/input.json) and writes a JSON report to standard output. The second runs the [controlled study](ensemblethermo/experiment.py). Compare your output with the [reference report](examples/report.json) and [recorded experiment](examples/experiment.json). Minor floating-point differences can occur across numerical libraries.

## What to look for

At 1 kcal/mol input noise, linearization estimated a signal standard deviation of 1.06. The simulation estimated 0.74.

Sum the gradient components. They cancel because a common shift cannot change the normalized distribution. When noise is large enough to swap the ordering of low-energy states, compare the simulated mean and spread with the linear prediction before quoting an interval.

## Read the implementation

| Question | Start here |
| --- | --- |
| Which assumptions drive the result? | [Derivation, worked example and failure modes](docs/methods.md) |
| What does the estimator actually compute? | [Core implementation](ensemblethermo/model.py) and [audit](ensemblethermo/audit.py) |
| Which checks are independent? | [Verification protocol](docs/verification.md) and [Rust computation](native/check.rs) |
| How are runs stored and compared? | [Architecture and transaction model](docs/architecture.md) |
| How do I replay a batch? | [Operator guide](docs/operations.md) |
| How do I challenge the assumptions? | [Tests](tests) and [experiment design](docs/experiment.md) |

## Scope and provenance

The levels and observables are fixed across temperature. No vibrational, solvent or kinetic model is implied. Count symmetry-equivalent minima once when multiplicity is explicit. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

This research prototype includes AI-assisted code and documentation. The model, audit, experiment and Rust calculation are specific to this project. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
