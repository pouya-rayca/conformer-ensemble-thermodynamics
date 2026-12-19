# Ensemble Thermo

Compute conformer populations, effective ensemble sizes and temperature responses from discrete energy levels.

## Research question

Which conformer groups drive a temperature-dependent signal? Treat each group as a discrete level with a multiplicity. Normalize log weights log(g) − E/(RT) using log-sum-exp. The response derivative is Cov(A,E)/(RT²), giving a direct check against finite differences.

## Run an experiment

Use Python 3.11 or 3.12. The example runs locally without API keys or a network connection after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
ensemble-thermo examples/input.json
python -m pytest -q
```

[Input fixture](examples/input.json) · [Example output](examples/report.json) · [Implementation](ensemblethermo/model.py)

## Data and interpretation

Provide energies in kcal/mol, temperatures in kelvin and one scalar observable per level. Multiplicities are positive integers. Entropy includes microstate multiplicity. The effective count is exp(S/R). Free energy retains the supplied zero of energy. The fluctuation heat capacity is in kcal/(mol K).

## Scope

The levels and observables are fixed across temperature. No vibrational, solvent or kinetic model is implied. Count symmetry-equivalent minima once when multiplicity is explicit. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

## Validation study

Propagate correlated energy errors into population intervals. Use a shared normal factor for common-mode error and independent residuals for level-specific error. The same energy draws are used at every temperature. Report central 95% simulation intervals conditional on the supplied uncertainty model.

See the [analysis](ensemblethermo/audit.py) and [regression cases](tests/test_audit.py). The command includes these results under `audit`.

## Reproduce the experiment

**Measure when first-order uncertainty propagation breaks down**

Differentiate the ensemble signal with respect to each level energy. Compare its delta-method standard deviation with an independent Monte Carlo estimate at three noise scales. The output also records the nonlinear shift in the mean signal. Linearization uses local gradients and can miss population switching.

```sh
python -m ensemblethermo.experiment
```

[Experiment code](ensemblethermo/experiment.py) · [Recorded results](examples/experiment.json) · [Checks](tests/test_experiment.py)
