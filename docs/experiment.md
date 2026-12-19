# Experimental protocol

**Measure when first-order uncertainty propagation breaks down**

Differentiate the ensemble signal with respect to each level energy. Compare its delta-method standard deviation with an independent Monte Carlo estimate at three noise scales. The output also records the nonlinear shift in the mean signal. Linearization uses local gradients and can miss population switching.

## Reproduction

```sh
python -m ensemblethermo.experiment > reproduced.json
python -m pytest -q tests/test_experiment.py tests/test_audit.py
```

Run these commands from the repository root. The study constructs its own cases in [experiment.py](../ensemblethermo/experiment.py). Editing the CLI example changes a separate run. Keep both inputs when reporting a discrepancy.

## Recorded observation

At 1 kcal/mol input noise, linearization estimated a signal standard deviation of 1.06. The simulation estimated 0.74.

[Inspect the recorded values](../examples/experiment.json). The numbers describe one scripted experiment. Signal strength, sampling scheme and input distribution constrain any extrapolation.

## A falsification exercise

Set every sigma to the same positive value and correlation to one. Each population interval should collapse to the point estimate even though the absolute free energy moves.

Keep the original file unchanged and write the altered data to `alternative.json`. Run the following comparison before inspecting any aggregate metric.

```sh
ensemble-thermo examples/input.json > baseline.json
ensemble-thermo alternative.json > alternative-report.json
diff -u baseline.json alternative-report.json
```

A nonzero diff exit status is expected when the output changes. Check which fields moved, whether the change propagated to the audit and whether it is consistent with the mechanism above.

## What to record in a replication

Include the exact Git revision, input, Python version, dependencies, random seed where applicable and both reports. Describe any excluded cases, changed denominators or unavailable metrics. Record a null result as carefully as a positive one.

Sum the gradient components. They cancel because a common shift cannot change the normalized distribution. When noise is large enough to swap the ordering of low-energy states, compare the simulated mean and spread with the linear prediction before quoting an interval.
