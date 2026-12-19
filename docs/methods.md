# Conformer populations and thermal response from uncertain energies

Which conformer groups drive a temperature-dependent signal? Treat each group as a discrete level with a multiplicity. Normalize log weights log(g) − E/(RT) using log-sum-exp. The response derivative is Cov(A,E)/(RT²), giving a direct check against finite differences.

## Mathematical model

$$
\frac{\partial\langle A\rangle}{\partial E_i}=-\frac{p_i(A_i-\langle A\rangle)}{RT}
$$

Two levels at equal energy with multiplicities one and three have populations 0.25 and 0.75. Signals of 2 and 6 give a mean of 5. Splitting the second group into three identical microstates leaves the mean and entropy unchanged. Counting all three explicitly while also retaining their multiplicity would overstate their contribution.

## Input contract

Provide energies in kcal/mol, temperatures in kelvin and one scalar observable per level. Multiplicities are positive integers. Entropy includes microstate multiplicity. The effective count is exp(S/R). Free energy retains the supplied zero of energy. The fluctuation heat capacity is in kcal/(mol K).

Read the [complete JSON fixture](../examples/input.json) alongside the [input handling code](../ensemblethermo/model.py). Keep the fixture order when comparing the saved output. If a data transformation changes units, document the conversion before fitting or replaying the model.

## Why this validation design

Use a shared normal factor for common-mode error and independent residuals for level-specific error. The same energy draws are used at every temperature. Report central 95% simulation intervals conditional on the supplied uncertainty model.

Sum the gradient components. They cancel because a common shift cannot change the normalized distribution. When noise is large enough to swap the ordering of low-energy states, compare the simulated mean and spread with the linear prediction before quoting an interval.

## Cost and failure modes

Monte Carlo memory grows with draws times levels. A common factor imposes the same nonnegative pairwise correlation on standardized errors. Anticorrelated energies and arbitrary covariance matrices require another noise model.

The levels and observables are fixed across temperature. No vibrational, solvent or kinetic model is implied. Count symmetry-equivalent minima once when multiplicity is explicit. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

[Study protocol](experiment.md) · [Cross-language verification](verification.md)
