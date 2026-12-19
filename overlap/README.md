# When does a free-energy interval cover the truth?

Four harmonic wells give us an unusually useful control experiment. We can
change the correlation time of every trajectory while holding the equilibrium
distributions fixed. In [the seeded study](results.json), the mean overlap
gap stayed near 0.367 across both conditions. Yet the fraction of nominal
95% intervals containing the known endpoint difference fell from 96% to 33%
when we treated correlated frames as independent.

## Run from the repository root

Use Python 3.10+ with NumPy and SciPy. Tests also use pytest.

```bash
python -m overlap fit overlap/fixture.json --block 2
python -m overlap study --seed 712 --replications 160 > /tmp/overlap-study.json
python -m pytest -q overlap/tests
```

[The eight-frame fixture](fixture.json) illustrates the JSON layout. It has a
symmetry exchanging the two states and reversing the sign of the observable.
Both the fitted difference and the reweighted mean should be zero to roundoff.
Use longer trajectories for inference.

- `counts` lists positive integer frame counts for at least two sampled states.
- `reduced[i][n]` is the finite dimensionless potential of state i on pooled
  frame n. Concatenate source trajectories in state order and retain time
  order. Each frame must be evaluated at **every** sampled state.
- Optional `target` and `observable` arrays use exactly the same frame order.
  Supply the target potential even if only its expectation is of interest.
- `--block` must divide every count and leave at least two blocks in each
  trajectory. This validates the arithmetic only. With just two blocks the
  standard error can fluctuate wildly.

For a new calculation, use a common configuration measure and include the
appropriate thermodynamic factors in every reduced potential. Free energies
are dimensionless, relative to the first sampled state. Changing the reference
state changes their individual values and preserves pairwise differences.

```python
import numpy as np
from overlap import fit, contrast, bootstrap
from overlap.study import generate, TARGET

x, u, counts = generate(1024, 0.9, np.random.default_rng(712))
model = fit(u, counts)
endpoint = contrast(model, [-1, 0, 0, 1], block=64)
target = model.reweight(TARGET.potential(x))
print(endpoint, target.expectation(x), target.effective_frames)

draws = bootstrap(u, counts, block=64, repetitions=200, seed=713)
print(np.quantile(draws[:, -1] - draws[:, 0], [0.025, 0.975]))
```

## From reduced potentials to relative normalizers

The estimator follows [Shirts and Chodera's multistate Bennett acceptance ratio
method](https://pmc.ncbi.nlm.nih.gov/articles/PMC2671659/). Write the free
energy as $f_i=-\log Z_i$ up to an additive constant. The conditional probability
that frame $n$ came from source $i$ is

$$
p_{in}=N_i\exp(f_i-u_{in})/D_n,\qquad
D_n=\sum_j N_j\exp(f_j-u_{jn}).
$$

The fitted row sums must equal the observed counts. We minimize
$\sum_n\log D_n-\sum_i N_i f_i$ with $f_0=0$ by damped Newton updates.
[The solver](solver.py) removes common frame offsets and state energy zeros
before evaluating log sums, then restores the reference for target estimates.
The score Jacobian is a graph Laplacian with edge weights
$\sum_n p_{in}p_{jn}$. Accumulating its diagonal from the edges avoids
subtracting almost equal numbers in a nearly disconnected state.

The normalized overlap matrix is $O_{ij}=\sum_n p_{in}p_{jn}/N_i$. Its rows
sum to one at convergence and $N_i O_{ij}=N_j O_{ji}$. We compute the gap
$1-\lambda_2$ through a symmetric similarity transform. A small gap warns of
poorly determined offsets between groups of states. A vanishing score can
coexist with disconnected groups, so the solver also checks the gap. The
default rejection floor of $10^{-9}$ is a numerical safeguard. A gap above
this floor gives no guarantee that the sampled configurations cover all modes.

An unsampled target receives masses $\exp(-u_{tn})/D_n$. Their sum determines
the relative normalization and their normalized values $w_n$ yield expectations.
The Kish count $1/\sum_n w_n^2$ measures concentration of the weights. It
ignores serial dependence and cannot detect missing regions of target support.

## Two uncertainty calculations

[Batch means](uncertainty.py) uses one independent stationary trajectory per
source. Within each source $i$, form $m_i$ consecutive disjoint blocks and
sum the probability vectors within each block. Let $S_i$ be the sample
covariance of those sums. Subtracting the source indicator from every frame
would add the same constant to every block and leave $S_i$ unchanged.

In the coordinates excluding state zero the sandwich covariance is

$$
\widehat V=H^{-1}\left(\sum_i m_i S_i\right)H^{-T},
$$

where $H$ is the total score Jacobian restricted to the same coordinates.
The code solves two linear systems and inserts a zero row and column for the
reference. A zero-sum contrast $c$ gets a normal interval from
$\sqrt{c^T\widehat V c}$. Compare several block lengths, seeking stability
while retaining many blocks per source.

The circular bootstrap independently samples consecutive runs with replacement
inside each trajectory, wrapping at its end. Each draw preserves the original
source counts and refits the full model. An unresolved draw raises an error.
This avoids filtering difficult draws from the reported distribution. Both
methods assume stationarity and sufficiently short memory. Replica exchange,
coupled trajectories and multiple chains concatenated within a state require
a resampling design that respects those dependencies.

## Calibration with an analytic endpoint

For $u_i(x)=a_i+k_i(x-\mu_i)^2/2$, integration gives
$f_i=a_i+\frac12\log(k_i/(2\pi))$. [The experiment](study.py) starts each
standardized coordinate from a unit Gaussian and advances it with a stationary
AR(1) recursion before restoring the well's mean and variance. The endpoint
difference is 0.796574. We ran 160 replicates of 1,024 frames per well and
paired the Gaussian innovations across the two correlation conditions.

| Lag-one correlation | Block length | Empirical SD | Mean reported SE | Coverage | Monte Carlo SE of coverage |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.0499 | 0.0542 | 96.25% | 1.50 pp |
| 0 | 16 | 0.0499 | 0.0543 | 94.38% | 1.82 pp |
| 0 | 64 | 0.0499 | 0.0538 | 93.75% | 1.91 pp |
| 0.9 | 1 | 0.2190 | 0.0539 | 32.50% | 3.70 pp |
| 0.9 | 16 | 0.2190 | 0.1657 | 88.13% | 2.56 pp |
| 0.9 | 64 | 0.2190 | 0.2088 | 91.88% | 2.16 pp |

The mean SE at block length 64 recovered about 95% of the empirical spread in
the correlated condition. Coverage still fell short of nominal in this run.
The last column reports binomial Monte Carlo standard errors in percentage
points. A fixed block length from this example should be reassessed for each
new dataset. The independent [numerical tests](tests) also check scalar
Bennett roots, direct quadrature, exact discrete masses and score derivatives.
