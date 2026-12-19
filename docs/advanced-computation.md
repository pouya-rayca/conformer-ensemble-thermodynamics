# Relaxation after a temperature jump

Equilibrium populations describe the late-time limit of a reversible, connected model. They cannot answer how long the population retains memory of a previous temperature. The [Go solver](../science/main.go) starts at one equilibrium, switches the temperature instantaneously and follows the transient signal through a supplied network of barriers.

```sh
go run ./science < science/jump.json
go test ./science
```

The [synthetic example](../science/jump.json) uses the same four energy levels and observables as the equilibrium study. The barriers and attempt frequencies are illustrative parameters. No experimental timescale is inferred.

## Rate convention

For each undirected transition channel between levels i and j, supply an absolute saddle energy B in kcal/mol and a positive attempt frequency ν in inverse time units. The saddle must be at least as high as both adjoining levels. Temperatures are in kelvin. The forward rate divides by the source multiplicity g.

$$
q_{ij}=\frac{\nu}{g_i}\exp\left[-\frac{B-E_i}{RT}\right].
$$

Multiplying by the equilibrium probability cancels both the source energy and its multiplicity. The resulting flux is the same in both directions. Repeated barriers represent parallel channels and add to the total rate. A multiplicity represents equivalent microstates grouped into one level, with the supplied attempt frequency aggregated across its transition channels.

```mermaid
flowchart LR
    A[Initial equilibrium] --> B[Temperature change]
    B --> C[Reversible transition rates]
    C --> D[Sparse stochastic matrix]
    D --> E[Poisson weighted products]
    E --> F[Signal and distance to final equilibrium]
```

## Why uniformization?

The largest total exit rate defines λ. Dividing the generator by λ and adding the identity produces the stochastic matrix P. Each time step is a Poisson mixture of powers of P.

$$
p(t+h)=\exp(-\lambda h)\sum_{k=0}^{\infty}
\frac{(\lambda h)^k}{k!}p(t)P^k.
$$

The implementation multiplies a row vector by sparse outgoing transitions. It divides long intervals so the Poisson mean stays at most 16. Once coefficients are decreasing, a geometric upper bound controls the omitted tail. Renormalizing the retained terms changes the mixture by at most that tail in total variation. The cumulative bound adds substep bounds because a stochastic matrix contracts total variation. Floating-point error and uncertainty in physical parameters fall outside this bound.

## Inspecting a trajectory

The example changes from 260 to 350 K. The observable starts at approximately 1.124 and approaches 1.254. At time 1, total variation from the target is about 0.0277. There is no general requirement that the observable itself move monotonically in a multilevel system.

The [tests](../science/main_test.go) compare with the closed-form two-state solution, verify stationarity, and show that duplicating every channel halves the relaxation timescale. A disconnected graph, invalid barrier or numerically vanishing transition is rejected. The solver limits a trajectory to 10,000 substeps. Very stiff networks may require a different propagator.
