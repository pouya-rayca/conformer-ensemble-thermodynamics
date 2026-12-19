# What changes when three microstates become one?

[Project overview](README.md) · [Baseline report](examples/report.json) · [Method notes](docs/methods.md) · [Model tests](tests/test_model.py)

## The two bookkeeping operations

The second level of the [four-level example](examples/input.json) sits 0.75 kcal/mol above the first and represents three microstates. At 298.15 K the population ratio of level 1 to level 0 is the Boltzmann factor for that gap multiplied by three. Numbering starts at zero.

Changing the energy zero multiplies every statistical weight by the same factor. Normalization removes it. Collapsing the second level’s multiplicity changes only its own weight. The following rows track equilibrium quantities at the middle temperature.

| Common offset in kcal/mol | Level 1 multiplicity | Level 1 probability | Signal | Free energy in kcal/mol |
|---:|---:|---:|---:|---:|
| 0 | 3 | 0.4345 | 1.1875 | −0.3948 |
| 10 | 3 | 0.4345 | 1.1875 | 9.6052 |
| 0 | 1 | 0.2039 | 0.9378 | −0.1922 |

The free energy follows the offset exactly up to numerical precision. Its absolute value alone cannot diagnose a population change.

## Reproduce the comparison

After [installing the project](README.md#run-the-study), run this block from the repository root. It works on copies of the synthetic fixture and leaves the original files unchanged.

```sh
python - <<'PYTHON'
import json
from copy import deepcopy
from pathlib import Path
from ensemblethermo.model import analyze

data = json.loads(Path("examples/input.json").read_text())
for shift, copies in ((0, 3), (10, 3), (0, 1)):
    d = deepcopy(data)
    d["energy"] = [energy + shift for energy in d["energy"]]
    d["degeneracy"][1] = copies
    row = analyze(d)["levels"][1]
    print(shift, copies, row["population"][1], row["signal"], row["free_energy"])
PYTHON
```

## A check for conformer preprocessing

Decide whether repeated records represent genuinely distinct microstates with the same energy or copies of a single generated pose. Counting duplicates as degeneracy gives a state extra equilibrium weight. Collapsing distinct states destroys it. Preserve an explicit mapping from source records to levels.

The [uncertainty experiment](examples/experiment.json) varies the size of energy errors. At σ = 1 the linearized signal spread is 1.056 against a simulated 0.740. The bounded observable and normalization make large perturbations nonlinear. A shared additive shift alone would contribute zero signal variance.

For time-dependent signals, inspect the [jump model](docs/advanced-computation.md). An equilibrium population fixes a stationary ratio but leaves the absolute relaxation timescale undetermined.

## Trace the calculation

[Model](ensemblethermo/model.py) · [Audit](ensemblethermo/audit.py) · [Audit tests](tests/test_audit.py) · [Controlled experiment](ensemblethermo/experiment.py)

## Related experiment

[Multistate reweighting and correlated uncertainty](overlap/README.md)

A [four-well simulation](overlap/results.json) holds equilibrium distributions fixed and varies time correlation. Treating strongly correlated frames as independent gave 32.5% coverage for nominal 95% intervals. Grouping 64 consecutive frames raised it to 91.9%.
