// Command science propagates a reversible conformer population after a
// temperature jump by uniformizing a continuous-time Markov chain.
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const gasConstant = 0.00198720425864083

type Barrier struct {
	I      int     `json:"i"`
	J      int     `json:"j"`
	Saddle float64 `json:"saddle"`
	Rate   float64 `json:"attempts_per_time"`
}
type Experiment struct {
	Energy             []float64 `json:"energy"`
	Multiplicity       []int     `json:"degeneracy"`
	Signal             []float64 `json:"observable"`
	InitialTemperature float64   `json:"initial_kelvin"`
	Temperature        float64   `json:"final_kelvin"`
	Times              []float64 `json:"times"`
	Barriers           []Barrier `json:"barriers"`
}

type Point struct {
	Time       float64   `json:"time"`
	Population []float64 `json:"population"`
	Signal     float64   `json:"mean_observable"`
	Distance   float64   `json:"total_variation_to_equilibrium"`
	ErrorBound float64   `json:"cumulative_poisson_tail_bound"`
}
type Trajectory struct {
	Target    []float64 `json:"equilibrium"`
	Frequency float64   `json:"uniformization_rate"`
	Points    []Point   `json:"trajectory"`
}

func (e Experiment) equilibrium(t float64) []float64 {
	p := make([]float64, len(e.Energy))
	minimum := e.Energy[0]
	for _, energy := range e.Energy {
		minimum = math.Min(minimum, energy)
	}
	mass := 0.
	for i, energy := range e.Energy {
		p[i] = float64(e.Multiplicity[i]) * math.Exp(-(energy-minimum)/(gasConstant*t))
		mass += p[i]
	}
	for i := range p {
		p[i] /= mass
	}
	return p
}

type jump struct {
	to          int
	probability float64
}
type network struct {
	out  [][]jump
	rate float64
}

func (e Experiment) compile() (network, error) {
	n := len(e.Energy)
	if n < 2 || n != len(e.Multiplicity) || n != len(e.Signal) || e.InitialTemperature <= 0 || e.Temperature <= 0 || len(e.Times) == 0 {
		return network{}, fmt.Errorf("require positive temperatures, times and aligned level vectors")
	}
	for i, m := range e.Multiplicity {
		if m <= 0 {
			return network{}, fmt.Errorf("nonpositive multiplicity at %d", i)
		}
	}
	g := network{out: make([][]jump, n)}
	exit := make([]float64, n)
	for k, b := range e.Barriers {
		if b.I < 0 || b.I >= n || b.J < 0 || b.J >= n || b.I == b.J || b.Rate <= 0 || b.Saddle < math.Max(e.Energy[b.I], e.Energy[b.J]) {
			return network{}, fmt.Errorf("invalid barrier %d", k)
		}
		// Use one symmetric transition-state flux per barrier. Dividing by the
		// source multiplicity ensures detailed balance for grouped levels.
		for _, pair := range [][2]int{{b.I, b.J}, {b.J, b.I}} {
			i, j := pair[0], pair[1]
			rate := b.Rate * math.Exp(-(b.Saddle-e.Energy[i])/(gasConstant*e.Temperature)) / float64(e.Multiplicity[i])
			if !(rate > 0) || math.IsInf(rate, 0) {
				return network{}, fmt.Errorf("barrier %d underflow or overflow", k)
			}
			g.out[i] = append(g.out[i], jump{j, rate})
			exit[i] += rate
			g.rate = math.Max(g.rate, exit[i])
		}
	}
	if math.IsInf(g.rate, 0) {
		return network{}, fmt.Errorf("exit rate overflow")
	}
	seen := make([]bool, n)
	seen[0] = true
	queue := []int{0}
	for len(queue) > 0 {
		i := queue[0]
		queue = queue[1:]
		for _, a := range g.out[i] {
			if !seen[a.to] {
				seen[a.to] = true
				queue = append(queue, a.to)
			}
		}
	}
	for i := range g.out {
		if !seen[i] {
			return network{}, fmt.Errorf("disconnected level %d", i)
		}
		for j := range g.out[i] {
			g.out[i][j].probability /= g.rate
		}
		g.out[i] = append(g.out[i], jump{i, 1 - exit[i]/g.rate})
	}
	return g, nil
}

func (g network) advance(x []float64) []float64 {
	y := make([]float64, len(x))
	for i, weight := range x {
		for _, a := range g.out[i] {
			y[a.to] += weight * a.probability
		}
	}
	return y
}

// Expand exp(lambda * (P-I)) with successive row-vector products. Once
// Poisson coefficients decrease, sum the remaining geometric majorant.
func (g network) step(x []float64, lambda float64) ([]float64, float64) {
	y := make([]float64, len(x))
	weight := math.Exp(-lambda)
	bound := 1.
	for k := 1; ; k++ {
		for i, v := range x {
			y[i] += weight * v
		}
		weight *= lambda / float64(k)
		if float64(k) > lambda {
			bound = weight / (1 - lambda/float64(k+1))
			if bound < 1e-14 {
				break
			}
		}
		x = g.advance(x)
	}
	// Renormalization conditions on the retained Poisson event, incurring
	// at most the omitted tail in total variation.
	sum := 0.
	for _, p := range y {
		sum += p
	}
	for j := range y {
		y[j] /= sum
	}
	return y, bound
}

func simulate(e Experiment) (Trajectory, error) {
	g, err := e.compile()
	if err != nil {
		return Trajectory{}, err
	}
	p := e.equilibrium(e.InitialTemperature)
	r := Trajectory{Target: e.equilibrium(e.Temperature), Frequency: g.rate}
	previous := 0.
	bound := 0.
	remaining := 10000
	for _, t := range e.Times {
		if t < previous {
			return Trajectory{}, fmt.Errorf("times must be nonnegative and sorted")
		}
		lambda := (t - previous) * g.rate
		steps := math.Ceil(lambda / 16)
		if steps > float64(remaining) {
			return Trajectory{}, fmt.Errorf("too many substeps, shorten time horizon or rescale rates")
		}
		remaining -= int(steps)
		for k := 0; k < int(steps); k++ {
			var increment float64
			p, increment = g.step(p, lambda/steps)
			bound += increment
		}
		sample := Point{Time: t, Population: p, ErrorBound: bound}
		for i, x := range p {
			sample.Signal += x * e.Signal[i]
			sample.Distance += .5 * math.Abs(x-r.Target[i])
		}
		r.Points = append(r.Points, sample)
		previous = t
	}
	return r, nil
}

func run() error {
	var d Experiment
	if err := json.NewDecoder(os.Stdin).Decode(&d); err != nil {
		return err
	}
	report, err := simulate(d)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
