package main

import (
	"math"
	"testing"
)

func pair() Experiment {
	return Experiment{[]float64{0, 1}, []int{1, 3}, []float64{0, 1}, 220, 400, []float64{0, .1, 1, 100}, []Barrier{{0, 1, 1, 4}}}
}
func TestAnalyticRelaxation(t *testing.T) {
	d := pair()
	r, err := simulate(d)
	if err != nil {
		t.Fatal(err)
	}
	up := 4 * math.Exp(-1/(gasConstant*d.Temperature))
	down := 4. / 3
	pi := up / (up + down)
	initial := d.equilibrium(d.InitialTemperature)[1]
	for _, p := range r.Points {
		expected := pi + (initial-pi)*math.Exp(-(up+down)*p.Time)
		if math.Abs(p.Signal-expected) > p.ErrorBound+1e-13 {
			t.Fatal(p, expected)
		}
	}
}
func TestEquilibriumRemainsStationary(t *testing.T) {
	d := pair()
	d.InitialTemperature = d.Temperature
	r, err := simulate(d)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range r.Points {
		if p.Distance > 1e-13 {
			t.Fatal(p)
		}
	}
}
func TestParallelChannels(t *testing.T) {
	d := pair()
	r, _ := simulate(d)
	d.Barriers = append(d.Barriers, d.Barriers[0])
	for i := range d.Times {
		d.Times[i] /= 2
	}
	s, _ := simulate(d)
	for i, p := range s.Points {
		if math.Abs(p.Signal-r.Points[i].Signal) > 1e-12 {
			t.Fatal(i)
		}
	}
}
func TestInvalidKinetics(t *testing.T) {
	for _, change := range []func(*Experiment){
		func(e *Experiment) { e.Times = []float64{2, 1} },
		func(e *Experiment) { e.Multiplicity[0] = 0 },
		func(e *Experiment) { e.Barriers = nil },
		func(e *Experiment) { e.Barriers[0].Saddle = -2 },
		func(e *Experiment) { e.Times = []float64{1e9} },
	} {
		d := pair()
		change(&d)
		if _, err := simulate(d); err == nil {
			t.Fatal(d)
		}
	}
}
