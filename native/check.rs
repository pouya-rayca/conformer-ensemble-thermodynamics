//! Independent numerical check over the tabular projection exported by Python.
use std::io::{self, BufRead};

const WIDTH: usize = 4;
fn parse(line: &str) -> Result<Vec<f64>, String> {
    let values = line
        .split('\t')
        .map(|s| s.parse::<f64>().map_err(|_| format!("invalid number: {s}")))
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != WIDTH || !values.iter().all(|v| v.is_finite()) {
        return Err(format!("expected {WIDTH} finite numbers per row"));
    }
    Ok(values)
}

fn calculate(rows: &[Vec<f64>]) -> Result<Vec<(&'static str, f64)>, String> {
    if rows.is_empty() {
        return Err("no levels".into());
    }
    let low = rows.iter().map(|x| x[0]).fold(f64::INFINITY, f64::min);
    let t = rows[0][3];
    let gas = 0.00198720425864083;
    let (mut total, mut mean, mut m2, mut signal) = (0., 0., 0., 0.);
    for x in rows {
        if x[3] != t || t <= 0. || x[1] <= 0. {
            return Err("inconsistent thermodynamic state".into());
        }
        let w = x[1] * (-(x[0] - low) / (gas * t)).exp();
        if w == 0. {
            continue;
        }
        total += w;
        let delta = x[0] - mean;
        mean += w * delta / total;
        m2 += w * delta * (x[0] - mean);
        signal += w * x[2];
    }
    Ok(vec![
        ("free_energy", low - gas * t * total.ln()),
        ("signal", signal / total),
        ("heat_capacity", m2 / (total * gas * t * t)),
    ])
}

fn main() -> Result<(), String> {
    let mut rows = Vec::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        rows.push(parse(&line).map_err(|e| format!("line {}: {e}", i + 1))?);
    }
    let metrics = calculate(&rows)?;
    for (key, value) in metrics {
        if !value.is_finite() {
            return Err(format!("non-finite output for {key}"));
        }
        println!("{key}\t{value:.17e}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_width() {
        assert!(parse("").is_err());
        assert!(parse(&vec!["0"; WIDTH + 1].join("\t")).is_err())
    }
    #[test]
    fn rejects_nonfinite() {
        assert!(parse(&vec!["NaN"; WIDTH].join("\t")).is_err())
    }
    #[test]
    fn analytic_case() {
        assert_eq!(calculate(&[vec![2., 1., 7., 300.]]).unwrap()[1].1, 7.);
    }
}
