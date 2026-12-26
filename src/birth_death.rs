//! Birth-death processes and steady-state probabilities.

use crate::error::{rate, require, QueueError, MAX_SERVERS};
use serde::{Deserialize, Serialize};

/// Parameters for a birth-death process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BirthDeath {
    /// Birth rates (arrival rates) λ_n for state n. λ_n = births[n].
    /// If births has length N, then λ_0..λ_{N-1} are defined.
    pub births: Vec<f64>,
    /// Death rates (service rates) μ_n for state n. μ_n = deaths[n].
    /// deaths[0] is typically 0 (no deaths from state 0).
    pub deaths: Vec<f64>,
}

impl BirthDeath {
    /// Create a new birth-death process with given birth and death rate vectors.
    pub fn new(births: Vec<f64>, deaths: Vec<f64>) -> Result<Self, QueueError> {
        let bd = Self { births, deaths };
        bd.check()?;
        Ok(bd)
    }

    fn check(&self) -> Result<(), QueueError> {
        let (b, d) = (self.births.len(), self.deaths.len());
        require(
            d > 0 && (b + 1 == d || b == d),
            "deaths needs as many entries as births, or one more",
        )?;
        require(
            self.births.iter().chain(&self.deaths).all(|&x| rate(x)),
            "rates must be finite and >= 0",
        )
    }

    /// Number of states (0 to max_state).
    pub fn num_states(&self) -> usize {
        self.deaths.len().max(self.births.len() + 1)
    }

    /// Compute steady-state probabilities π_n using the product formula:
    /// π_n ∝ (λ_0·λ_1·…·λ_{n-1}) / (μ_1·μ_2·…·μ_n)
    ///
    /// A zero death rate above a positive birth rate makes the lower states
    /// transient (probability 0). If the chain splits into parts that never
    /// reach each other the answer is not unique, which is an error.
    pub fn steady_state_probabilities(&self) -> Result<Vec<f64>, QueueError> {
        self.check()?;
        let n = self.num_states();
        let birth = |i: usize| self.births.get(i).copied().unwrap_or(0.0);
        let death = |i: usize| self.deaths.get(i).copied().unwrap_or(0.0);
        let mut start = 0;
        for i in 1..n {
            if death(i) == 0.0 {
                if birth(i - 1) == 0.0 {
                    return Err(QueueError::NoSolution(
                        "the chain splits; no unique steady state",
                    ));
                }
                start = i;
            }
        }
        // Logarithms, so that long or heavily loaded chains do not overflow.
        let mut logs = vec![f64::NEG_INFINITY; n];
        logs[start] = 0.0;
        for i in start + 1..n {
            logs[i] = logs[i - 1] + birth(i - 1).ln() - death(i).ln();
        }
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logs.iter().map(|l| (l - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        Ok(weights.iter().map(|w| w / sum).collect())
    }

    /// Mean number in the system from steady-state probabilities.
    pub fn mean_population(&self) -> Result<f64, QueueError> {
        let pi = self.steady_state_probabilities()?;
        Ok(pi.iter().enumerate().map(|(n, p)| n as f64 * p).sum())
    }

    /// Variance of the number in the system.
    pub fn population_variance(&self) -> Result<f64, QueueError> {
        let mean = self.mean_population()?;
        let pi = self.steady_state_probabilities()?;
        Ok(pi
            .iter()
            .enumerate()
            .map(|(n, p)| p * (n as f64 - mean).powi(2))
            .sum())
    }
}

/// Build an M/M/1 birth-death process.
pub fn mm1_birth_death(lambda: f64, mu: f64, max_states: usize) -> Result<BirthDeath, QueueError> {
    mmc_birth_death(lambda, mu, 1, max_states)
}

/// Build an M/M/c birth-death process.
pub fn mmc_birth_death(
    lambda: f64,
    mu: f64,
    c: usize,
    max_states: usize,
) -> Result<BirthDeath, QueueError> {
    require(max_states <= MAX_SERVERS, "too many states")?;
    let births = vec![lambda; max_states];
    let mut deaths = vec![0.0; max_states + 1];
    for (i, d) in deaths.iter_mut().enumerate().skip(1) {
        *d = i.min(c) as f64 * mu;
    }
    BirthDeath::new(births, deaths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mm1_steady_state() {
        // M/M/1 with λ=2, μ=3 → ρ=2/3
        let bd = mm1_birth_death(2.0, 3.0, 100).unwrap();
        let pi = bd.steady_state_probabilities().unwrap();
        // π_n = (1-ρ)ρ^n
        let rho = 2.0 / 3.0;
        assert!((pi[0] - (1.0 - rho)).abs() < 1e-8);
        assert!((pi[1] - (1.0 - rho) * rho).abs() < 1e-8);
        assert!((pi[2] - (1.0 - rho) * rho.powi(2)).abs() < 1e-8);
    }

    #[test]
    fn test_steady_state_sums_to_one() {
        let bd = mm1_birth_death(1.0, 2.0, 30).unwrap();
        let pi = bd.steady_state_probabilities().unwrap();
        let sum: f64 = pi.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_mean_population_mm1() {
        // M/M/1 mean = ρ/(1-ρ)
        let bd = mm1_birth_death(0.5, 1.0, 80).unwrap();
        let mean = bd.mean_population().unwrap();
        let expected = 0.5 / 0.5;
        assert!((mean - expected).abs() < 1e-8);
    }

    #[test]
    fn test_mmc_birth_death() {
        let bd = mmc_birth_death(3.0, 2.0, 3, 20).unwrap();
        assert_eq!(bd.deaths[1], 2.0); // 1 server active
        assert_eq!(bd.deaths[2], 4.0); // 2 servers active
        assert_eq!(bd.deaths[3], 6.0); // 3 servers active
        assert_eq!(bd.deaths[4], 6.0); // capped at 3 servers
    }

    #[test]
    fn test_birth_death_construction() {
        let bd = BirthDeath::new(vec![1.0, 2.0], vec![0.0, 3.0, 4.0]).unwrap();
        assert_eq!(bd.num_states(), 3);
    }
}
