//! M/M/c queue: multi-server queue with Poisson arrivals and exponential service.

use crate::erlang::{blocking, c_from_b};
use crate::error::{positive, rate, require, QueueError, MAX_SERVERS};
use serde::{Deserialize, Serialize};

/// M/M/c queue parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MMc {
    /// Arrival rate (λ).
    pub lambda: f64,
    /// Service rate per server (μ).
    pub mu: f64,
    /// Number of servers (c).
    pub servers: usize,
}

impl MMc {
    /// Create a new M/M/c queue. λ >= c·μ is [`QueueError::Unstable`].
    pub fn new(lambda: f64, mu: f64, servers: usize) -> Result<Self, QueueError> {
        require(rate(lambda) && positive(mu), "need finite λ >= 0 and μ > 0")?;
        require(
            servers > 0 && servers <= MAX_SERVERS,
            "server count out of range",
        )?;
        let q = Self {
            lambda,
            mu,
            servers,
        };
        if q.utilization() >= 1.0 {
            return Err(QueueError::Unstable);
        }
        Ok(q)
    }

    fn valid(&self) -> bool {
        rate(self.lambda) && positive(self.mu) && self.servers > 0 && self.servers <= MAX_SERVERS
    }

    /// Traffic intensity per server: ρ = λ/(c·μ).
    pub fn utilization(&self) -> f64 {
        self.lambda / (self.servers as f64 * self.mu)
    }

    /// Offered load: a = λ/μ.
    pub fn offered_load(&self) -> f64 {
        self.lambda / self.mu
    }

    /// Erlang C formula: probability that an arriving customer must wait.
    /// Computed from the Erlang B recursion, so large systems do not overflow.
    pub fn erlang_c(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let (c, a) = (self.servers, self.offered_load());
        c_from_b(blocking(c, a), c, a)
    }

    /// Probability that an arriving customer must wait = Erlang C.
    pub fn prob_wait(&self) -> f64 {
        self.erlang_c()
    }

    /// Probability that the system is empty (NaN when there is no steady state).
    pub fn prob_empty(&self) -> f64 {
        self.prob_n(0)
    }

    /// Steady-state probability of n customers in system.
    /// NaN when there is no steady state. Takes O(c) time.
    pub fn prob_n(&self, n: usize) -> f64 {
        if !self.valid() || self.utilization() >= 1.0 {
            return f64::NAN;
        }
        let (a, c, rho) = (self.offered_load(), self.servers, self.utilization());
        if a == 0.0 {
            return if n == 0 { 1.0 } else { 0.0 };
        }
        // Logarithms of the terms p_k / p_0, summed without overflow.
        let add = |x: f64, y: f64| x.max(y) + (-(x - y).abs()).exp().ln_1p();
        let (mut term, mut total, mut wanted) = (0.0f64, f64::NEG_INFINITY, 0.0);
        for k in 0..c {
            if k == n {
                wanted = term;
            }
            total = add(total, term);
            term += (a / (k + 1) as f64).ln();
        }
        total = add(total, term - (-rho).ln_1p());
        if n >= c {
            wanted = term + (n - c) as f64 * rho.ln();
        }
        (wanted - total).exp()
    }

    /// Mean number of customers in the queue: Lq = C(c,a) · ρ/(1-ρ).
    pub fn mean_queue_length(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let rho = self.utilization();
        if rho >= 1.0 {
            return f64::INFINITY;
        }
        self.erlang_c() * rho / (1.0 - rho)
    }

    /// Mean number of customers in the system: L = Lq + a.
    pub fn mean_system_size(&self) -> f64 {
        self.mean_queue_length() + self.offered_load()
    }

    /// Mean wait time in queue: Wq = C / (c·μ - λ).
    pub fn mean_wait_time(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let spare = self.servers as f64 * self.mu - self.lambda;
        if self.utilization() >= 1.0 {
            f64::INFINITY
        } else {
            self.erlang_c() / spare
        }
    }

    /// Mean time in system: W = Wq + 1/μ.
    pub fn mean_system_time(&self) -> f64 {
        self.mean_wait_time() + 1.0 / self.mu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmc_mm1_equivalence() {
        // M/M/1 should match M/M/1 when c=1
        let mm1 = crate::mm1::MM1::new(2.0, 5.0).unwrap();
        let mmc = MMc::new(2.0, 5.0, 1).unwrap();

        assert!((mmc.utilization() - mm1.utilization()).abs() < 1e-12);
        assert!((mmc.mean_queue_length() - mm1.mean_queue_length()).abs() < 1e-8);
        assert!((mmc.mean_system_size() - mm1.mean_system_size()).abs() < 1e-8);
        assert!((mmc.mean_wait_time() - mm1.mean_wait_time()).abs() < 1e-8);
    }

    #[test]
    fn test_mmc_utilization() {
        let q = MMc::new(4.0, 2.0, 3).unwrap();
        // ρ = 4/(3*2) = 2/3
        assert!((q.utilization() - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_mmc_offered_load() {
        let q = MMc::new(4.0, 2.0, 3).unwrap();
        assert!((q.offered_load() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_erlang_c_single_server() {
        let q = MMc::new(2.0, 5.0, 1).unwrap();
        // For M/M/1: C(1,a) = ρ = 0.4
        assert!((q.erlang_c() - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_erlang_c_two_servers() {
        let q = MMc::new(3.0, 2.0, 2).unwrap();
        // a = 1.5, c = 2
        // C(2, 1.5) should be < 1 and > 0
        let c = q.erlang_c();
        assert!(c > 0.0 && c < 1.0);
    }

    #[test]
    fn test_mmc_littles_law() {
        let q = MMc::new(4.0, 2.0, 3).unwrap();
        let l = q.mean_system_size();
        let w = q.mean_system_time();
        assert!((l - q.lambda * w).abs() < 1e-8);
    }

    #[test]
    fn test_mmc_probabilities_sum() {
        let q = MMc::new(2.0, 3.0, 2).unwrap();
        let sum: f64 = (0..50).map(|n| q.prob_n(n)).sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_mmc_more_servers_less_wait() {
        let q1 = MMc::new(4.0, 5.0, 1).unwrap();
        let q2 = MMc::new(4.0, 5.0, 2).unwrap();
        assert!(q2.mean_wait_time() < q1.mean_wait_time());
    }

    #[test]
    fn test_prob_wait_decreases_with_servers() {
        let pw1 = MMc::new(4.0, 5.0, 1).unwrap().prob_wait();
        let pw2 = MMc::new(4.0, 5.0, 2).unwrap().prob_wait();
        let pw3 = MMc::new(4.0, 5.0, 3).unwrap().prob_wait();
        assert!(pw1 > pw2);
        assert!(pw2 > pw3);
    }
}
