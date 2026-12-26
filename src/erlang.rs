//! Erlang B and C formulas for teletraffic engineering.

use crate::error::{rate, require, QueueError, MAX_SERVERS};
use serde::{Deserialize, Serialize};

/// One step of the Erlang B recursion: B(k, a) from B(k-1, a).
pub(crate) fn step_b(b: f64, k: usize, a: f64) -> f64 {
    let x = a * b;
    x / (k as f64 + x)
}

pub(crate) fn blocking(c: usize, a: f64) -> f64 {
    if !rate(a) || c > MAX_SERVERS {
        return f64::NAN;
    }
    let mut b = 1.0;
    for k in 1..=c {
        b = step_b(b, k, a);
        if b == 0.0 {
            break;
        }
    }
    b
}

/// Erlang C from Erlang B; 1 when the load is not below the server count.
pub(crate) fn c_from_b(b: f64, c: usize, a: f64) -> f64 {
    let rho = a / c as f64;
    if rho >= 1.0 {
        1.0
    } else {
        b / (1.0 - rho * (1.0 - b))
    }
}

/// Erlang B formula: blocking probability in a loss system (M/M/c/c, no queue).
/// B(c, a) = (a^c / c!) / Σ_{k=0}^{c} (a^k / k!)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErlangB {
    /// Number of servers/channels.
    pub channels: usize,
    /// Offered load (a = λ/μ).
    pub offered_load: f64,
}

impl ErlangB {
    pub fn new(channels: usize, offered_load: f64) -> Result<Self, QueueError> {
        require(rate(offered_load), "offered load must be finite and >= 0")?;
        require(channels <= MAX_SERVERS, "too many channels")?;
        Ok(Self {
            channels,
            offered_load,
        })
    }

    /// Erlang B blocking probability by the recursion, which does not overflow:
    /// B(0, a) = 1
    /// B(c, a) = (a · B(c-1, a)) / (c + a · B(c-1, a))
    pub fn blocking_probability(&self) -> f64 {
        blocking(self.channels, self.offered_load)
    }

    /// Carried load = a · (1 - B(c,a)).
    pub fn carried_load(&self) -> f64 {
        self.offered_load * (1.0 - self.blocking_probability())
    }

    /// Number of busy channels on average.
    pub fn mean_busy_channels(&self) -> f64 {
        self.carried_load()
    }

    /// Channel utilization = carried load / c.
    pub fn utilization(&self) -> f64 {
        if self.channels == 0 {
            return 0.0;
        }
        self.carried_load() / self.channels as f64
    }
}

/// Erlang C formula: probability of waiting in an M/M/c queue.
/// C(c, a) = [a^c / (c! · (1 - a/c))] / [Σ_{k=0}^{c-1} a^k/k! + a^c / (c! · (1 - a/c))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErlangC {
    /// Number of servers.
    pub servers: usize,
    /// Offered load (a = λ/μ). Must satisfy a < c.
    pub offered_load: f64,
}

impl ErlangC {
    pub fn new(servers: usize, offered_load: f64) -> Result<Self, QueueError> {
        require(rate(offered_load), "offered load must be finite and >= 0")?;
        require(
            servers > 0 && servers <= MAX_SERVERS,
            "server count out of range",
        )?;
        if offered_load >= servers as f64 {
            return Err(QueueError::Unstable);
        }
        Ok(Self {
            servers,
            offered_load,
        })
    }

    /// Probability of waiting (Erlang C formula), computed from Erlang B.
    pub fn waiting_probability(&self) -> f64 {
        let (c, a) = (self.servers, self.offered_load);
        if c == 0 {
            return f64::NAN;
        }
        c_from_b(blocking(c, a), c, a)
    }

    /// Mean number in queue: Lq = C(c,a) · ρ / (1-ρ). Infinite when overloaded.
    pub fn mean_queue_length(&self) -> f64 {
        let rho = self.offered_load / self.servers as f64;
        if rho >= 1.0 {
            return f64::INFINITY;
        }
        self.waiting_probability() * rho / (1.0 - rho)
    }

    /// Given service rate μ, compute mean wait time: C / (μ (c - a)).
    pub fn mean_wait_time(&self, mu: f64) -> f64 {
        let spare = self.servers as f64 - self.offered_load;
        if mu.is_nan() || mu <= 0.0 {
            f64::NAN
        } else if spare <= 0.0 {
            f64::INFINITY
        } else {
            self.waiting_probability() / (mu * spare)
        }
    }
}

/// Find the minimum number of channels (at least 1) for a target blocking probability.
pub fn erlang_b_find_channels(
    offered_load: f64,
    target_blocking: f64,
) -> Result<usize, QueueError> {
    require(rate(offered_load), "offered load must be finite and >= 0")?;
    require(target_blocking >= 0.0, "target must be >= 0")?;
    let mut b = 1.0;
    for c in 1..=MAX_SERVERS {
        b = step_b(b, c, offered_load);
        // A computed 0 for a positive load is underflow, not "never blocks".
        if b <= target_blocking && (target_blocking > 0.0 || offered_load == 0.0) {
            return Ok(c);
        }
    }
    Err(QueueError::NoSolution(
        "no channel count up to MAX_SERVERS meets the target",
    ))
}

/// First stable server count whose (servers, Erlang C) passes `ok`.
pub(crate) fn find_stable(
    offered_load: f64,
    ok: impl Fn(usize, f64) -> bool,
) -> Result<usize, QueueError> {
    require(rate(offered_load), "offered load must be finite and >= 0")?;
    require(offered_load < MAX_SERVERS as f64, "offered load too large")?;
    let mut b = 1.0;
    for c in 1..=MAX_SERVERS {
        b = step_b(b, c, offered_load);
        if c as f64 > offered_load && ok(c, c_from_b(b, c, offered_load)) {
            return Ok(c);
        }
    }
    Err(QueueError::NoSolution(
        "no server count up to MAX_SERVERS meets the target",
    ))
}

/// Find the minimum number of servers to achieve a target waiting probability.
pub fn erlang_c_find_servers(
    offered_load: f64,
    target_wait_prob: f64,
) -> Result<usize, QueueError> {
    require(target_wait_prob >= 0.0, "target must be >= 0")?;
    require(
        target_wait_prob > 0.0 || offered_load == 0.0,
        "a waiting probability of 0 cannot be reached",
    )?;
    find_stable(offered_load, |_, p| p <= target_wait_prob)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erlang_b_single_channel() {
        // B(1, a) = a/(1+a)
        let eb = ErlangB::new(1, 2.0).unwrap();
        let expected = 2.0 / 3.0;
        assert!((eb.blocking_probability() - expected).abs() < 1e-12);
    }

    #[test]
    fn test_erlang_b_blocking_decreases_with_channels() {
        let b1 = ErlangB::new(1, 2.0).unwrap().blocking_probability();
        let b2 = ErlangB::new(2, 2.0).unwrap().blocking_probability();
        let b3 = ErlangB::new(3, 2.0).unwrap().blocking_probability();
        assert!(b1 > b2);
        assert!(b2 > b3);
    }

    #[test]
    fn test_erlang_b_zero_load() {
        let eb = ErlangB::new(5, 0.0).unwrap();
        assert!((eb.blocking_probability() - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_erlang_b_carried_load() {
        let eb = ErlangB::new(5, 3.0).unwrap();
        let carried = eb.carried_load();
        assert!(carried < 3.0); // some blocked
        assert!(carried > 0.0);
    }

    #[test]
    fn test_erlang_c_single_server() {
        // C(1, a) = a (utilization)
        let ec = ErlangC::new(1, 0.5).unwrap();
        assert!((ec.waiting_probability() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_erlang_c_zero_load() {
        let ec = ErlangC::new(3, 0.0).unwrap();
        assert!((ec.waiting_probability() - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_erlang_c_decreases_with_servers() {
        let c1 = ErlangC::new(2, 1.5).unwrap().waiting_probability();
        let c2 = ErlangC::new(3, 1.5).unwrap().waiting_probability();
        let c3 = ErlangC::new(4, 1.5).unwrap().waiting_probability();
        assert!(c1 > c2);
        assert!(c2 > c3);
    }

    #[test]
    fn test_find_channels() {
        let c = erlang_b_find_channels(5.0, 0.01).unwrap();
        let eb = ErlangB::new(c, 5.0).unwrap();
        assert!(eb.blocking_probability() <= 0.01);
        // Should be reasonably tight
        let eb_prev = ErlangB::new(c - 1, 5.0).unwrap();
        assert!(eb_prev.blocking_probability() > 0.01);
    }

    #[test]
    fn test_find_servers() {
        let s = erlang_c_find_servers(5.0, 0.1).unwrap();
        let ec = ErlangC::new(s, 5.0).unwrap();
        assert!(ec.waiting_probability() <= 0.1);
    }

    #[test]
    fn test_erlang_b_known_values() {
        // B(5, 3) ≈ 0.1101
        let eb = ErlangB::new(5, 3.0).unwrap();
        assert!((eb.blocking_probability() - 0.1101).abs() < 0.001);
    }

    #[test]
    fn test_erlang_b_utilization() {
        let eb = ErlangB::new(10, 5.0).unwrap();
        let u = eb.utilization();
        assert!(u > 0.0 && u < 1.0);
    }
}
