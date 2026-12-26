//! Priority queues: preemptive and non-preemptive priority disciplines.

use crate::error::{positive, rate, require, QueueError};
use serde::{Deserialize, Serialize};

/// A priority class with arrival rate, service rate, and priority level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorityClass {
    /// Priority level (lower number = higher priority).
    pub priority: usize,
    /// Arrival rate for this class (λ_k).
    pub lambda: f64,
    /// Service rate for this class (μ_k).
    pub mu: f64,
}

impl PriorityClass {
    /// Mean service time for this class.
    pub fn mean_service(&self) -> f64 {
        1.0 / self.mu
    }
}

fn sorted(mut c: Vec<PriorityClass>) -> Result<Vec<PriorityClass>, QueueError> {
    require(!c.is_empty(), "no priority classes")?;
    require(
        c.iter().all(|k| rate(k.lambda) && positive(k.mu)),
        "need finite λ >= 0 and μ > 0",
    )?;
    c.sort_by_key(|k| k.priority);
    require(
        c.windows(2).all(|w| w[0].priority != w[1].priority),
        "two classes have the same priority level",
    )?;
    Ok(c)
}

fn find(classes: &[PriorityClass], priority: usize) -> Result<&PriorityClass, QueueError> {
    let class = classes
        .iter()
        .find(|c| c.priority == priority)
        .ok_or(QueueError::Invalid("priority class not found"))?;
    require(
        classes.iter().all(|k| rate(k.lambda) && positive(k.mu)),
        "need finite λ >= 0 and μ > 0",
    )?;
    Ok(class)
}

/// Load of the classes above level `k`, and up to and including it.
fn loads(classes: &[PriorityClass], k: usize) -> (f64, f64) {
    let sum = |keep: &dyn Fn(usize) -> bool| {
        classes
            .iter()
            .filter(|c| keep(c.priority))
            .map(|c| c.lambda / c.mu)
            .sum::<f64>()
    };
    (sum(&|p| p < k), sum(&|p| p <= k))
}

/// M/M/1 priority queue (non-preemptive, exponential service).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonPreemptivePriority {
    /// Priority classes, sorted by priority (ascending).
    pub classes: Vec<PriorityClass>,
}

impl NonPreemptivePriority {
    /// Create from a list of priority classes with distinct levels.
    pub fn new(classes: Vec<PriorityClass>) -> Result<Self, QueueError> {
        Ok(Self {
            classes: sorted(classes)?,
        })
    }

    /// Total arrival rate across all classes.
    pub fn total_lambda(&self) -> f64 {
        self.classes.iter().map(|c| c.lambda).sum()
    }

    /// Total utilization.
    pub fn total_utilization(&self) -> f64 {
        self.classes.iter().map(|c| c.lambda / c.mu).sum()
    }

    /// W₀ = Σ λ_i·E[S_i²] / 2, the mean remaining work of the job in service.
    /// When the total load is 1 or more the server is never idle: classes below
    /// the one that saturates it are never served.
    pub fn w0(&self) -> f64 {
        let (mut load, mut work) = (0.0, 0.0);
        for c in &self.classes {
            let rho = c.lambda / c.mu;
            if load + rho >= 1.0 {
                return work + (1.0 - load) / c.mu;
            }
            load += rho;
            work += c.lambda / (c.mu * c.mu);
        }
        work
    }

    /// Mean wait time for class k (Cobham):
    /// W_k = W_0 / ((1 - σ_{k-1})(1 - σ_k))
    /// where σ_k = Σ_{i≤k} ρ_i. Infinite when σ_k >= 1.
    pub fn mean_wait_time(&self, priority: usize) -> Result<f64, QueueError> {
        find(&self.classes, priority)?;
        let (above, upto) = loads(&self.classes, priority);
        Ok(if upto >= 1.0 {
            f64::INFINITY
        } else {
            self.w0() / ((1.0 - above) * (1.0 - upto))
        })
    }

    /// Mean system time for class k.
    pub fn mean_system_time(&self, priority: usize) -> Result<f64, QueueError> {
        let service = find(&self.classes, priority)?.mean_service();
        Ok(self.mean_wait_time(priority)? + service)
    }

    /// Mean queue length for class k: Lq_k = λ_k · Wq_k.
    pub fn mean_queue_length(&self, priority: usize) -> Result<f64, QueueError> {
        let lambda = find(&self.classes, priority)?.lambda;
        let wait = self.mean_wait_time(priority)?;
        Ok(if lambda == 0.0 { 0.0 } else { lambda * wait })
    }
}

/// M/M/1 preemptive-resume priority queue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreemptivePriority {
    /// Priority classes.
    pub classes: Vec<PriorityClass>,
}

impl PreemptivePriority {
    /// Create from a list of priority classes with distinct levels.
    pub fn new(classes: Vec<PriorityClass>) -> Result<Self, QueueError> {
        Ok(Self {
            classes: sorted(classes)?,
        })
    }

    /// Total utilization.
    pub fn total_utilization(&self) -> f64 {
        self.classes.iter().map(|c| c.lambda / c.mu).sum()
    }

    /// Mean system time for class k (preemptive-resume, exponential service):
    /// T_k = E[S_k] / (1 - σ_{k-1}) + R_k / ((1 - σ_{k-1})(1 - σ_k)),
    /// R_k = Σ_{i≤k} λ_i / μ_i². Infinite when σ_k >= 1.
    pub fn mean_system_time(&self, priority: usize) -> Result<f64, QueueError> {
        let service = find(&self.classes, priority)?.mean_service();
        let (above, upto) = loads(&self.classes, priority);
        if upto >= 1.0 {
            return Ok(f64::INFINITY);
        }
        let residual: f64 = self
            .classes
            .iter()
            .filter(|c| c.priority <= priority)
            .map(|c| c.lambda / (c.mu * c.mu))
            .sum();
        Ok(service / (1.0 - above) + residual / ((1.0 - above) * (1.0 - upto)))
    }

    /// Mean wait time for class k: Wq_k = T_k - E[S_k] (includes interruptions).
    pub fn mean_wait_time(&self, priority: usize) -> Result<f64, QueueError> {
        let service = find(&self.classes, priority)?.mean_service();
        Ok(self.mean_system_time(priority)? - service)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_two_class() -> Vec<PriorityClass> {
        vec![
            PriorityClass {
                priority: 1,
                lambda: 1.0,
                mu: 5.0,
            },
            PriorityClass {
                priority: 2,
                lambda: 2.0,
                mu: 5.0,
            },
        ]
    }

    #[test]
    fn test_nonpreemptive_higher_priority_waits_less() {
        let q = NonPreemptivePriority::new(make_two_class()).unwrap();
        let w1 = q.mean_wait_time(1).unwrap();
        let w2 = q.mean_wait_time(2).unwrap();
        assert!(w1 < w2);
    }

    #[test]
    fn test_preemptive_higher_priority_faster() {
        let q = PreemptivePriority::new(make_two_class()).unwrap();
        let w1 = q.mean_system_time(1).unwrap();
        let w2 = q.mean_system_time(2).unwrap();
        assert!(w1 < w2);
    }

    #[test]
    fn test_nonpreemptive_total_utilization() {
        let q = NonPreemptivePriority::new(make_two_class()).unwrap();
        // ρ = 1/5 + 2/5 = 0.6
        assert!((q.total_utilization() - 0.6).abs() < 1e-12);
    }

    #[test]
    fn test_nonpreemptive_littles_law() {
        let q = NonPreemptivePriority::new(make_two_class()).unwrap();
        for class in &q.classes {
            let lq = q.mean_queue_length(class.priority).unwrap();
            let wq = q.mean_wait_time(class.priority).unwrap();
            assert!((lq - class.lambda * wq).abs() < 1e-10);
        }
    }

    #[test]
    fn test_preemptive_highest_priority_like_mm1() {
        // With only one class, preemptive = M/M/1
        let classes = vec![PriorityClass {
            priority: 1,
            lambda: 2.0,
            mu: 5.0,
        }];
        let q = PreemptivePriority::new(classes).unwrap();
        let w = q.mean_system_time(1).unwrap();
        let mm1 = crate::mm1::MM1::new(2.0, 5.0).unwrap();
        assert!((w - mm1.mean_system_time()).abs() < 1e-12);
    }
}
