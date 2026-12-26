//! Queue networks: Jackson networks (open and closed).

use crate::error::{positive, rate, require, QueueError, MAX_SERVERS};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// A single node (queue) in a Jackson network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkNode {
    /// Node identifier.
    pub id: usize,
    /// Number of servers at this node.
    pub servers: usize,
    /// Service rate per server at this node.
    pub mu: f64,
}

impl NetworkNode {
    /// Create a single-server node.
    pub fn single(id: usize, mu: f64) -> Self {
        Self { id, servers: 1, mu }
    }

    /// Create a multi-server node.
    pub fn multi(id: usize, mu: f64, servers: usize) -> Self {
        Self { id, servers, mu }
    }

    /// Total service rate.
    pub fn total_mu(&self) -> f64 {
        self.servers as f64 * self.mu
    }
}

fn check_parts(nodes: &[NetworkNode], routing: &DMatrix<f64>) -> Result<(), QueueError> {
    let n = nodes.len();
    require(n > 0, "no nodes")?;
    require(
        routing.nrows() == n && routing.ncols() == n,
        "routing matrix has the wrong size",
    )?;
    require(
        nodes
            .iter()
            .all(|x| positive(x.mu) && x.servers > 0 && x.servers <= MAX_SERVERS),
        "every node needs μ > 0 and a server",
    )?;
    require(
        routing.iter().all(|&p| rate(p)),
        "routing probabilities must be >= 0",
    )?;
    require(
        routing.row_iter().all(|r| r.sum() <= 1.0 + 1e-9),
        "a routing row sums to more than 1",
    )
}

/// Open Jackson network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JacksonNetwork {
    /// Nodes in the network.
    pub nodes: Vec<NetworkNode>,
    /// Routing probability matrix P[i][j]: probability of going from i to j.
    /// External arrival rates: gamma[i].
    pub routing: DMatrix<f64>,
    /// External arrival rates for each node.
    pub external_arrivals: Vec<f64>,
}

impl JacksonNetwork {
    /// Create a new Jackson network. Every job must be able to leave it.
    pub fn new(
        nodes: Vec<NetworkNode>,
        routing: DMatrix<f64>,
        external_arrivals: Vec<f64>,
    ) -> Result<Self, QueueError> {
        let net = Self {
            nodes,
            routing,
            external_arrivals,
        };
        net.check()?;
        Ok(net)
    }

    fn check(&self) -> Result<(), QueueError> {
        check_parts(&self.nodes, &self.routing)?;
        let n = self.nodes.len();
        let gamma = &self.external_arrivals;
        require(
            gamma.len() == n && gamma.iter().all(|&g| rate(g)),
            "need one external arrival rate >= 0 per node",
        )?;
        // Walk back from the nodes with a way out.
        let mut leaves: Vec<bool> = self
            .routing
            .row_iter()
            .map(|r| r.sum() < 1.0 - 1e-9)
            .collect();
        let mut stack: Vec<usize> = (0..n).filter(|&i| leaves[i]).collect();
        while let Some(j) = stack.pop() {
            for (i, out) in leaves.iter_mut().enumerate() {
                if !*out && self.routing[(i, j)] > 0.0 {
                    *out = true;
                    stack.push(i);
                }
            }
        }
        if leaves.iter().all(|&x| x) {
            Ok(())
        } else {
            Err(QueueError::NoSolution(
                "some jobs can never leave the network",
            ))
        }
    }

    /// Number of nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Solve for effective arrival rates at each node using traffic equations:
    /// λ_i = γ_i + Σ_j λ_j · P[j][i], i.e. (I - P^T)λ = γ.
    pub fn effective_arrival_rates(&self) -> Result<Vec<f64>, QueueError> {
        self.check()?;
        let n = self.num_nodes();
        let a = DMatrix::<f64>::identity(n, n) - self.routing.transpose();
        let gamma = DMatrix::from_column_slice(n, 1, &self.external_arrivals);
        let lambda = a
            .lu()
            .solve(&gamma)
            .ok_or(QueueError::NoSolution("routing matrix is singular"))?;
        require(
            lambda.iter().all(|x| x.is_finite()),
            "arrival rates overflow",
        )?;
        Ok(lambda.iter().map(|x| x.max(0.0)).collect())
    }

    /// Are all nodes stable (λ_i < c_i · μ_i)? False for an invalid network.
    pub fn is_stable(&self) -> bool {
        self.effective_arrival_rates()
            .is_ok_and(|l| l.iter().zip(&self.nodes).all(|(l, n)| *l < n.total_mu()))
    }

    /// Offered utilization at each node; 1 or more means overload.
    pub fn utilizations(&self) -> Result<Vec<f64>, QueueError> {
        let lambdas = self.effective_arrival_rates()?;
        Ok(lambdas
            .iter()
            .zip(&self.nodes)
            .map(|(l, n)| l / n.total_mu())
            .collect())
    }

    /// Mean number of customers at each node (each behaves as an M/M/c queue).
    /// An overloaded node anywhere is [`QueueError::Unstable`].
    pub fn mean_node_populations(&self) -> Result<Vec<f64>, QueueError> {
        let lambdas = self.effective_arrival_rates()?;
        self.nodes
            .iter()
            .zip(lambdas)
            .map(|(node, l)| {
                crate::mmc::MMc::new(l, node.mu, node.servers).map(|q| q.mean_system_size())
            })
            .collect()
    }

    /// Total mean population across all nodes.
    pub fn total_population(&self) -> Result<f64, QueueError> {
        Ok(self.mean_node_populations()?.iter().sum())
    }

    /// Throughput at each node (= effective arrival rate) of a stable network.
    pub fn throughputs(&self) -> Result<Vec<f64>, QueueError> {
        self.mean_node_populations()?;
        self.effective_arrival_rates()
    }

    /// Total throughput (sum of external arrivals).
    pub fn total_throughput(&self) -> f64 {
        self.external_arrivals.iter().sum()
    }

    /// Mean system time across the entire network (Little's law): W = L / γ_total.
    pub fn mean_network_time(&self) -> Result<f64, QueueError> {
        let total = self.total_population()?;
        let gamma = self.total_throughput();
        require(gamma > 0.0, "no external arrivals")?;
        Ok(total / gamma)
    }
}

/// Closed Jackson network (fixed population, no external arrivals).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedJacksonNetwork {
    /// Nodes.
    pub nodes: Vec<NetworkNode>,
    /// Routing matrix (rows must sum to 1).
    pub routing: DMatrix<f64>,
    /// Total population (fixed number of jobs).
    pub population: usize,
}

impl ClosedJacksonNetwork {
    /// Create a new closed Jackson network. Routing rows must sum to 1.
    pub fn new(
        nodes: Vec<NetworkNode>,
        routing: DMatrix<f64>,
        population: usize,
    ) -> Result<Self, QueueError> {
        let net = Self {
            nodes,
            routing,
            population,
        };
        net.check()?;
        Ok(net)
    }

    fn check(&self) -> Result<(), QueueError> {
        check_parts(&self.nodes, &self.routing)?;
        require(
            self.routing
                .row_iter()
                .all(|r| (r.sum() - 1.0).abs() <= 1e-9),
            "every routing row of a closed network must sum to 1",
        )
    }

    /// Relative throughputs (visit ratios), normalised to sum 1: the solution
    /// of v = v·P. An error if it is not unique (two or more closed groups).
    pub fn relative_throughputs(&self) -> Result<Vec<f64>, QueueError> {
        self.check()?;
        let n = self.num_nodes();
        let p = &self.routing;
        // Exactly one group of nodes may be closed: some node is reachable from all.
        let mut common = vec![true; n];
        for i in 0..n {
            let mut seen = vec![false; n];
            seen[i] = true;
            let mut stack = vec![i];
            while let Some(u) = stack.pop() {
                for v in 0..n {
                    if !seen[v] && p[(u, v)] > 0.0 {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            common.iter_mut().zip(seen).for_each(|(c, s)| *c &= s);
        }
        if !common.contains(&true) {
            return Err(QueueError::NoSolution("throughputs are not unique"));
        }
        // (P^T - I)v = 0, with the last equation replaced by sum v = 1.
        let mut a = p.transpose() - DMatrix::<f64>::identity(n, n);
        a.row_mut(n - 1).fill(1.0);
        let mut rhs = DMatrix::<f64>::zeros(n, 1);
        rhs[(n - 1, 0)] = 1.0;
        let v = a
            .lu()
            .solve(&rhs)
            .ok_or(QueueError::NoSolution("routing matrix is singular"))?;
        Ok(v.iter().map(|x| x.max(0.0)).collect())
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_two_node_open_network() {
        let nodes = vec![NetworkNode::single(0, 5.0), NetworkNode::single(1, 3.0)];
        // Node 0 → node 1 with prob 0.5, exits with prob 0.5
        // Node 1 → exits with prob 1.0
        let routing = DMatrix::from_row_slice(2, 2, &[0.0, 0.5, 0.0, 0.0]);
        let external = vec![2.0, 0.0];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        let lambdas = net.effective_arrival_rates().unwrap();

        // λ_0 = 2.0 (external only)
        // λ_1 = 0.5 * 2.0 = 1.0
        assert!((lambdas[0] - 2.0).abs() < 1e-10);
        assert!((lambdas[1] - 1.0).abs() < 1e-10);
        assert!(net.is_stable());
    }

    #[test]
    fn test_open_network_littles_law() {
        let nodes = vec![NetworkNode::single(0, 5.0), NetworkNode::single(1, 4.0)];
        let routing = DMatrix::from_row_slice(2, 2, &[0.0, 0.3, 0.0, 0.0]);
        let external = vec![2.0, 0.5];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        let total_l = net.total_population().unwrap();
        let total_gamma = net.total_throughput();
        let w = net.mean_network_time().unwrap();

        assert!((total_l - total_gamma * w).abs() < 1e-8);
    }

    #[test]
    fn test_three_node_network() {
        let nodes = vec![
            NetworkNode::single(0, 10.0),
            NetworkNode::single(1, 5.0),
            NetworkNode::single(2, 8.0),
        ];
        let routing = DMatrix::from_row_slice(3, 3, &[0.0, 0.6, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0]);
        let external = vec![3.0, 0.0, 0.0];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        let lambdas = net.effective_arrival_rates().unwrap();

        assert!((lambdas[0] - 3.0).abs() < 1e-10);
        assert!((lambdas[1] - 1.8).abs() < 1e-10);
        assert!((lambdas[2] - 1.44).abs() < 1e-10);
    }

    #[test]
    fn test_stability_check() {
        let nodes = vec![
            NetworkNode::single(0, 1.0), // way too slow
        ];
        let routing = DMatrix::from_row_slice(1, 1, &[0.0]);
        let external = vec![2.0];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        assert!(!net.is_stable());
    }

    #[test]
    fn test_closed_network_throughputs() {
        let nodes = vec![NetworkNode::single(0, 5.0), NetworkNode::single(1, 3.0)];
        let routing = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let net = ClosedJacksonNetwork::new(nodes, routing, 5).unwrap();
        let v = net.relative_throughputs().unwrap();
        // Symmetric: should be [0.5, 0.5]
        assert!((v[0] - 0.5).abs() < 1e-10);
        assert!((v[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_utilization_open_network() {
        let nodes = vec![NetworkNode::single(0, 10.0)];
        let routing = DMatrix::from_row_slice(1, 1, &[0.0]);
        let external = vec![5.0];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        let utils = net.utilizations().unwrap();
        assert!((utils[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_multi_node_with_feedback() {
        let nodes = vec![NetworkNode::single(0, 8.0), NetworkNode::single(1, 6.0)];
        // Node 0 → 1 (0.7), feedback to 0 (0.1), exit (0.2)
        // Node 1 → 0 (0.5), exit (0.5)
        let routing = DMatrix::from_row_slice(2, 2, &[0.1, 0.7, 0.5, 0.0]);
        let external = vec![1.0, 0.5];

        let net = JacksonNetwork::new(nodes, routing, external).unwrap();
        assert!(net.is_stable());

        let lambdas = net.effective_arrival_rates().unwrap();
        assert!(lambdas[0] > 1.0); // feedback increases it
        assert!(lambdas[1] > 0.5);
    }
}
