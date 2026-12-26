# queueing-theory

Queueing theory in Rust — M/M/1, M/M/c, Erlang, Jackson networks, priority queues. Model capacity before you build.

`nalgebra` + `serde` · MIT

---

## The SRE Use Case

Your API gets **1000 req/s** with an average **50ms** response time. How many servers do you need to keep the **mean** queueing delay under **0.2ms**? (This crate gives mean waits, not percentiles.)

```rust
use queueing_theory::ServerPool;

// λ = 1000 req/s, μ = 20 req/s per server (1/0.05s)
let servers = ServerPool::find_optimal_servers(0.0002, 1000.0, 20.0)?;

let pool = ServerPool::new(servers, 1000.0, 20.0);
println!("Servers: {}", pool.num_servers);
println!("Utilization: {:.1}%", pool.utilization() * 100.0);
println!("Mean wait: {:.3}ms", pool.mean_task_wait_time() * 1000.0);
println!("P(queue): {:.3}", pool.prob_task_waits());
# Ok::<(), queueing_theory::QueueError>(())
```

Or use the SLA planner:

```rust
use queueing_theory::SlaConfig;

let sla = SlaConfig {
    max_wait_time: 0.0002,       // 0.2ms mean wait
    max_wait_probability: 0.01,  // <1% chance of queueing
    max_utilization: 0.7,        // keep utilization under 70%
};
let plan = sla.plan_capacity(1000.0, 20.0)?;
println!("Recommended: {} servers", plan.recommended_servers);
# Ok::<(), queueing_theory::QueueError>(())
```

---

## What This Does

Closed-form and algorithmic solutions for queueing system performance metrics: expected queue length, waiting time, server utilisation, blocking probability, throughput, and more.

No simulation, no Monte Carlo — exact formulas where they exist, numerically stable recursions where they don't.

| Module | System | What you get |
|---|---|---|
| `kendall` | Kendall notation parser/builder | Structured `KendallNotation` |
| `mm1` | M/M/1 | L, L_q, W, W_q, ρ, P_n, P(N>n) |
| `mmc` | M/M/c (multi-server) | Same metrics, Erlang-C formula |
| `mg1` | M/G/1 (Pollaczek–Khinchine) | L, L_q, W, W_q from variance of service time |
| `erlang` | Erlang-B (loss), Erlang-C (delay) | Blocking probability, waiting probability |
| `birth_death` | General birth-death | Steady-state probabilities via recurrence |
| `networks` | Jackson networks | Open: throughput and populations. Closed: visit ratios only |
| `priority` | M/M/1 with priorities | Per-class metrics (preemptive & non-preemptive) |
| `staffing` | Server/staffing planning | Smallest server count for a target, SLA capacity planning |

---

## Install

```toml
[dependencies]
queueing-theory = "0.2"
```

Or:

```sh
cargo add queueing-theory
```

---

## Quick Start

Constructors return `Result`: an overloaded or impossible system is an error, not a panic.

### M/M/1 Queue

```rust
use queueing_theory::MM1;

// λ = 5 arrivals/sec, μ = 8 services/sec
let q = MM1::new(5.0, 8.0)?;

println!("Utilisation ρ = {:.3}", q.utilization());          // 0.625
println!("Mean queue length L_q = {:.3}", q.mean_queue_length()); // 1.042
println!("Mean waiting time W_q = {:.3} s", q.mean_wait_time());  // 0.208
println!("P(empty) = {:.3}", q.prob_n(0));                   // 0.375
# Ok::<(), queueing_theory::QueueError>(())
```

### Erlang-B: How many circuits?

```rust
use queueing_theory::ErlangB;

let blocking = ErlangB::new(20, 12.0)?.blocking_probability(); // 20 circuits, 12 Erlangs
println!("Blocking probability: {blocking:.4}");
# Ok::<(), queueing_theory::QueueError>(())
```

### Jackson Network

```rust
use nalgebra::DMatrix;
use queueing_theory::{JacksonNetwork, NetworkNode};

let nodes = vec![NetworkNode::single(0, 2.0), NetworkNode::single(1, 3.0)];
// 60% from node 0 go to node 1, 30% from node 1 go back to node 0
let routing = DMatrix::from_row_slice(2, 2, &[0.0, 0.6, 0.3, 0.0]);
let net = JacksonNetwork::new(nodes, routing, vec![1.0, 0.0])?;

println!("λ_eff = {:?}", net.effective_arrival_rates()?);
println!("L per node = {:?}", net.mean_node_populations()?);
println!("W = {:.3}", net.mean_network_time()?);
# Ok::<(), queueing_theory::QueueError>(())
```

---

## The Math

### Little's Law

For any queueing system in steady state: **L = λW**

### Pollaczek–Khinchine (M/G/1)

- ρ = λE[S]
- L_q = (λ² · Var[S] + ρ²) / (2(1 − ρ))

### Erlang-B (M/M/c/c Loss System)

**B(c, a) = (a^c / c!) / Σ_{k=0}^{c} a^k / k!**

### Jackson's Theorem

Each node in an open Jackson network behaves as an independent M/M/c queue with effective arrival rate given by the traffic equations.

---

## License

MIT

## Version history

See crates.io for releases and CHANGELOG.md for what changed.
