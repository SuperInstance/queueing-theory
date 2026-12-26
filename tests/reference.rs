//! Repaired functions against slow, plain, independent methods.
use queueing_theory::*;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn exp(&mut self, rate: f64) -> f64 {
        -self.unit().ln() / rate
    }
}

/// Textbook sums, only usable for small c.
fn exact_b_c(c: usize, a: f64) -> (f64, f64) {
    let term = |k: usize| (1..=k).fold(1.0, |t, i| t * a / i as f64);
    let below: f64 = (0..c).map(term).sum();
    let queue = term(c) / (1.0 - a / c as f64);
    (term(c) / (below + term(c)), queue / (below + queue))
}

#[test]
fn erlang_matches_exact_sums_for_small_sizes() {
    let mut r = Rng(1);
    for _ in 0..500 {
        let c = 1 + (r.unit() * 30.0) as usize;
        let a = r.unit() * c as f64 * 0.98;
        let (b, cc) = exact_b_c(c, a);
        let got_b = ErlangB::new(c, a).unwrap().blocking_probability();
        let got_c = ErlangC::new(c, a).unwrap().waiting_probability();
        assert!((got_b - b).abs() <= 1e-12 * b.max(1e-300), "B {c} {a}");
        assert!((got_c - cc).abs() <= 1e-10 * cc.max(1e-300), "C {c} {a}");
        let q = MMc::new(a.max(1e-9), 1.0, c).unwrap();
        for n in [0, 1, c / 2, c, c + 3] {
            let p: f64 = (0..=n)
                .skip(1)
                .fold(1.0, |t, i| t * q.lambda / i.min(c) as f64);
            let p0 = q.prob_n(0);
            assert!((q.prob_n(n) - p0 * p).abs() <= 1e-10 * (p0 * p).max(1e-300));
        }
    }
}

#[test]
fn erlang_is_finite_for_large_sizes() {
    // Known value: an M/M/200 queue at load 180 waits with probability about 0.09.
    let c = ErlangC::new(200, 180.0).unwrap().waiting_probability();
    // Independent: inverse Erlang B by its own recursion.
    let inv = (1..=200).fold(1.0, |i, k| 1.0 + i * k as f64 / 180.0);
    let b = 1.0 / inv;
    assert!((c - b / (1.0 - 0.9 * (1.0 - b))).abs() < 1e-12);
    assert!(c > 0.05 && c < 0.15, "{c}");
    // Erlang B table: 100 channels at 84.06 erlangs block 1 %.
    let t = ErlangB::new(100, 84.06).unwrap().blocking_probability();
    assert!((t - 0.01).abs() < 5e-5, "{t}");
    let q = MMc::new(180.0, 1.0, 200).unwrap();
    assert!((q.mean_queue_length() - c * 9.0).abs() < 1e-9);
    let total: f64 = (0..3000).map(|n| q.prob_n(n)).sum();
    assert!((total - 1.0).abs() < 1e-9);
}

#[test]
fn staffing_search_is_minimal_and_handles_large_loads() {
    let n = ServerPool::find_optimal_servers(0.1, 200.0, 1.0).unwrap();
    assert!((201..=215).contains(&n), "{n}");
    assert!(ServerPool::new(n, 200.0, 1.0).mean_task_wait_time() <= 0.1);
    assert!(ServerPool::new(n - 1, 200.0, 1.0).mean_task_wait_time() > 0.1);
    assert_eq!(erlang_c_find_servers(0.5, 0.6).unwrap(), 1);

    let mut r = Rng(2);
    for _ in 0..300 {
        let a = 0.01 + r.unit() * 20.0;
        let target = 0.001 + r.unit() * 0.9;
        let want = (a.floor() as usize + 1..)
            .find(|&c| exact_b_c(c, a).1 <= target)
            .unwrap();
        assert_eq!(erlang_c_find_servers(a, target).unwrap(), want);
        let want = (a.floor() as usize + 1..)
            .find(|&c| exact_b_c(c, a).1 / (c as f64 - a) <= target)
            .unwrap();
        assert_eq!(
            ServerPool::find_optimal_servers(target, a, 1.0).unwrap(),
            want
        );
        let want = (1..).find(|&c| exact_b_c(c, a).0 <= target).unwrap();
        assert_eq!(erlang_b_find_channels(a, target).unwrap(), want);
    }
}

#[test]
fn impossible_input_is_an_error_not_a_panic() {
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(ErlangB::new(3, bad).is_err());
        assert!(ErlangC::new(3, bad).is_err());
        assert!(MMc::new(bad, 1.0, 2).is_err());
        assert!(MM1::new(bad, 1.0).is_err());
        assert!(erlang_c_find_servers(bad, 0.5).is_err());
        assert!(ServerPool::find_optimal_servers(0.1, bad, 1.0).is_err());
    }
    assert!(ErlangC::new(3, 3.0).is_err());
    assert!(MM1::new(2.0, 2.0).is_err());
    assert!(erlang_c_find_servers(5.0, 0.0).is_err());
    assert!(erlang_b_find_channels(1e18, 0.1).is_err());
    assert!(ErlangB::new(usize::MAX, 1.0).is_err());
    assert!(mm1_birth_death(1.0, 2.0, usize::MAX).is_err());
    assert_eq!(
        MM1::new_unchecked(3.0, 2.0).mean_system_size(),
        f64::INFINITY
    );
    assert_eq!(
        ServerPool::new(2, 10.0, 3.0).mean_task_wait_time(),
        f64::INFINITY
    );
}

fn solve(mut m: Vec<Vec<f64>>) -> Vec<f64> {
    let n = m.len();
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap();
        m.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = m[r][c] / m[c][c];
                let pivot = m[c].clone();
                for (x, y) in m[r].iter_mut().zip(pivot).skip(c) {
                    *x -= f * y;
                }
            }
        }
    }
    (0..n).map(|i| m[i][n] / m[i][i]).collect()
}

#[test]
fn closed_network_handles_periodic_routing() {
    let nodes: Vec<_> = (0..3).map(|i| NetworkNode::single(i, 1.0)).collect();
    let star = nalgebra::DMatrix::from_row_slice(3, 3, &[0., 0.5, 0.5, 1., 0., 0., 1., 0., 0.]);
    let v = ClosedJacksonNetwork::new(nodes, star, 4)
        .unwrap()
        .relative_throughputs()
        .unwrap();
    for (got, want) in v.iter().zip([0.5, 0.25, 0.25]) {
        assert!((got - want).abs() < 1e-12, "{v:?}");
    }
    let mut r = Rng(3);
    for _ in 0..200 {
        let n = 2 + (r.unit() * 4.0) as usize;
        let mut p = vec![vec![0.0; n]; n];
        for (i, row) in p.iter_mut().enumerate() {
            row.iter_mut()
                .for_each(|x| *x = if r.unit() < 0.5 { r.unit() } else { 0.0 });
            row[(i + 1) % n] += 0.1; // keeps the chain irreducible
            let s: f64 = row.iter().sum();
            row.iter_mut().for_each(|x| *x /= s);
        }
        let mut m: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| p[j][i] - f64::from(u8::from(i == j)))
                    .chain([0.0])
                    .collect()
            })
            .collect();
        m[0] = vec![1.0; n + 1];
        let want = solve(m);
        let flat: Vec<f64> = p.concat();
        let nodes: Vec<_> = (0..n).map(|i| NetworkNode::single(i, 1.0)).collect();
        let got =
            ClosedJacksonNetwork::new(nodes, nalgebra::DMatrix::from_row_slice(n, n, &flat), 2)
                .unwrap()
                .relative_throughputs()
                .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-10);
        }
    }
    let nodes: Vec<_> = (0..2).map(|i| NetworkNode::single(i, 1.0)).collect();
    let split = nalgebra::DMatrix::identity(2, 2);
    let net = ClosedJacksonNetwork::new(nodes, split, 2).unwrap();
    assert!(net.relative_throughputs().is_err(), "not unique");
}

/// Event-by-event simulation of an M/M/1 queue with priorities; mean time in system.
fn simulate(classes: &[(f64, f64)], preemptive: bool, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed);
    let k = classes.len();
    let mut queue: Vec<std::collections::VecDeque<(f64, f64)>> = vec![Default::default(); k];
    let mut next: Vec<f64> = classes.iter().map(|c| r.exp(c.0)).collect();
    let (mut now, mut serving) = (0.0f64, None::<usize>);
    let (mut total, mut count) = (vec![0.0; k], vec![0usize; k]);
    while now < 600_000.0 {
        if serving.is_none() || preemptive {
            serving = (0..k).find(|&i| !queue[i].is_empty());
        }
        let a = (0..k).min_by(|&i, &j| next[i].total_cmp(&next[j])).unwrap();
        let done = serving.map_or(f64::INFINITY, |i| now + queue[i][0].1);
        let t = done.min(next[a]);
        if let Some(i) = serving {
            queue[i][0].1 -= t - now;
        }
        now = t;
        if done <= next[a] {
            let i = serving.take().unwrap();
            total[i] += now - queue[i].pop_front().unwrap().0;
            count[i] += 1;
        } else {
            let s = r.exp(classes[a].1);
            queue[a].push_back((now, s));
            next[a] = now + r.exp(classes[a].0);
        }
    }
    (0..k).map(|i| total[i] / count[i] as f64).collect()
}

#[test]
fn priority_formulas_match_a_simulation() {
    let rates = [(0.2, 1.0), (0.05, 0.1)];
    let classes: Vec<_> = rates
        .iter()
        .enumerate()
        .map(|(i, &(lambda, mu))| PriorityClass {
            priority: i,
            lambda,
            mu,
        })
        .collect();
    let p = PreemptivePriority::new(classes.clone()).unwrap();
    assert!((p.mean_system_time(1).unwrap() - 34.1666666667).abs() < 1e-8);
    let np = NonPreemptivePriority::new(classes).unwrap();
    for preemptive in [true, false] {
        let sim = simulate(&rates, preemptive, 7);
        for (k, s) in sim.iter().enumerate() {
            let f = if preemptive {
                p.mean_system_time(k)
            } else {
                np.mean_system_time(k)
            };
            let f = f.unwrap();
            assert!((f - s).abs() < 0.08 * f, "{preemptive} {k}: {f} vs {s}");
        }
    }
    assert!(p.mean_system_time(9).is_err());
}

#[test]
fn overloaded_priority_classes_wait_for_ever_and_the_rest_do_not() {
    let c = |priority, lambda| PriorityClass {
        priority,
        lambda,
        mu: 1.0,
    };
    let q = NonPreemptivePriority::new(vec![c(1, 0.5), c(2, 0.9), c(3, 0.1)]).unwrap();
    // The server is never idle, so a class 1 arrival always finds one job in service.
    assert!((q.mean_wait_time(1).unwrap() - 1.0 / 0.5).abs() < 1e-12);
    assert_eq!(q.mean_wait_time(2).unwrap(), f64::INFINITY);
    assert_eq!(q.mean_wait_time(3).unwrap(), f64::INFINITY);
}

#[test]
fn birth_death_matches_balance_equations() {
    let many = mm1_birth_death(1000.0, 1.0, 500)
        .unwrap()
        .steady_state_probabilities()
        .unwrap();
    assert!((many.iter().sum::<f64>() - 1.0).abs() < 1e-9 && many[500] > 0.99);
    // No way back below state 1: all the mass is in states 1 and 2.
    let pi = BirthDeath::new(vec![1.0, 1.0], vec![0.0, 0.0, 2.0])
        .unwrap()
        .steady_state_probabilities()
        .unwrap();
    assert!(pi[0] == 0.0 && (pi[1] - 2.0 / 3.0).abs() < 1e-12);
    let split = BirthDeath::new(vec![0.0], vec![0.0, 0.0]).unwrap();
    assert!(split.steady_state_probabilities().is_err());
}
