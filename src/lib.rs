//! # queueing-theory
//!
//! Queueing theory — mathematical analysis of waiting lines and service systems.
//!
//! Covers Kendall's notation, birth-death processes, M/M/1, M/M/c, M/G/1 queues,
//! priority queues, Jackson networks, Erlang formulas, and staffing/capacity planning.
//!
//! Impossible input is a [`QueueError`]. The model structs have public fields; a
//! struct changed into an impossible state reports NaN, and a metric of an
//! overloaded queue is infinite.

pub mod birth_death;
pub mod erlang;
mod error;
pub mod kendall;
pub mod mg1;
pub mod mm1;
pub mod mmc;
pub mod networks;
pub mod priority;
pub mod staffing;

pub use birth_death::*;
pub use erlang::*;
pub use error::*;
pub use kendall::*;
pub use mg1::*;
pub use mm1::*;
pub use mmc::*;
pub use networks::*;
pub use priority::*;
pub use staffing::*;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
