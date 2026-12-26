//! The error type and shared limits.

/// Largest server, channel or state count accepted. Keeps every loop bounded.
pub const MAX_SERVERS: usize = 10_000_000;

/// Why a question has no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueError {
    /// The input is impossible (NaN, negative, empty, too large, ...).
    Invalid(&'static str),
    /// The system is overloaded and has no steady state.
    Unstable,
    /// The answer does not exist or is not unique.
    NoSolution(&'static str),
}

impl std::fmt::Display for QueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "invalid input: {why}"),
            Self::Unstable => write!(f, "system is unstable"),
            Self::NoSolution(why) => write!(f, "no solution: {why}"),
        }
    }
}

impl std::error::Error for QueueError {}

pub(crate) fn require(ok: bool, why: &'static str) -> Result<(), QueueError> {
    if ok {
        Ok(())
    } else {
        Err(QueueError::Invalid(why))
    }
}

pub(crate) fn rate(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

pub(crate) fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
