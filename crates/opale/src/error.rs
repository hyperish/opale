//! Errors the engine reports instead of panicking.

use crate::Adapter;

/// A failure reported by the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// None of the requested adapters could be opened. Each entry says why.
    NoAdapter(Vec<(Adapter, String)>),
    /// The GPU device was lost or rejected a command.
    Device(String),
    /// The adapter ran a kernel and returned a wrong result.
    Mismatch(String),
    /// A value handed to the engine cannot be used. The text says why.
    Invalid(String),
    /// The request is beyond what the baseline path supports.
    Limit(String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter(tried) => {
                f.write_str("no adapter could be opened")?;
                for (adapter, reason) in tried {
                    write!(f, "; {adapter}: {reason}")?;
                }
                Ok(())
            }
            Self::Device(reason) => write!(f, "GPU device error: {reason}"),
            Self::Mismatch(what) => write!(f, "the adapter returned a wrong result: {what}"),
            Self::Invalid(why) => write!(f, "invalid input: {why}"),
            Self::Limit(what) => write!(f, "beyond the baseline limits: {what}"),
        }
    }
}

impl std::error::Error for Error {}
