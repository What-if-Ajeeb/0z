//! Benchmark + cluster economics for 0z.
//!
//! - [`bench`]: measure single-stream prefill/decode throughput on an `Engine`.
//! - [`econ`]: turn measurements + workload/SLO/GPU price into cost per token,
//!   bottleneck mix and optimal prefill:decode GPU split (with KV transfer cost).
//!
//! Pure Rust std + own crates, dependency-free JSON report/parse.

pub mod bench;
pub mod econ;
pub mod json;

pub use bench::{BenchError, BenchReport};
pub use econ::{Cluster, EconError, EconReport, Slo, Workload};
pub use json::{parse_json, JsonError, JsonValue};
