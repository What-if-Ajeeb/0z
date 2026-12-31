//! 0z HTTP serving layer: pure-std HTTP/1.1 server, continuous-batching
//! scheduler (per-sequence paged KV caches sharing one `Arc<Model>`), and
//! block-level prefix caching.

pub mod disagg;
pub mod http;
pub mod prefix;
pub mod scheduler;

pub use disagg::DisaggRouter;
pub use http::{HttpRequest, HttpResponse, Server, ServerConfig, ServerHandle};
pub use prefix::PrefixCache;
pub use scheduler::{
    spawn_scheduler, try_spawn_scheduler, Generation, SchedulerConfig, SchedulerHandle,
    SchedulerStats, StreamEvent,
};
