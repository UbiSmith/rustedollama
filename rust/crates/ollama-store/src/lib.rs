//! Read-only access to the local model store (`~/.ollama/models`).
//!
//! The store has two parts. `blobs` holds files named by the SHA-256 hash of
//! their contents, much like a table keyed by content hash. The `manifests`
//! and `manifests-v2` trees map a model name to the blobs it is made of.
//!
//! Port of the reading half of Go `manifest`, plus the listing logic from
//! `server/model_list.go`. Unlike the Go version, nothing here creates
//! folders or repairs links, so it is safe to point at a store in use.

mod digest;
mod json;
mod list;
mod manifest;
mod store;

use std::io;

pub use list::{Listing, ModelSummary, Skipped};
pub use store::Store;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("invalid JSON: {0}")]
    Json(String),
    #[error("invalid digest format")]
    InvalidDigest,
    #[error("ambiguous digest prefix {0:?}")]
    AmbiguousDigest(String),
    #[error("{0}")]
    Invalid(String),
}

fn not_found() -> Error {
    Error::Io(io::ErrorKind::NotFound.into())
}
