//! Small building blocks shared by the other crates: model names, settings
//! from environment variables, and display formatting.
//!
//! Ported from the Go packages `types/model`, `envconfig` and `format`.

pub mod env;
pub mod format;
pub mod name;

pub use name::Name;
