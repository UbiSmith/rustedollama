//! SHA-256 digests, which name every blob in the store.

use std::fmt;

use sha2::{Digest as _, Sha256};

use crate::Error;

/// A SHA-256 hash, always 64 lowercase hex digits.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Digest(String);

impl Digest {
    pub fn of(data: &[u8]) -> Digest {
        Digest(format!("{:x}", Sha256::digest(data)))
    }

    /// Accepts `sha256:<hex>`, as written in manifests, and `sha256-<hex>`,
    /// as used for file names.
    pub fn parse(s: &str) -> Result<Digest, Error> {
        s.strip_prefix("sha256:")
            .or_else(|| s.strip_prefix("sha256-"))
            .and_then(Digest::from_hex)
            .ok_or(Error::InvalidDigest)
    }

    pub fn parse_file_name(s: &str) -> Option<Digest> {
        Digest::from_hex(s.strip_prefix("sha256-")?)
    }

    pub fn from_hex(hex: &str) -> Option<Digest> {
        let valid = hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit());
        valid.then(|| Digest(hex.to_ascii_lowercase()))
    }

    pub fn hex(&self) -> &str {
        &self.0
    }

    pub fn file_name(&self) -> String {
        format!("sha256-{}", self.0)
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sha256:{}", self.0)
    }
}
