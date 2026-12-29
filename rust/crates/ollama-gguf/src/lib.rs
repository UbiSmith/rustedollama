//! Reads the metadata at the front of a GGUF model file: its key/value
//! settings and the list of tensors. The tensor data itself is not read, only
//! checked to be inside the file.
//!
//! Port of Go `fs/gguf` (`ReadFileMetadata`).

mod reader;
mod types;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use bstr::{BStr, BString};

pub use types::{FileType, TensorType};

/// Arrays longer than this are skipped unless the caller asks for more. The
/// long ones are tokenizer vocabularies, which most callers do not need.
pub const DEFAULT_MAX_ARRAY: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("unsupported GGUF file: {0}")]
    Unsupported(String),
}

/// One setting. GGUF strings are bytes that are usually, but not always,
/// UTF-8 text, which is why they are `BString` and not `String`.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(BString),
    Array(Array),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Array {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    String(Vec<BString>),
    /// The array was longer than the caller's limit, so it was not kept.
    Omitted,
}

impl Value {
    /// The value as a non-negative whole number, if it is one.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(n) => Some(n.into()),
            Value::U16(n) => Some(n.into()),
            Value::U32(n) => Some(n.into()),
            Value::U64(n) => Some(n),
            Value::I8(n) => n.try_into().ok(),
            Value::I16(n) => n.try_into().ok(),
            Value::I32(n) => n.try_into().ok(),
            Value::I64(n) => n.try_into().ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&BStr> {
        match self {
            Value::String(s) => Some(s.as_ref()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: BString,
    /// Position relative to the start of the tensor data.
    pub offset: u64,
    pub shape: Vec<u64>,
    pub kind: TensorType,
}

impl Tensor {
    /// The number of values, or `None` if it does not fit in an `i64`.
    pub fn num_values(&self) -> Option<i64> {
        self.shape.iter().try_fold(1i64, |total, &dim| {
            total.checked_mul(i64::try_from(dim).ok()?)
        })
    }

    /// The size in bytes, or `None` if the type is unknown, the row length
    /// does not suit the type, or the size does not fit in an `i64`.
    pub fn num_bytes(&self) -> Option<i64> {
        let num_values = self.num_values()?;
        let layout = self.kind.layout()?;
        let row = self.shape.first().map_or(1, |&dim| dim as i64);
        if row % layout.block_values != 0 {
            return None;
        }
        (num_values / layout.block_values).checked_mul(layout.block_bytes)
    }
}

/// Everything before the tensor data in a GGUF file.
#[derive(Debug, Clone)]
pub struct Metadata {
    pub version: u32,
    /// If a key is repeated, the last value wins.
    pub values: BTreeMap<BString, Value>,
    pub tensors: Vec<Tensor>,
    pub parameter_count: u64,
}

impl Metadata {
    /// Reads a file, leaving out arrays with more than `max_array` items.
    pub fn read(path: impl AsRef<Path>, max_array: usize) -> Result<Metadata, Error> {
        reader::read(path.as_ref(), max_array)
    }

    /// Looks up a setting. Unless the key starts with `general.` or
    /// `tokenizer.` it is relative to the architecture, so `context_length`
    /// finds `llama.context_length` in a llama model.
    pub fn get(&self, key: &str) -> Option<&Value> {
        if key.starts_with("general.") || key.starts_with("tokenizer.") {
            return self.values.get(BStr::new(key));
        }
        if key.starts_with("split.")
            && let Some(value) = self.values.get(BStr::new(key))
        {
            return Some(value);
        }
        let mut full = self.architecture().to_owned();
        full.extend_from_slice(b".");
        full.extend_from_slice(key.as_bytes());
        self.values.get(&full)
    }

    pub fn architecture(&self) -> &BStr {
        match self.values.get(BStr::new("general.architecture")) {
            None => BStr::new("unknown"),
            Some(value) => value.as_str().unwrap_or_default(),
        }
    }

    pub fn file_type(&self) -> FileType {
        self.get("general.file_type")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .map_or(FileType::UNKNOWN, FileType)
    }

    pub fn context_length(&self) -> u64 {
        self.get("context_length")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    }
}
