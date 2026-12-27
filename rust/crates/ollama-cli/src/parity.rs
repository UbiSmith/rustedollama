//! The Rust half of the comparison tests in `rust/parity`. Each line of input
//! is a JSON string; each line of output is this program's answer, in a form
//! that the Go half also produces.

use std::error::Error;
use std::io::{self, BufRead, BufWriter, Write};
use std::time::{Duration, SystemTime};

use bstr::ByteSlice;
use clap::ValueEnum;
use ollama_core::{Name, format};
use ollama_gguf::{Array, Metadata, Value};
use serde_json::json;

#[derive(Clone, Copy, ValueEnum)]
pub enum Topic {
    /// Input: a model name
    Names,
    /// Input: a byte count
    Bytes,
    /// Input: an age in seconds, negative for the future
    Ages,
    /// Input: the path of a GGUF file
    Gguf,
}

/// Low enough that small test files have arrays on both sides of it.
const MAX_ARRAY: usize = 8;

pub fn run(topic: Topic) -> Result<(), Box<dyn Error>> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let input: String = serde_json::from_str(&line?)?;
        let answer = match topic {
            Topic::Names => name(&input),
            Topic::Bytes => json!(format::human_bytes(input.parse()?)),
            Topic::Ages => json!(age(input.parse()?)),
            Topic::Gguf => gguf(&input),
        };
        writeln!(out, "{answer}")?;
    }
    out.flush()?;
    Ok(())
}

fn name(input: &str) -> serde_json::Value {
    let bare = Name::parse_bare(input);
    let full = Name::parse(input);
    json!([
        bare.host,
        bare.namespace,
        bare.model,
        bare.tag,
        bare.scheme,
        bare.is_valid(),
        bare.to_string(),
        full.is_valid(),
        full.to_string(),
        full.display_shortest(),
    ])
}

fn age(seconds: i64) -> String {
    let now = SystemTime::now();
    let distance = Duration::from_secs(seconds.unsigned_abs());
    let time = if seconds < 0 {
        now + distance
    } else {
        now - distance
    };
    format::human_time(time, now)
}

fn gguf(path: &str) -> serde_json::Value {
    let Ok(metadata) = Metadata::read(path, MAX_ARRAY) else {
        return json!("error");
    };
    let values: serde_json::Map<_, _> = metadata
        .values
        .iter()
        .map(|(key, value)| (hex(key), json!(describe(value))))
        .collect();
    let tensors: Vec<_> = metadata
        .tensors
        .iter()
        .map(|t| json!([hex(&t.name), t.offset, t.shape, t.kind.0, t.num_bytes()]))
        .collect();
    json!({
        "values": values,
        "tensors": tensors,
        "parameters": metadata.parameter_count,
        "architecture": hex(metadata.architecture()),
        "file_type": metadata.file_type().to_string(),
        "context_length": metadata.context_length(),
    })
}

/// Strings are compared as hex because they may not be valid text.
fn hex(bytes: &[u8]) -> String {
    bytes.bytes().map(|b| format!("{b:02x}")).collect()
}

/// Writes a value as its Go type and contents. Floats are compared by their
/// bits, so that NaN and rounding cannot hide a difference.
fn describe(value: &Value) -> String {
    fn list<T>(kind: &str, items: &[T], item: impl Fn(&T) -> String) -> String {
        let items: Vec<_> = items.iter().map(item).collect();
        format!("[]{kind} {}", items.join(","))
    }
    match value {
        Value::U8(n) => format!("uint8 {n}"),
        Value::I8(n) => format!("int8 {n}"),
        Value::U16(n) => format!("uint16 {n}"),
        Value::I16(n) => format!("int16 {n}"),
        Value::U32(n) => format!("uint32 {n}"),
        Value::I32(n) => format!("int32 {n}"),
        Value::U64(n) => format!("uint64 {n}"),
        Value::I64(n) => format!("int64 {n}"),
        Value::F32(n) => format!("float32 {}", n.to_bits()),
        Value::F64(n) => format!("float64 {}", n.to_bits()),
        Value::Bool(b) => format!("bool {b}"),
        Value::String(s) => format!("string {}", hex(s)),
        Value::Array(array) => match array {
            Array::U8(v) => list("uint8", v, u8::to_string),
            Array::I8(v) => list("int8", v, i8::to_string),
            Array::U16(v) => list("uint16", v, u16::to_string),
            Array::I16(v) => list("int16", v, i16::to_string),
            Array::U32(v) => list("uint32", v, u32::to_string),
            Array::I32(v) => list("int32", v, i32::to_string),
            Array::U64(v) => list("uint64", v, u64::to_string),
            Array::I64(v) => list("int64", v, i64::to_string),
            Array::F32(v) => list("float32", v, |n| n.to_bits().to_string()),
            Array::F64(v) => list("float64", v, |n| n.to_bits().to_string()),
            Array::Bool(v) => list("bool", v, bool::to_string),
            Array::String(v) => list("string", v, |s| hex(s)),
            Array::Omitted => "omitted".to_owned(),
        },
    }
}
