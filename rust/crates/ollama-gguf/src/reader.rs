//! The byte-level parser. Every length in the file is untrusted: it is
//! checked against a limit, and memory grows only as data actually arrives.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use bstr::BString;

use crate::{Array, Error, Metadata, Tensor, TensorType, Value};

const MAX_STRING_LEN: u64 = 16 << 20;
const MAX_ARRAY_LEN: u64 = 64 << 20;
const MAX_TENSOR_DIMS: u32 = 4;
const DEFAULT_ALIGNMENT: u64 = 32;

/// How many array items to read at once.
const CHUNK_ITEMS: usize = 4096;

pub(crate) fn read(path: &Path, max_array: usize) -> Result<Metadata, Error> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let mut parser = Parser {
        input: BufReader::with_capacity(32 << 10, file),
        position: 0,
        big_endian: false,
        version: 0,
        max_array,
    };
    parser.parse(file_size)
}

struct Parser {
    input: BufReader<File>,
    position: u64,
    big_endian: bool,
    version: u32,
    max_array: usize,
}

/// A fixed-size number that can be decoded from either byte order.
trait Scalar: Sized {
    const SIZE: usize;
    fn decode(bytes: &[u8], big_endian: bool) -> Self;
}

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const SIZE: usize = size_of::<$t>();
            fn decode(bytes: &[u8], big_endian: bool) -> Self {
                let bytes = bytes.try_into().expect("caller passes SIZE bytes");
                if big_endian { <$t>::from_be_bytes(bytes) } else { <$t>::from_le_bytes(bytes) }
            }
        }
    )*};
}
scalar!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

impl Scalar for bool {
    const SIZE: usize = 1;
    fn decode(bytes: &[u8], _: bool) -> Self {
        bytes[0] != 0
    }
}

fn unsupported<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::Unsupported(message.into()))
}

impl Parser {
    fn parse(&mut self, file_size: u64) -> Result<Metadata, Error> {
        let mut magic = [0; 4];
        self.fill(&mut magic)?;
        self.big_endian = match &magic {
            b"GGUF" => false,
            b"FUGG" => true,
            _ => return unsupported(format!("file starts with {magic:?}, not GGUF")),
        };
        self.version = self.scalar()?;
        if self.version == 0 {
            return unsupported("version 0");
        }

        let num_tensors = self.count()?;
        let num_values = self.count()?;

        let mut values = BTreeMap::new();
        let mut alignment = None;
        for _ in 0..num_values {
            let key = self.string()?;
            let value = self.value()?;
            // Go uses the first alignment but the last of any other repeat.
            if key == "general.alignment" && alignment.is_none() {
                alignment = Some(value.clone());
            }
            values.insert(key, value);
        }

        let mut tensors = Vec::new();
        let mut parameter_count = 0u64;
        for _ in 0..num_tensors {
            let tensor = self.tensor()?;
            let Some(total) = tensor
                .num_values()
                .and_then(|n| parameter_count.checked_add(n as u64))
            else {
                return unsupported(format!("tensor {:?} has too many values", tensor.name));
            };
            parameter_count = total;
            tensors.push(tensor);
        }

        let alignment = match alignment {
            None => DEFAULT_ALIGNMENT,
            Some(value) => match value.as_u64() {
                Some(n) if n > 0 && n <= i64::MAX as u64 => n,
                _ => return unsupported(format!("alignment {value:?}")),
            },
        };
        let data_start = self.position.next_multiple_of(alignment);
        for tensor in &tensors {
            check_inside_file(tensor, data_start, file_size)?;
        }

        Ok(Metadata {
            version: self.version,
            values,
            tensors,
            parameter_count,
        })
    }

    fn fill(&mut self, buffer: &mut [u8]) -> io::Result<()> {
        self.input.read_exact(buffer)?;
        self.position += buffer.len() as u64;
        Ok(())
    }

    fn skip(&mut self, len: u64) -> io::Result<()> {
        let skipped = io::copy(&mut self.input.by_ref().take(len), &mut io::sink())?;
        self.position += skipped;
        if skipped < len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(())
    }

    fn scalar<T: Scalar>(&mut self) -> io::Result<T> {
        let mut bytes = [0; 8];
        let bytes = &mut bytes[..T::SIZE];
        self.fill(bytes)?;
        Ok(T::decode(bytes, self.big_endian))
    }

    /// The number of tensors or settings. Version 1 stored it in 32 bits.
    fn count(&mut self) -> Result<u64, Error> {
        if self.version == 1 {
            return Ok(self.scalar::<u32>()?.into());
        }
        let count = self.scalar::<u64>()?;
        if count > i64::MAX as u64 {
            return unsupported(format!("item count {count}"));
        }
        Ok(count)
    }

    fn length(&mut self, what: &str, max: u64) -> Result<u64, Error> {
        let len = self.scalar::<u64>()?;
        if len > max {
            return unsupported(format!("{what} length {len} is over the limit of {max}"));
        }
        Ok(len)
    }

    fn string_length(&mut self) -> Result<u64, Error> {
        let len = self.length("string", MAX_STRING_LEN)?;
        if self.version == 1 && len == 0 {
            return unsupported("version 1 string without its terminator");
        }
        Ok(len)
    }

    fn string(&mut self) -> Result<BString, Error> {
        let len = self.string_length()?;
        let mut bytes = Vec::new();
        let got = self.input.by_ref().take(len).read_to_end(&mut bytes)?;
        self.position += got as u64;
        if (got as u64) < len {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
        }
        // Version 1 strings end in a zero byte that is not part of the text.
        if self.version == 1 && bytes.pop() != Some(0) {
            return unsupported("version 1 string without its terminator");
        }
        Ok(bytes.into())
    }

    fn skip_string(&mut self) -> Result<(), Error> {
        let len = self.string_length()?;
        if self.version == 1 {
            self.skip(len - 1)?;
            if self.scalar::<u8>()? != 0 {
                return unsupported("version 1 string without its terminator");
            }
            return Ok(());
        }
        Ok(self.skip(len)?)
    }

    fn value(&mut self) -> Result<Value, Error> {
        Ok(match self.scalar::<u32>()? {
            0 => Value::U8(self.scalar()?),
            1 => Value::I8(self.scalar()?),
            2 => Value::U16(self.scalar()?),
            3 => Value::I16(self.scalar()?),
            4 => Value::U32(self.scalar()?),
            5 => Value::I32(self.scalar()?),
            6 => Value::F32(self.scalar()?),
            7 => Value::Bool(self.scalar()?),
            8 => Value::String(self.string()?),
            9 => Value::Array(self.array()?),
            10 => Value::U64(self.scalar()?),
            11 => Value::I64(self.scalar()?),
            12 => Value::F64(self.scalar()?),
            other => return unsupported(format!("value type {other}")),
        })
    }

    fn array(&mut self) -> Result<Array, Error> {
        let kind = self.scalar::<u32>()?;
        if !matches!(kind, 0..=8 | 10..=12) {
            return unsupported(format!("array item type {kind}"));
        }
        let len = self.length("array", MAX_ARRAY_LEN)? as usize;
        Ok(match kind {
            0 => self.items(len)?.map_or(Array::Omitted, Array::U8),
            1 => self.items(len)?.map_or(Array::Omitted, Array::I8),
            2 => self.items(len)?.map_or(Array::Omitted, Array::U16),
            3 => self.items(len)?.map_or(Array::Omitted, Array::I16),
            4 => self.items(len)?.map_or(Array::Omitted, Array::U32),
            5 => self.items(len)?.map_or(Array::Omitted, Array::I32),
            6 => self.items(len)?.map_or(Array::Omitted, Array::F32),
            7 => self.items(len)?.map_or(Array::Omitted, Array::Bool),
            8 => self.strings(len)?.map_or(Array::Omitted, Array::String),
            10 => self.items(len)?.map_or(Array::Omitted, Array::U64),
            11 => self.items(len)?.map_or(Array::Omitted, Array::I64),
            _ => self.items(len)?.map_or(Array::Omitted, Array::F64),
        })
    }

    /// Reads `len` numbers, or skips them and returns `None` if that is more
    /// than the caller wants.
    fn items<T: Scalar>(&mut self, len: usize) -> Result<Option<Vec<T>>, Error> {
        if len > self.max_array {
            self.skip((len * T::SIZE) as u64)?;
            return Ok(None);
        }
        let mut items = Vec::new();
        let mut buffer = vec![0; len.min(CHUNK_ITEMS) * T::SIZE];
        while items.len() < len {
            let chunk = &mut buffer[..(len - items.len()).min(CHUNK_ITEMS) * T::SIZE];
            self.fill(chunk)?;
            let big_endian = self.big_endian;
            items.extend(
                chunk
                    .chunks_exact(T::SIZE)
                    .map(|bytes| T::decode(bytes, big_endian)),
            );
        }
        Ok(Some(items))
    }

    fn strings(&mut self, len: usize) -> Result<Option<Vec<BString>>, Error> {
        if len > self.max_array {
            for _ in 0..len {
                self.skip_string()?;
            }
            return Ok(None);
        }
        let mut strings = Vec::new();
        for _ in 0..len {
            strings.push(self.string()?);
        }
        Ok(Some(strings))
    }

    fn tensor(&mut self) -> Result<Tensor, Error> {
        let name = self.string()?;
        let dims = self.scalar::<u32>()?;
        if dims > MAX_TENSOR_DIMS {
            return unsupported(format!("tensor {name:?} has {dims} dimensions"));
        }
        let shape = (0..dims)
            .map(|_| self.scalar())
            .collect::<io::Result<_>>()?;
        Ok(Tensor {
            name,
            shape,
            kind: TensorType(self.scalar()?),
            offset: self.scalar()?,
        })
    }
}

fn check_inside_file(tensor: &Tensor, data_start: u64, file_size: u64) -> Result<(), Error> {
    let size = match tensor.num_bytes() {
        Some(size) if size > 0 => size as u64,
        _ => return unsupported(format!("tensor {:?} has no usable size", tensor.name)),
    };
    let end = data_start
        .checked_add(tensor.offset)
        .and_then(|start| start.checked_add(size));
    match end {
        Some(end) if end <= file_size => Ok(()),
        _ => unsupported(format!("tensor {:?} ends past the file", tensor.name)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Builds the front of a version 3 file.
    fn header(tensors: u64, values: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(tensors.to_le_bytes());
        bytes.extend(values.to_le_bytes());
        bytes
    }

    fn put_string(bytes: &mut Vec<u8>, s: &str) {
        bytes.extend((s.len() as u64).to_le_bytes());
        bytes.extend(s.as_bytes());
    }

    fn parse(bytes: &[u8], max_array: usize) -> Result<Metadata, Error> {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(bytes).unwrap();
        read(file.path(), max_array)
    }

    fn llama(array_len: u32) -> Vec<u8> {
        let mut bytes = header(1, 3);
        put_string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        put_string(&mut bytes, "llama");
        put_string(&mut bytes, "llama.context_length");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(8192u32.to_le_bytes());
        put_string(&mut bytes, "llama.layers");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(u64::from(array_len).to_le_bytes());
        for i in 0..array_len {
            bytes.extend((i as i32).to_le_bytes());
        }
        put_string(&mut bytes, "output.weight");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 24, 0);
        bytes
    }

    #[test]
    fn reads_values_and_tensors() {
        let metadata = parse(&llama(3), 1024).unwrap();
        assert_eq!(metadata.architecture(), "llama");
        assert_eq!(metadata.context_length(), 8192);
        assert_eq!(
            metadata.get("layers"),
            Some(&Value::Array(Array::I32(vec![0, 1, 2])))
        );
        assert_eq!(metadata.parameter_count, 6);
        assert_eq!(metadata.tensors[0].num_bytes(), Some(24));
        assert_eq!(metadata.file_type().to_string(), "unknown");
    }

    #[test]
    fn omits_long_arrays_and_reads_on() {
        let metadata = parse(&llama(9000), 1024).unwrap();
        assert_eq!(metadata.get("layers"), Some(&Value::Array(Array::Omitted)));
        assert_eq!(metadata.tensors.len(), 1);

        let metadata = parse(&llama(9000), 9000).unwrap();
        let Some(Value::Array(Array::I32(layers))) = metadata.get("layers") else {
            panic!("array was not kept");
        };
        assert!(layers.iter().copied().eq(0..9000));
    }

    #[test]
    fn rejects_every_truncation() {
        let bytes = llama(3);
        for len in 0..bytes.len() {
            assert!(parse(&bytes[..len], 1024).is_err(), "first {len} bytes");
        }
    }

    #[test]
    fn huge_declared_sizes_fail_without_allocating() {
        assert!(parse(&header(0, i64::MAX as u64), 1024).is_err());
        assert!(parse(&header(0, u64::MAX), 1024).is_err());

        let mut bytes = header(0, 1);
        put_string(&mut bytes, "big");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(10u32.to_le_bytes());
        bytes.extend(MAX_ARRAY_LEN.to_le_bytes());
        assert!(parse(&bytes, usize::MAX).is_err());
    }
}
