//! JSON reading and writing that follows the rules of Go's `encoding/json`.
//!
//! Rust's usual JSON library is stricter than Go's. Existing stores were
//! written and accepted by Go, so these rules are kept: field names match in
//! any letter case, `null` means "leave the default", and unknown fields are
//! ignored. Writing matters too, because some digests are hashes of JSON text
//! that has to come out byte for byte the same.

use serde_json::Value;

use crate::Error;

/// Parses text that must be exactly one JSON value.
pub(crate) fn parse(data: &[u8]) -> Result<Value, Error> {
    // Go replaces invalid UTF-8 where Rust would reject the document.
    serde_json::from_str(&String::from_utf8_lossy(data)).map_err(syntax_error)
}

/// Parses the first JSON value and ignores anything after it.
pub(crate) fn parse_first(data: &[u8]) -> Result<Value, Error> {
    match serde_json::Deserializer::from_str(&String::from_utf8_lossy(data))
        .into_iter()
        .next()
    {
        Some(value) => value.map_err(syntax_error),
        None => Err(Error::Json("no value".to_owned())),
    }
}

fn syntax_error(err: serde_json::Error) -> Error {
    Error::Json(err.to_string())
}

fn type_error<T>(field: &str, want: &str) -> Result<T, Error> {
    Err(Error::Json(format!("{field} is not {want}")))
}

/// The fields of a JSON object.
pub(crate) struct Object<'a>(Option<&'a serde_json::Map<String, Value>>);

impl<'a> Object<'a> {
    pub fn new(value: &'a Value) -> Result<Object<'a>, Error> {
        match value {
            Value::Null => Ok(Object(None)),
            Value::Object(map) => Ok(Object(Some(map))),
            _ => type_error("value", "an object"),
        }
    }

    /// Finds a field that is present and not null.
    fn field(&self, name: &str) -> Option<&'a Value> {
        self.0?
            .iter()
            .filter(|(key, value)| key.eq_ignore_ascii_case(name) && !value.is_null())
            .map(|(_, value)| value)
            .next_back()
    }

    pub fn string(&self, name: &str) -> Result<String, Error> {
        match self.field(name) {
            None => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => type_error(name, "a string"),
        }
    }

    pub fn int(&self, name: &str) -> Result<i64, Error> {
        match self.field(name) {
            None => Ok(0),
            Some(value) => match value.as_i64() {
                Some(n) => Ok(n),
                None => type_error(name, "a whole number"),
            },
        }
    }

    pub fn object(&self, name: &str) -> Result<Object<'a>, Error> {
        match self.field(name) {
            None => Ok(Object(None)),
            Some(Value::Object(map)) => Ok(Object(Some(map))),
            Some(_) => type_error(name, "an object"),
        }
    }

    /// Reads a list, or `None` if the field is missing or null.
    pub fn list<T>(
        &self,
        name: &str,
        item: impl Fn(&'a Value) -> Result<T, Error>,
    ) -> Result<Option<Vec<T>>, Error> {
        match self.field(name) {
            None => Ok(None),
            Some(Value::Array(items)) => items.iter().map(item).collect::<Result<_, _>>().map(Some),
            Some(_) => type_error(name, "a list"),
        }
    }

    pub fn check_string_list(&self, name: &str) -> Result<(), Error> {
        self.list(name, |item| match item {
            Value::Null | Value::String(_) => Ok(()),
            _ => type_error(name, "a list of strings"),
        })
        .map(drop)
    }
}

/// Appends a quoted string, escaped the way Go escapes it.
pub(crate) fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' | '<' | '>' | '&' | '\u{2028}' | '\u{2029}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            _ => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_reading_rules() {
        let value = parse(br#"{"MediaType": "x", "size": null, "other": [1]}"#).unwrap();
        let object = Object::new(&value).unwrap();
        assert_eq!(object.string("mediaType").unwrap(), "x");
        assert_eq!(object.int("size").unwrap(), 0);
        assert!(object.string("other").is_err());
    }

    #[test]
    fn trailing_text() {
        assert!(parse(b"{} {}").is_err());
        assert!(parse_first(b"{} garbage").is_ok());
        assert!(parse_first(b"").is_err());
    }

    #[test]
    fn go_string_escapes() {
        let mut out = String::new();
        write_string(&mut out, "a<b>&\"\\\n\u{1}\u{2028}é");
        assert_eq!(out, r#""a\u003cb\u003e\u0026\"\\\n\u0001\u2028é""#);
    }
}
