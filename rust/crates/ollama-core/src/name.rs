//! Model names such as `llama3.2:1b` or `registry.ollama.ai/library/gemma:2b`.
//! Port of Go `types/model/name.go`.

use std::fmt;

pub const DEFAULT_HOST: &str = "registry.ollama.ai";
pub const DEFAULT_NAMESPACE: &str = "library";
pub const DEFAULT_TAG: &str = "latest";
const DEFAULT_SCHEME: &str = "https";

/// Stands in for a part that a separator promised but that was empty, as in
/// `model:`. It can never be part of a valid name.
const MISSING_PART: &str = "!MISSING!";

/// The parts of a model name. A `Name` can hold invalid text; call
/// [`Name::is_valid`] before trusting one that came from outside.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Name {
    pub host: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
    pub scheme: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Host,
    Namespace,
    Model,
    Tag,
}

impl Name {
    /// Parses a name and fills in the default host, namespace and tag.
    pub fn parse(s: &str) -> Name {
        let mut name = Name::parse_bare(s);
        for (part, default) in [
            (&mut name.host, DEFAULT_HOST),
            (&mut name.namespace, DEFAULT_NAMESPACE),
            (&mut name.tag, DEFAULT_TAG),
            (&mut name.scheme, DEFAULT_SCHEME),
        ] {
            if part.is_empty() {
                *part = default.to_owned();
            }
        }
        name
    }

    /// Parses a name without filling in defaults.
    pub fn parse_bare(s: &str) -> Name {
        let mut name = Name::default();
        let mut rest = s;

        // A tag cannot contain "/", so a ":" before the last "/" belongs to
        // the host's port or the scheme instead.
        if rest.rfind(':') > rest.rfind('/')
            && let Some((before, tag)) = cut_promised(rest, ':')
        {
            rest = before;
            name.tag = tag.to_owned();
        }

        let Some((before, model)) = cut_promised(rest, '/') else {
            name.model = rest.to_owned();
            return name;
        };
        name.model = model.to_owned();

        let Some((before, namespace)) = cut_promised(before, '/') else {
            name.namespace = before.to_owned();
            return name;
        };
        name.namespace = namespace.to_owned();

        match before.split_once("://") {
            Some((scheme, host)) => {
                name.scheme = scheme.to_owned();
                name.host = host.to_owned();
            }
            None => name.host = before.to_owned(),
        }
        name
    }

    /// Reports whether every part is present and well formed.
    pub fn is_valid(&self) -> bool {
        is_valid_part(Part::Host, &self.host)
            && is_valid_part(Part::Namespace, &self.namespace)
            && is_valid_part(Part::Model, &self.model)
            && is_valid_part(Part::Tag, &self.tag)
    }

    /// The name as shown to people, leaving out the default host and
    /// namespace. The tag is always included.
    pub fn display_shortest(&self) -> String {
        let Name {
            host,
            namespace,
            model,
            tag,
            ..
        } = self;
        if !host.eq_ignore_ascii_case(DEFAULT_HOST) {
            format!("{host}/{namespace}/{model}:{tag}")
        } else if !namespace.eq_ignore_ascii_case(DEFAULT_NAMESPACE) {
            format!("{namespace}/{model}:{tag}")
        } else {
            format!("{model}:{tag}")
        }
    }

    /// Compares two names ignoring letter case and the scheme.
    pub fn eq_fold(&self, other: &Name) -> bool {
        self.host.eq_ignore_ascii_case(&other.host)
            && self.namespace.eq_ignore_ascii_case(&other.namespace)
            && self.model.eq_ignore_ascii_case(&other.model)
            && self.tag.eq_ignore_ascii_case(&other.tag)
    }
}

/// Writes the parts that are present, so `to_string()` gives the full name.
impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.host.is_empty() {
            write!(f, "{}/", self.host)?;
        }
        if !self.namespace.is_empty() {
            write!(f, "{}/", self.namespace)?;
        }
        f.write_str(&self.model)?;
        if !self.tag.is_empty() {
            write!(f, ":{}", self.tag)?;
        }
        Ok(())
    }
}

/// Splits at the last separator. A separator promises text on both sides, so
/// an empty side becomes [`MISSING_PART`].
fn cut_promised(s: &str, separator: char) -> Option<(&str, &str)> {
    let or_missing = |part| {
        if str::is_empty(part) {
            MISSING_PART
        } else {
            part
        }
    };
    let (before, after) = s.rsplit_once(separator)?;
    Some((or_missing(before), or_missing(after)))
}

fn is_valid_part(part: Part, s: &str) -> bool {
    let max_len = if part == Part::Host { 350 } else { 80 };
    if s.len() > max_len {
        return false;
    }

    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let Some((&first, rest)) = s.as_bytes().split_first() else {
        return false;
    };
    is_word(first)
        && rest.iter().all(|&b| match b {
            b'-' => true,
            b'.' => part != Part::Namespace,
            b':' => part == Part::Host,
            _ => is_word(b),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(host: &str, namespace: &str, model: &str, tag: &str, scheme: &str) -> Name {
        Name {
            host: host.into(),
            namespace: namespace.into(),
            model: model.into(),
            tag: tag.into(),
            scheme: scheme.into(),
        }
    }

    #[test]
    fn parse_bare_splits_parts() {
        for (input, want) in [
            (
                "scheme://host:port/namespace/model:tag",
                name("host:port", "namespace", "model", "tag", "scheme"),
            ),
            (
                "host/namespace/model",
                name("host", "namespace", "model", "", ""),
            ),
            ("namespace/model", name("", "namespace", "model", "", "")),
            ("model", name("", "", "model", "", "")),
            ("mm:", name("", "", "mm", MISSING_PART, "")),
        ] {
            assert_eq!(Name::parse_bare(input), want, "{input}");
        }
    }

    #[test]
    fn parse_fills_defaults() {
        assert_eq!(
            Name::parse("xx").to_string(),
            "registry.ollama.ai/library/xx:latest"
        );
    }

    #[test]
    fn validity() {
        let part80 = "8".repeat(80);
        let part350 = "3".repeat(350);
        let longest = format!("{part350}/{part80}/{part80}:{part80}");
        let too_long = format!("{part350}3/{part80}/{part80}:{part80}");
        for (input, want) in [
            ("", false),
            ("_why/_the/_lucky:_stiff", true),
            ("h/n/m:t", true),
            ("host/namespace/model", false),
            ("m", false),
            ("mm:", false),
            ("/nn/mm", false),
            ("//", false),
            ("hh/nn/mm:-tt", false),
            ("host:https/namespace/model:tag", true),
            ("host/name:space/model:tag", false),
            ("host/name.space/model:tag", false),
            (&longest, true),
            (&too_long, false),
        ] {
            let parsed = Name::parse_bare(input);
            assert_eq!(parsed.is_valid(), want, "{input}");
            if want {
                assert_eq!(parsed.to_string(), input);
            }
        }
    }

    #[test]
    fn shortest_display() {
        for (input, want) in [
            ("registry.ollama.ai/library/model:latest", "model:latest"),
            (
                "registry.ollama.ai/namespace/model:tag",
                "namespace/model:tag",
            ),
            ("host/library/model:tag", "host/library/model:tag"),
        ] {
            assert_eq!(Name::parse_bare(input).display_shortest(), want);
        }
    }
}
