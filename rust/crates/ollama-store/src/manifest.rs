//! Manifests: the JSON documents that say which blobs make up a model.

use serde_json::Value;

use crate::Error;
use crate::digest::Digest;
use crate::json::{self, Object};

pub(crate) const MEDIA_TYPE_MANIFEST: &str = "application/vnd.docker.distribution.manifest.v2+json";
pub(crate) const MEDIA_TYPE_LIST: &str = "application/vnd.ollama.manifest.list.v2+json";

pub(crate) const RUNNER_MLX: &str = "mlx";
pub(crate) const RUNNER_GGML: &str = "ggml";
pub(crate) const RUNNER_LLAMACPP: &str = "llamacpp";

/// One blob that is part of a model.
#[derive(Debug, Clone, Default)]
pub(crate) struct Layer {
    pub media_type: String,
    pub digest: String,
    pub size: i64,
    pub from: String,
    pub name: String,
}

/// Either one runnable model, or a list with one manifest per runner. An entry
/// in a list can be a complete manifest or only a digest that points to one.
#[derive(Debug, Clone, Default)]
pub(crate) struct Manifest {
    pub schema_version: i64,
    pub media_type: String,
    pub config: Layer,
    /// `None` when the field was missing, which Go writes back as `null`.
    pub layers: Option<Vec<Layer>>,
    pub runner: String,
    pub format: String,
    pub manifests: Vec<Manifest>,
    pub digest: Option<Digest>,
}

impl Layer {
    fn from_json(value: &Value) -> Result<Layer, Error> {
        Layer::from_object(&Object::new(value)?)
    }

    fn from_object(object: &Object) -> Result<Layer, Error> {
        Ok(Layer {
            media_type: object.string("mediaType")?,
            digest: object.string("digest")?,
            size: object.int("size")?,
            from: object.string("from")?,
            name: object.string("name")?,
        })
    }

    fn write_json(&self, out: &mut String) {
        out.push_str("{\"mediaType\":");
        json::write_string(out, &self.media_type);
        out.push_str(",\"digest\":");
        json::write_string(out, &self.digest);
        out.push_str(&format!(",\"size\":{}", self.size));
        write_optional(out, "from", &self.from);
        write_optional(out, "name", &self.name);
        out.push('}');
    }
}

fn write_optional(out: &mut String, field: &str, value: &str) {
    if !value.is_empty() {
        out.push_str(&format!(",\"{field}\":"));
        json::write_string(out, value);
    }
}

impl Manifest {
    /// Parses a manifest exactly as stored.
    pub fn parse(data: &[u8]) -> Result<Manifest, Error> {
        Manifest::from_json(&json::parse(data)?)
    }

    /// Parses a manifest and works out the digest of each complete manifest
    /// in a list, so that every entry can be identified.
    pub fn parse_with_child_digests(data: &[u8]) -> Result<Manifest, Error> {
        let mut manifest = Manifest::parse(data)?;
        if manifest.is_list() {
            for child in &mut manifest.manifests {
                if child.is_list() {
                    return Err(nested_list());
                }
                if !child.is_reference() {
                    child.digest = Some(Digest::of(child.to_json().as_bytes()));
                }
            }
        }
        Ok(manifest)
    }

    fn from_json(value: &Value) -> Result<Manifest, Error> {
        let object = Object::new(value)?;
        let digest = object.string("digest")?;
        Ok(Manifest {
            schema_version: object.int("schemaVersion")?,
            media_type: object.string("mediaType")?,
            config: Layer::from_object(&object.object("config")?)?,
            layers: object.list("layers", Layer::from_json)?,
            runner: object.string("runner")?,
            format: object.string("format")?,
            manifests: object
                .list("manifests", Manifest::from_json)?
                .unwrap_or_default(),
            digest: match digest.as_str() {
                "" => None,
                digest => Some(Digest::parse(digest)?),
            },
        })
    }

    pub fn is_list(&self) -> bool {
        self.media_type == MEDIA_TYPE_LIST
    }

    /// Reports whether this is only a pointer to a manifest blob.
    pub fn is_reference(&self) -> bool {
        !self.is_list()
            && self.digest.is_some()
            && self.config.digest.is_empty()
            && self.layers.as_ref().is_none_or(Vec::is_empty)
    }

    /// The total size of the blobs. Sums wrap as they do in Go.
    pub fn size(&self) -> i64 {
        self.layers
            .iter()
            .flatten()
            .fold(self.config.size, |total, layer| {
                total.wrapping_add(layer.size)
            })
    }

    /// The digest that identifies an entry of a list as stored.
    pub fn child_digest(&self) -> Digest {
        match &self.digest {
            Some(digest) => digest.clone(),
            None => Digest::of(self.to_json().as_bytes()),
        }
    }

    /// Writes a complete manifest as Go does. The text is hashed, so the
    /// order of the fields and the escaping must not change.
    fn to_json(&self) -> String {
        let mut out = format!("{{\"schemaVersion\":{},\"mediaType\":", self.schema_version);
        json::write_string(&mut out, &self.media_type);
        out.push_str(",\"config\":");
        self.config.write_json(&mut out);
        out.push_str(",\"layers\":");
        match &self.layers {
            None => out.push_str("null"),
            Some(layers) => {
                out.push('[');
                for (i, layer) in layers.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    layer.write_json(&mut out);
                }
                out.push(']');
            }
        }
        write_optional(&mut out, "runner", &self.runner);
        write_optional(&mut out, "format", &self.format);
        out.push('}');
        out
    }
}

pub(crate) fn nested_list() -> Error {
    Error::Invalid("nested manifest lists are not supported".to_owned())
}

pub(crate) fn canonical_runner(runner: &str) -> String {
    runner.trim().to_lowercase()
}

/// Checks a runner name that will be shown or used, accepting old spellings.
pub(crate) fn check_runner(runner: &str) -> Result<(), Error> {
    match canonical_runner(runner).as_str() {
        "" | RUNNER_MLX | "mlxrunner" | RUNNER_GGML | RUNNER_LLAMACPP | "llama.cpp"
        | "llama-cpp" | "llama_cpp" => Ok(()),
        _ => Err(Error::Invalid(format!("unknown runner {runner:?}"))),
    }
}

/// The order in which this platform picks a manifest from a list.
pub(crate) fn runner_preferences() -> [&'static str; 3] {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        [RUNNER_MLX, RUNNER_LLAMACPP, RUNNER_GGML]
    } else {
        [RUNNER_LLAMACPP, RUNNER_GGML, RUNNER_MLX]
    }
}

/// The parts of a model's config blob that listing needs. The rest is still
/// checked, because Go rejects a config if any known field has a wrong type.
pub(crate) struct Config {
    pub remote_model: String,
}

impl Config {
    pub fn parse(data: &[u8]) -> Result<Config, Error> {
        let value = json::parse_first(data)?;
        let object = Object::new(&value)?;
        for field in [
            "model_format",
            "model_family",
            "model_type",
            "file_type",
            "renderer",
            "parser",
            "requires",
            "remote_host",
            "base_name",
        ] {
            object.string(field)?;
        }
        for field in ["model_families", "capabilities", "voices"] {
            object.check_string_list(field)?;
        }
        for field in ["context_length", "embedding_length"] {
            object.int(field)?;
        }
        object.object("generation_defaults")?;
        let draft = object.object("draft")?;
        for field in ["model_format", "architecture", "tensor_prefix", "config"] {
            draft.string(field)?;
        }
        Ok(Config {
            remote_model: object.string("remote_model")?,
        })
    }
}
