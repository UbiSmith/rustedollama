//! Builds the rows of `ollama list`. Port of Go `server/model_list.go`.

use std::time::SystemTime;

use ollama_core::Name;

use crate::manifest::{Config, Manifest, RUNNER_LLAMACPP, check_runner, nested_list};
use crate::store::Selected;
use crate::{Error, Store};

/// One row of the listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSummary {
    pub name: String,
    /// 64 hex digits, without the `sha256:` prefix.
    pub digest: String,
    pub size: i64,
    pub modified: SystemTime,
    /// The model runs in the cloud, so its size on disk means nothing.
    pub remote: bool,
}

/// Something in the store that could not be listed.
#[derive(Debug)]
pub struct Skipped {
    pub model: String,
    pub reason: Error,
}

#[derive(Debug, Default)]
pub struct Listing {
    /// Most recently modified first.
    pub models: Vec<ModelSummary>,
    pub skipped: Vec<Skipped>,
}

impl Store {
    /// Lists the models in the store. One bad model does not stop the rest;
    /// it is reported in [`Listing::skipped`].
    pub fn list(&self) -> Result<Listing, Error> {
        let mut listing = Listing::default();
        for (name, path) in self.named_manifests(&mut listing.skipped)? {
            let row = self
                .select(&path)
                .and_then(|selected| self.describe(&name, &selected));
            match row {
                Ok(row) => listing.models.extend(row),
                Err(reason) => listing.skipped.push(Skipped {
                    model: name.to_string(),
                    reason,
                }),
            }
        }

        listing.models.sort_by(|a, b| {
            b.modified
                .cmp(&a.modified)
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.digest.cmp(&b.digest))
        });
        Ok(listing)
    }

    /// Describes one model, or returns `None` for entries that are not meant
    /// to be shown.
    fn describe(&self, name: &Name, selected: &Selected) -> Result<Option<ModelSummary>, Error> {
        // Ollama keeps a copy under this name so that an older version does
        // not delete the model's files.
        let guard = Name::parse(&format!("{RUNNER_LLAMACPP}:{}", selected.digest.hex()));
        if name.eq_fold(&guard) {
            return Ok(None);
        }

        // The name is looked up again, as Go does. This matters for a name
        // that is also the start of a digest, which leads somewhere else.
        let named = self.read_manifest(&self.resolve(name)?)?;
        let stored = Manifest::parse(&named.data)?;
        if !stored.is_list() {
            check_runner(&selected.manifest.runner)?;
            return self
                .summary(
                    name,
                    &selected.manifest,
                    selected.digest.hex(),
                    selected.modified,
                )
                .map(Some);
        }

        for child in &stored.manifests {
            let digest = child.child_digest();
            if digest != selected.selected_digest {
                continue;
            }
            if child.is_list() {
                return Err(nested_list());
            }
            if let Some(resolved) = self.resolve_child(child)? {
                check_runner(&child.runner)?;
                return self
                    .summary(name, &resolved, digest.hex(), named.modified)
                    .map(Some);
            }
        }
        Ok(None)
    }

    fn summary(
        &self,
        name: &Name,
        manifest: &Manifest,
        digest: &str,
        modified: SystemTime,
    ) -> Result<ModelSummary, Error> {
        let remote = match manifest.config.digest.as_str() {
            "" => false,
            digest => !Config::parse(&self.read_blob(digest)?)?
                .remote_model
                .is_empty(),
        };
        Ok(ModelSummary {
            name: name.display_shortest(),
            digest: digest.to_owned(),
            size: manifest.size(),
            modified,
            remote,
        })
    }
}
