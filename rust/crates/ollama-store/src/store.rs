//! Finding and verifying files in the model store.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use ollama_core::Name;
use ollama_core::name::{DEFAULT_HOST, DEFAULT_NAMESPACE, DEFAULT_TAG};

use crate::digest::Digest;
use crate::manifest::MEDIA_TYPE_MANIFEST;
use crate::manifest::{Manifest, canonical_runner, runner_preferences};
use crate::{Error, Skipped, not_found};

/// The host name that `manifests-v2` uses for the public registry.
const V2_HOST: &str = "ollama.com";

/// A model store on disk.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

/// Where a name's manifest is, and the tree it must stay inside.
#[derive(Debug, Clone)]
pub(crate) struct ManifestPath {
    pub path: PathBuf,
    pub root: PathBuf,
}

/// The contents of a manifest file after its hash was checked.
pub(crate) struct ManifestFile {
    pub data: Vec<u8>,
    pub digest: Digest,
    pub modified: SystemTime,
}

/// The manifest that a name leads to on this platform.
pub(crate) struct Selected {
    pub manifest: Manifest,
    /// Hash of the named file, which is a list if the model has several
    /// runners.
    pub digest: Digest,
    /// Identifies the chosen entry of a list. Same as `digest` otherwise.
    pub selected_digest: Digest,
    pub modified: SystemTime,
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Store {
        Store { root: root.into() }
    }

    fn legacy_root(&self) -> PathBuf {
        self.root.join("manifests")
    }

    fn v2_root(&self) -> PathBuf {
        self.root.join("manifests-v2")
    }

    fn blobs_root(&self) -> PathBuf {
        self.root.join("blobs")
    }

    fn blob_path(&self, digest: &Digest) -> PathBuf {
        self.blobs_root().join(digest.file_name())
    }

    /// Reads a blob without checking its hash, as Go does for config blobs.
    pub(crate) fn read_blob(&self, digest: &str) -> Result<Vec<u8>, Error> {
        Ok(fs::read(self.blob_path(&Digest::parse(digest)?))?)
    }

    /// Finds the manifest file of every named model. A name in `manifests-v2`
    /// hides the same name in the older `manifests` tree.
    pub(crate) fn named_manifests(
        &self,
        skipped: &mut Vec<Skipped>,
    ) -> Result<BTreeMap<Name, ManifestPath>, Error> {
        let mut found = BTreeMap::new();
        for root in [self.v2_root(), self.legacy_root()] {
            for (parts, path) in files_at_depth_four(&root) {
                // Fails the whole listing if a file vanished, like Go.
                if fs::symlink_metadata(&path)?.is_dir() {
                    continue;
                }
                match name_from_parts(&parts) {
                    Some(name) => {
                        found.entry(name).or_insert_with(|| ManifestPath {
                            path,
                            root: root.clone(),
                        });
                    }
                    None => skipped.push(Skipped {
                        model: parts.join("/"),
                        reason: Error::Invalid("not a valid model name".to_owned()),
                    }),
                }
            }
        }
        Ok(found)
    }

    /// Finds the manifest file for one name.
    pub(crate) fn resolve(&self, name: &Name) -> Result<ManifestPath, Error> {
        if let Some(digest) = self.digest_reference(name)? {
            let path = self.blob_path(&digest);
            fs::symlink_metadata(&path)?;
            return Ok(ManifestPath {
                path,
                root: self.blobs_root(),
            });
        }

        let root = self.v2_root();
        let host = if is_public_host(&name.host) {
            V2_HOST.to_owned()
        } else {
            name.host.replace(':', "%3A")
        };
        let path = manifest_path(&root, &host, name);
        // Follows a link, so a dangling one falls through to the old tree.
        match fs::metadata(&path) {
            Ok(_) => return Ok(ManifestPath { path, root }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }

        let root = self.legacy_root();
        let other_host = if name.host.eq_ignore_ascii_case(DEFAULT_HOST) {
            V2_HOST
        } else {
            DEFAULT_HOST
        };
        let mut hosts = vec![name.host.as_str()];
        if is_public_host(&name.host) {
            hosts.push(other_host);
        }
        for host in hosts {
            // Windows file names cannot contain ":".
            if cfg!(windows) && host.contains(':') {
                continue;
            }
            let path = manifest_path(&root, host, name);
            match fs::symlink_metadata(&path) {
                Ok(_) => return Ok(ManifestPath { path, root }),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Err(not_found())
    }

    /// A name made of 12 to 64 hex digits, such as `0123456789ab`, can stand
    /// for the start of a digest.
    fn digest_reference(&self, name: &Name) -> Result<Option<Digest>, Error> {
        if !is_public_host(&name.host)
            || !name.namespace.eq_ignore_ascii_case(DEFAULT_NAMESPACE)
            || !name.tag.eq_ignore_ascii_case(DEFAULT_TAG)
        {
            return Ok(None);
        }
        let model = name.model.to_ascii_lowercase();
        let hex = model.strip_prefix("sha256-").unwrap_or(&model);
        if !(12..=64).contains(&hex.len()) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(None);
        }
        if let Some(digest) = Digest::from_hex(hex) {
            return Ok(Some(digest));
        }

        let prefix = format!("sha256-{hex}");
        let mut matches = file_names(&self.blobs_root())
            .into_iter()
            .filter(|file| file.starts_with(&prefix))
            .filter_map(|file| Digest::parse_file_name(&file));
        match (matches.next(), matches.next()) {
            (_, Some(_)) => Err(Error::AmbiguousDigest(hex.to_owned())),
            (first, None) => Ok(first),
        }
    }

    /// Reads a manifest file and checks it. A link must lead to a blob whose
    /// name matches the hash of its contents; a plain file must be inside its
    /// tree.
    pub(crate) fn read_manifest(&self, at: &ManifestPath) -> Result<ManifestFile, Error> {
        let root = fs::canonicalize(&at.root)?;
        let info = fs::symlink_metadata(&at.path)?;
        let target = fs::canonicalize(&at.path)?;

        let mut expected = None;
        if info.is_symlink() {
            let digest = target
                .file_name()
                .and_then(|name| Digest::parse_file_name(name.to_str()?))
                .ok_or_else(|| Error::Invalid("manifest link does not lead to a blob".into()))?;
            if !same_file::is_same_file(&target, self.blob_path(&digest)).unwrap_or(false) {
                return Err(Error::Invalid(
                    "manifest link leads outside the model store".into(),
                ));
            }
            expected = Some(digest);
        } else if target == root || !target.starts_with(&root) {
            return Err(Error::Invalid(
                "manifest path leads outside its folder".into(),
            ));
        }

        let data = fs::read(&target)?;
        let digest = Digest::of(&data);
        if expected.is_some_and(|expected| expected != digest) {
            return Err(digest_mismatch());
        }
        Ok(ManifestFile {
            data,
            digest,
            modified: info.modified()?,
        })
    }

    /// Reads a manifest file and, if it is a list, picks the entry for this
    /// platform.
    pub(crate) fn select(&self, at: &ManifestPath) -> Result<Selected, Error> {
        let ManifestFile {
            data,
            digest,
            modified,
        } = self.read_manifest(at)?;
        let manifest = Manifest::parse_with_child_digests(&data)?;
        if !manifest.is_list() {
            return Ok(Selected {
                manifest,
                selected_digest: digest.clone(),
                digest,
                modified,
            });
        }

        for runner in runner_preferences() {
            let child = manifest.manifests.iter().find(|child| {
                matches!(child.media_type.as_str(), "" | MEDIA_TYPE_MANIFEST)
                    && canonical_runner(&child.runner) == runner
            });
            if let Some(child) = child
                && let Some(chosen) = self.resolve_child(child)?
            {
                let selected_digest = chosen.digest.clone().unwrap_or_else(|| digest.clone());
                return Ok(Selected {
                    manifest: chosen,
                    digest,
                    selected_digest,
                    modified,
                });
            }
        }
        Err(Error::Invalid("no compatible manifest found".into()))
    }

    /// Returns the complete manifest for an entry of a list, or `None` if it
    /// is a reference to a manifest that has not been downloaded.
    pub(crate) fn resolve_child(&self, child: &Manifest) -> Result<Option<Manifest>, Error> {
        let digest = match &child.digest {
            Some(digest) if child.is_reference() => digest,
            _ => return Ok(Some(child.clone())),
        };
        let data = match fs::read(self.blob_path(digest)) {
            Ok(data) => data,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        if Digest::of(&data) != *digest {
            return Err(digest_mismatch());
        }
        let mut resolved = Manifest::parse_with_child_digests(&data)?;
        if resolved.runner.is_empty() {
            resolved.runner = child.runner.clone();
        }
        resolved.digest.get_or_insert_with(|| digest.clone());
        Ok(Some(resolved))
    }
}

fn digest_mismatch() -> Error {
    Error::Invalid("digest mismatch".to_owned())
}

fn is_public_host(host: &str) -> bool {
    host.eq_ignore_ascii_case(DEFAULT_HOST) || host.eq_ignore_ascii_case(V2_HOST)
}

fn manifest_path(root: &Path, host: &str, name: &Name) -> PathBuf {
    root.join(host)
        .join(&name.namespace)
        .join(&name.model)
        .join(&name.tag)
}

/// Turns the four folder levels of a manifest path back into a name.
fn name_from_parts([host, namespace, model, tag]: &[String; 4]) -> Option<Name> {
    let mut name = Name {
        host: host.replace("%3A", ":").replace("%3a", ":"),
        namespace: namespace.clone(),
        model: model.clone(),
        tag: tag.clone(),
        scheme: String::new(),
    };
    if !name.is_valid() {
        return None;
    }
    if is_public_host(&name.host) {
        name.host = DEFAULT_HOST.to_owned();
    }
    Some(name)
}

/// Lists everything exactly four levels down: host, namespace, model, tag.
fn files_at_depth_four(root: &Path) -> Vec<([String; 4], PathBuf)> {
    let mut found = Vec::new();
    for host in file_names(root) {
        let host_path = root.join(&host);
        for namespace in file_names(&host_path) {
            let namespace_path = host_path.join(&namespace);
            for model in file_names(&namespace_path) {
                let model_path = namespace_path.join(&model);
                for tag in file_names(&model_path) {
                    let path = model_path.join(&tag);
                    let parts = [host.clone(), namespace.clone(), model.clone(), tag];
                    found.push((parts, path));
                }
            }
        }
    }
    found
}

/// The sorted names in a folder. Something that is not a readable folder has
/// none. Names that are not valid text cannot be model names, so they are
/// left out.
fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}
