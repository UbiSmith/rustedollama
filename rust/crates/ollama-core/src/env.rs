//! Settings read from environment variables. Port of Go `envconfig`; only the
//! settings that ported code needs are here so far.

use std::env;
use std::path::PathBuf;

/// Returns an environment variable without surrounding spaces or quotes.
/// An unset variable is the same as an empty one, as in Go.
pub fn var(key: &str) -> String {
    let value = env::var_os(key).unwrap_or_default();
    clean(&value.to_string_lossy()).to_owned()
}

fn clean(value: &str) -> &str {
    value.trim().trim_matches(['"', '\''])
}

/// The models directory: `OLLAMA_MODELS`, or `.ollama/models` in the user's
/// home directory. `None` means there is no home directory to fall back on.
pub fn models_dir() -> Option<PathBuf> {
    let configured = var("OLLAMA_MODELS");
    if !configured.is_empty() {
        return Some(configured.into());
    }
    Some(env::home_dir()?.join(".ollama").join("models"))
}

#[cfg(test)]
mod tests {
    use super::clean;

    #[test]
    fn clean_strips_spaces_then_quotes() {
        assert_eq!(clean("  \"/data/models\" "), "/data/models");
        assert_eq!(clean("'x'"), "x");
        // Spaces inside the quotes are kept, as in Go.
        assert_eq!(clean("' x '"), " x ");
        assert_eq!(clean(""), "");
    }
}
