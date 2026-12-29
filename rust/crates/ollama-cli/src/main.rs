//! `ollama-rs`: the Rust port of the `ollama` command, as far as it has got.

mod parity;

use std::error::Error;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::SystemTime;

use clap::{Parser, Subcommand};
use ollama_core::{env, format};
use ollama_gguf::{DEFAULT_MAX_ARRAY, Metadata};
use ollama_store::Store;

#[derive(Parser)]
#[command(
    name = "ollama-rs",
    version,
    about = "Rust port of Ollama (in progress)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the models on this computer, without needing a running server
    #[command(visible_alias = "ls")]
    List {
        /// Only show models whose name starts with this
        prefix: Option<String>,
    },
    /// Show what is inside a GGUF model file
    Gguf { file: PathBuf },
    /// Answer questions from the Go tests that compare the two versions
    #[command(hide = true)]
    Parity { what: parity::Topic },
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::List { prefix } => list(prefix.as_deref().unwrap_or_default()),
        Command::Gguf { file } => show_gguf(&file),
        Command::Parity { what } => parity::run(what),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn list(prefix: &str) -> Result<(), Box<dyn Error>> {
    let root = env::models_dir().ok_or("no home directory; set OLLAMA_MODELS")?;
    let listing = Store::new(root).list()?;
    for skipped in &listing.skipped {
        eprintln!("Warning: skipped {}: {}", skipped.model, skipped.reason);
    }

    let now = SystemTime::now();
    let prefix = prefix.to_lowercase();
    let mut rows = vec![["NAME", "ID", "SIZE", "MODIFIED"].map(str::to_owned)];
    for model in listing.models {
        if !model.name.to_lowercase().starts_with(&prefix) {
            continue;
        }
        let size = if model.remote {
            "-".to_owned()
        } else {
            format::human_bytes(model.size)
        };
        rows.push([
            model.name,
            model.digest[..12].to_owned(),
            size,
            format::human_time(model.modified, now),
        ]);
    }
    print_table(&rows)?;
    Ok(())
}

/// Prints columns padded to their widest cell, with four spaces after each.
/// The Go version puts only one space after the last heading, and scripts may
/// compare the output, so that is kept.
fn print_table<const N: usize>(rows: &[[String; N]]) -> io::Result<()> {
    let widths: [usize; N] =
        std::array::from_fn(|i| rows.iter().map(|row| row[i].len()).max().unwrap_or(0));
    let mut out = io::stdout().lock();
    for (r, row) in rows.iter().enumerate() {
        for (c, (cell, width)) in row.iter().zip(widths).enumerate() {
            let gap = if r == 0 && c == N - 1 { 1 } else { 4 };
            write!(out, "{cell:width$}{:gap$}", "")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn show_gguf(path: &Path) -> Result<(), Box<dyn Error>> {
    let metadata = Metadata::read(path, DEFAULT_MAX_ARRAY)?;
    let mut out = io::stdout().lock();
    writeln!(out, "GGUF version      {}", metadata.version)?;
    writeln!(out, "Architecture      {}", metadata.architecture())?;
    writeln!(out, "Quantization      {}", metadata.file_type())?;
    writeln!(out, "Context length    {}", metadata.context_length())?;
    writeln!(out, "Parameters        {}", metadata.parameter_count)?;
    writeln!(out, "Tensors           {}", metadata.tensors.len())?;
    writeln!(out, "Settings          {}", metadata.values.len())?;
    Ok(())
}
