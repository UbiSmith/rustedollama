# Ollama in Rust

This folder holds the Rust port of Ollama. It is built up one piece at a time
beside the Go code, which stays in place and in charge until the Rust version
can replace it. The aim of this stage is the same behavior as Go. Speed and
new hardware support come later.

## Try it

Install Rust from <https://rustup.rs>, then from the repository root:

```sh
cargo build --release --manifest-path rust/Cargo.toml
rust/target/release/ollama-rs list
rust/target/release/ollama-rs gguf path/to/model.gguf
```

On Windows the program is `rust\target\release\ollama-rs.exe`.

`list` shows the same table as `ollama list`, but it reads the model store
directly, so no server has to be running. It only reads: it never creates,
changes or deletes anything in the store. It prints a warning for each model
that it has to skip, where Go writes to the server log.

## What is here

| Crate | Ported from Go | Status |
| --- | --- | --- |
| `ollama-core` | `types/model` (names), `format`, `envconfig` | Names done. Only the settings and formats that `list` needs. |
| `ollama-gguf` | `fs/gguf` | Metadata and tensor list done. Reading tensor data and models split over several files are not. |
| `ollama-store` | `manifest`, `server/model_list.go` | Reading and listing done. Writing, deleting and cleaning up are not. |
| `ollama-cli` | `cmd` | `list` only, plus `gguf`, which is new. |

A crate is Rust's unit of code, like a project in a Visual Studio solution, and
`Cargo.toml` plays the part of the solution file.

## Coming from C# or Visual Basic

- **No garbage collector.** Each value has one owner and is freed when the
  owner goes away. `&` lends a value without giving it up. The compiler checks
  this, so there is no `Dispose` to forget.
- **No exceptions.** A function that can fail returns `Result`, which is either
  a value or an error. The `?` after a call means "if that failed, return the
  error to my caller".
- **No null.** Something that may be missing is an `Option`, and the compiler
  makes you handle the missing case.
- **`match`** is `Select Case`, but the compiler complains if a case is missing.

## Checking against Go

```sh
cargo test --manifest-path rust/Cargo.toml
cargo build --manifest-path rust/Cargo.toml
OLLAMA_RS_BIN=$PWD/rust/target/debug/ollama-rs go test ./rust/parity -v
```

`rust/parity` gives both versions the same input and fails on any difference.
It covers 50,000 names, thousands of sizes and ages, 5,200 GGUF files (most
of them deliberately damaged) and 300 model stores listed by the real
`ollama list`.
It has been run on Linux. It is not built on Windows.

Every later piece should get the same treatment: port it, then compare it.

### Known differences

- A name that is not valid Unicode is ignored in a store. Go logs it.
- JSON nested more than 128 levels deep is rejected. Go allows 10,000.
- If one JSON object repeats a field, Go merges some of the repeats. Rust uses
  the last one.
- On Windows, Go replaces manifest links with copies as it reads them. Rust
  leaves them alone.

## How Ollama is put together

About 230,000 lines of Go, not counting tests. The sizes below are rounded.

| Part | Go packages | Lines | Plan |
| --- | --- | --- | --- |
| Model store and downloads | `manifest`, `transfer`, `fs`, parts of `server` | 8,000 | Port |
| HTTP server and scheduler | `server`, `middleware`, `auth` | 18,000 | Port |
| API formats | `api`, `openai`, `anthropic` | 8,500 | Port |
| Prompts, tool calls, thinking | `template`, `model`, `harmony`, `tools`, `thinking`, `parser` | 21,000 | Port |
| Engine control and GPU detection | `llm`, `discover`, `ml` | 10,000 | Port |
| Tokenizers | `tokenizer` | 4,500 | Port with MLX |
| MLX engine | `mlx`, `mlxrunner` | 80,000 | Last, see below |
| Model creation | `create`, `compatmigrate` | 13,000 | Port |
| Command line and chat screens | `cmd`, `agent`, `progress`, `readline` | 45,000 | Port, commands first |
| Desktop app | `app` | 16,000 | Leave until the end |

The part that does the heavy math is mostly not Go. For GGUF models, Ollama
starts a separate C++ program, `llama-server` from the llama.cpp project, and
talks to it over HTTP. Rust can start the same program, so the port needs no
C++ bindings to run GGUF models, and it keeps the existing CUDA, ROCm, Vulkan
and Metal support.

MLX is the other engine. It runs models in the safetensors format, on Apple
hardware and on NVIDIA through CUDA. It is the largest single part, and its Go
code is tied closely to a C library, so it is best left until the rest works.

## Porting order

1. **Names, GGUF files, model store, `list`.** Done.
2. **Read-only server:** `/api/version`, `/api/tags` and `/api/show`, with the
   host and origin checks. `/api/tags` reports what each model can do, which
   means reading Go's template language, so that comes in here.
3. **First answers from a model:** start `llama-server`, then `/api/generate`
   and `/api/chat` with streaming, for one model at a time.
4. **Scheduler and GPU detection:** several models at once, memory limits,
   unloading, `/api/ps` and embeddings.
5. **Changing the store:** pull, push, copy, delete, create and cleanup.
6. **Prompt details:** the model-specific renderers and parsers, tool calls,
   thinking and structured output.
7. **OpenAI and Anthropic formats**, then audio and cloud models.
8. **The rest of the command line**, including the interactive chat.
9. **MLX engine and tokenizers.**
10. **Desktop app and installers.** The Go code can be removed after this.

Steps 2 to 4 give a Rust server that can answer a prompt on a GPU. The order
after step 4 is a suggestion and easy to change.
