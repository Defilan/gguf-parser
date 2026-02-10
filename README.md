# gguf-parser

A fast, standalone Rust tool and library for parsing and inspecting [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) model files used by [llama.cpp](https://github.com/ggerganov/llama.cpp), [Ollama](https://ollama.com/), [LLMKube](https://llmkube.com), and other GGML-based inference engines.

Reads only the file header and metadata — **does not load tensor data** — so it inspects multi-gigabyte models in milliseconds.

## What It Does

- Validates GGUF file integrity (magic number, version, structure)
- Extracts all metadata: architecture, quantization, context length, embedding dimensions, layer count, attention heads, vocabulary, tokenizer config, and more
- Lists all tensor names, shapes, and data types
- Detects truncated or corrupt downloads before your inference engine crashes
- Supports GGUF v2 and v3 with all quantization formats (Q4_K_M, Q5_K_M, IQ3_M, etc.)

## Install

```bash
cargo install --path .
```

## Usage

```bash
# Quick summary
gguf-inspect model.gguf

# Show all metadata key-value pairs
gguf-inspect model.gguf --metadata

# Show all tensor names and shapes
gguf-inspect model.gguf --tensors

# Everything
gguf-inspect model.gguf --metadata --tensors
```

### Example Output

```
$ gguf-inspect llama-3.2-1b-instruct-iq3m.gguf

Format:         GGUF v3
Name:           Llama 3.2 1B Instruct
Architecture:   llama
Quantization:   IQ3_M
Context Length:  131072
Embedding Dim:  2048
Layers:         16
Attn Heads:     32
Tensors:        147
Metadata Keys:  35
```

## Library Usage

`gguf-parser` is also a Rust library you can use in your own projects:

```rust
use std::fs::File;
use std::io::BufReader;
use gguf_parser::GgufFile;

let file = File::open("model.gguf")?;
let mut reader = BufReader::new(file);
let gguf = GgufFile::parse(&mut reader)?;

println!("Architecture: {:?}", gguf.architecture());
println!("Quantization: {:?}", gguf.quantization_name());
println!("Context Length: {:?}", gguf.context_length());
println!("Tensors: {}", gguf.header.tensor_count);

// Look up any metadata key
if let Some(value) = gguf.get_metadata("tokenizer.ggml.model") {
    println!("Tokenizer: {value}");
}
```

## Supported Quantization Formats

F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ3_M, IQ4_NL, IQ4_XS, Q4_0_4_4, Q4_0_4_8, Q4_0_8_8

## Project Structure

```
src/
  lib.rs        — crate root and re-exports
  main.rs       — CLI binary (gguf-inspect)
  error.rs      — error types with thiserror
  types.rs      — GgufFile, GgufValue, GgmlType, and helpers
  parser.rs     — parsing logic and unit tests
tests/
  parse_tests.rs — integration tests with synthetic GGUF data
```

## Testing

```bash
cargo test
```

19 tests cover header parsing, metadata extraction, tensor info, error handling, and full model simulation with synthetic GGUF data.

## License

[MIT](LICENSE)
