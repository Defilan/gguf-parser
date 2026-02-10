//! # gguf-parser
//!
//! A Rust library for parsing GGUF model files used by llama.cpp and LLMKube.
//!
//! Reads the file header, metadata, and tensor info without loading tensor data.
//! Useful for validating model files, extracting metadata, and inspecting
//! quantization details before passing files to an inference engine.

pub mod error;
pub mod parser;
pub mod types;

// Re-export the main types at the crate root for convenience.
// Users can write `use gguf_parser::GgufFile` instead of `use gguf_parser::types::GgufFile`.
pub use error::GgufError;
pub use types::{GgmlType, GgufFile, GgufMetadataKv, GgufTensorInfo, GgufValue};
