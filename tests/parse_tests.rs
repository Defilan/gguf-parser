//! Integration tests for the GGUF parser.
//!
//! These test the public API as an external consumer would use it.
//! The helper functions build synthetic GGUF data in memory so tests
//! don't depend on real model files (which are multi-GB).

use std::io::Cursor;

use gguf_parser::{GgufError, GgufFile, GgufValue};

// ---------------------------------------------------------------------------
// Test data builders
// ---------------------------------------------------------------------------

/// Build a minimal valid GGUF byte buffer with the given metadata and tensor count.
/// This is the test equivalent of a GGUF file — just enough structure to parse.
fn build_gguf(metadata: &[(&str, TestValue)], tensor_count: u64) -> Vec<u8> {
    let mut buf = Vec::new();

    // Header
    buf.extend_from_slice(&0x46554747u32.to_le_bytes()); // magic
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    // Metadata KV pairs
    for (key, value) in metadata {
        write_gguf_string(&mut buf, key);
        write_test_value(&mut buf, value);
    }

    // Tensor info entries (minimal: 1D tensors of type F32 at offset 0)
    for i in 0..tensor_count {
        let name = format!("tensor.{i}");
        write_gguf_string(&mut buf, &name);
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dimensions = 1
        buf.extend_from_slice(&128u64.to_le_bytes()); // dimension[0] = 128
        buf.extend_from_slice(&0u32.to_le_bytes()); // type = F32
        buf.extend_from_slice(&(i * 512).to_le_bytes()); // offset
    }

    buf
}

/// Simplified value type for test construction.
/// We only need a few types to exercise the parser.
enum TestValue {
    String(String),
    Uint32(u32),
    Bool(bool),
    Array(Vec<TestValue>),
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_test_value(buf: &mut Vec<u8>, value: &TestValue) {
    match value {
        TestValue::String(s) => {
            buf.extend_from_slice(&8u32.to_le_bytes()); // type tag = STRING
            write_gguf_string(buf, s);
        }
        TestValue::Uint32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes()); // type tag = UINT32
            buf.extend_from_slice(&v.to_le_bytes());
        }
        TestValue::Bool(v) => {
            buf.extend_from_slice(&7u32.to_le_bytes()); // type tag = BOOL
            buf.push(if *v { 1 } else { 0 });
        }
        TestValue::Array(elements) => {
            buf.extend_from_slice(&9u32.to_le_bytes()); // type tag = ARRAY
            // Infer element type from first element (all must be same type)
            let elem_type: u32 = match elements.first() {
                Some(TestValue::String(_)) => 8,
                Some(TestValue::Uint32(_)) => 4,
                Some(TestValue::Bool(_)) => 7,
                _ => 4, // default
            };
            buf.extend_from_slice(&elem_type.to_le_bytes());
            buf.extend_from_slice(&(elements.len() as u64).to_le_bytes());
            for elem in elements {
                // Array elements don't have individual type tags
                write_test_value_data(buf, elem);
            }
        }
    }
}

/// Write just the value data without a type tag (for array elements).
fn write_test_value_data(buf: &mut Vec<u8>, value: &TestValue) {
    match value {
        TestValue::String(s) => write_gguf_string(buf, s),
        TestValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        TestValue::Bool(v) => buf.push(if *v { 1 } else { 0 }),
        TestValue::Array(_) => panic!("nested arrays not supported in test helper"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn test_parse_empty_gguf() {
    // Valid GGUF with 0 metadata and 0 tensors
    let data = build_gguf(&[], 0);
    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    assert_eq!(gguf.header.version, 3);
    assert_eq!(gguf.header.tensor_count, 0);
    assert_eq!(gguf.header.metadata_kv_count, 0);
    assert!(gguf.metadata.is_empty());
    assert!(gguf.tensor_info.is_empty());
}

#[test]
fn test_parse_string_metadata() {
    let data = build_gguf(
        &[
            ("general.architecture", TestValue::String("llama".into())),
            ("general.name", TestValue::String("Test Model".into())),
        ],
        0,
    );

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    assert_eq!(gguf.architecture(), Some("llama"));
    assert_eq!(gguf.name(), Some("Test Model"));
}

#[test]
fn test_parse_numeric_metadata() {
    let data = build_gguf(
        &[
            ("general.architecture", TestValue::String("llama".into())),
            ("general.file_type", TestValue::Uint32(15)),
            ("llama.context_length", TestValue::Uint32(4096)),
            ("llama.embedding_length", TestValue::Uint32(4096)),
            ("llama.block_count", TestValue::Uint32(32)),
            ("llama.attention.head_count", TestValue::Uint32(32)),
        ],
        0,
    );

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    assert_eq!(gguf.file_type(), Some(15));
    assert_eq!(gguf.quantization_name(), Some("Q4_K_M"));
    assert_eq!(gguf.context_length(), Some(4096));
    assert_eq!(gguf.embedding_length(), Some(4096));
    assert_eq!(gguf.block_count(), Some(32));
    assert_eq!(gguf.head_count(), Some(32));
}

#[test]
fn test_parse_bool_metadata() {
    let data = build_gguf(
        &[("general.little_endian", TestValue::Bool(true))],
        0,
    );

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();
    let val = gguf.get_metadata("general.little_endian").unwrap();
    assert_eq!(val.as_bool(), Some(true));
}

#[test]
fn test_parse_array_metadata() {
    let data = build_gguf(
        &[(
            "tokenizer.ggml.tokens",
            TestValue::Array(vec![
                TestValue::String("hello".into()),
                TestValue::String("world".into()),
                TestValue::String("test".into()),
            ]),
        )],
        0,
    );

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();
    let val = gguf.get_metadata("tokenizer.ggml.tokens").unwrap();
    let arr = val.as_array().unwrap();
    assert_eq!(arr.len(), 3);
    assert_eq!(arr[0], GgufValue::String("hello".into()));
    assert_eq!(arr[1], GgufValue::String("world".into()));
    assert_eq!(arr[2], GgufValue::String("test".into()));
}

#[test]
fn test_parse_tensor_info() {
    let data = build_gguf(&[], 3);

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    assert_eq!(gguf.tensor_info.len(), 3);
    assert_eq!(gguf.tensor_info[0].name, "tensor.0");
    assert_eq!(gguf.tensor_info[0].dimensions, vec![128]);
    assert_eq!(gguf.tensor_info[0].tensor_type, gguf_parser::GgmlType::F32);
    assert_eq!(gguf.tensor_info[0].offset, 0);

    assert_eq!(gguf.tensor_info[1].name, "tensor.1");
    assert_eq!(gguf.tensor_info[1].offset, 512);

    assert_eq!(gguf.tensor_info[2].name, "tensor.2");
    assert_eq!(gguf.tensor_info[2].offset, 1024);
}

#[test]
fn test_missing_metadata_returns_none() {
    let data = build_gguf(&[], 0);
    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    // All helpers gracefully return None when metadata is missing
    assert_eq!(gguf.architecture(), None);
    assert_eq!(gguf.name(), None);
    assert_eq!(gguf.file_type(), None);
    assert_eq!(gguf.quantization_name(), None);
    assert_eq!(gguf.context_length(), None);
}

#[test]
fn test_reject_invalid_magic() {
    let mut data = Vec::new();
    data.extend_from_slice(&0xDEADBEEFu32.to_le_bytes());
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());

    let err = GgufFile::parse(&mut Cursor::new(&data)).unwrap_err();
    assert!(matches!(err, GgufError::InvalidMagic(0xDEADBEEF)));
}

#[test]
fn test_reject_truncated_file() {
    // Just the magic — missing everything else
    let data = 0x46554747u32.to_le_bytes();

    let err = GgufFile::parse(&mut Cursor::new(&data)).unwrap_err();
    assert!(matches!(err, GgufError::Io(_)));
    assert_eq!(err.hint(), "The file appears truncated — download may be incomplete.");
}

#[test]
fn test_reject_empty_file() {
    let data: Vec<u8> = vec![];

    let err = GgufFile::parse(&mut Cursor::new(&data)).unwrap_err();
    assert!(matches!(err, GgufError::Io(_)));
}

#[test]
fn test_full_model_metadata_roundtrip() {
    // Simulate a realistic model with both metadata and tensors
    let data = build_gguf(
        &[
            ("general.architecture", TestValue::String("llama".into())),
            ("general.name", TestValue::String("Llama 3.1 8B Instruct".into())),
            ("general.file_type", TestValue::Uint32(17)),
            ("llama.context_length", TestValue::Uint32(131072)),
            ("llama.embedding_length", TestValue::Uint32(4096)),
            ("llama.block_count", TestValue::Uint32(32)),
            ("llama.attention.head_count", TestValue::Uint32(32)),
        ],
        5, // 5 tensors
    );

    let gguf = GgufFile::parse(&mut Cursor::new(&data)).unwrap();

    assert_eq!(gguf.architecture(), Some("llama"));
    assert_eq!(gguf.name(), Some("Llama 3.1 8B Instruct"));
    assert_eq!(gguf.quantization_name(), Some("Q5_K_M"));
    assert_eq!(gguf.context_length(), Some(131072));
    assert_eq!(gguf.embedding_length(), Some(4096));
    assert_eq!(gguf.block_count(), Some(32));
    assert_eq!(gguf.head_count(), Some(32));
    assert_eq!(gguf.tensor_info.len(), 5);
}
