use std::io::Read;

use byteorder::{LittleEndian, ReadBytesExt};

use crate::error::{GgufError, Result};
use crate::types::*;

/// Magic number: bytes [G, G, U, F] = [0x47, 0x47, 0x55, 0x46] read as little-endian u32.
const GGUF_MAGIC: u32 = 0x46554747;

// ---------------------------------------------------------------------------
// Top-level parser
// ---------------------------------------------------------------------------

impl GgufFile {
    /// Parse a GGUF file from any reader (file, buffer, network stream, etc.).
    ///
    /// This only reads the header, metadata, and tensor info — NOT the tensor data.
    /// For a 7B Q4_K_M model (~4.4 GB), this reads about 100-200 KB.
    ///
    /// ```no_run
    /// use std::fs::File;
    /// use std::io::BufReader;
    /// use gguf_parser::GgufFile;
    ///
    /// let file = File::open("model.gguf").unwrap();
    /// let mut reader = BufReader::new(file);
    /// let gguf = GgufFile::parse(&mut reader).unwrap();
    /// println!("Architecture: {:?}", gguf.architecture());
    /// ```
    pub fn parse<R: Read>(reader: &mut R) -> Result<Self> {
        let header = parse_header(reader)?;

        let mut metadata = Vec::with_capacity(header.metadata_kv_count as usize);
        for _ in 0..header.metadata_kv_count {
            metadata.push(parse_metadata_kv(reader)?);
        }

        let mut tensor_info = Vec::with_capacity(header.tensor_count as usize);
        for _ in 0..header.tensor_count {
            tensor_info.push(parse_tensor_info(reader)?);
        }

        Ok(GgufFile {
            header,
            metadata,
            tensor_info,
        })
    }
}

// ---------------------------------------------------------------------------
// Header parsing
// ---------------------------------------------------------------------------

/// Parse the fixed 24-byte GGUF header.
///
/// Layout (all little-endian):
///   bytes 0-3:   magic (u32) — must be 0x46554747 ("GGUF")
///   bytes 4-7:   version (u32) — currently 2 or 3
///   bytes 8-15:  tensor_count (u64)
///   bytes 16-23: metadata_kv_count (u64)
fn parse_header<R: Read>(reader: &mut R) -> Result<GgufHeader> {
    let magic = reader.read_u32::<LittleEndian>()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(magic));
    }

    let version = reader.read_u32::<LittleEndian>()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = reader.read_u64::<LittleEndian>()?;
    let metadata_kv_count = reader.read_u64::<LittleEndian>()?;

    Ok(GgufHeader {
        version,
        tensor_count,
        metadata_kv_count,
    })
}

// ---------------------------------------------------------------------------
// String parsing
// ---------------------------------------------------------------------------

/// Read a GGUF string: u64 length followed by that many UTF-8 bytes.
/// Not null-terminated — the length is authoritative.
fn read_gguf_string<R: Read>(reader: &mut R) -> Result<String> {
    let len = reader.read_u64::<LittleEndian>()?;

    let mut buf = vec![0u8; len as usize];
    reader.read_exact(&mut buf)?;

    // The `?` here converts FromUtf8Error → GgufError::InvalidUtf8
    // via the `#[from]` attribute on the error enum. Same idea as Go's
    // `fmt.Errorf("...: %w", err)` but automatic.
    Ok(String::from_utf8(buf)?)
}

// ---------------------------------------------------------------------------
// Metadata parsing
// ---------------------------------------------------------------------------

/// Parse one metadata key-value pair.
///
/// Layout:
///   - key: GGUF string
///   - value_type: u32
///   - value_data: depends on value_type
fn parse_metadata_kv<R: Read>(reader: &mut R) -> Result<GgufMetadataKv> {
    let key = read_gguf_string(reader)?;
    let value = parse_value(reader)?;
    Ok(GgufMetadataKv { key, value })
}

/// Read a value: type tag (u32) + value data.
fn parse_value<R: Read>(reader: &mut R) -> Result<GgufValue> {
    let value_type = reader.read_u32::<LittleEndian>()?;
    read_value_data(reader, value_type)
}

/// Read value data for a known type (without reading the type tag).
/// Separated from `parse_value` because array elements share a type tag
/// declared once in the array header.
fn read_value_data<R: Read>(reader: &mut R, value_type: u32) -> Result<GgufValue> {
    match value_type {
        VALUE_TYPE_UINT8 => Ok(GgufValue::Uint8(reader.read_u8()?)),
        VALUE_TYPE_INT8 => Ok(GgufValue::Int8(reader.read_i8()?)),
        VALUE_TYPE_UINT16 => Ok(GgufValue::Uint16(reader.read_u16::<LittleEndian>()?)),
        VALUE_TYPE_INT16 => Ok(GgufValue::Int16(reader.read_i16::<LittleEndian>()?)),
        VALUE_TYPE_UINT32 => Ok(GgufValue::Uint32(reader.read_u32::<LittleEndian>()?)),
        VALUE_TYPE_INT32 => Ok(GgufValue::Int32(reader.read_i32::<LittleEndian>()?)),
        VALUE_TYPE_FLOAT32 => Ok(GgufValue::Float32(reader.read_f32::<LittleEndian>()?)),
        VALUE_TYPE_BOOL => {
            // GGUF stores bools as a single byte: 0 = false, nonzero = true.
            let byte = reader.read_u8()?;
            Ok(GgufValue::Bool(byte != 0))
        }
        VALUE_TYPE_STRING => {
            let s = read_gguf_string(reader)?;
            Ok(GgufValue::String(s))
        }
        VALUE_TYPE_ARRAY => {
            // Array header: element type (u32) + count (u64).
            // All elements share the same type — no per-element type tags.
            let elem_type = reader.read_u32::<LittleEndian>()?;
            let count = reader.read_u64::<LittleEndian>()?;

            let mut values = Vec::with_capacity(count as usize);
            for _ in 0..count {
                values.push(read_value_data(reader, elem_type)?);
            }
            Ok(GgufValue::Array(values))
        }
        VALUE_TYPE_UINT64 => Ok(GgufValue::Uint64(reader.read_u64::<LittleEndian>()?)),
        VALUE_TYPE_INT64 => Ok(GgufValue::Int64(reader.read_i64::<LittleEndian>()?)),
        VALUE_TYPE_FLOAT64 => Ok(GgufValue::Float64(reader.read_f64::<LittleEndian>()?)),
        _ => Err(GgufError::UnknownValueType(value_type)),
    }
}

// ---------------------------------------------------------------------------
// Tensor info parsing
// ---------------------------------------------------------------------------

/// Parse a single tensor info entry.
///
/// Layout:
///   - name: GGUF string
///   - n_dimensions: u32
///   - dimensions: [u64; n_dimensions]
///   - type: u32 (GgmlType)
///   - offset: u64 (from start of tensor data section, NOT from file start)
fn parse_tensor_info<R: Read>(reader: &mut R) -> Result<GgufTensorInfo> {
    let name = read_gguf_string(reader)?;

    let n_dimensions = reader.read_u32::<LittleEndian>()?;
    let mut dimensions = Vec::with_capacity(n_dimensions as usize);
    for _ in 0..n_dimensions {
        dimensions.push(reader.read_u64::<LittleEndian>()?);
    }

    let type_id = reader.read_u32::<LittleEndian>()?;
    let tensor_type = GgmlType::from(type_id);

    let offset = reader.read_u64::<LittleEndian>()?;

    Ok(GgufTensorInfo {
        name,
        dimensions,
        tensor_type,
        offset,
    })
}

// ---------------------------------------------------------------------------
// Unit tests — co-located with the code they test
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_parse_valid_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&10u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&5u64.to_le_bytes()); // metadata_kv_count

        let header = parse_header(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(header.version, 3);
        assert_eq!(header.tensor_count, 10);
        assert_eq!(header.metadata_kv_count, 5);
    }

    #[test]
    fn test_reject_invalid_magic() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0xDEADBEEFu32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let err = parse_header(&mut Cursor::new(&buf)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidMagic(0xDEADBEEF)));
    }

    #[test]
    fn test_reject_unsupported_version() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&99u32.to_le_bytes()); // bad version
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let err = parse_header(&mut Cursor::new(&buf)).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedVersion(99)));
    }

    #[test]
    fn test_read_gguf_string() {
        let mut buf = Vec::new();
        let s = "hello, gguf!";
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());

        let result = read_gguf_string(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(result, "hello, gguf!");
    }

    #[test]
    fn test_parse_string_value() {
        let mut buf = Vec::new();
        // Type tag: STRING = 8
        buf.extend_from_slice(&8u32.to_le_bytes());
        // String: "llama"
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(b"llama");

        let value = parse_value(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(value.as_str(), Some("llama"));
    }

    #[test]
    fn test_parse_uint32_value() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&VALUE_TYPE_UINT32.to_le_bytes());
        buf.extend_from_slice(&4096u32.to_le_bytes());

        let value = parse_value(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(value.as_u32(), Some(4096));
    }

    #[test]
    fn test_truncated_input_returns_io_error() {
        // Only 2 bytes — not enough for a u32 magic number
        let buf = vec![0x47, 0x47];

        let err = parse_header(&mut Cursor::new(&buf)).unwrap_err();
        assert!(matches!(err, GgufError::Io(_)));
    }
}
