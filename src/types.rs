use std::fmt;

// ---------------------------------------------------------------------------
// GgufValue — the heart of GGUF metadata
// ---------------------------------------------------------------------------

/// A metadata value from a GGUF file.
///
/// This is a Rust enum with associated data — fundamentally different from Go's iota enums.
/// Each variant carries a different type of value. The compiler forces you to handle
/// every variant when you `match` on it (exhaustive matching).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

/// GGUF value type IDs as stored in the file format.
/// These are the uint32 tags that precede each metadata value.
pub const VALUE_TYPE_UINT8: u32 = 0;
pub const VALUE_TYPE_INT8: u32 = 1;
pub const VALUE_TYPE_UINT16: u32 = 2;
pub const VALUE_TYPE_INT16: u32 = 3;
pub const VALUE_TYPE_UINT32: u32 = 4;
pub const VALUE_TYPE_INT32: u32 = 5;
pub const VALUE_TYPE_FLOAT32: u32 = 6;
pub const VALUE_TYPE_BOOL: u32 = 7;
pub const VALUE_TYPE_STRING: u32 = 8;
pub const VALUE_TYPE_ARRAY: u32 = 9;
pub const VALUE_TYPE_UINT64: u32 = 10;
pub const VALUE_TYPE_INT64: u32 = 11;
pub const VALUE_TYPE_FLOAT64: u32 = 12;

/// Convenience methods for extracting typed values.
///
/// These return `Option<T>` — Rust's replacement for nil.
/// The compiler forces callers to handle the `None` case.
impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the value as u64, accepting any unsigned integer type.
    /// Useful because GGUF stores some values as u32 that you'd want as u64.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::Uint64(v) => Some(*v),
            GgufValue::Uint32(v) => Some(*v as u64),
            GgufValue::Uint16(v) => Some(*v as u64),
            GgufValue::Uint8(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::Uint32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

impl fmt::Display for GgufValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufValue::Uint8(v) => write!(f, "{v}"),
            GgufValue::Int8(v) => write!(f, "{v}"),
            GgufValue::Uint16(v) => write!(f, "{v}"),
            GgufValue::Int16(v) => write!(f, "{v}"),
            GgufValue::Uint32(v) => write!(f, "{v}"),
            GgufValue::Int32(v) => write!(f, "{v}"),
            GgufValue::Float32(v) => write!(f, "{v}"),
            GgufValue::Bool(v) => write!(f, "{v}"),
            GgufValue::String(v) => write!(f, "{v}"),
            GgufValue::Array(v) => write!(f, "[{} elements]", v.len()),
            GgufValue::Uint64(v) => write!(f, "{v}"),
            GgufValue::Int64(v) => write!(f, "{v}"),
            GgufValue::Float64(v) => write!(f, "{v}"),
        }
    }
}

// ---------------------------------------------------------------------------
// GgufHeader
// ---------------------------------------------------------------------------

/// The fixed-size header at the start of every GGUF file.
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

// ---------------------------------------------------------------------------
// GgufMetadataKv
// ---------------------------------------------------------------------------

/// A single key-value pair from the GGUF metadata section.
#[derive(Debug, Clone)]
pub struct GgufMetadataKv {
    pub key: String,
    pub value: GgufValue,
}

// ---------------------------------------------------------------------------
// GgmlType — tensor data types
// ---------------------------------------------------------------------------

/// GGML tensor data types. These describe how tensor weights are stored.
///
/// The `Unknown(u32)` variant handles future types gracefully — the parser
/// won't fail on models with newer quantization formats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1M,
    BF16,
    /// A tensor type this parser doesn't recognize yet.
    Unknown(u32),
}

impl From<u32> for GgmlType {
    fn from(value: u32) -> Self {
        match value {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            15 => GgmlType::Q8K,
            16 => GgmlType::IQ2XXS,
            17 => GgmlType::IQ2XS,
            18 => GgmlType::IQ3XXS,
            19 => GgmlType::IQ1S,
            20 => GgmlType::IQ4NL,
            21 => GgmlType::IQ3S,
            22 => GgmlType::IQ2S,
            23 => GgmlType::IQ4XS,
            24 => GgmlType::I8,
            25 => GgmlType::I16,
            26 => GgmlType::I32,
            27 => GgmlType::I64,
            28 => GgmlType::F64,
            29 => GgmlType::IQ1M,
            30 => GgmlType::BF16,
            other => GgmlType::Unknown(other),
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgmlType::F32 => write!(f, "F32"),
            GgmlType::F16 => write!(f, "F16"),
            GgmlType::Q4_0 => write!(f, "Q4_0"),
            GgmlType::Q4_1 => write!(f, "Q4_1"),
            GgmlType::Q5_0 => write!(f, "Q5_0"),
            GgmlType::Q5_1 => write!(f, "Q5_1"),
            GgmlType::Q8_0 => write!(f, "Q8_0"),
            GgmlType::Q8_1 => write!(f, "Q8_1"),
            GgmlType::Q2K => write!(f, "Q2_K"),
            GgmlType::Q3K => write!(f, "Q3_K"),
            GgmlType::Q4K => write!(f, "Q4_K"),
            GgmlType::Q5K => write!(f, "Q5_K"),
            GgmlType::Q6K => write!(f, "Q6_K"),
            GgmlType::Q8K => write!(f, "Q8_K"),
            GgmlType::IQ2XXS => write!(f, "IQ2_XXS"),
            GgmlType::IQ2XS => write!(f, "IQ2_XS"),
            GgmlType::IQ3XXS => write!(f, "IQ3_XXS"),
            GgmlType::IQ1S => write!(f, "IQ1_S"),
            GgmlType::IQ4NL => write!(f, "IQ4_NL"),
            GgmlType::IQ3S => write!(f, "IQ3_S"),
            GgmlType::IQ2S => write!(f, "IQ2_S"),
            GgmlType::IQ4XS => write!(f, "IQ4_XS"),
            GgmlType::I8 => write!(f, "I8"),
            GgmlType::I16 => write!(f, "I16"),
            GgmlType::I32 => write!(f, "I32"),
            GgmlType::I64 => write!(f, "I64"),
            GgmlType::F64 => write!(f, "F64"),
            GgmlType::IQ1M => write!(f, "IQ1_M"),
            GgmlType::BF16 => write!(f, "BF16"),
            GgmlType::Unknown(id) => write!(f, "Unknown({id})"),
        }
    }
}

// ---------------------------------------------------------------------------
// GgufTensorInfo
// ---------------------------------------------------------------------------

/// Metadata about a single tensor (not the tensor data itself).
/// The actual weights live later in the file at `offset` from the data section start.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub tensor_type: GgmlType,
    pub offset: u64,
}

// ---------------------------------------------------------------------------
// GgufFile — the top-level parsed result
// ---------------------------------------------------------------------------

/// A fully parsed GGUF file (header + metadata + tensor info).
///
/// Does NOT load tensor data — only the metadata headers.
/// For a 7B model this means reading ~100KB of header, not 7GB of weights.
#[derive(Debug)]
pub struct GgufFile {
    pub header: GgufHeader,
    pub metadata: Vec<GgufMetadataKv>,
    pub tensor_info: Vec<GgufTensorInfo>,
}

impl GgufFile {
    /// Look up a metadata value by key.
    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata
            .iter()
            .find(|kv| kv.key == key)
            .map(|kv| &kv.value)
    }

    /// The model architecture (e.g., "llama", "mistral", "phi", "qwen2").
    pub fn architecture(&self) -> Option<&str> {
        self.get_metadata("general.architecture")?.as_str()
    }

    /// The model name as stored in the file.
    pub fn name(&self) -> Option<&str> {
        self.get_metadata("general.name")?.as_str()
    }

    /// The GGUF file type ID (encodes the quantization used).
    pub fn file_type(&self) -> Option<u32> {
        self.get_metadata("general.file_type")?.as_u32()
    }

    /// Human-readable quantization name (e.g., "Q4_K_M", "Q5_K_M").
    pub fn quantization_name(&self) -> Option<&'static str> {
        Some(file_type_name(self.file_type()?))
    }

    /// The model's context length (max tokens).
    /// Reads from the architecture-specific key, e.g., `llama.context_length`.
    pub fn context_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.context_length");
        self.get_metadata(&key)?.as_u64()
    }

    /// The embedding dimension size.
    pub fn embedding_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.embedding_length");
        self.get_metadata(&key)?.as_u64()
    }

    /// Number of attention heads.
    pub fn head_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count");
        self.get_metadata(&key)?.as_u64()
    }

    /// Number of transformer layers/blocks.
    pub fn block_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.block_count");
        self.get_metadata(&key)?.as_u64()
    }
}

// ---------------------------------------------------------------------------
// file_type → quantization name mapping
// ---------------------------------------------------------------------------

/// Maps the `general.file_type` uint32 to a human-readable quantization name.
/// These IDs are defined in ggml and correspond to the "mostly" quantization type.
pub fn file_type_name(file_type: u32) -> &'static str {
    match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "IQ3_XXS",
        22 => "IQ1_S",
        23 => "IQ4_NL",
        24 => "IQ3_S",
        25 => "IQ2_S",
        26 => "IQ4_XS",
        27 => "IQ3_M",
        28 => "IQ1_M",
        29 => "BF16",
        30 => "Q4_0_4_4",
        31 => "Q4_0_4_8",
        32 => "Q4_0_8_8",
        _ => "Unknown",
    }
}
