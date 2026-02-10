use thiserror::Error;

/// All errors that can occur when parsing a GGUF file.
///
/// Coming from Go: this is like defining a set of sentinel errors,
/// but each variant can carry data (the invalid value, the underlying IO error, etc.).
/// The `#[from]` attribute auto-generates `From` impls so the `?` operator
/// converts these automatically — no more `if err != nil { return fmt.Errorf(...) }`.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("invalid magic number: expected 0x46554747 (GGUF), got 0x{0:08X}")]
    InvalidMagic(u32),

    #[error("unsupported GGUF version: {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),

    #[error("unknown metadata value type: {0}")]
    UnknownValueType(u32),

    #[error("invalid UTF-8 in metadata string")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience alias — like defining `type Result[T] = (T, error)` if Go had generics.
/// Every function in this crate returns `Result<T>` which is `std::result::Result<T, GgufError>`.
pub type Result<T> = std::result::Result<T, GgufError>;

/// Human-readable error category for the CLI.
impl GgufError {
    pub fn hint(&self) -> &'static str {
        match self {
            GgufError::InvalidMagic(_) => "This file is not a valid GGUF file.",
            GgufError::UnsupportedVersion(_) => "This GGUF version is not supported. Try updating gguf-parser.",
            GgufError::UnknownValueType(_) => "The file contains a metadata type this parser doesn't recognize.",
            GgufError::InvalidUtf8(_) => "A metadata string contains invalid UTF-8.",
            GgufError::Io(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                "The file appears truncated — download may be incomplete."
            }
            GgufError::Io(_) => "Failed to read the file.",
        }
    }
}
