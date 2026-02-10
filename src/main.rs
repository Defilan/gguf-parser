use std::fs::File;
use std::io::BufReader;
use std::process;

use clap::Parser;

use gguf_parser::GgufFile;

#[derive(Parser)]
#[command(name = "gguf-inspect")]
#[command(about = "Inspect GGUF model files — validate, extract metadata, and report details")]
#[command(version)]
struct Cli {
    /// Path to the GGUF file to inspect
    file: String,

    /// Show all metadata key-value pairs
    #[arg(long)]
    metadata: bool,

    /// Show all tensor names and shapes
    #[arg(long)]
    tensors: bool,
}

fn main() {
    let cli = Cli::parse();

    let file = match File::open(&cli.file) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Error: cannot open '{}': {e}", cli.file);
            process::exit(1);
        }
    };

    let mut reader = BufReader::new(file);

    let gguf = match GgufFile::parse(&mut reader) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Error: failed to parse '{}': {e}", cli.file);
            eprintln!("Hint:  {}", e.hint());
            process::exit(1);
        }
    };

    // -- Summary --
    println!("Format:         GGUF v{}", gguf.header.version);

    if let Some(name) = gguf.name() {
        println!("Name:           {name}");
    }
    if let Some(arch) = gguf.architecture() {
        println!("Architecture:   {arch}");
    }
    if let Some(quant) = gguf.quantization_name() {
        println!("Quantization:   {quant}");
    }
    if let Some(ctx) = gguf.context_length() {
        println!("Context Length:  {ctx}");
    }
    if let Some(embd) = gguf.embedding_length() {
        println!("Embedding Dim:  {embd}");
    }
    if let Some(blocks) = gguf.block_count() {
        println!("Layers:         {blocks}");
    }
    if let Some(heads) = gguf.head_count() {
        println!("Attn Heads:     {heads}");
    }

    println!("Tensors:        {}", gguf.header.tensor_count);
    println!("Metadata Keys:  {}", gguf.header.metadata_kv_count);

    // -- Optional: all metadata --
    if cli.metadata {
        println!("\n--- Metadata ---");
        for kv in &gguf.metadata {
            println!("  {}: {}", kv.key, kv.value);
        }
    }

    // -- Optional: all tensors --
    if cli.tensors {
        println!("\n--- Tensors ---");
        for t in &gguf.tensor_info {
            let dims: Vec<String> = t.dimensions.iter().map(|d| d.to_string()).collect();
            println!("  {} [{}] ({})", t.name, dims.join(" x "), t.tensor_type);
        }
    }
}
