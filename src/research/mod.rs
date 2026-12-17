//! Phase G1: Academic & Formal Proof Corpus Extraction (`ResearchDocIR`, Lean 4 taint
//! propagation, and multi-shard `.bres` + `.bsrc` + `.bpack` persistence).
//!
//! Built directly on top of the zero-dependency Babelea v0.4.0 core, reusing
//! [`crate::serve::bproof::{Hasher256, hash256, hex_encode_32}`] for all SHA-256 commitments.

pub mod ir;
pub mod lean;
pub mod storage;

pub use ir::{
     expand_safe_preamble_macros, validate_tex_import_path, DependencyEdge, DependencyKind,
    Occurrence, OccurrenceRole, ResearchDocIR, MACRO_UNEXPANDED, OCR_AMBIGUOUS, PROOF_LOCAL,
    STRUCTURE_VERSION, TRUNCATED_SPAN, UNPROVED_HOLE, UNRESOLVED_REF, UNTRUSTED_AXIOM,
};
pub use lean::{analyze_lean_project, parse_lean_file, LEAN_EXTRACTOR_ID};
pub use storage::{
    ingest, ingest_with_config, MultiShardResearchStore, ResearchIndex, ResearchSearchHit,
    ResearchShard, ShardConfig, BRES_MAGIC,
};

use crate::serve::bproof::Hasher256;
use std::ffi::OsStr;

/// Parse a decimal or `0x`/`0X` hexadecimal 64-bit occurrence ID without signs or separators.
pub fn parse_occ_id(id: &str) -> Option<u64> {
    let (digits, radix) = id
        .strip_prefix("0x")
        .or_else(|| id.strip_prefix("0X"))
        .map_or((id, 10), |hex| (hex, 16));
    if !digits.starts_with(|c: char| c.is_digit(radix)) {
        return None;
    }
    u64::from_str_radix(digits, radix).ok()
}

/// Domain-separated length-prefixed SHA-256 digest over variable-width byte slices.
pub fn digest_fields(fields: &[&[u8]]) -> [u8; 32] {
    let mut h = Hasher256::new();
    for field in fields {
        h.update(&(field.len() as u64).to_le_bytes());
        h.update(field);
    }
    h.finalize()
}

/// Deterministic 64-bit occurrence / structural ID (lower 64 bits little-endian of [`digest_fields`]).
pub fn short_hash(fields: &[&[u8]]) -> u64 {
    let d = digest_fields(fields);
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

/// Filter out hidden dotfiles and build/vendor artifact directories during directory discovery.
pub fn skip_repository_entry(name: &OsStr, is_dir: bool) -> bool {
    let Some(s) = name.to_str() else {
        return true;
    };
    if s.is_empty() || s.starts_with('.') {
        return true;
    }
    is_dir
        && matches!(
            s,
            "target"
                | "node_modules"
                | "__pycache__"
                | "venv"
                | "build"
                | "dist"
                | "vendor"
                | "lake-packages"
        )
}
