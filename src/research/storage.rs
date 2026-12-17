//! `.bres` v1 research sidecar persistence and multi-shard academic corpus store (Issue #5).
//!
//! Capabilities:
//! - Persists extracted text (`.bsrc`), zero-copy `mmap` token/posting index (`.bpack` v2 with
//!   `FactId == occ_id` 1-to-1 dense ID alignment), and structural occurrence/dependency graph
//!   (`.bres`, `BRES\x01\x00\x00\x00` magic + trailing 32-byte SHA-256 via [`Hasher256`]).
//! - Fails closed on 1-byte tampering or truncation in `.bres`, `.bsrc`, `.bpack`, `.btomb`, or
//!   `.bmanifest`.
//! - Replaces `am0921`'s fixed 4,096-doc / 64 MiB single-pack ceiling with configurable
//!   [`ShardConfig`] + [`MultiShardResearchStore`], partitioning large corpora across multiple
//!   `.bpack` + `.bsrc` + `.bres` shards (registered in a `BmanifestV3` `.bmanifest` when `K > 1`
//!   so [`OverlayEngine`] opens the entire shard set natively) and resolving cross-shard
//!   dependencies, prerequisite closures, `proof_eligible`, and unified WAND search seamlessly.
//! - Reflects on-disk `.btomb` and live in-memory [`OverlayEngine`] tombstones in real time.

use super::ir::{
    check_limit, project_docs, DependencyEdge, DependencyKind, Occurrence, OccurrenceRole,
    ResearchDocIR, STRUCTURE_VERSION,
};
use super::{digest_fields, skip_repository_entry};
use crate::bpack::{
    compile_to_bytes_with_source, search_multi_shard_block_max_wand, write_bpack_bytes_atomic,
    Bpack, BsrcStore, BuildOptions, Tombstone,
};
use crate::fact::{word_hashes, Fact, FactKind, SourceRef};
use crate::index::Index;
use crate::ingest::biba_manifest::{BmanifestV3, BmanifestV3Entry, TrustTier};
use crate::overlay::{is_safe_manifest_filename, manifest_path_for, OverlayEngine};
use crate::serve::bproof::{hash256, Hasher256};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Magic 8-byte header at offset `0..8` of every `.bres` v1 sidecar file.
pub const BRES_MAGIC: [u8; 8] = *b"BRES\x01\x00\x00\x00";

/// Configurable sharding and corpus capacity policy replacing the legacy 4,096-doc / 64 MiB
/// single-pack hard ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardConfig {
    /// Maximum documents packed into a single `.bpack` + `.bres` shard before rolling over.
    pub max_docs_per_shard: usize,
    /// Maximum extracted UTF-8 bytes stored in a single `.bsrc` shard before rolling over.
    pub max_extracted_bytes_per_shard: usize,
    /// Maximum occurrences (`Fact`s) stored in a single `.bpack` + `.bres` shard before rolling over.
    pub max_occurrences_per_shard: usize,
    /// Optional corpus-wide cap on raw input bytes (`None` = unlimited across shards).
    pub max_total_input_bytes: Option<u64>,
    /// Optional corpus-wide cap on total documents (`None` = unlimited across shards).
    pub max_total_docs: Option<usize>,
}

impl Default for ShardConfig {
    fn default() -> Self {
        Self {
            max_docs_per_shard: 4_096,
            max_extracted_bytes_per_shard: 64 * 1024 * 1024,
            max_occurrences_per_shard: 250_000,
            max_total_input_bytes: None,
            max_total_docs: None,
        }
    }
}

impl ShardConfig {
    fn normalized(self) -> Self {
        Self {
            max_docs_per_shard: self.max_docs_per_shard.max(1),
            max_extracted_bytes_per_shard: self.max_extracted_bytes_per_shard.max(1),
            max_occurrences_per_shard: self.max_occurrences_per_shard.max(1),
            max_total_input_bytes: self.max_total_input_bytes,
            max_total_docs: self.max_total_docs,
        }
    }
}

/// One ranked occurrence hit returned by [`MultiShardResearchStore::search`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResearchSearchHit {
    pub occ_id: u64,
    pub shard_idx: usize,
    pub dense_id: u32,
    pub score: f64,
    pub doc_id: String,
    pub role: OccurrenceRole,
    pub uncertainty_flags: u16,
    pub proof_eligible: bool,
}

/// Type alias preserving compatibility with single-shard callers expecting `ResearchIndex`.
pub type ResearchIndex = ResearchShard;

/// One self-verifying `.bpack` + `.bsrc` + `.bres` research shard.
pub struct ResearchShard {
    pub docs: Vec<ResearchDocIR>,
    pub shard_digest: [u8; 32],
    pub bpack: Option<Bpack>,
    pub bsrc: Option<BsrcStore>,
    pub tombstone: Option<Tombstone>,
    pub bpack_path: Option<PathBuf>,
    dense: Vec<u64>,
    /// `occ_id -> (doc_idx, occ_idx, dense_idx)`
    locations: HashMap<u64, (usize, usize, u32)>,
    deps: HashMap<u64, Vec<DependencyEdge>>,
    reverse: HashMap<u64, Vec<u64>>,
}

impl std::fmt::Debug for ResearchShard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResearchShard")
            .field("docs", &self.docs.len())
            .field("occurrences", &self.dense.len())
            .field("shard_digest", &self.shard_digest)
            .field("has_bpack", &self.bpack.is_some())
            .field("bpack_path", &self.bpack_path)
            .finish()
    }
}

impl ResearchShard {
    /// Build and validate a single standalone [`ResearchShard`], requiring all dependency edges
    /// to resolve within `docs`.
    pub fn build(docs: Vec<ResearchDocIR>) -> Result<Self, String> {
        Self::build_internal(docs, false)
    }

    /// Build a shard belonging to a partitioned [`MultiShardResearchStore`], where cross-shard
    /// `edge.to_occ` targets are verified globally across the store.
    pub(crate) fn build_partition_member(docs: Vec<ResearchDocIR>) -> Result<Self, String> {
        Self::build_internal(docs, true)
    }

    fn build_internal(
        mut docs: Vec<ResearchDocIR>,
        allow_cross_shard_targets: bool,
    ) -> Result<Self, String> {
        docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let mut shard = Self {
            docs,
            shard_digest: [0u8; 32],
            bpack: None,
            bsrc: None,
            tombstone: None,
            bpack_path: None,
            dense: Vec::new(),
            locations: HashMap::new(),
            deps: HashMap::new(),
            reverse: HashMap::new(),
        };

        for (doc_idx, d) in shard.docs.iter().enumerate() {
            if d.doc_id.is_empty()
                || (doc_idx > 0 && shard.docs[doc_idx - 1].doc_id >= d.doc_id)
                || d.structure_version != STRUCTURE_VERSION
                || d.extracted_sha256 != hash256(d.extracted.as_bytes())
            {
                return Err(format!(
                    "invalid, unsorted, or corrupted research document `{}`",
                    d.doc_id
                ));
            }
            for (occ_idx, o) in d.occurrences.iter().enumerate() {
                let (a, b) = o.byte_span;
                if a >= b
                    || d.extracted.get(a as usize..b as usize).is_none()
                    || o.identity(d) != Some(o.occ_id)
                    || shard
                        .locations
                        .insert(o.occ_id, (doc_idx, occ_idx, 0))
                        .is_some()
                {
                    return Err(format!(
                        "invalid research occurrence span or 64-bit occ_id collision in `{}`",
                        d.doc_id
                    ));
                }
            }
        }

        for d in &shard.docs {
            for &edge in &d.edges {
                if !shard.locations.contains_key(&edge.from_occ) {
                    return Err("research edge `from_occ` missing from owning shard".into());
                }
                if !allow_cross_shard_targets && !shard.locations.contains_key(&edge.to_occ) {
                    return Err("dangling research edge `to_occ` in standalone shard".into());
                }
                shard.deps.entry(edge.from_occ).or_default().push(edge);
                if shard.locations.contains_key(&edge.to_occ) {
                    shard
                        .reverse
                        .entry(edge.to_occ)
                        .or_default()
                        .push(edge.from_occ);
                }
            }
        }

        shard.dense.extend(shard.locations.keys().copied());
        shard.dense.sort_unstable();
        if u32::try_from(shard.dense.len()).is_err() {
            return Err("too many occurrences in single research shard".into());
        }
        for (dense_idx, &occ_id) in shard.dense.iter().enumerate() {
            shard.locations.get_mut(&occ_id).unwrap().2 = dense_idx as u32;
        }

        let mut h = Hasher256::new();
        h.update(&BRES_MAGIC);
        for d in &shard.docs {
            h.update(&digest_fields(&[
                d.doc_id.as_bytes(),
                &d.source_sha256,
                &d.extracted_sha256,
                &d.structure_version.to_le_bytes(),
                d.extractor_id.as_bytes(),
            ]));
            h.update(&(d.occurrences.len() as u64).to_le_bytes());
            for o in &d.occurrences {
                h.update(&o.occ_id.to_le_bytes());
                h.update(&o.uncertainty_flags.to_le_bytes());
            }
            h.update(&(d.edges.len() as u64).to_le_bytes());
            for e in &d.edges {
                h.update(&e.from_occ.to_le_bytes());
                h.update(&e.to_occ.to_le_bytes());
                h.update(&[e.kind as u8]);
            }
        }
        shard.shard_digest = h.finalize();
        Ok(shard)
    }

    /// Sorted dense `occ_id` list (`dense_ids()[dense_id as usize] == FactMetaV2::fact_id_hash`).
    pub fn dense_ids(&self) -> &[u64] {
        &self.dense
    }

    /// Lookup `(&ResearchDocIR, &Occurrence)` by `occ_id` in $O(1)$.
    pub fn lookup(&self, occ_id: u64) -> Option<(&ResearchDocIR, &Occurrence)> {
        let &(doc_idx, occ_idx, _) = self.locations.get(&occ_id)?;
        Some((&self.docs[doc_idx], &self.docs[doc_idx].occurrences[occ_idx]))
    }

    /// Lookup the dense `.bpack` fact index (`0..num_facts`) for `occ_id`.
    pub fn dense_id_of(&self, occ_id: u64) -> Option<u32> {
        self.locations.get(&occ_id).map(|&(_, _, d)| d)
    }

    /// Direct outgoing structural dependency edges from `occ_id`.
    pub fn dependencies(&self, occ_id: u64) -> &[DependencyEdge] {
        self.deps.get(&occ_id).map(Vec::as_slice).unwrap_or_default()
    }

    /// Direct incoming dependent `occ_id`s within this shard.
    pub fn dependents(&self, occ_id: u64) -> &[u64] {
        self.reverse
            .get(&occ_id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Check whether `occ_id` is absent or tombstoned in this shard's `.btomb` / optional [`OverlayEngine`].
    pub fn is_dead(&self, occ_id: u64, overlay: Option<&OverlayEngine>) -> bool {
        let Some(&(_, _, dense_id)) = self.locations.get(&occ_id) else {
            return true;
        };
        if self
            .tombstone
            .as_ref()
            .is_some_and(|t| t.is_dead(dense_id))
        {
            return true;
        }
        overlay.is_some_and(|eng| is_tombstoned_in_overlay(eng, occ_id))
    }

    /// Mark `occ_id` dead in this shard's tombstone bitmap (and persist `.btomb` if backed by disk).
    pub fn tombstone_occurrence(&mut self, occ_id: u64) -> Result<bool, String> {
        let Some(&(_, _, dense_id)) = self.locations.get(&occ_id) else {
            return Ok(false);
        };
        let nfacts = self.dense.len() as u32;
        let tomb = self
            .tombstone
            .get_or_insert_with(|| Tombstone::new(nfacts));
        if tomb.is_dead(dense_id) {
            return Ok(false);
        }
        tomb.mark_dead(dense_id);
        if let Some(bp_path) = &self.bpack_path {
            tomb.save_to_path(&bp_path.with_extension("btomb"))
                .map_err(|e| e.to_string())?;
        }
        Ok(true)
    }

    /// Reload on-disk `.btomb` sidecar if present, failing closed on corruption or count mismatch.
    pub fn reload_tombstone(&mut self) -> Result<(), String> {
        let Some(bp_path) = &self.bpack_path else {
            return Ok(());
        };
        self.tombstone = load_verified_tombstone(bp_path, self.dense.len() as u32)?;
        Ok(())
    }

    /// Intra-shard `proof_eligible` check honoring live `.btomb` and [`OverlayEngine`] tombstones.
    pub fn proof_eligible(&self, occ_id: u64, overlay: Option<&OverlayEngine>) -> bool {
        let Some((_, root_occ)) = self.lookup(occ_id) else {
            return false;
        };
        if !root_occ.proof_eligible() || self.is_dead(occ_id, overlay) {
            return false;
        }
        let mut visited = BTreeSet::from([occ_id]);
        let mut stack = vec![occ_id];
        while let Some(cur) = stack.pop() {
            for edge in self.dependencies(cur) {
                if edge.kind.is_prerequisite() {
                    let Some((_, target)) = self.lookup(edge.to_occ) else {
                        return false;
                    };
                    if !target.proof_eligible() || self.is_dead(edge.to_occ, overlay) {
                        return false;
                    }
                    if visited.insert(edge.to_occ) {
                        stack.push(edge.to_occ);
                    }
                }
            }
        }
        true
    }

    /// Persist this shard atomically as `<stem>.bsrc`, `<stem>.bpack`, and `<stem>.bres`
    /// (`BRES\x01\x00\x00\x00` + trailing SHA-256 checksum).
    pub fn save<T: Tokenizer>(
        &self,
        bpack_path: &Path,
        pack_name: &str,
        tok: &T,
    ) -> Result<(), String> {
        self.save_internal(bpack_path, pack_name, tok, true)
    }

    fn save_internal<T: Tokenizer>(
        &self,
        bpack_path: &Path,
        pack_name: &str,
        tok: &T,
        forbid_manifest: bool,
    ) -> Result<(), String> {
        if bpack_path.extension().and_then(|e| e.to_str()) != Some("bpack") {
            return Err("expected output path with `.bpack` extension".into());
        }

        let mut source = String::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for (doc_idx, d) in self.docs.iter().enumerate() {
            if doc_idx > 0 {
                source.push_str("\n\n");
            }
            let base = source.len();
            source.push_str(&d.extracted);
            for o in &d.occurrences {
                let raw = d.raw(o);
                let block = tok.encode_fact(raw);
                if block.len() > u16::MAX as usize || raw.len() > 0xff_ffff {
                    return Err(format!(
                        "occurrence in `{}` exceeds .bpack v2 span (16 MiB) or token (65535) limit",
                        d.doc_id
                    ));
                }
                let mut surface_tokens = block.tokens.clone();
                let mut folded_tokens = Vec::new();
                for t in crate::retrieve::folded_word_tokens(tok, raw) {
                    if !surface_tokens.contains(&t) {
                        surface_tokens.push(t);
                        folded_tokens.push(t);
                    }
                }
                for word in raw.split(|c: char| !c.is_alphanumeric()) {
                    if !word.is_empty() && word.is_ascii() {
                        for t in tok.encode_text(&format!(" {word}")) {
                            if !surface_tokens.contains(&t) {
                                surface_tokens.push(t);
                            }
                        }
                    }
                }
                let fact = Fact {
                    id: o.occ_id,
                    surface_tokens,
                    block,
                    kind: FactKind::Assertion,
                    source: SourceRef {
                        pack: pack_name.to_string(),
                        span: (
                            base + o.byte_span.0 as usize,
                            base + o.byte_span.1 as usize,
                        ),
                        title: Some(d.doc_id.clone()),
                    },
                    entities: Vec::new(),
                    valid_from: None,
                    valid_to: None,
                    validity_explicit: false,
                    recorded_at: 0,
                    supersedes: None,
                    superseded_by: None,
                    subject: None,
                    predicate: None,
                    folded_tokens,
                    predicate_token_seqs: Vec::new(),
                    predicate_ids: Vec::new(),
                    relation: None,
                    derived_from: Vec::new(),
                    word_hashes: word_hashes(raw),
                    derivation_depth: 0,
                };
                index.add(&fact);
                store.insert(fact);
            }
        }

        let bpack_bytes =
            compile_to_bytes_with_source(&store, &index, tok, &BuildOptions::default(), &source);

        let mut buf = Vec::with_capacity(256 + self.dense.len() * 48);
        buf.extend_from_slice(&BRES_MAGIC);
        buf.extend_from_slice(&hash256(&bpack_bytes));
        buf.extend_from_slice(&hash256(source.as_bytes()));
        put_len(&mut buf, self.docs.len())?;
        for d in &self.docs {
            put_str(&mut buf, &d.doc_id)?;
            buf.extend_from_slice(&d.source_sha256);
            buf.extend_from_slice(&d.extracted_sha256);
            put_str(&mut buf, &d.extractor_id)?;
            buf.extend_from_slice(&d.structure_version.to_le_bytes());
            put_len(&mut buf, d.extracted.len())?;
            put_len(&mut buf, d.occurrences.len())?;
            for o in &d.occurrences {
                buf.extend_from_slice(&o.occ_id.to_le_bytes());
                buf.extend_from_slice(&o.byte_span.0.to_le_bytes());
                buf.extend_from_slice(&o.byte_span.1.to_le_bytes());
                buf.push(o.role as u8);
                buf.extend_from_slice(&o.uncertainty_flags.to_le_bytes());
                put_len(&mut buf, o.scope_path.len())?;
                for seg in &o.scope_path {
                    put_str(&mut buf, seg)?;
                }
            }
            put_len(&mut buf, d.edges.len())?;
            for edge in &d.edges {
                buf.extend_from_slice(&edge.from_occ.to_le_bytes());
                buf.extend_from_slice(&edge.to_occ.to_le_bytes());
                buf.push(edge.kind as u8);
            }
        }
        let mut trailer_hasher = Hasher256::new();
        trailer_hasher.update(&buf);
        buf.extend_from_slice(&trailer_hasher.finalize());

        if bpack_path.with_extension("bwal").exists() {
            return Err("cannot overwrite active .bwal overlay with research shard".into());
        }
        if forbid_manifest && bpack_path.with_extension("bmanifest").exists() {
            return Err(
                "cannot overwrite multi-shard .bmanifest with single-shard save (use MultiShardResearchStore)"
                    .into(),
            );
        }

        let tomb_path = bpack_path.with_extension("btomb");
        let remove_tomb = match tomb_path.symlink_metadata() {
            Ok(meta) if meta.is_file() => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            _ => return Err("invalid .btomb path metadata".into()),
        };

        BsrcStore::write(&bpack_path.with_extension("bsrc"), &source)
            .map_err(|e| e.to_string())?;
        write_bpack_bytes_atomic(bpack_path, &bpack_bytes).map_err(|e| e.to_string())?;
        if remove_tomb {
            fs::remove_file(&tomb_path).map_err(|e| e.to_string())?;
        }
        write_bpack_bytes_atomic(&bpack_path.with_extension("bres"), &buf)
            .map_err(|e| e.to_string())
    }

    /// Open and fail-closed verify a standalone `.bpack` + `.bsrc` + `.bres` shard.
    pub fn open(bpack_path: &Path) -> Result<Self, String> {
        Self::open_internal(bpack_path, false)
    }

    pub(crate) fn open_partition_member(bpack_path: &Path) -> Result<Self, String> {
        Self::open_internal(bpack_path, true)
    }

    fn open_internal(bpack_path: &Path, allow_cross_shard_targets: bool) -> Result<Self, String> {
        let bres_path = bpack_path.with_extension("bres");
        let bytes = fs::read(&bres_path)
            .map_err(|e| format!("failed to read `{}`: {e}", bres_path.display()))?;
        let split_at = bytes
            .len()
            .checked_sub(32)
            .ok_or_else(|| format!("truncated .bres file `{}`", bres_path.display()))?;
        let (body, trailer) = bytes.split_at(split_at);

        let mut hasher = Hasher256::new();
        hasher.update(body);
        if hasher.finalize().as_slice() != trailer {
            return Err(format!(
                "research sidecar (.bres) SHA-256 checksum mismatch in `{}`",
                bres_path.display()
            ));
        }

        let mut r = BresReader(body);
        if r.array::<8>()? != BRES_MAGIC {
            return Err(format!(
                "unsupported or invalid .bres magic in `{}`",
                bres_path.display()
            ));
        }
        let expected_bpack_sha256 = r.array::<32>()?;
        let expected_bsrc_sha256 = r.array::<32>()?;

        let pack = Bpack::open(bpack_path)
            .map_err(|e| format!("failed to open `{}`: {e}", bpack_path.display()))?;
        pack.verify_integrity()
            .map_err(|e| format!("corrupted .bpack `{}`: {e}", bpack_path.display()))?;
        if hash256(pack.as_bytes()) != expected_bpack_sha256 {
            return Err(format!(
                "research .bpack SHA-256 digest mismatch against .bres in `{}`",
                bpack_path.display()
            ));
        }

        let bsrc_path = bpack_path.with_extension("bsrc");
        let bsrc = BsrcStore::open(&bsrc_path)
            .map_err(|e| format!("failed to open `{}`: {e}", bsrc_path.display()))?;
        let full_text = bsrc.as_str();
        if hash256(full_text.as_bytes()) != expected_bsrc_sha256 {
            return Err(format!(
                "research .bsrc SHA-256 digest mismatch against .bres in `{}`",
                bsrc_path.display()
            ));
        }

        let num_docs = r.len()?;
        let mut offset = 0usize;
        let mut docs = Vec::with_capacity(num_docs.min(4096));
        let mut expected_spans: HashMap<u64, (usize, usize)> = HashMap::new();

        for i in 0..num_docs {
            let doc_id = r.string()?;
            let source_sha256 = r.array::<32>()?;
            let extracted_sha256 = r.array::<32>()?;
            let extractor_id = r.string()?;
            let structure_version = u32::from_le_bytes(r.array::<4>()?);
            if i > 0 {
                if full_text.get(offset..offset + 2) != Some("\n\n") {
                    return Err("corrupted document separator in .bsrc".into());
                }
                offset += 2;
            }
            let doc_base = offset;
            let doc_len = r.len()?;
            let end = offset
                .checked_add(doc_len)
                .ok_or("document byte length overflow in .bres")?;
            let extracted = full_text
                .get(offset..end)
                .ok_or("document byte span out of bounds in .bsrc")?
                .to_owned();
            offset = end;

            let num_occs = r.len()?;
            let mut occurrences = Vec::with_capacity(num_occs.min(4096));
            for _ in 0..num_occs {
                let occ_id = r.id()?;
                let s0 = u32::from_le_bytes(r.array::<4>()?);
                let s1 = u32::from_le_bytes(r.array::<4>()?);
                let role = r.tag(&OccurrenceRole::ALL)?;
                let uncertainty_flags = u16::from_le_bytes(r.array::<2>()?);
                let depth = r.len()?;
                if depth > 256 {
                    return Err("excessive scope_path depth in .bres".into());
                }
                let mut scope_path = Vec::with_capacity(depth);
                for _ in 0..depth {
                    scope_path.push(r.string()?);
                }
                expected_spans.insert(
                    occ_id,
                    (doc_base + s0 as usize, doc_base + s1 as usize),
                );
                occurrences.push(Occurrence {
                    occ_id,
                    byte_span: (s0, s1),
                    role,
                    scope_path,
                    uncertainty_flags,
                });
            }

            let num_edges = r.len()?;
            let mut edges = Vec::with_capacity(num_edges.min(4096));
            for _ in 0..num_edges {
                edges.push(DependencyEdge {
                    from_occ: r.id()?,
                    to_occ: r.id()?,
                    kind: r.tag(&DependencyKind::ALL)?,
                });
            }

            docs.push(ResearchDocIR {
                doc_id,
                source_sha256,
                extracted_sha256,
                extractor_id,
                structure_version,
                extracted,
                occurrences,
                edges,
            });
        }

        if !r.0.is_empty() || offset != full_text.len() {
            return Err("unexpected trailing bytes in .bres or .bsrc".into());
        }
        if docs.windows(2).any(|w| w[0].doc_id >= w[1].doc_id) {
            return Err("unsorted research documents in .bres".into());
        }

        let mut shard = Self::build_internal(docs, allow_cross_shard_targets)?;
        if pack.num_facts() as usize != shard.dense.len() {
            return Err("research .bpack fact count does not match .bres occurrences".into());
        }
        for (dense_idx, &occ_id) in shard.dense.iter().enumerate() {
            let Some(meta) = pack.fact_meta_v2(dense_idx as u32) else {
                return Err("missing FactMetaV2 in research .bpack".into());
            };
            if meta.fact_id_hash != occ_id {
                return Err("research FactId <-> occ_id dense alignment mismatch".into());
            }
            if pack.fact_span(dense_idx as u32) != expected_spans.get(&occ_id).copied() {
                return Err("research .bpack verbatim byte span mismatch against .bres".into());
            }
        }

        shard.tombstone = load_verified_tombstone(bpack_path, pack.num_facts())?;
        shard.bpack = Some(pack);
        shard.bsrc = Some(bsrc);
        shard.bpack_path = Some(bpack_path.to_path_buf());
        Ok(shard)
    }
}

/// Multi-shard academic & formal proof store grouping $K \ge 1$ `.bpack` + `.bsrc` + `.bres`
/// shards without single-pack 4,096-doc or 64 MiB ceilings.
pub struct MultiShardResearchStore {
    pub shards: Vec<ResearchShard>,
    pub store_digest: [u8; 32],
    pub anchor_path: Option<PathBuf>,
    /// `occ_id -> (shard_idx, doc_idx, occ_idx, dense_id)`
    occ_locations: HashMap<u64, (usize, usize, usize, u32)>,
    deps: HashMap<u64, Vec<DependencyEdge>>,
    reverse_deps: HashMap<u64, Vec<u64>>,
}

impl std::fmt::Debug for MultiShardResearchStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiShardResearchStore")
            .field("num_shards", &self.shards.len())
            .field("total_occurrences", &self.occ_locations.len())
            .field("store_digest", &self.store_digest)
            .field("anchor_path", &self.anchor_path)
            .finish()
    }
}

impl MultiShardResearchStore {
    /// Partition `docs` deterministically into shards under `cfg` and validate all cross-shard
    /// dependency edges and global `occ_id` uniqueness in memory.
    pub fn partition_and_build(
        mut docs: Vec<ResearchDocIR>,
        cfg: &ShardConfig,
    ) -> Result<Self, String> {
        let cfg = cfg.normalized();
        if let Some(max_docs) = cfg.max_total_docs {
            if docs.len() > max_docs {
                return Err(format!(
                    "research corpus exceeds configured max_total_docs ({} > {})",
                    docs.len(),
                    max_docs
                ));
            }
        }
        docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        if docs.windows(2).any(|w| w[0].doc_id == w[1].doc_id) {
            return Err("duplicate doc_id in research corpus".into());
        }

        let mut buckets: Vec<Vec<ResearchDocIR>> = Vec::new();
        let mut cur_bucket: Vec<ResearchDocIR> = Vec::new();
        let mut cur_bytes = 0usize;
        let mut cur_occs = 0usize;

        for doc in docs {
            let doc_bytes = doc.extracted.len();
            let doc_occs = doc.occurrences.len();
            let sep_bytes = if cur_bucket.is_empty() { 0 } else { 2 };
            let exceeds = !cur_bucket.is_empty()
                && (cur_bucket.len() >= cfg.max_docs_per_shard
                    || cur_bytes.saturating_add(sep_bytes).saturating_add(doc_bytes)
                        > cfg.max_extracted_bytes_per_shard
                    || cur_occs.saturating_add(doc_occs) > cfg.max_occurrences_per_shard);
            if exceeds {
                buckets.push(std::mem::take(&mut cur_bucket));
                cur_bytes = 0;
                cur_occs = 0;
            }
            if !cur_bucket.is_empty() {
                cur_bytes += 2;
            }
            cur_bytes += doc_bytes;
            cur_occs += doc_occs;
            cur_bucket.push(doc);
        }
        if !cur_bucket.is_empty() || buckets.is_empty() {
            buckets.push(cur_bucket);
        }

        let mut shards = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            shards.push(ResearchShard::build_partition_member(bucket)?);
        }
        Self::assemble_from_shards(shards, None)
    }

    fn assemble_from_shards(
        shards: Vec<ResearchShard>,
        anchor_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        if shards.is_empty() {
            return Err("MultiShardResearchStore requires at least one shard".into());
        }
        let mut occ_locations: HashMap<u64, (usize, usize, usize, u32)> = HashMap::new();
        for (s_idx, sh) in shards.iter().enumerate() {
            for (d_idx, d) in sh.docs.iter().enumerate() {
                for (o_idx, o) in d.occurrences.iter().enumerate() {
                    let dense_id = sh
                        .dense_id_of(o.occ_id)
                        .ok_or("internal dense_id missing in shard")?;
                    if occ_locations
                        .insert(o.occ_id, (s_idx, d_idx, o_idx, dense_id))
                        .is_some()
                    {
                        return Err("duplicate 64-bit occ_id across research shards".into());
                    }
                }
            }
        }

        let mut deps: HashMap<u64, Vec<DependencyEdge>> = HashMap::new();
        let mut reverse_deps: HashMap<u64, Vec<u64>> = HashMap::new();
        for sh in &shards {
            for d in &sh.docs {
                for &edge in &d.edges {
                    if !occ_locations.contains_key(&edge.from_occ)
                        || !occ_locations.contains_key(&edge.to_occ)
                    {
                        return Err(format!(
                            "dangling cross-shard research edge ({} -> {}) in `{}`",
                            edge.from_occ, edge.to_occ, d.doc_id
                        ));
                    }
                    deps.entry(edge.from_occ).or_default().push(edge);
                    reverse_deps
                        .entry(edge.to_occ)
                        .or_default()
                        .push(edge.from_occ);
                }
            }
        }

        // Canonical store digest commits to ordered document records across all shards, so
        // logical corpus identity is invariant to shard partitioning boundaries!
        let mut all_docs: Vec<&ResearchDocIR> = shards.iter().flat_map(|s| &s.docs).collect();
        all_docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let mut h = Hasher256::new();
        h.update(&BRES_MAGIC);
        for d in all_docs {
            h.update(&digest_fields(&[
                d.doc_id.as_bytes(),
                &d.source_sha256,
                &d.extracted_sha256,
                &d.structure_version.to_le_bytes(),
                d.extractor_id.as_bytes(),
            ]));
            h.update(&(d.occurrences.len() as u64).to_le_bytes());
            for o in &d.occurrences {
                h.update(&o.occ_id.to_le_bytes());
                h.update(&o.uncertainty_flags.to_le_bytes());
            }
            h.update(&(d.edges.len() as u64).to_le_bytes());
            for e in &d.edges {
                h.update(&e.from_occ.to_le_bytes());
                h.update(&e.to_occ.to_le_bytes());
                h.update(&[e.kind as u8]);
            }
        }

        Ok(Self {
            shards,
            store_digest: h.finalize(),
            anchor_path,
            occ_locations,
            deps,
            reverse_deps,
        })
    }

    /// Partition `docs` under `cfg`, persist all `.bpack` + `.bsrc` + `.bres` shards (plus a
    /// `BmanifestV3` `.bmanifest` when `shards.len() > 1`), and re-open via `mmap` verification.
    pub fn build_and_save<T: Tokenizer>(
        docs: Vec<ResearchDocIR>,
        anchor_bpack_path: &Path,
        pack_name: &str,
        cfg: &ShardConfig,
        tok: &T,
    ) -> Result<Self, String> {
        if anchor_bpack_path.extension().and_then(|e| e.to_str()) != Some("bpack") {
            return Err("expected anchor output path ending in `.bpack`".into());
        }
        let built = Self::partition_and_build(docs, cfg)?;
        let mpath = manifest_path_for(anchor_bpack_path);

        if built.shards.len() == 1 {
            if mpath.exists() {
                fs::remove_file(&mpath).map_err(|e| e.to_string())?;
            }
            built.shards[0].save_internal(anchor_bpack_path, pack_name, tok, false)?;
            return Self::open(anchor_bpack_path);
        }

        let dir = anchor_parent_dir(anchor_bpack_path);
        let anchor_fname = anchor_bpack_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid anchor .bpack filename")?;
        if !is_safe_manifest_filename(anchor_fname) {
            return Err("unsafe anchor .bpack filename".into());
        }
        let stem = anchor_fname
            .strip_suffix(".bpack")
            .unwrap_or(anchor_fname);

        let mut entries = Vec::with_capacity(built.shards.len());
        for (idx, sh) in built.shards.iter().enumerate() {
            let shard_id = (idx + 1) as u64;
            let bpack_rel = if idx == 0 {
                anchor_fname.to_string()
            } else {
                format!("{stem}.s{shard_id:08x}.bpack")
            };
            let shard_path = dir.join(&bpack_rel);
            sh.save_internal(&shard_path, pack_name, tok, false)?;
            entries.push(BmanifestV3Entry {
                shard_id,
                level: 2,
                trust_tier: TrustTier::L2Verified,
                origin_domain_bloom: 0,
                bpack_rel,
                btomb_rel: String::new(),
            });
        }

        let manifest = BmanifestV3 {
            generation: 1,
            next_shard_id: (built.shards.len() + 1) as u64,
            entries,
            next_mem_shard_id: 1,
            mem_entries: Vec::new(),
        };
        manifest
            .save_atomic(&mpath)
            .map_err(|e| format!("failed to write `.bmanifest`: {e}"))?;

        Self::open(anchor_bpack_path)
    }

    /// Discover and ingest all supported academic/formal proof files from `input` (file or
    /// directory) into a single- or multi-shard `.bpack` + `.bsrc` + `.bres` store.
    pub fn ingest_path<T: Tokenizer>(
        input: &Path,
        anchor_bpack_path: &Path,
        pack_name: &str,
        cfg: &ShardConfig,
        tok: &T,
    ) -> Result<Self, String> {
        let docs = load_research_inputs_from_path(input, anchor_bpack_path, cfg)?;
        Self::build_and_save(docs, anchor_bpack_path, pack_name, cfg, tok)
    }

    /// Open a single- or multi-shard research store from `anchor_bpack_path`, verifying every
    /// `.bmanifest` CRC, `.bres` SHA-256 trailer, `.bpack` digest, `.bsrc` digest, and `FactId == occ_id` table.
    pub fn open(anchor_bpack_path: &Path) -> Result<Self, String> {
        let mpath = manifest_path_for(anchor_bpack_path);
        if mpath.exists() {
            let manifest = BmanifestV3::load_from_path(&mpath)
                .map_err(|e| format!("corrupted or invalid `.bmanifest`: {e}"))?;
            let dir = anchor_parent_dir(anchor_bpack_path);
            let mut shard_paths = Vec::with_capacity(manifest.entries.len());
            for entry in &manifest.entries {
                shard_paths.push(dir.join(&entry.bpack_rel));
            }
            let mut store = Self::open_shards(&shard_paths)?;
            store.anchor_path = Some(anchor_bpack_path.to_path_buf());
            return Ok(store);
        }

        let shard = ResearchShard::open_partition_member(anchor_bpack_path)?;
        Self::assemble_from_shards(vec![shard], Some(anchor_bpack_path.to_path_buf()))
    }

    /// Open an explicit slice of `.bpack` shard paths (each paired with `.bsrc` and `.bres`).
    pub fn open_shards(shard_bpack_paths: &[PathBuf]) -> Result<Self, String> {
        if shard_bpack_paths.is_empty() {
            return Err("open_shards requires at least one shard path".into());
        }
        let mut shards = Vec::with_capacity(shard_bpack_paths.len());
        for p in shard_bpack_paths {
            shards.push(ResearchShard::open_partition_member(p)?);
        }
        Self::assemble_from_shards(shards, shard_bpack_paths.first().cloned())
    }

    /// Number of loaded `.bpack` + `.bres` shards.
    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Total documents across all shards.
    pub fn total_docs(&self) -> usize {
        self.shards.iter().map(|s| s.docs.len()).sum()
    }

    /// Total occurrences across all shards.
    #[inline]
    pub fn total_occurrences(&self) -> usize {
        self.occ_locations.len()
    }

    /// All `occ_id`s across all shards in deterministic ascending order.
    pub fn all_occ_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.occ_locations.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Lookup `(shard_idx, &ResearchDocIR, &Occurrence)` by `occ_id` in $O(1)$.
    pub fn lookup(&self, occ_id: u64) -> Option<(usize, &ResearchDocIR, &Occurrence)> {
        let &(s_idx, d_idx, o_idx, _) = self.occ_locations.get(&occ_id)?;
        let d = &self.shards[s_idx].docs[d_idx];
        Some((s_idx, d, &d.occurrences[o_idx]))
    }

    /// Outgoing dependency edges from `occ_id` (including cross-shard edges).
    pub fn dependencies(&self, occ_id: u64) -> &[DependencyEdge] {
        self.deps.get(&occ_id).map(Vec::as_slice).unwrap_or_default()
    }

    /// Incoming dependent `occ_id`s pointing to `occ_id` across all shards.
    pub fn dependents(&self, occ_id: u64) -> &[u64] {
        self.reverse_deps
            .get(&occ_id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Compute the full transitive prerequisite closure (`occ_id` plus every cross-shard
    /// prerequisite reachable via `DependencyKind::is_prerequisite()`).
    pub fn prerequisite_closure(&self, occ_id: u64) -> Option<BTreeSet<u64>> {
        let (_, _, root_occ) = self.lookup(occ_id)?;
        if root_occ.is_local() {
            return None;
        }
        let mut visited = BTreeSet::from([occ_id]);
        let mut stack = vec![occ_id];
        while let Some(cur) = stack.pop() {
            for edge in self.dependencies(cur) {
                if edge.kind.is_prerequisite() && visited.insert(edge.to_occ) {
                    stack.push(edge.to_occ);
                }
            }
        }
        Some(visited)
    }

    /// Real-time tombstone check combining shard `.btomb` bitmaps and an optional live [`OverlayEngine`].
    pub fn is_dead(&self, occ_id: u64, overlay: Option<&OverlayEngine>) -> bool {
        let Some(&(s_idx, _, _, dense_id)) = self.occ_locations.get(&occ_id) else {
            return true;
        };
        if self.shards[s_idx]
            .tombstone
            .as_ref()
            .is_some_and(|t| t.is_dead(dense_id))
        {
            return true;
        }
        overlay.is_some_and(|eng| is_tombstoned_in_overlay(eng, occ_id))
    }

    /// Mark `occ_id` dead in its owning shard's `.btomb` bitmap (persisting `.btomb` to disk if backed).
    pub fn tombstone_occurrence(&mut self, occ_id: u64) -> Result<bool, String> {
        let Some(&(s_idx, _, _, _)) = self.occ_locations.get(&occ_id) else {
            return Ok(false);
        };
        self.shards[s_idx].tombstone_occurrence(occ_id)
    }

    /// Reload all shard `.btomb` files from disk, failing closed on corrupted `.btomb` payloads.
    pub fn reload_tombstones(&mut self) -> Result<(), String> {
        for sh in &mut self.shards {
            sh.reload_tombstone()?;
        }
        Ok(())
    }

    /// Evaluate cross-shard `proof_eligible` for `occ_id` in real time:
    /// returns `true` iff `occ_id` AND every occurrence in its transitive prerequisite closure
    /// across all shards is live (not tombstoned in `.btomb` or `overlay`), non-local, and free
    /// of uncertainty/taint flags (`uncertainty_flags == 0`).
    pub fn proof_eligible(&self, occ_id: u64, overlay: Option<&OverlayEngine>) -> bool {
        let Some(closure) = self.prerequisite_closure(occ_id) else {
            return false;
        };
        closure.into_iter().all(|node_id| {
            !self.is_dead(node_id, overlay)
                && self
                    .lookup(node_id)
                    .is_some_and(|(_, _, o)| o.proof_eligible())
        })
    }

    /// Execute deterministic Unified Global IDF + Block-Max WAND retrieval across all `.bpack`
    /// shards, filtering out `.btomb` and live [`OverlayEngine`] tombstones in real time.
    pub fn search<T: Tokenizer>(
        &self,
        query: &str,
        top_k: usize,
        tok: &T,
        overlay: Option<&OverlayEngine>,
    ) -> Vec<ResearchSearchHit> {
        if top_k == 0 || query.trim().is_empty() {
            return Vec::new();
        }
        let mut q_tokens = tok.encode_text(query);
        for t in tok.encode_text(&format!(" {}", query.trim())) {
            if !q_tokens.contains(&t) {
                q_tokens.push(t);
            }
        }
        for t in crate::retrieve::folded_word_tokens(tok, query) {
            if !q_tokens.contains(&t) {
                q_tokens.push(t);
            }
        }
        if q_tokens.is_empty() {
            return Vec::new();
        }

        // Materialize combined (shard `.btomb` | live `OverlayEngine`) tombstone bitmaps per shard.
        let mut merged_tombs: Vec<Option<Tombstone>> = Vec::with_capacity(self.shards.len());
        for sh in &self.shards {
            let Some(pack) = &sh.bpack else {
                return self.search_in_memory_fallback(&q_tokens, top_k, tok, overlay);
            };
            let nfacts = pack.num_facts();
            if overlay.is_none() {
                merged_tombs.push(sh.tombstone.clone());
                continue;
            }
            let eng = overlay.unwrap();
            let mut combined = sh
                .tombstone
                .clone()
                .unwrap_or_else(|| Tombstone::new(nfacts));
            let mut any_dead = combined.dead_count() > 0;
            for (dense_idx, &oid) in sh.dense.iter().enumerate() {
                if is_tombstoned_in_overlay(eng, oid) {
                    combined.mark_dead(dense_idx as u32);
                    any_dead = true;
                }
            }
            merged_tombs.push(any_dead.then_some(combined));
        }

        let shard_refs: Vec<(&Bpack, Option<&Tombstone>)> = self
            .shards
            .iter()
            .zip(merged_tombs.iter())
            .map(|(sh, t)| (sh.bpack.as_ref().unwrap(), t.as_ref()))
            .collect();

        let (wand_hits, _) =
            search_multi_shard_block_max_wand(&shard_refs, &q_tokens, None, top_k);

        wand_hits
            .into_iter()
            .filter_map(|h| {
                let (_, doc, occ) = self.lookup(h.fact_id)?;
                if self.is_dead(h.fact_id, overlay) {
                    return None;
                }
                Some(ResearchSearchHit {
                    occ_id: h.fact_id,
                    shard_idx: h.shard_idx,
                    dense_id: h.dense_id,
                    score: h.score,
                    doc_id: doc.doc_id.clone(),
                    role: occ.role,
                    uncertainty_flags: occ.uncertainty_flags,
                    proof_eligible: self.proof_eligible(h.fact_id, overlay),
                })
            })
            .collect()
    }

    fn search_in_memory_fallback<T: Tokenizer>(
        &self,
        q_tokens: &[u32],
        top_k: usize,
        tok: &T,
        overlay: Option<&OverlayEngine>,
    ) -> Vec<ResearchSearchHit> {
        let mut uniq = q_tokens.to_vec();
        uniq.sort_unstable();
        uniq.dedup();

        let mut live_docs: Vec<(u64, usize, u32, BTreeSet<u32>)> = Vec::new();
        let mut df_map: BTreeMap<u32, usize> = BTreeMap::new();
        for (&oid, &(s_idx, d_idx, o_idx, dense_id)) in &self.occ_locations {
            if self.is_dead(oid, overlay) {
                continue;
            }
            let d = &self.shards[s_idx].docs[d_idx];
            let raw = d.raw(&d.occurrences[o_idx]);
            let tset: BTreeSet<u32> = tok.encode_fact(raw).tokens.into_iter().collect();
            for &qt in &uniq {
                if tset.contains(&qt) {
                    *df_map.entry(qt).or_insert(0) += 1;
                }
            }
            live_docs.push((oid, s_idx, dense_id, tset));
        }

        let n_live = live_docs.len().max(1) as f64;
        let mut hits: Vec<ResearchSearchHit> = live_docs
            .into_iter()
            .filter_map(|(oid, s_idx, dense_id, tset)| {
                let mut matched = false;
                let mut score = 0.0f64;
                for &qt in &uniq {
                    if tset.contains(&qt) {
                        matched = true;
                        let df = df_map.get(&qt).copied().unwrap_or(1).max(1) as f64;
                        score += (n_live / df).log2();
                    }
                }
                if !matched {
                    return None;
                }
                let (_, doc, occ) = self.lookup(oid)?;
                Some(ResearchSearchHit {
                    occ_id: oid,
                    shard_idx: s_idx,
                    dense_id,
                    score,
                    doc_id: doc.doc_id.clone(),
                    role: occ.role,
                    uncertainty_flags: occ.uncertainty_flags,
                    proof_eligible: self.proof_eligible(oid, overlay),
                })
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.occ_id.cmp(&b.occ_id))
        });
        hits.truncate(top_k);
        hits
    }
}

/// Single-shard convenience ingest entry point (compatible with `ResearchShard::open`).
pub fn ingest<T: Tokenizer>(
    input: &Path,
    bpack_path: &Path,
    pack_name: &str,
    tok: &T,
) -> Result<ResearchShard, String> {
    let cfg = ShardConfig::default();
    let docs = load_research_inputs_from_path(input, bpack_path, &cfg)?;
    let shard = ResearchShard::build(docs)?;
    shard.save(bpack_path, pack_name, tok)?;
    ResearchShard::open(bpack_path)
}

/// Multi-shard ingest entry point parameterized by [`ShardConfig`].
pub fn ingest_with_config<T: Tokenizer>(
    input: &Path,
    anchor_bpack_path: &Path,
    pack_name: &str,
    cfg: &ShardConfig,
    tok: &T,
) -> Result<MultiShardResearchStore, String> {
    MultiShardResearchStore::ingest_path(input, anchor_bpack_path, pack_name, cfg, tok)
}

fn load_research_inputs_from_path(
    input: &Path,
    anchor_bpack_path: &Path,
    cfg: &ShardConfig,
) -> Result<Vec<ResearchDocIR>, String> {
    let mut paths = BTreeSet::new();
    let directory = input.is_dir();
    let root = if directory {
        enumerate_files(input, input, cfg.max_total_docs, &mut paths)?;
        input
    } else {
        paths.insert(input.to_path_buf());
        input.parent().unwrap_or_else(|| Path::new(""))
    };
    let canonical_root = directory
        .then(|| root.canonicalize())
        .transpose()
        .map_err(|e| e.to_string())?;

    let out_candidates = [
        anchor_bpack_path.to_path_buf(),
        anchor_bpack_path.with_extension("bsrc"),
        anchor_bpack_path.with_extension("bres"),
        anchor_bpack_path.with_extension("btomb"),
        manifest_path_for(anchor_bpack_path),
    ];

    let mut used_bytes = 0u64;
    let mut inputs = BTreeMap::new();
    for file in paths {
        let id = file
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .components()
            .map(|part| match part {
                Component::Normal(name) => name.to_str(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("invalid research document path")?
            .join("/");
        let src = file.canonicalize().map_err(|e| e.to_string())?;
        let meta = src.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file()
            || canonical_root
                .as_ref()
                .is_some_and(|r| !src.starts_with(r))
        {
            return Err(format!(
                "expected regular research document inside import root (`{id}`)"
            ));
        }
        for out_p in &out_candidates {
            if let Ok(canon_out) = out_p.canonicalize() {
                if canon_out == src {
                    return Err("research input and output paths overlap".into());
                }
            }
        }
        if let Some(max_bytes) = cfg.max_total_input_bytes {
            check_limit(
                &id,
                "input_bytes",
                used_bytes.saturating_add(meta.len()),
                max_bytes,
            )?;
            let mut source = String::new();
            fs::File::open(&src)
                .and_then(|f| f.take(max_bytes - used_bytes + 1).read_to_string(&mut source))
                .map_err(|e| format!("{id}: {e}"))?;
            used_bytes += source.len() as u64;
            check_limit(&id, "input_bytes", used_bytes, max_bytes)?;
            inputs.insert(id, source);
        } else {
            let source = fs::read_to_string(&src).map_err(|e| format!("{id}: {e}"))?;
            used_bytes = used_bytes.saturating_add(source.len() as u64);
            inputs.insert(id, source);
        }
    }

    let docs = project_docs(inputs)?;
    if docs.is_empty() {
        return Err("no supported research files found".into());
    }
    Ok(docs)
}

fn enumerate_files(
    root: &Path,
    dir: &Path,
    max_total_docs: Option<usize>,
    out: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let typ = entry.file_type().map_err(|e| e.to_string())?;
        if skip_repository_entry(&entry.file_name(), typ.is_dir()) {
            continue;
        }
        let path = entry.path();
        if typ.is_dir() {
            enumerate_files(root, &path, max_total_docs, out)?;
        } else if typ.is_file()
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "lean" | "md" | "markdown" | "tex" | "latex" | "sty" | "txt" | "html" | "htm"
                )
            })
        {
            if let Some(max_docs) = max_total_docs {
                let id = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
                check_limit(&id, "documents", out.len() as u64 + 1, max_docs as u64)?;
            }
            out.insert(path);
        }
    }
    Ok(())
}

fn anchor_parent_dir(anchor_path: &Path) -> PathBuf {
    match anchor_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

fn load_verified_tombstone(bpack_path: &Path, expected_facts: u32) -> Result<Option<Tombstone>, String> {
    let tomb_path = bpack_path.with_extension("btomb");
    match tomb_path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
        Ok(meta) => {
            if !meta.is_file() {
                return Err("invalid .btomb file type".into());
            }
            let tomb = Tombstone::load_from_path(&tomb_path)
                .map_err(|e| format!("corrupted .btomb `{}`: {e}", tomb_path.display()))?;
            if tomb.num_facts != expected_facts {
                return Err(format!(
                    ".btomb fact count mismatch ({} != {}) in `{}`",
                    tomb.num_facts,
                    expected_facts,
                    tomb_path.display()
                ));
            }
            Ok(Some(tomb))
        }
    }
}

fn is_tombstoned_in_overlay(engine: &OverlayEngine, occ_id: u64) -> bool {
    for sh in engine.shards().iter().rev() {
        if let Some(dense_id) = sh.bpack.find_dense_id(occ_id) {
            return sh.tombstone.is_dead(dense_id)
                || sh
                    .bpack
                    .fact_meta_v2(dense_id)
                    .is_some_and(|m| m.is_superseded());
        }
    }
    if let Some(f) = engine.delta_store().get(occ_id) {
        return f.superseded_by.is_some();
    }
    false
}

fn put_len(buf: &mut Vec<u8>, n: usize) -> Result<(), String> {
    let len32 = u32::try_from(n).map_err(|_| "research .bres record length exceeds u32::MAX")?;
    buf.extend_from_slice(&len32.to_le_bytes());
    Ok(())
}

fn put_str(buf: &mut Vec<u8>, s: &str) -> Result<(), String> {
    put_len(buf, s.len())?;
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

struct BresReader<'a>(&'a [u8]);

impl<'a> BresReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (v, rest) = self.0.split_at_checked(n).ok_or("truncated .bres record")?;
        self.0 = rest;
        Ok(v)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn len(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.array::<4>()?) as usize)
    }

    fn id(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array::<8>()?))
    }

    fn tag<T: Copy>(&mut self, tags: &[T]) -> Result<T, String> {
        let b = self.take(1)?[0] as usize;
        tags.get(b)
            .copied()
            .ok_or_else(|| format!("invalid .bres enum discriminant {b}"))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.len()?;
        std::str::from_utf8(self.take(n)?)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in .bres string: {e}"))
    }
}
