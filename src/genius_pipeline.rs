//! Phase G6: Unified End-to-End Academic Shard Builder, `ResearchStore` -> `GeniusCorpus` +
//! `TrustLedger` Bridge, Lean 4 Kernel Auditor Runner, and Hosted Server Bootstrap.
//!
//! Connects:
//! - **Phase G1 (`crate::research`)**: Multi-file LaTeX/HTML/Markdown/Lean extraction (`ResearchDocIR`)
//!   and multi-shard `.bpack` + `.bres` + `.bsrc` persistence (`MultiShardResearchStore`).
//! - **Phase G2 (`crate::genius_query`)**: LaTeX/Unicode `MathRelIndex`, 24-band MinHash
//!   `ColdStartIndex`, `compute_claim_context_sha256`, 4-mode strict `.bvocab` packing,
//!   cross-paper Sigma MUC (`check_cross_paper_premises`), and DAG verification frontier
//!   (`compute_corpus_frontier`).
//! - **Phase G3 (`crate::trust`)**: Append-only SHA-256 hash-chained `TrustLedger`, 3-tier
//!   Sybil-resistant `TrustSummary` with `stale_context` invalidation and transitive dependency
//!   demotion.
//! - **Phase G4 (`crate::corpus`)**: arXiv OAI-PMH/Atom XML license classifier & hosted
//!   redistribution gate (`IngestionMode`), OpenReview v2/v1 `readers: ["everyone"]` forum
//!   connector, and Lean 4 `#print axioms` `KernelAxiomAuditor`.
//! - **Phase G5 (`crate::hosted`)**: Multi-threaded HTTP/1.1 & Streamable MCP `HostedGateway`
//!   seeded with verified `.bpack`/`.bsrc` shards and `TrustLedger` receipts/baselines/votes.

use crate::corpus::arxiv::{
    ingest_arxiv_paper, parse_arxiv_xml, ArxivLicenseClass, ArxivMetadata, IngestionMode,
};
use crate::corpus::mathlib::{
    AxiomAuditReceipt, FormalKernelOutcome, KernelAuditorConfig, KernelAxiomAuditor,
};
use crate::corpus::openreview::{parse_openreview_forum_json, OpenReviewForumThread};
use crate::genius_query::{
    check_cross_paper_premises, compute_claim_context_sha256, compute_corpus_frontier,
    pack_genius_query, transitive_premise_closure, ClaimScope, DependencyEdge, DependencyKind,
    EvidenceOutcome, EvidenceRecord, FrontierReport, GeniusCorpus, GeniusOccurrence,
    GeniusPackOptions, GeniusPackResult, OccurrenceRole, PremiseCheckReport, PremiseCheckRequest,
    PremiseSatStatus, ScopeBinding, ScopedVar,
};
use crate::hosted::{
    ActorClaims, AuthProvider, GatewayConfig, HostedGateway, HostedShard, HostedState,
    PeerReviewBaseline, RateLimitConfig, Tier1Receipt, Tier1ReceiptKind,
    VoteTarget,
};
use crate::overlay::{manifest_path_for, OverlayEngine};
use crate::research::ir::check_limit;
use crate::research::{
    parse_occ_id, skip_repository_entry, DependencyKind as ResearchDepKind, MultiShardResearchStore,
    OccurrenceRole as ResearchRole, ResearchDocIR, ShardConfig,
};
use crate::serve::bproof::{hash256, hex_encode_32};
use crate::serve::{obj, parse_json, JsonVal};
use crate::tokenizer::Tokenizer;
use crate::trust::ledger::LedgerFileLock;
use crate::trust::{
    apply_host_verify_receipt_file, evaluate_claim_with_deps, ActorIdentity, ActorRole,
    DeterministicReceiptKind, GeniusTrustTier, HostVerifyReceiptRequest, OccId, TrustEventKind,
    TrustLedger, TrustMutationOutput, TrustSummary, TrustTarget, DEFAULT_CLAIM_SCOPE,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Default environment variable name holding the hosted gateway HMAC-SHA256 secret.
pub const DEFAULT_HOSTED_SECRET_ENV: &str = "BABELEA_HOSTED_SECRET";

// ---------------------------------------------------------------------------
// 1. Unified Corpus Shard Builder (`build_genius_shards`)
// ---------------------------------------------------------------------------

/// Configuration for [`build_genius_shards`].
#[derive(Clone, Debug)]
pub struct GeniusBuildConfig {
    /// Input directory or single academic/formal proof file.
    pub input_path: PathBuf,
    /// Anchor `.bpack` output path (produces `<stem>.bpack`, `<stem>.bres`, `<stem>.bsrc`,
    /// plus `<stem>.bmanifest` & `<stem>.sXXXXXXXX.bpack` when partitioned across `K > 1` shards).
    pub output_bpack: PathBuf,
    /// Hosted redistribution vs local personal build policy for arXiv papers.
    pub mode: IngestionMode,
    /// Optional `.jsonl` `TrustLedger` path to create or append OpenReview Tier-2 baselines into.
    pub ledger_path: Option<PathBuf>,
    /// Optional directory (or single `.json` file) of OpenReview API v2/v1 forum dumps.
    pub openreview_dir: Option<PathBuf>,
    /// Optional arXiv Atom or OAI-PMH `.xml` metadata feed paired with `input_path`.
    pub arxiv_xml: Option<PathBuf>,
    /// Facet / pack name stored in `.bpack` metadata.
    pub pack_name: String,
    /// Sharding capacity configuration.
    pub shard_config: ShardConfig,
}

impl GeniusBuildConfig {
    /// Construct a default `HostedPublicShard` build configuration for `(input_path, output_bpack)`.
    pub fn new(input_path: impl Into<PathBuf>, output_bpack: impl Into<PathBuf>) -> Self {
        Self {
            input_path: input_path.into(),
            output_bpack: output_bpack.into(),
            mode: IngestionMode::HostedPublicShard,
            ledger_path: None,
            openreview_dir: None,
            arxiv_xml: None,
            pack_name: "genius".to_string(),
            shard_config: ShardConfig::default(),
        }
    }
}

/// Summary report returned by [`build_genius_shards`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeniusBuildReport {
    pub output_bpack: PathBuf,
    pub mode: IngestionMode,
    pub pack_name: String,
    pub num_shards: usize,
    pub total_docs: usize,
    pub total_occurrences: usize,
    pub store_digest: [u8; 32],
    pub arxiv_papers_total: usize,
    pub arxiv_permissive_fulltext: Vec<String>,
    pub arxiv_restricted_stripped: Vec<String>,
    pub openreview_forums: usize,
    pub openreview_public_reviews: usize,
    pub openreview_dropped_non_public: usize,
    pub ledger_path: Option<PathBuf>,
    pub ledger_epochs: u64,
    pub ledger_head_sha256: [u8; 32],
}

impl GeniusBuildReport {
    /// Serialize this build report into a deterministic [`JsonVal`].
    pub fn to_json(&self) -> JsonVal {
        let mode_str = match self.mode {
            IngestionMode::HostedPublicShard => "hosted-public",
            IngestionMode::LocalPersonalBuild => "local-personal",
        };
        obj(vec![
            (
                "arxiv_papers_total",
                JsonVal::UInt(self.arxiv_papers_total as u64),
            ),
            (
                "arxiv_permissive_fulltext",
                JsonVal::Arr(
                    self.arxiv_permissive_fulltext
                        .iter()
                        .cloned()
                        .map(JsonVal::Str)
                        .collect(),
                ),
            ),
            (
                "arxiv_restricted_stripped",
                JsonVal::Arr(
                    self.arxiv_restricted_stripped
                        .iter()
                        .cloned()
                        .map(JsonVal::Str)
                        .collect(),
                ),
            ),
            ("ledger_epochs", JsonVal::UInt(self.ledger_epochs)),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&self.ledger_head_sha256)),
            ),
            (
                "ledger_path",
                match &self.ledger_path {
                    Some(p) => JsonVal::Str(p.to_string_lossy().into_owned()),
                    None => JsonVal::Null,
                },
            ),
            ("mode", JsonVal::Str(mode_str.to_string())),
            ("num_shards", JsonVal::UInt(self.num_shards as u64)),
            (
                "openreview_dropped_non_public",
                JsonVal::UInt(self.openreview_dropped_non_public as u64),
            ),
            (
                "openreview_forums",
                JsonVal::UInt(self.openreview_forums as u64),
            ),
            (
                "openreview_public_reviews",
                JsonVal::UInt(self.openreview_public_reviews as u64),
            ),
            (
                "output_bpack",
                JsonVal::Str(self.output_bpack.to_string_lossy().into_owned()),
            ),
            ("pack_name", JsonVal::Str(self.pack_name.clone())),
            (
                "store_digest_sha256",
                JsonVal::Str(hex_encode_32(&self.store_digest)),
            ),
            ("total_docs", JsonVal::UInt(self.total_docs as u64)),
            (
                "total_occurrences",
                JsonVal::UInt(self.total_occurrences as u64),
            ),
        ])
    }
}

/// Parse CLI `--mode <hosted-public|local-personal>` into [`IngestionMode`].
pub fn parse_ingestion_mode(raw: &str) -> Result<IngestionMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hosted-public" | "hosted_public" | "hosted" | "public" => {
            Ok(IngestionMode::HostedPublicShard)
        }
        "local-personal" | "local_personal" | "local" | "personal" => {
            Ok(IngestionMode::LocalPersonalBuild)
        }
        other => Err(format!(
            "invalid ingestion mode '{other}': expected 'hosted-public' or 'local-personal'"
        )),
    }
}

/// Compute the default `<pack_stem>.trust.jsonl` path sibling to `bpack_path`.
pub fn default_trust_ledger_path(bpack_path: &Path) -> PathBuf {
    let stem = bpack_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("genius");
    let fname = format!("{stem}.trust.jsonl");
    match bpack_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(fname),
        _ => PathBuf::from(fname),
    }
}

/// Build multi-shard `.bpack` + `.bres` + `.bsrc` academic shards from mixed LaTeX, HTML (`ar5iv`),
/// Markdown, Plaintext, and Lean 4 sources, enforcing arXiv license redistribution rules via
/// [`IngestionMode`] and seeding OpenReview Tier-2 `PeerReviewBaseline` entries into a SHA-256
/// hash-chained [`TrustLedger`] `.jsonl` file.
pub fn build_genius_shards<T: Tokenizer>(
    cfg: &GeniusBuildConfig,
    tok: &T,
) -> Result<GeniusBuildReport, String> {
    if cfg.output_bpack.extension().and_then(|e| e.to_str()) != Some("bpack") {
        return Err("expected output path ending in `.bpack`".to_string());
    }
    if !cfg.input_path.exists() {
        return Err(format!(
            "input path `{}` does not exist",
            cfg.input_path.display()
        ));
    }
    if let Some(parent) = cfg.output_bpack.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let (mut raw_inputs, auto_openreview_paths) = collect_academic_inputs(
        &cfg.input_path,
        &cfg.output_bpack,
        cfg.ledger_path.as_deref(),
        &cfg.shard_config,
    )?;

    // Track document titles extracted from raw sources before arXiv stripping / IR compilation
    // so OpenReview submissions can bind to matching papers in the corpus.
    let mut raw_doc_titles: BTreeMap<String, String> = BTreeMap::new();
    for (doc_id, content) in &raw_inputs {
        if let Some(t) = extract_source_title(content) {
            let norm = normalize_title_for_match(&t);
            if !norm.is_empty() {
                raw_doc_titles.insert(doc_id.clone(), norm);
            }
        }
    }

    // 1. Apply arXiv XML feed metadata + hosted redistribution license gate (`src/corpus/arxiv.rs`).
    let mut arxiv_papers_total = 0usize;
    let mut arxiv_permissive_fulltext = Vec::new();
    let mut arxiv_restricted_stripped = Vec::new();

    if let Some(xml_path) = &cfg.arxiv_xml {
        let xml_raw = read_utf8_file_bounded(xml_path, MAX_ARXIV_XML_BYTES, "arXiv XML")?;
        let metas = parse_arxiv_xml(&xml_raw).map_err(|e| e.to_string())?;
        arxiv_papers_total = metas.len();

        // Sort more-specific versioned IDs peacefully while preserving deterministic order.
        let mut claimed_rels: BTreeSet<String> = BTreeSet::new();
        for meta in &metas {
            let matched_rels = find_matching_arxiv_files(&raw_inputs, &claimed_rels, meta);
            for r in &matched_rels {
                claimed_rels.insert(r.clone());
            }

            let combined_src = if matched_rels.is_empty() {
                None
            } else {
                let mut joined = String::new();
                for (idx, rel) in matched_rels.iter().enumerate() {
                    if idx > 0 {
                        joined.push('\n');
                    }
                    if let Some(src) = raw_inputs.get(rel) {
                        joined.push_str(src);
                    }
                }
                Some(joined)
            };

            let ingested = ingest_arxiv_paper(meta, combined_src.as_deref(), cfg.mode);
            let restrict_strip = meta.license_class == ArxivLicenseClass::RestrictedNonExclusive
                && cfg.mode == IngestionMode::HostedPublicShard;

            if restrict_strip {
                debug_assert!(!ingested.full_text_retained);
                debug_assert!(ingested.body_spans.is_empty());
                for rel in &matched_rels {
                    raw_inputs.remove(rel);
                    raw_doc_titles.remove(rel);
                }
                let stub_doc_id = format!("arxiv/{}.txt", sanitize_doc_slug(&meta.versioned_id));
                let stub_payload = ingested.to_bsrc_payload();
                if !meta.title.trim().is_empty() {
                    raw_doc_titles.insert(
                        stub_doc_id.clone(),
                        normalize_title_for_match(&meta.title),
                    );
                }
                raw_inputs.insert(stub_doc_id, stub_payload);
                arxiv_restricted_stripped.push(meta.versioned_id.clone());
            } else {
                if matched_rels.is_empty() {
                    let doc_id = format!("arxiv/{}.txt", sanitize_doc_slug(&meta.versioned_id));
                    if !meta.title.trim().is_empty() {
                        raw_doc_titles
                            .insert(doc_id.clone(), normalize_title_for_match(&meta.title));
                    }
                    raw_inputs.insert(doc_id, ingested.to_bsrc_payload());
                } else if !meta.title.trim().is_empty() {
                    let norm_t = normalize_title_for_match(&meta.title);
                    for rel in &matched_rels {
                        raw_doc_titles.entry(rel.clone()).or_insert_with(|| norm_t.clone());
                    }
                }
                arxiv_permissive_fulltext.push(meta.versioned_id.clone());
            }
        }
    }

    // 2. Parse OpenReview API v2/v1 JSON forum dumps (`src/corpus/openreview.rs`).
    let openreview_json_files = if let Some(or_path) = &cfg.openreview_dir {
        collect_openreview_json_files(or_path)?
    } else {
        auto_openreview_paths
    };

    let mut parsed_forums: Vec<(String, OpenReviewForumThread)> = Vec::new();
    let mut openreview_public_reviews = 0usize;
    let mut openreview_dropped_non_public = 0usize;

    for json_path in openreview_json_files {
        let raw_json =
            read_utf8_file_bounded(&json_path, MAX_OPENREVIEW_JSON_BYTES, "OpenReview JSON")?;
        let thread = parse_openreview_forum_json(&raw_json).map_err(|e| {
            format!(
                "invalid OpenReview forum JSON `{}`: {e}",
                json_path.display()
            )
        })?;
        openreview_public_reviews += thread.reviews.len();
        openreview_dropped_non_public += thread.dropped_non_public_count;

        let fallback_slug = json_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("forum");
        let forum_key = if thread.forum_id.trim().is_empty() {
            fallback_slug.to_string()
        } else {
            thread.forum_id.clone()
        };
        let or_doc_id = format!("openreview/{}.md", sanitize_doc_slug(&forum_key));
        if let Some(md) = render_public_openreview_markdown(&thread) {
            raw_inputs.insert(or_doc_id.clone(), md);
        }
        parsed_forums.push((or_doc_id, thread));
    }
    let openreview_forums = parsed_forums.len();

    if raw_inputs.is_empty() {
        return Err("no academic, formal proof, arXiv, or public OpenReview documents found".into());
    }

    // 3. Compile multi-file LaTeX / HTML / Markdown / Lean into `ResearchDocIR` and save shards.
    let docs = ResearchDocIR::parse_project(raw_inputs)?;
    if docs.is_empty() {
        return Err("parsed academic project produced zero documents".into());
    }
    let store = MultiShardResearchStore::build_and_save(
        docs,
        &cfg.output_bpack,
        &cfg.pack_name,
        &cfg.shard_config,
        tok,
    )?;

    let built_doc_ids: BTreeSet<String> = store
        .shards
        .iter()
        .flat_map(|s| s.docs.iter().map(|d| d.doc_id.clone()))
        .collect();

    // 4. Seed OpenReview `PeerReviewBaseline` Tier-2 entries into `TrustLedger` `.jsonl`.
    let effective_ledger_path = match &cfg.ledger_path {
        Some(p) => Some(p.clone()),
        None if !parsed_forums.is_empty() => Some(default_trust_ledger_path(&cfg.output_bpack)),
        None => None,
    };

    let (ledger_epochs, ledger_head_sha256) = if let Some(lpath) = &effective_ledger_path {
        let _lock = LedgerFileLock::acquire(lpath).map_err(|e| e.to_string())?;
        let mut ledger = TrustLedger::open_or_create_jsonl(lpath).map_err(|e| e.to_string())?;

        for (or_doc_id, thread) in &parsed_forums {
            seed_openreview_thread_into_ledger(
                &mut ledger,
                or_doc_id,
                thread,
                &built_doc_ids,
                &raw_doc_titles,
            )?;
        }

        ledger
            .write_jsonl_atomic(lpath)
            .map_err(|e| e.to_string())?;
        (ledger.head_epoch(), ledger.head_sha256())
    } else {
        (0, [0u8; 32])
    };

    Ok(GeniusBuildReport {
        output_bpack: cfg.output_bpack.clone(),
        mode: cfg.mode,
        pack_name: cfg.pack_name.clone(),
        num_shards: store.num_shards(),
        total_docs: store.total_docs(),
        total_occurrences: store.total_occurrences(),
        store_digest: store.store_digest,
        arxiv_papers_total,
        arxiv_permissive_fulltext,
        arxiv_restricted_stripped,
        openreview_forums,
        openreview_public_reviews,
        openreview_dropped_non_public,
        ledger_path: effective_ledger_path,
        ledger_epochs,
        ledger_head_sha256,
    })
}

fn collect_academic_inputs(
    input: &Path,
    anchor_bpack: &Path,
    ledger_path: Option<&Path>,
    cfg: &ShardConfig,
) -> Result<(BTreeMap<String, String>, Vec<PathBuf>), String> {
    let mut academic_paths = BTreeSet::new();
    let mut auto_openreview = Vec::new();
    let is_dir = input.is_dir();

    let root = if is_dir {
        walk_build_dir(
            input,
            input,
            0,
            cfg.max_total_docs,
            &mut academic_paths,
            &mut auto_openreview,
        )?;
        input
    } else {
        let is_or_json = input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        if is_or_json {
            auto_openreview.push(input.to_path_buf());
        } else {
            academic_paths.insert(input.to_path_buf());
        }
        input.parent().unwrap_or_else(|| Path::new(""))
    };

    let canonical_root = is_dir
        .then(|| root.canonicalize())
        .transpose()
        .map_err(|e| e.to_string())?;

    let mut out_candidates = vec![
        anchor_bpack.to_path_buf(),
        anchor_bpack.with_extension("bsrc"),
        anchor_bpack.with_extension("bres"),
        anchor_bpack.with_extension("btomb"),
        manifest_path_for(anchor_bpack),
    ];
    if let Some(lp) = ledger_path {
        out_candidates.push(lp.to_path_buf());
    }

    let mut used_bytes = 0u64;
    let mut inputs = BTreeMap::new();
    for file in academic_paths {
        let rel_id = file
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .components()
            .map(|part| match part {
                Component::Normal(name) => name.to_str(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| "invalid relative document path".to_string())?
            .join("/");
        let canon = file.canonicalize().map_err(|e| e.to_string())?;
        let meta = canon.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file()
            || canonical_root
                .as_ref()
                .is_some_and(|r| !canon.starts_with(r))
        {
            return Err(format!(
                "rejected document escaping project root (`{rel_id}`)"
            ));
        }
        for out_p in &out_candidates {
            if let Ok(canon_out) = out_p.canonicalize() {
                if canon_out == canon {
                    return Err("genius-build input and output paths overlap".to_string());
                }
            }
        }
        if let Some(max_bytes) = cfg.max_total_input_bytes {
            check_limit(
                &rel_id,
                "input_bytes",
                used_bytes.saturating_add(meta.len()),
                max_bytes,
            )?;
            let mut source = String::new();
            fs::File::open(&canon)
                .and_then(|f| f.take(max_bytes - used_bytes + 1).read_to_string(&mut source))
                .map_err(|e| format!("{rel_id}: {e}"))?;
            used_bytes += source.len() as u64;
            check_limit(&rel_id, "input_bytes", used_bytes, max_bytes)?;
            inputs.insert(rel_id, source);
        } else {
            let source = fs::read_to_string(&canon).map_err(|e| format!("{rel_id}: {e}"))?;
            used_bytes = used_bytes.saturating_add(source.len() as u64);
            inputs.insert(rel_id, source);
        }
    }

    auto_openreview.sort();
    Ok((inputs, auto_openreview))
}

const MAX_WALK_DEPTH: usize = 32;
const MAX_OPENREVIEW_JSON_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARXIV_XML_BYTES: u64 = 32 * 1024 * 1024;
const OPENREVIEW_SNIFF_BYTES: u64 = 64 * 1024;

fn read_utf8_file_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<String, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat {label} `{}`: {e}", path.display()))?;
    if meta.len() > max_bytes {
        return Err(format!(
            "{label} `{}` exceeds size limit ({} > {} bytes)",
            path.display(),
            meta.len(),
            max_bytes
        ));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
    fs::File::open(path)
        .and_then(|f| f.take(max_bytes + 1).read_to_end(&mut buf))
        .map_err(|e| format!("failed to read {label} `{}`: {e}", path.display()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!(
            "{label} `{}` exceeds size limit ({} bytes)",
            path.display(),
            max_bytes
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| format!("{label} `{}` is not valid UTF-8: {e}", path.display()))
}

fn walk_build_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    max_total_docs: Option<usize>,
    academic_out: &mut BTreeSet<PathBuf>,
    openreview_out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "directory nesting exceeds maximum depth ({MAX_WALK_DEPTH}) at `{}`",
            dir.display()
        ));
    }
    let canonical_root = root.canonicalize().map_err(|e| e.to_string())?;
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let typ = entry.file_type().map_err(|e| e.to_string())?;
        if skip_repository_entry(&entry.file_name(), typ.is_dir()) {
            continue;
        }
        let path = entry.path();
        if typ.is_symlink() {
            let canon = path.canonicalize().map_err(|e| e.to_string())?;
            if !canon.starts_with(&canonical_root) {
                return Err(format!(
                    "rejected symlink escaping input root: `{}`",
                    path.display()
                ));
            }
        }
        if typ.is_dir() {
            walk_build_dir(root, &path, depth + 1, max_total_docs, academic_out, openreview_out)?;
        } else if typ.is_file() {
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let ext_low = ext.to_ascii_lowercase();
            if matches!(
                ext_low.as_str(),
                "lean" | "md" | "markdown" | "tex" | "latex" | "sty" | "txt" | "html" | "htm"
            ) {
                if let Some(max_docs) = max_total_docs {
                    let id = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
                    check_limit(&id, "documents", academic_out.len() as u64 + 1, max_docs as u64)?;
                }
                academic_out.insert(path);
            } else if ext_low == "json" && looks_like_openreview_file(&path) {
                openreview_out.push(path);
            }
        }
    }
    Ok(())
}

fn looks_like_openreview_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() > MAX_OPENREVIEW_JSON_BYTES {
        return false;
    }
    let mut buf = Vec::new();
    if fs::File::open(path)
        .and_then(|f| f.take(OPENREVIEW_SNIFF_BYTES).read_to_end(&mut buf))
        .is_err()
    {
        return false;
    }
    let raw = String::from_utf8_lossy(&buf);
    (raw.contains("\"notes\"") && raw.contains("\"readers\""))
        || (raw.contains("\"forum\"") && raw.contains("\"readers\"") && raw.contains("\"content\""))
}

fn collect_openreview_json_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if !path.exists() {
        return Err(format!(
            "OpenReview path `{}` does not exist",
            path.display()
        ));
    }
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let canon_root = path.canonicalize().map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    collect_json_recursive(&canon_root, path, 0, &mut out)?;
    out.sort();
    if out.is_empty() {
        return Err(format!(
            "no OpenReview `.json` files found under `{}`",
            path.display()
        ));
    }
    Ok(out)
}

fn collect_json_recursive(
    canon_root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "OpenReview directory nesting exceeds maximum depth ({MAX_WALK_DEPTH}) at `{}`",
            dir.display()
        ));
    }
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let typ = entry.file_type().map_err(|e| e.to_string())?;
        if skip_repository_entry(&entry.file_name(), typ.is_dir()) {
            continue;
        }
        let p = entry.path();
        let canon = p.canonicalize().map_err(|e| e.to_string())?;
        if !canon.starts_with(canon_root) {
            return Err(format!(
                "rejected OpenReview symlink escaping root: `{}`",
                p.display()
            ));
        }
        if typ.is_dir() {
            collect_json_recursive(canon_root, &p, depth + 1, out)?;
        } else if typ.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            out.push(p);
        }
    }
    Ok(())
}

fn sanitize_doc_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "doc".to_string()
    } else {
        trimmed.to_string()
    }
}

fn extract_source_title(content: &str) -> Option<String> {
    if let Some(pos) = content.find("\\title{") {
        let after = &content[pos + "\\title{".len()..];
        if let Some(end) = after.find('}') {
            let t = after[..end].trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    if let Some(pos) = content.find("<title>") {
        let after = &content[pos + "<title>".len()..];
        if let Some(end) = after.find("</title>") {
            let t = after[..end].trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    for line in content.lines().take(32) {
        let t = line.trim();
        if let Some(h) = t.strip_prefix("# ") {
            let h = h.trim();
            if !h.is_empty() {
                return Some(h.to_string());
            }
        }
    }
    None
}

fn normalize_title_for_match(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn contains_bounded_id(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let after_pos = pos + nlen;
        let after_ok = if after_pos >= bytes.len() {
            true
        } else {
            let nb = bytes[after_pos];
            // Do not let base ID `2503.12345` match `2503.123456` or `2503.12345v2` when version differs.
            !nb.is_ascii_alphanumeric()
        };
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn contains_bounded_base_arxiv_id(haystack: &str, base_id: &str, expected_ver: &str) -> bool {
    if base_id.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let nlen = base_id.len();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(base_id) {
        let pos = start + rel;
        let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let tail = &haystack[pos + nlen..];
        let after_ok = if tail.is_empty() {
            true
        } else if tail.starts_with('v') || tail.starts_with('V') {
            let digits: String = tail[1..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if digits.is_empty() {
                !tail.as_bytes()[0].is_ascii_alphanumeric()
            } else {
                format!("v{digits}") == expected_ver
            }
        } else {
            !tail.as_bytes()[0].is_ascii_alphanumeric()
        };
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn find_matching_arxiv_files(
    raw_inputs: &BTreeMap<String, String>,
    already_claimed: &BTreeSet<String>,
    meta: &ArxivMetadata,
) -> Vec<String> {
    let ver_id = &meta.versioned_id;
    let base_id = &meta.arxiv_id;
    let ver_slug = ver_id.replace('/', "_");
    let base_slug = base_id.replace('/', "_");
    let norm_meta_title = normalize_title_for_match(&meta.title);

    let mut matched = Vec::new();
    for (rel_path, content) in raw_inputs {
        if already_claimed.contains(rel_path) {
            continue;
        }
        let path_hit = contains_bounded_id(rel_path, ver_id)
            || contains_bounded_id(rel_path, &ver_slug)
            || contains_bounded_base_arxiv_id(rel_path, base_id, &meta.version)
            || contains_bounded_base_arxiv_id(rel_path, &base_slug, &meta.version);

        let header_slice = match content.char_indices().nth(2048) {
            Some((idx, _)) => &content[..idx],
            None => content.as_str(),
        };
        let header_hit = (header_slice.contains("arXiv")
            || header_slice.contains("arxiv"))
            && (contains_bounded_id(header_slice, ver_id)
                || contains_bounded_base_arxiv_id(header_slice, base_id, &meta.version));

        let title_hit = !norm_meta_title.is_empty()
            && extract_source_title(content)
                .map(|t| normalize_title_for_match(&t) == norm_meta_title)
                .unwrap_or(false);

        if path_hit || header_hit || title_hit {
            matched.push(rel_path.clone());
        }
    }
    matched
}

fn render_public_openreview_markdown(thread: &OpenReviewForumThread) -> Option<String> {
    if thread.submission.is_none()
        && thread.reviews.is_empty()
        && thread.rebuttals.is_empty()
        && thread.meta_reviews.is_empty()
        && thread.decision.is_none()
        && thread.public_comments.is_empty()
    {
        return None;
    }

    let mut md = String::new();
    if let Some(sub) = &thread.submission {
        let title = if sub.title.trim().is_empty() {
            format!("OpenReview Forum {}", thread.forum_id)
        } else {
            sub.title.trim().to_string()
        };
        md.push_str(&format!("# {title}\n\n"));
        if !sub.authors.is_empty() {
            md.push_str(&format!("Authors: {}.\n", sub.authors.join(", ")));
        }
        if let Some(v) = sub.venue.as_ref().or(sub.venueid.as_ref()) {
            if !v.trim().is_empty() {
                md.push_str(&format!("Venue: {}.\n", v.trim()));
            }
        }
        md.push_str(&format!(
            "Provenance: CC0-1.0 ({}).\n\n",
            sub.provenance.attribution_url
        ));
        if !sub.abstract_text.trim().is_empty() {
            md.push_str("## Abstract\n\n");
            md.push_str(sub.abstract_text.trim());
            md.push_str("\n\n");
        }
    } else {
        md.push_str(&format!("# OpenReview Forum {}\n\n", thread.forum_id));
    }

    if let Some(dec) = &thread.decision {
        md.push_str(&format!(
            "## Decision\n\nDecision: {} ({}).\n",
            dec.decision_raw.trim(),
            dec.provenance.attribution_url
        ));
        if let Some(c) = &dec.comment {
            if !c.trim().is_empty() {
                md.push_str(c.trim());
                md.push('\n');
            }
        }
        md.push('\n');
    }

    for (idx, rev) in thread.reviews.iter().enumerate() {
        md.push_str(&format!("## Official Review {}\n\n", idx + 1));
        if let Some(r) = rev.rating {
            let conf = rev.confidence.unwrap_or(0);
            md.push_str(&format!(
                "Review rating {r} with confidence {conf} ({}).\n",
                rev.provenance.attribution_url
            ));
        }
        for part in [
            &rev.summary,
            &rev.strengths,
            &rev.weaknesses,
            &rev.questions,
            &rev.body,
        ]
        .into_iter()
        .flatten()
        {
            let t = part.trim();
            if !t.is_empty() {
                md.push_str(t);
                md.push('\n');
            }
        }
        md.push('\n');
    }

    for (idx, reb) in thread.rebuttals.iter().enumerate() {
        if !reb.body.trim().is_empty() {
            md.push_str(&format!("## Author Rebuttal {}\n\n", idx + 1));
            md.push_str(reb.body.trim());
            md.push_str("\n\n");
        }
    }

    for (idx, mr) in thread.meta_reviews.iter().enumerate() {
        if !mr.body.trim().is_empty() {
            md.push_str(&format!("## Meta-Review {}\n\n", idx + 1));
            md.push_str(mr.body.trim());
            md.push_str("\n\n");
        }
    }

    Some(md)
}

fn seed_openreview_thread_into_ledger(
    ledger: &mut TrustLedger,
    or_doc_id: &str,
    thread: &OpenReviewForumThread,
    built_doc_ids: &BTreeSet<String>,
    raw_doc_titles: &BTreeMap<String, String>,
) -> Result<(), String> {
    let venue = thread
        .submission
        .as_ref()
        .and_then(|s| s.venue.clone().or_else(|| s.venueid.clone()))
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "OpenReview".to_string());

    let decision = thread
        .decision
        .as_ref()
        .map(|d| d.decision_raw.trim().to_string())
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| "Public Review".to_string());

    let mut target_paper_ids = BTreeSet::new();
    if built_doc_ids.contains(or_doc_id) {
        target_paper_ids.insert(or_doc_id.to_string());
    }
    if !thread.forum_id.trim().is_empty() {
        target_paper_ids.insert(thread.forum_id.trim().to_string());
        for doc_id in built_doc_ids {
            if contains_bounded_id(doc_id, thread.forum_id.trim()) {
                target_paper_ids.insert(doc_id.clone());
            }
        }
    }
    if let Some(sub) = &thread.submission {
        let norm_sub_title = normalize_title_for_match(&sub.title);
        if !norm_sub_title.is_empty() {
            for (doc_id, doc_norm_title) in raw_doc_titles {
                if doc_norm_title == &norm_sub_title && built_doc_ids.contains(doc_id) {
                    target_paper_ids.insert(doc_id.clone());
                }
            }
        }
    }
    if target_paper_ids.is_empty() {
        target_paper_ids.insert(or_doc_id.to_string());
    }

    for paper_id in target_paper_ids {
        let target = TrustTarget::paper(&paper_id).map_err(|e| e.to_string())?;
        if !thread.reviews.is_empty() {
            for rev in &thread.reviews {
                let raw_sig = rev
                    .signatures
                    .first()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("{}:{}", thread.forum_id, rev.id));
                let actor = ActorIdentity::new(
                    "openreview",
                    raw_sig,
                    Some("openreview.net".to_string()),
                    ActorRole::PeerReviewer,
                )
                .map_err(|e| e.to_string())?;
                let rating = (rev.rating.unwrap_or(6).clamp(0, 100)) as f64;
                let confidence = (rev.confidence.unwrap_or(4).clamp(0, 100)) as f64;
                let review_url = Some(rev.provenance.attribution_url.trim().to_string())
                    .filter(|u| !u.is_empty());
                ledger
                    .append(
                        target.clone(),
                        actor,
                        TrustEventKind::PeerReviewBaseline {
                            venue: venue.clone(),
                            rating,
                            confidence,
                            decision: decision.clone(),
                            review_url,
                        },
                    )
                    .map_err(|e| e.to_string())?;
            }
        } else if let Some(dec) = &thread.decision {
            let actor = ActorIdentity::new(
                "openreview",
                format!("decision:{}:{}", thread.forum_id, dec.id),
                Some("openreview.net".to_string()),
                ActorRole::PeerReviewer,
            )
            .map_err(|e| e.to_string())?;
            let rating = if dec.outcome.is_accepted() { 8.0 } else { 3.0 };
            let review_url =
                Some(dec.provenance.attribution_url.trim().to_string()).filter(|u| !u.is_empty());
            ledger
                .append(
                    target,
                    actor,
                    TrustEventKind::PeerReviewBaseline {
                        venue: venue.clone(),
                        rating,
                        confidence: 4.0,
                        decision: decision.clone(),
                        review_url,
                    },
                )
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. ResearchStore -> GeniusCorpus + TrustLedger Adapter
// ---------------------------------------------------------------------------

/// Loaded end-to-end academic corpus pairing [`MultiShardResearchStore`] with [`GeniusCorpus`]
/// and verified [`TrustLedger`] state.
pub struct LoadedGeniusCorpus {
    pub store: MultiShardResearchStore,
    pub corpus: GeniusCorpus,
    pub context_map: BTreeMap<u64, [u8; 32]>,
    pub trust_summaries: BTreeMap<u64, TrustSummary>,
    pub ledger_epochs: Option<u64>,
    pub ledger_head_sha256: Option<[u8; 32]>,
    pub min_tier: Option<GeniusTrustTier>,
}

/// Map a Phase G1 [`ResearchRole`] to a Phase G2 [`OccurrenceRole`].
pub fn map_research_role(role: ResearchRole) -> OccurrenceRole {
    match role {
        ResearchRole::Theorem
        | ResearchRole::Lemma
        | ResearchRole::Proposition
        | ResearchRole::Corollary
        | ResearchRole::Prose => OccurrenceRole::Claim,
        ResearchRole::Assumption => OccurrenceRole::StandingAssumption,
        ResearchRole::Definition => OccurrenceRole::Definition,
        ResearchRole::CaseClause => OccurrenceRole::CaseClause,
        ResearchRole::Proof => OccurrenceRole::ProofStep,
        ResearchRole::TableCell => OccurrenceRole::TableCell,
        ResearchRole::ExperimentResult => OccurrenceRole::ExperimentResult,
    }
}

/// Map a Phase G1 [`ResearchDepKind`] to a Phase G2 [`DependencyKind`].
pub fn map_research_dep_kind(kind: ResearchDepKind) -> DependencyKind {
    match kind {
        ResearchDepKind::Requires => DependencyKind::Requires,
        ResearchDepKind::Defines => DependencyKind::Defines,
        ResearchDepKind::CaseOf => DependencyKind::CaseOf,
        ResearchDepKind::ExceptionTo => DependencyKind::ExceptionTo,
        ResearchDepKind::ProofLocal => DependencyKind::ProofLocal,
        ResearchDepKind::RefersTo => DependencyKind::RefersTo,
        ResearchDepKind::TableCondition => DependencyKind::TableCondition,
    }
}

/// Parse a flexible `--scope <k=v,...>` specification, accepting both `slot.dim=val`
/// (e.g. `run.dtype=fp32`), `@slot/dim/val`, and shorthand `dim=val` (`scope.dim=val`).
pub fn parse_flexible_claim_scope(raw: &str) -> Result<ClaimScope, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ClaimScope::empty());
    }
    let mut bindings = Vec::new();
    for part in trimmed.split([',', ';']) {
        for tok in part.split_whitespace() {
            if tok.is_empty() {
                continue;
            }
            if tok.starts_with('@') {
                bindings.push(tok.parse::<ScopeBinding>()?);
            } else if let Some((lhs, val)) = tok.split_once('=') {
                if lhs.contains('.') {
                    bindings.push(tok.parse::<ScopeBinding>()?);
                } else {
                    bindings.push(ScopeBinding::new("scope", lhs, val)?);
                }
            } else {
                return Err(format!("missing '=' in scope binding {tok:?}"));
            }
        }
    }
    ClaimScope::from_bindings(bindings)
}

fn extract_inline_claim_scope(scope_path: &[String], text: &str) -> ClaimScope {
    let mut map: BTreeMap<(String, String), ScopeBinding> = BTreeMap::new();
    for seg in scope_path {
        for tok in seg.split([',', ';', ' ']) {
            let cleaned = tok.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']'));
            if let Ok(sb) = cleaned.parse::<ScopeBinding>() {
                map.entry((sb.slot.clone(), sb.dimension.clone()))
                    .or_insert(sb);
            }
        }
    }
    for raw_tok in text.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| {
            matches!(c, ',' | ';' | '.' | '(' | ')' | '[' | ']' | '"' | '\'')
        });
        if (cleaned.starts_with('@') || cleaned.contains('.')) && (cleaned.contains('=') || cleaned.starts_with('@')) {
            if let Ok(sb) = cleaned.parse::<ScopeBinding>() {
                map.entry((sb.slot.clone(), sb.dimension.clone()))
                    .or_insert(sb);
            }
        }
    }
    ClaimScope::from_bindings(map.into_values()).unwrap_or_default()
}

/// Load a [`MultiShardResearchStore`] from `bpack_path` (respecting `.btomb` and optional live
/// `overlay` tombstones), map all occurrences and dependency edges into [`GeniusCorpus`], and
/// overlay an optional [`TrustLedger`] with `stale_context` invalidation against
/// [`compute_claim_context_sha256`], transitive dependency demotion, and `min_tier` filtering.
pub fn load_genius_corpus_with_trust(
    bpack_path: &Path,
    ledger: Option<&TrustLedger>,
    min_tier: Option<GeniusTrustTier>,
    overlay: Option<&OverlayEngine>,
) -> Result<LoadedGeniusCorpus, String> {
    if let Some(l) = ledger {
        l.verify_chain().map_err(|e| e.to_string())?;
    }

    let store = MultiShardResearchStore::open(bpack_path)?;
    let mut genius_occs = Vec::with_capacity(store.total_occurrences());
    let mut genius_edges = Vec::new();
    let mut occ_doc_map: BTreeMap<u64, String> = BTreeMap::new();

    for shard in &store.shards {
        for doc in &shard.docs {
            for occ in &doc.occurrences {
                let slice = doc
                    .extracted
                    .get(occ.byte_span.0 as usize..occ.byte_span.1 as usize)
                    .ok_or_else(|| {
                        format!(
                            "occurrence {} byte_span out of bounds in `{}`",
                            occ.occ_id, doc.doc_id
                        )
                    })?;
                let is_dead = store.is_dead(occ.occ_id, overlay);
                let claim_scope = extract_inline_claim_scope(&occ.scope_path, slice);
                let g_occ = GeniusOccurrence::new(
                    occ.occ_id,
                    doc.doc_id.clone(),
                    map_research_role(occ.role),
                    slice.to_string(),
                )
                .with_flags(occ.uncertainty_flags)
                .with_scope_path(occ.scope_path.clone())
                .with_scope(claim_scope)
                .with_tombstoned(is_dead);
                occ_doc_map.insert(occ.occ_id, doc.doc_id.clone());
                genius_occs.push(g_occ);
            }
            for edge in &doc.edges {
                genius_edges.push(DependencyEdge::new(
                    edge.from_occ,
                    edge.to_occ,
                    map_research_dep_kind(edge.kind),
                ));
            }
        }
    }

    let mut corpus = GeniusCorpus::build(genius_occs.clone(), genius_edges.clone(), Vec::new());

    // Compute live premise-closure `context_sha256` and prerequisite adjacency map for every occurrence.
    let mut context_map: BTreeMap<u64, [u8; 32]> = BTreeMap::new();
    let mut premise_deps: BTreeMap<OccId, Vec<OccId>> = BTreeMap::new();

    for &oid in &corpus.occurrence_ids() {
        if let Ok(ctx) = compute_claim_context_sha256(&corpus, oid) {
            context_map.insert(oid, ctx);
        }
        let mut prereqs: Vec<u64> = corpus
            .outgoing_edges(oid)
            .iter()
            .filter(|e| e.kind.is_premise_closure() || e.kind == DependencyKind::ExceptionTo)
            .map(|e| e.to_occ)
            .collect();
        prereqs.sort_unstable();
        prereqs.dedup();
        if !prereqs.is_empty() {
            premise_deps.insert(oid, prereqs);
        }
    }

    let mut trust_summaries: BTreeMap<u64, TrustSummary> = BTreeMap::new();
    let (ledger_epochs, ledger_head_sha256) = match ledger {
        Some(l) => {
            let ledger_paper_ids: BTreeSet<String> = l
                .records()
                .iter()
                .filter_map(|r| match &r.target {
                    TrustTarget::PaperId(pid) => Some(pid.clone()),
                    _ => None,
                })
                .collect();

            // Gather latest verifier/artifact metadata per occurrence for active FormalPass/Reproduced.
            let mut latest_formal_meta: BTreeMap<u64, (String, String, ClaimScope, [u8; 32])> =
                BTreeMap::new();
            let mut latest_repro_meta: BTreeMap<u64, (String, String, ClaimScope, [u8; 32])> =
                BTreeMap::new();
            for rec in l.records() {
                if let TrustTarget::ClaimOccurrences {
                    occ_ids,
                    scope,
                    context_sha256,
                } = &rec.target
                {
                    let parsed_scope = parse_flexible_claim_scope(scope).unwrap_or_default();
                    let verifier = rec.actor.canonical_principal_key();
                    if let TrustEventKind::DeterministicReceipt {
                        kind,
                        artifact_sha256,
                        ..
                    } = &rec.kind
                    {
                        let art_hex = hex_encode_32(artifact_sha256);
                        for &oid in occ_ids {
                            if context_map.get(&oid) == Some(context_sha256) {
                                match kind {
                                    DeterministicReceiptKind::FormalPass => {
                                        latest_formal_meta.insert(
                                            oid,
                                            (
                                                verifier.clone(),
                                                art_hex.clone(),
                                                parsed_scope.clone(),
                                                *context_sha256,
                                            ),
                                        );
                                    }
                                    DeterministicReceiptKind::Reproduced => {
                                        latest_repro_meta.insert(
                                            oid,
                                            (
                                                verifier.clone(),
                                                art_hex.clone(),
                                                parsed_scope.clone(),
                                                *context_sha256,
                                            ),
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }

            for (&oid, doc_id) in &occ_doc_map {
                let matched_paper = resolve_ledger_paper_id(&ledger_paper_ids, doc_id);
                let summary = evaluate_claim_with_deps(
                    l,
                    oid,
                    None,
                    context_map.get(&oid),
                    &premise_deps,
                    Some(&context_map),
                    matched_paper.as_deref(),
                );

                if summary.refuted_count > 0 {
                    corpus.record_evidence(EvidenceRecord::new(
                        oid,
                        EvidenceOutcome::CounterexampleFound,
                    ));
                }
                if summary.dispute_count > 0 || !summary.tainted_by_dependencies.is_empty() {
                    corpus.record_evidence(EvidenceRecord::new(oid, EvidenceOutcome::Challenged));
                }
                if summary.check_failed_count > 0 && summary.formal_pass_count == 0 {
                    corpus.record_evidence(EvidenceRecord::new(
                        oid,
                        EvidenceOutcome::EnvFailureRetryable,
                    ));
                }
                if summary.formal_pass_count > 0
                    && !summary.stale_context
                    && summary.stale_dependencies.is_empty()
                    && !summary.disputed_or_refuted
                {
                    let ev = if let Some((ver, art, sc, ctx)) = latest_formal_meta.get(&oid) {
                        EvidenceRecord::new(oid, EvidenceOutcome::FormallyChecked)
                            .with_verifier(ver.clone(), art.clone())
                            .with_scope(sc.clone())
                            .with_context_sha256(*ctx)
                    } else if let Some(&ctx) = context_map.get(&oid) {
                        EvidenceRecord::new(oid, EvidenceOutcome::FormallyChecked)
                            .with_context_sha256(ctx)
                    } else {
                        EvidenceRecord::new(oid, EvidenceOutcome::FormallyChecked)
                    };
                    corpus.record_evidence(ev);
                }
                if summary.reproduced_count > 0
                    && !summary.stale_context
                    && summary.stale_dependencies.is_empty()
                    && !summary.disputed_or_refuted
                {
                    let ev = if let Some((ver, art, sc, ctx)) = latest_repro_meta.get(&oid) {
                        EvidenceRecord::new(oid, EvidenceOutcome::ReproducedUnderScope)
                            .with_verifier(ver.clone(), art.clone())
                            .with_scope(sc.clone())
                            .with_context_sha256(*ctx)
                    } else if let Some(&ctx) = context_map.get(&oid) {
                        EvidenceRecord::new(oid, EvidenceOutcome::ReproducedUnderScope)
                            .with_context_sha256(ctx)
                    } else {
                        EvidenceRecord::new(oid, EvidenceOutcome::ReproducedUnderScope)
                    };
                    corpus.record_evidence(ev);
                }

                trust_summaries.insert(oid, summary);
            }
            (Some(l.head_epoch()), Some(l.head_sha256()))
        }
        None => (None, None),
    };

    // Enforce optional `min_tier` gate (`1` = DeterministicProof, `2` = BackedTrust, `3` = CommunityHype):
    // Only occurrences satisfying `summary.meets_min_tier(req_tier)` may be selected as root claims,
    // while keeping their transitive prerequisite closure alive so atomic premise rendering succeeds.
    if let Some(req_tier) = min_tier {
        let mut qualifying_roots = BTreeSet::new();
        for &oid in &corpus.occurrence_ids() {
            if corpus.is_tombstoned(oid) {
                continue;
            }
            let meets = trust_summaries
                .get(&oid)
                .is_some_and(|s| s.meets_min_tier(req_tier));
            if meets {
                qualifying_roots.insert(oid);
            }
        }

        let mut keep_closure = BTreeSet::new();
        for &root_id in &qualifying_roots {
            if let Ok(closure) = transitive_premise_closure(&corpus, root_id) {
                for nid in closure {
                    if !corpus.is_tombstoned(nid) {
                        keep_closure.insert(nid);
                    }
                }
            }
        }
        // Also retain live TableCondition headers referenced by kept occurrences.
        let snapshot_kept: Vec<u64> = keep_closure.iter().copied().collect();
        for nid in snapshot_kept {
            for edge in corpus.outgoing_edges(nid) {
                if edge.kind == DependencyKind::TableCondition && !corpus.is_tombstoned(edge.to_occ)
                {
                    keep_closure.insert(edge.to_occ);
                }
            }
        }

        let existing_ev: Vec<EvidenceRecord> = corpus
            .occurrence_ids()
            .into_iter()
            .filter(|id| keep_closure.contains(id))
            .flat_map(|id| corpus.active_evidence_for(id).into_iter().cloned().collect::<Vec<_>>())
            .collect();

        let filtered_occs: Vec<GeniusOccurrence> = genius_occs
            .into_iter()
            .map(|mut o| {
                if !keep_closure.contains(&o.occ_id) {
                    o.tombstoned = true;
                } else if !qualifying_roots.contains(&o.occ_id)
                    && o.role != OccurrenceRole::StandingAssumption
                {
                    // Prevent non-qualifying prerequisites from being ranked as standalone root claims
                    // while preserving premise closure lifting and rendering.
                    o.role = OccurrenceRole::StandingAssumption;
                }
                o
            })
            .collect();

        corpus = GeniusCorpus::build(filtered_occs, genius_edges, existing_ev);
    }

    Ok(LoadedGeniusCorpus {
        store,
        corpus,
        context_map,
        trust_summaries,
        ledger_epochs,
        ledger_head_sha256,
        min_tier,
    })
}

/// Load [`LoadedGeniusCorpus`] from on-disk `bpack_path` and optional `ledger_path` (automatically
/// picking up a non-symlink sibling `<pack_stem>.trust.jsonl` when `ledger_path` is `None` and the
/// default sidecar exists).
pub fn load_genius_corpus_from_paths(
    bpack_path: &Path,
    ledger_path: Option<&Path>,
    min_tier: Option<GeniusTrustTier>,
    overlay: Option<&OverlayEngine>,
) -> Result<LoadedGeniusCorpus, String> {
    if let Some(lp) = ledger_path {
        let ledger = TrustLedger::open_jsonl(lp).map_err(|e| e.to_string())?;
        return load_genius_corpus_with_trust(bpack_path, Some(&ledger), min_tier, overlay);
    }
    let default_lp = default_trust_ledger_path(bpack_path);
    if let Ok(meta) = fs::symlink_metadata(&default_lp) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing symlink default trust ledger `{}`",
                default_lp.display()
            ));
        }
        if meta.is_file() {
            let ledger = TrustLedger::open_jsonl(&default_lp).map_err(|e| e.to_string())?;
            return load_genius_corpus_with_trust(bpack_path, Some(&ledger), min_tier, overlay);
        }
    }
    load_genius_corpus_with_trust(bpack_path, None, min_tier, overlay)
}

fn resolve_ledger_paper_id(ledger_paper_ids: &BTreeSet<String>, doc_id: &str) -> Option<String> {
    if ledger_paper_ids.contains(doc_id) {
        return Some(doc_id.to_string());
    }
    let file_name = doc_id.rsplit('/').next().unwrap_or(doc_id);
    let stem = file_name
        .rsplit_once('.')
        .map(|(s, _)| s)
        .unwrap_or(file_name);
    if ledger_paper_ids.contains(stem) {
        return Some(stem.to_string());
    }
    let or_prefixed = format!("openreview:{stem}");
    if ledger_paper_ids.contains(&or_prefixed) {
        return Some(or_prefixed);
    }
    let arxiv_prefixed = format!("arxiv:{stem}");
    if ledger_paper_ids.contains(&arxiv_prefixed) {
        return Some(arxiv_prefixed);
    }
    None
}

// ---------------------------------------------------------------------------
// 3. Shared Execution Kernels for Query, Compose, Frontier, & Lean Audit
// ---------------------------------------------------------------------------

fn role_label(role: OccurrenceRole) -> &'static str {
    match role {
        OccurrenceRole::Claim => "claim",
        OccurrenceRole::StandingAssumption => "assumption",
        OccurrenceRole::Definition => "definition",
        OccurrenceRole::CaseClause => "case_clause",
        OccurrenceRole::ProofStep => "proof_step",
        OccurrenceRole::TableCell => "table_cell",
        OccurrenceRole::ExperimentResult => "experiment_result",
    }
}

/// Run 4-mode strict token-budget packing over [`LoadedGeniusCorpus`] and format both the
/// [`GeniusPackResult`] and structured JSON output shared by CLI `genius-query` and MCP `babelea_genius_query`.
pub fn execute_genius_query<T: Tokenizer>(
    loaded: &LoadedGeniusCorpus,
    query: &str,
    options: &GeniusPackOptions,
    tok: &T,
) -> (GeniusPackResult, JsonVal) {
    let packed = pack_genius_query(&loaded.corpus, query, options, tok);

    let claims_json: Vec<JsonVal> = packed
        .included_occ_ids
        .iter()
        .filter_map(|&oid| {
            let occ = loaded.corpus.get_occurrence(oid)?;
            let ctx_hex = loaded
                .context_map
                .get(&oid)
                .map(hex_encode_32)
                .map(JsonVal::Str)
                .unwrap_or(JsonVal::Null);
            let summary = loaded.trust_summaries.get(&oid);
            let eff_tier = summary
                .and_then(|s| s.effective_tier)
                .map(|t| JsonVal::UInt(t.as_u8() as u64))
                .unwrap_or(JsonVal::Null);
            Ok::<JsonVal, ()>(obj(vec![
                ("context_sha256", ctx_hex),
                ("doc_id", JsonVal::Str(occ.doc_id.clone())),
                ("effective_tier", eff_tier),
                ("occ_id", JsonVal::UInt(oid)),
                (
                    "proof_eligible",
                    JsonVal::Bool(loaded.corpus.is_proof_eligible(oid)),
                ),
                ("role", JsonVal::Str(role_label(occ.role).to_string())),
                ("scope", JsonVal::Str(occ.scope.to_string())),
                ("text", JsonVal::Str(occ.text.clone())),
                (
                    "uncertainty_flags",
                    JsonVal::UInt(occ.uncertainty_flags as u64),
                ),
            ]))
            .ok()
        })
        .collect();

    let payload = obj(vec![
        ("budget_tokens", JsonVal::UInt(packed.budget_tokens as u64)),
        ("claims", JsonVal::Arr(claims_json)),
        (
            "included_occ_ids",
            JsonVal::Arr(
                packed
                    .included_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "ledger_epochs",
            loaded
                .ledger_epochs
                .map(JsonVal::UInt)
                .unwrap_or(JsonVal::Null),
        ),
        (
            "ledger_head_sha256",
            loaded
                .ledger_head_sha256
                .as_ref()
                .map(hex_encode_32)
                .map(JsonVal::Str)
                .unwrap_or(JsonVal::Null),
        ),
        (
            "min_tier",
            loaded
                .min_tier
                .map(|t| JsonVal::UInt(t.as_u8() as u64))
                .unwrap_or(JsonVal::Null),
        ),
        ("mode", JsonVal::Str(packed.mode.as_str().to_string())),
        ("query", JsonVal::Str(query.to_string())),
        ("rendered", JsonVal::Str(packed.rendered.clone())),
        ("scope", JsonVal::Str(options.required_scope.to_string())),
        (
            "selected_claim_ids",
            JsonVal::Arr(
                packed
                    .selected_claim_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "skipped_over_budget_ids",
            JsonVal::Arr(
                packed
                    .skipped_over_budget_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        ("top_k", JsonVal::UInt(options.top_k as u64)),
        ("used_tokens", JsonVal::UInt(packed.used_tokens as u64)),
    ]);

    (packed, payload)
}

/// Parse a comma-separated list of decimal or `0x`-prefixed 64-bit occurrence IDs.
pub fn parse_occ_id_csv(raw: &str, field: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let id = parse_occ_id(t).ok_or_else(|| {
            format!("invalid {field} '{t}': expected unsigned 64-bit decimal or 0x hex integer")
        })?;
        out.push(id);
    }
    if out.is_empty() {
        return Err(format!("missing non-empty {field}"));
    }
    Ok(out)
}

/// Parse an occurrence ID from a [`JsonVal`] (`UInt`, integer `Num`, or decimal/`0x` hex `Str`).
pub fn parse_occ_id_json(val: &JsonVal, field: &str) -> Result<u64, String> {
    match val {
        JsonVal::UInt(u) => Ok(*u),
        JsonVal::Num(n)
            if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= (u64::MAX as f64) =>
        {
            Ok(*n as u64)
        }
        JsonVal::Str(s) => parse_occ_id(s.trim()).ok_or_else(|| {
            format!("invalid {field} '{s}': expected unsigned 64-bit integer")
        }),
        _ => Err(format!(
            "invalid {field}: expected unsigned 64-bit integer or string"
        )),
    }
}

fn parse_single_scoped_var(val: &JsonVal) -> Result<ScopedVar, String> {
    match val {
        JsonVal::Str(s) => {
            let (occ_s, sym) = s.trim().split_once(':').ok_or_else(|| {
                format!("invalid alias spec '{s}': expected '<occ_id>:<symbol>'")
            })?;
            let occ = parse_occ_id(occ_s.trim()).ok_or_else(|| {
                format!("invalid occ_id '{occ_s}' in alias spec '{s}'")
            })?;
            if sym.trim().is_empty() {
                return Err(format!("empty symbol in alias spec '{s}'"));
            }
            Ok(ScopedVar::new(occ, sym.trim()))
        }
        JsonVal::Arr(pair) if pair.len() == 2 => {
            let occ = parse_occ_id_json(&pair[0], "alias[0]")?;
            let sym = pair[1]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "alias[1] symbol must be a non-empty string".to_string())?;
            Ok(ScopedVar::new(occ, sym))
        }
        JsonVal::Obj(m) => {
            let occ_val = m
                .get("occ")
                .or_else(|| m.get("occ_id"))
                .or_else(|| m.get("binder_occ"))
                .ok_or_else(|| "alias object missing 'occ' / 'binder_occ'".to_string())?;
            let occ = parse_occ_id_json(occ_val, "alias.occ")?;
            let sym = m
                .get("symbol")
                .or_else(|| m.get("var"))
                .or_else(|| m.get("name"))
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "alias object missing non-empty 'symbol'".to_string())?;
            Ok(ScopedVar::new(occ, sym))
        }
        _ => Err(
            "invalid alias item: expected '{\"occ\":id,\"symbol\":\"x\"}', '[id,\"x\"]', or '\"id:x\"'"
                .to_string(),
        ),
    }
}

fn is_single_var_shape(val: &JsonVal) -> bool {
    match val {
        JsonVal::Str(_) | JsonVal::Obj(_) => true,
        JsonVal::Arr(items) => {
            items.len() == 2
                && (matches!(items[0], JsonVal::UInt(_) | JsonVal::Num(_))
                    || items[0]
                        .as_str()
                        .is_some_and(|s| parse_occ_id(s.trim()).is_some()))
                && items[1]
                    .as_str()
                    .is_some_and(|s| !s.contains(':') && parse_occ_id(s.trim()).is_none())
        }
        _ => false,
    }
}

/// Parse cross-paper variable alias equivalence groups from [`JsonVal`] (accepting JSON strings,
/// nested group arrays `[[{"occ":1,"symbol":"x"},{"occ":2,"symbol":"y"}]]`, `[["1:x","2:y"]]`,
/// `[[[1,"x"],[2,"y"]]]`, or a single flat group `[{"occ":1,"symbol":"x"},{"occ":2,"symbol":"y"}]`).
pub fn parse_compose_aliases_json(val: &JsonVal) -> Result<Vec<Vec<ScopedVar>>, String> {
    if matches!(val, JsonVal::Null) {
        return Ok(Vec::new());
    }
    if let Some(raw_s) = val.as_str() {
        if raw_s.trim().is_empty() {
            return Ok(Vec::new());
        }
        let parsed = parse_json(raw_s.trim())
            .map_err(|e| format!("invalid aliases JSON: {e}"))?;
        return parse_compose_aliases_json(&parsed);
    }
    let arr = val
        .as_arr()
        .ok_or_else(|| "aliases must be a JSON array of equivalence groups".to_string())?;
    if arr.is_empty() {
        return Ok(Vec::new());
    }
    if arr.iter().all(is_single_var_shape) {
        let mut group = Vec::with_capacity(arr.len());
        for item in arr {
            group.push(parse_single_scoped_var(item)?);
        }
        return Ok(vec![group]);
    }

    let mut groups = Vec::with_capacity(arr.len());
    for g_val in arr {
        let g_arr = g_val
            .as_arr()
            .ok_or_else(|| "each alias equivalence group must be a JSON array".to_string())?;
        let mut group = Vec::with_capacity(g_arr.len());
        for item in g_arr {
            group.push(parse_single_scoped_var(item)?);
        }
        groups.push(group);
    }
    Ok(groups)
}

/// Parse extra per-occurrence scope bindings from [`JsonVal`] (accepting JSON strings,
/// `{"<occ_id>": "run.dtype=fp32"}` maps, `[{"occ": 1, "scope": "run.dtype=fp32"}]` arrays,
/// or `["1:run.dtype=fp32"]` strings).
pub fn parse_compose_scopes_json(val: &JsonVal) -> Result<Vec<(u64, ScopeBinding)>, String> {
    if matches!(val, JsonVal::Null) {
        return Ok(Vec::new());
    }
    if let Some(raw_s) = val.as_str() {
        if raw_s.trim().is_empty() {
            return Ok(Vec::new());
        }
        let parsed =
            parse_json(raw_s.trim()).map_err(|e| format!("invalid scopes JSON: {e}"))?;
        return parse_compose_scopes_json(&parsed);
    }

    let mut out = Vec::new();
    if let Some(map) = val.as_obj() {
        for (k, v) in map {
            let occ = parse_occ_id(k.trim())
                .ok_or_else(|| format!("invalid occ_id key '{k}' in scopes object"))?;
            if let Some(s) = v.as_str() {
                for b in parse_flexible_claim_scope(s)?.bindings() {
                    out.push((occ, b.clone()));
                }
            } else if let Some(arr) = v.as_arr() {
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        format!("scopes['{k}'] array items must be scope strings")
                    })?;
                    for b in parse_flexible_claim_scope(s)?.bindings() {
                        out.push((occ, b.clone()));
                    }
                }
            } else {
                return Err(format!(
                    "scopes['{k}'] must be a scope string or array of scope strings"
                ));
            }
        }
        return Ok(out);
    }

    if let Some(arr) = val.as_arr() {
        for item in arr {
            match item {
                JsonVal::Str(s) => {
                    let (occ_s, sc_s) = s.trim().split_once(':').ok_or_else(|| {
                        format!("invalid scope entry '{s}': expected '<occ_id>:<k=v>'")
                    })?;
                    let occ = parse_occ_id(occ_s.trim())
                        .ok_or_else(|| format!("invalid occ_id in scope entry '{s}'"))?;
                    for b in parse_flexible_claim_scope(sc_s)?.bindings() {
                        out.push((occ, b.clone()));
                    }
                }
                JsonVal::Arr(pair) if pair.len() == 2 => {
                    let occ = parse_occ_id_json(&pair[0], "scopes[0]")?;
                    let sc_s = pair[1]
                        .as_str()
                        .ok_or_else(|| "scopes[1] must be a scope string".to_string())?;
                    for b in parse_flexible_claim_scope(sc_s)?.bindings() {
                        out.push((occ, b.clone()));
                    }
                }
                JsonVal::Obj(m) => {
                    let occ_val = m
                        .get("occ")
                        .or_else(|| m.get("occ_id"))
                        .ok_or_else(|| "scope object missing 'occ'".to_string())?;
                    let occ = parse_occ_id_json(occ_val, "scope.occ")?;
                    let sc_s = m
                        .get("scope")
                        .or_else(|| m.get("binding"))
                        .and_then(JsonVal::as_str)
                        .ok_or_else(|| "scope object missing string 'scope'".to_string())?;
                    for b in parse_flexible_claim_scope(sc_s)?.bindings() {
                        out.push((occ, b.clone()));
                    }
                }
                _ => {
                    return Err(
                        "invalid scopes element: expected object, [occ, scope], or 'occ:scope'"
                            .to_string(),
                    )
                }
            }
        }
        return Ok(out);
    }

    Err("scopes must be a JSON object or array".to_string())
}

/// Run cross-paper premise composition & Babelea Sigma MUC extraction over [`LoadedGeniusCorpus`].
pub fn execute_genius_compose(
    loaded: &LoadedGeniusCorpus,
    roots: &[u64],
    aliases_val: Option<&JsonVal>,
    scopes_val: Option<&JsonVal>,
) -> Result<(PremiseCheckReport, JsonVal), String> {
    let aliases = match aliases_val {
        Some(v) => parse_compose_aliases_json(v)?,
        None => Vec::new(),
    };
    let extra_scopes = match scopes_val {
        Some(v) => parse_compose_scopes_json(v)?,
        None => Vec::new(),
    };

    let req = PremiseCheckRequest {
        root_occ_ids: roots.to_vec(),
        aliases,
        extra_scopes,
        extra_requires: Vec::new(),
    };
    let report = check_cross_paper_premises(&loaded.corpus, &req).map_err(|e| e.to_string())?;

    let status_str = match report.status {
        PremiseSatStatus::SatFragment => "sat_fragment",
        PremiseSatStatus::Unsat => "unsat",
        PremiseSatStatus::Unknown => "unknown",
    };

    let payload = obj(vec![
        (
            "closure_occ_ids",
            JsonVal::Arr(
                report
                    .closure_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "is_unsat",
            JsonVal::Bool(report.status == PremiseSatStatus::Unsat),
        ),
        (
            "muc_occ_ids",
            JsonVal::Arr(
                report
                    .muc_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "roots",
            JsonVal::Arr(roots.iter().map(|&id| JsonVal::UInt(id)).collect()),
        ),
        (
            "sigma_trace",
            match &report.sigma_trace {
                Some(t) => JsonVal::Str(t.clone()),
                None => JsonVal::Null,
            },
        ),
        ("status", JsonVal::Str(status_str.to_string())),
        (
            "unmapped_vars",
            JsonVal::Arr(
                report
                    .unmapped_vars
                    .iter()
                    .map(|v| {
                        obj(vec![
                            ("binder_occ", JsonVal::UInt(v.binder_occ)),
                            ("symbol", JsonVal::Str(v.symbol.clone())),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "unsat_kind",
            match &report.unsat_kind {
                Some(k) => JsonVal::Str(format!("{k:?}")),
                None => JsonVal::Null,
            },
        ),
        (
            "unsupported_occ_ids",
            JsonVal::Arr(
                report
                    .unsupported_occ_ids
                    .iter()
                    .map(|(id, reason)| {
                        obj(vec![
                            ("occ_id", JsonVal::UInt(*id)),
                            ("reason", JsonVal::Str((*reason).to_string())),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]);

    Ok((report, payload))
}

/// Run diamond-DAG verification frontier analysis over [`LoadedGeniusCorpus`].
pub fn execute_genius_frontier(
    loaded: &LoadedGeniusCorpus,
    targets: &[u64],
    limit: usize,
) -> Result<(FrontierReport, JsonVal), String> {
    let report =
        compute_corpus_frontier(&loaded.corpus, targets, limit).map_err(|e| e.to_string())?;

    let actions_json: Vec<JsonVal> = report
        .actions
        .iter()
        .map(|a| {
            let text = loaded
                .corpus
                .get_occurrence(a.occ_id)
                .map(|o| o.text.clone())
                .unwrap_or_default();
            let ctx_hex = loaded
                .context_map
                .get(&a.occ_id)
                .map(hex_encode_32)
                .map(JsonVal::Str)
                .unwrap_or(JsonVal::Null);
            obj(vec![
                ("action_kind", JsonVal::Str(a.action_kind.to_string())),
                ("context_sha256", ctx_hex),
                ("doc_id", JsonVal::Str(a.doc_id.clone())),
                ("newly_ready", JsonVal::UInt(a.newly_ready as u64)),
                ("occ_id", JsonVal::UInt(a.occ_id)),
                ("restored", JsonVal::UInt(a.restored as u64)),
                ("role", JsonVal::Str(role_label(a.role).to_string())),
                ("text", JsonVal::Str(text)),
            ])
        })
        .collect();

    let payload = obj(vec![
        ("actions", JsonVal::Arr(actions_json)),
        (
            "ledger_epochs",
            loaded
                .ledger_epochs
                .map(JsonVal::UInt)
                .unwrap_or(JsonVal::Null),
        ),
        (
            "ledger_head_sha256",
            loaded
                .ledger_head_sha256
                .as_ref()
                .map(hex_encode_32)
                .map(JsonVal::Str)
                .unwrap_or(JsonVal::Null),
        ),
        (
            "threatened_occ_ids",
            JsonVal::Arr(
                report
                    .threatened_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "unsupported_occ_ids",
            JsonVal::Arr(
                report
                    .unsupported_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
        (
            "vacuous_occ_ids",
            JsonVal::Arr(
                report
                    .vacuous_occ_ids
                    .iter()
                    .map(|&id| JsonVal::UInt(id))
                    .collect(),
            ),
        ),
    ]);

    Ok((report, payload))
}

/// Request parameters for `babelea genius-audit-lean` ([`execute_genius_audit_lean`]).
#[derive(Clone, Debug)]
pub struct GeniusLeanAuditRequest {
    pub module_name: String,
    pub decl_name: String,
    pub lean_bin: PathBuf,
    pub work_dir: Option<PathBuf>,
    pub ledger_path: Option<PathBuf>,
    pub occ_ids: Vec<u64>,
    pub context_sha256: Option<[u8; 32]>,
    pub scope: String,
}

/// Output of [`execute_genius_audit_lean`].
#[derive(Clone, Debug)]
pub struct GeniusLeanAuditOutput {
    pub receipt: AxiomAuditReceipt,
    pub ledger_mutation: Option<TrustMutationOutput>,
}

impl GeniusLeanAuditOutput {
    pub fn to_json(&self) -> JsonVal {
        let mut map = self
            .receipt
            .to_json()
            .as_obj()
            .cloned()
            .unwrap_or_default();
        map.insert(
            "formal_pass".to_string(),
            JsonVal::Bool(self.receipt.outcome.is_formal_pass()),
        );
        map.insert(
            "ledger_mutation".to_string(),
            match &self.ledger_mutation {
                Some(m) => m.to_json(),
                None => JsonVal::Null,
            },
        );
        JsonVal::Obj(map)
    }
}

/// Execute Lean 4 `#print axioms <DeclName>` verification via [`KernelAxiomAuditor`] and
/// optionally record the Tier-1 `FormalPass` (or `CheckFailed`) deterministic receipt into
/// `TrustLedger` `.jsonl`.
pub fn execute_genius_audit_lean(
    req: &GeniusLeanAuditRequest,
) -> Result<GeniusLeanAuditOutput, String> {
    if req.ledger_path.is_some() {
        if req.occ_ids.is_empty() {
            return Err(
                "genius-audit-lean with --ledger requires --occ <id[,id2...]>"
                    .to_string(),
            );
        }
        if req.context_sha256.is_none() {
            return Err(
                "genius-audit-lean with --ledger requires --context-sha256 <64-hex>"
                    .to_string(),
            );
        }
    }

    let auditor_cfg = KernelAuditorConfig {
        lean_bin: req.lean_bin.clone(),
        work_dir: req.work_dir.clone(),
        ..KernelAuditorConfig::default()
    };
    let auditor = KernelAxiomAuditor::with_config(auditor_cfg);
    let receipt = auditor
        .audit_declaration(&req.module_name, &req.decl_name)
        .map_err(|e| e.to_string())?;
    if !receipt.verify_commitment() {
        return Err("internal error: Lean AxiomAuditReceipt commitment check failed".into());
    }

    let ledger_mutation = if let Some(lpath) = &req.ledger_path {
        let ctx = req.context_sha256.expect("checked above");
        let outcome = match &receipt.outcome {
            FormalKernelOutcome::FormalPass => DeterministicReceiptKind::FormalPass,
            FormalKernelOutcome::Rejected { .. } => DeterministicReceiptKind::CheckFailed,
        };
        let actor = ActorIdentity::new(
            "lean4-kernel",
            "babelea-lean-auditor",
            None,
            ActorRole::HostVerifier,
        )
        .map_err(|e| e.to_string())?;
        let scope = if req.scope.trim().is_empty() {
            DEFAULT_CLAIM_SCOPE.to_string()
        } else {
            req.scope.trim().to_string()
        };
        let host_req = HostVerifyReceiptRequest {
            occ_ids: req.occ_ids.clone(),
            scope,
            context_sha256: ctx,
            actor,
            outcome,
            plan_sha256: receipt.harness_sha256,
            artifact_sha256: receipt.receipt_commitment_sha256,
        };
        let mut_out = apply_host_verify_receipt_file(lpath, &host_req)
            .map_err(|e| e.to_string())?;
        Some(mut_out)
    } else {
        None
    };

    Ok(GeniusLeanAuditOutput {
        receipt,
        ledger_mutation,
    })
}

// ---------------------------------------------------------------------------
// 4. Hosted Gateway Loader & Bootstrap (`genius-serve-hosted`)
// ---------------------------------------------------------------------------

/// Configuration for [`start_hosted_gateway_from_packs`].
#[derive(Clone, Debug)]
pub struct HostedServeOptions {
    pub bpack_paths: Vec<PathBuf>,
    pub bind_addr: String,
    pub ledger_path: Option<PathBuf>,
    pub auth_secret: Vec<u8>,
    pub worker_threads: usize,
    pub rate_capacity: u32,
    pub rate_refill_per_sec: f64,
}

impl HostedServeOptions {
    pub fn new(bpack_paths: Vec<PathBuf>, auth_secret: Vec<u8>) -> Self {
        let def = GatewayConfig::default();
        Self {
            bpack_paths,
            bind_addr: "127.0.0.1:0".to_string(),
            ledger_path: None,
            auth_secret,
            worker_threads: def.worker_threads,
            rate_capacity: def.rate_limit.capacity,
            rate_refill_per_sec: def.rate_limit.refill_per_sec,
        }
    }
}

/// Fail-closed HMAC secret loader for `babelea genius-serve-hosted --secret-env <ENV_VAR>`.
pub fn resolve_hosted_secret_from_env(env_var: &str) -> Result<Vec<u8>, String> {
    let var_name = env_var.trim();
    if var_name.is_empty() {
        return Err("--secret-env variable name must not be empty".to_string());
    }
    let val = std::env::var(var_name).map_err(|_| {
        format!(
            "missing required HMAC secret environment variable '{var_name}' (refusing to start hosted gateway without secret)"
        )
    })?;
    if val.trim().is_empty() {
        return Err(format!(
            "HMAC secret environment variable '{var_name}' is empty (refusing to start hosted gateway with empty secret)"
        ));
    }
    if val.trim().len() < 16 {
        return Err(format!(
            "HMAC secret environment variable '{var_name}' must be at least 16 bytes for HS256 security"
        ));
    }
    Ok(val.into_bytes())
}

struct PendingHostedVote {
    provider: AuthProvider,
    principal_id: String,
    verified_org: Option<String>,
    body_json: JsonVal,
}

/// Build a [`HostedState`] from one or more `.bpack` (+ `.bsrc` / `.bres`) shards and seed
/// Tier-1 verification receipts + OpenReview peer-review baselines from an optional [`TrustLedger`].
pub fn build_hosted_state_from_packs(
    opts: &HostedServeOptions,
) -> Result<Arc<HostedState>, String> {
    let (state, _) = build_hosted_state_and_votes(opts)?;
    Ok(state)
}

fn build_hosted_state_and_votes(
    opts: &HostedServeOptions,
) -> Result<(Arc<HostedState>, Vec<PendingHostedVote>), String> {
    if opts.bpack_paths.is_empty() {
        return Err("at least one .bpack path is required for hosted gateway".to_string());
    }
    if opts.auth_secret.is_empty() {
        return Err("hosted gateway auth_secret must not be empty".to_string());
    }

    let ledger_opt = match &opts.ledger_path {
        Some(lp) => Some(TrustLedger::open_jsonl(lp).map_err(|e| e.to_string())?),
        None => None,
    };

    let mut hosted_shards = Vec::with_capacity(opts.bpack_paths.len());
    let mut occ_to_doc: BTreeMap<u64, String> = BTreeMap::new();
    let mut live_ctx_map: BTreeMap<u64, [u8; 32]> = BTreeMap::new();
    let mut has_any_bres = false;

    for (idx, bp_path) in opts.bpack_paths.iter().enumerate() {
        if !bp_path.is_file() {
            return Err(format!(
                "hosted .bpack shard `{}` does not exist",
                bp_path.display()
            ));
        }
        let engine = OverlayEngine::open(bp_path, None)
            .map_err(|e| format!("failed to open `{}`: {e}", bp_path.display()))?;
        let stem = bp_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("shard");
        let shard_id = format!("shard-{idx}-{stem}");
        hosted_shards.push(HostedShard::new(shard_id, Arc::new(RwLock::new(engine))));

        if bp_path.with_extension("bres").is_file() || manifest_path_for(bp_path).is_file() {
            has_any_bres = true;
            let loaded = load_genius_corpus_with_trust(bp_path, None, None, None)?;
            for oid in loaded.corpus.occurrence_ids() {
                if let Some(occ) = loaded.corpus.get_occurrence(oid) {
                    occ_to_doc.insert(oid, occ.doc_id.clone());
                }
            }
            live_ctx_map.extend(loaded.context_map);
        }
    }

    let gw_cfg = GatewayConfig {
        bind_addr: opts.bind_addr.clone(),
        worker_threads: opts.worker_threads.max(1),
        rate_limit: RateLimitConfig {
            capacity: opts.rate_capacity.max(1),
            refill_per_sec: opts.rate_refill_per_sec.max(0.0),
            ..RateLimitConfig::default()
        },
        auth_secret: opts.auth_secret.clone(),
        ..GatewayConfig::default()
    };

    let state = Arc::new(HostedState::new(hosted_shards, gw_cfg));
    let mut pending_votes = Vec::new();

    if let Some(ledger) = &ledger_opt {
        seed_trust_ledger_into_hosted_state(
            &state,
            ledger,
            &occ_to_doc,
            if has_any_bres {
                Some(&live_ctx_map)
            } else {
                None
            },
            &mut pending_votes,
        )?;
    }

    Ok((state, pending_votes))
}

/// Start a live [`HostedGateway`] from one or more `.bpack` (+ `.bsrc` / `.bres`) shards and an
/// optional [`TrustLedger`] `.jsonl` file, seeding all Tier-1 receipts, OpenReview peer-review
/// baselines, and Tier-2/3 votes into [`HostedState`].
pub fn start_hosted_gateway_from_packs(
    opts: &HostedServeOptions,
) -> Result<HostedGateway, String> {
    let (state, pending_votes) = build_hosted_state_and_votes(opts)?;
    if !pending_votes.is_empty() {
        let now_unix = state.now_unix().max(1_700_000_000);
        for pv in &pending_votes {
            seed_pending_vote_in_memory(&state, now_unix, pv)?;
        }
    }
    HostedGateway::start_with_state(state)
        .map_err(|e| format!("failed to bind hosted gateway on `{}`: {e}", opts.bind_addr))
}

fn map_actor_provider(raw: &str) -> AuthProvider {
    AuthProvider::parse(raw).unwrap_or(AuthProvider::GitHub)
}

fn seed_trust_ledger_into_hosted_state(
    state: &HostedState,
    ledger: &TrustLedger,
    occ_to_doc: &BTreeMap<u64, String>,
    live_ctx_map: Option<&BTreeMap<u64, [u8; 32]>>,
    pending_votes: &mut Vec<PendingHostedVote>,
) -> Result<(), String> {
    ledger.verify_chain().map_err(|e| e.to_string())?;

    // Aggregate per-paper OpenReview baselines (`paper_id -> (venue, decision, ratings_vec)`).
    let mut paper_reviews: BTreeMap<String, (String, String, BTreeMap<String, f64>)> =
        BTreeMap::new();

    for rec in ledger.records() {
        match &rec.target {
            TrustTarget::PaperId(paper_id) => match &rec.kind {
                TrustEventKind::PeerReviewBaseline {
                    venue,
                    rating,
                    decision,
                    ..
                } => {
                    let entry = paper_reviews.entry(paper_id.clone()).or_insert_with(|| {
                        (venue.clone(), decision.clone(), BTreeMap::new())
                    });
                    entry.0 = venue.clone();
                    entry.1 = decision.clone();
                    entry
                        .2
                        .insert(rec.actor.canonical_principal_key(), rating.clamp(0.0, 10.0));
                }
                TrustEventKind::BackedEndorsement {
                    artifact_sha256,
                    repo_commit,
                    note,
                } => {
                    pending_votes.push(PendingHostedVote {
                        provider: map_actor_provider(&rec.actor.provider),
                        principal_id: sanitize_principal(&rec.actor.principal_id),
                        verified_org: rec.actor.org_domain.clone(),
                        body_json: obj(vec![
                            (
                                "artifact_sha256",
                                JsonVal::Str(hex_encode_32(artifact_sha256)),
                            ),
                            ("kind", JsonVal::Str("BackedEndorsement".to_string())),
                            (
                                "note",
                                note.clone().map(JsonVal::Str).unwrap_or(JsonVal::Null),
                            ),
                            ("paper_id", JsonVal::Str(paper_id.clone())),
                            (
                                "repo_or_log_ref",
                                JsonVal::Str(
                                    repo_commit
                                        .clone()
                                        .unwrap_or_else(|| "trust-ledger-seed".to_string()),
                                ),
                            ),
                        ]),
                    });
                }
                TrustEventKind::LightweightUpvote => {
                    pending_votes.push(PendingHostedVote {
                        provider: map_actor_provider(&rec.actor.provider),
                        principal_id: sanitize_principal(&rec.actor.principal_id),
                        verified_org: rec.actor.org_domain.clone(),
                        body_json: obj(vec![
                            ("kind", JsonVal::Str("Upvote".to_string())),
                            ("paper_id", JsonVal::Str(paper_id.clone())),
                        ]),
                    });
                }
                _ => {}
            },
            TrustTarget::ClaimOccurrences {
                occ_ids,
                context_sha256,
                ..
            } => {
                for &oid in occ_ids {
                    if let Some(ctx_map) = live_ctx_map {
                        if let Some(live_ctx) = ctx_map.get(&oid) {
                            if live_ctx != context_sha256 {
                                // Skip stale receipts whose premise closure drifted.
                                continue;
                            }
                        }
                    }
                    let paper_id = occ_to_doc
                        .get(&oid)
                        .cloned()
                        .unwrap_or_else(|| "corpus".to_string());
                    let occ_str = oid.to_string();

                    match &rec.kind {
                        TrustEventKind::DeterministicReceipt {
                            kind,
                            artifact_sha256,
                            ..
                        } => match kind {
                            DeterministicReceiptKind::FormalPass => {
                                let target = VoteTarget::claim(&paper_id, &occ_str)
                                    .map_err(|e| e.to_string())?;
                                state.seed_tier1_receipt(Tier1Receipt {
                                    target,
                                    artifact_sha256: *artifact_sha256,
                                    kind: Tier1ReceiptKind::FormalProof {
                                        verifier: rec.actor.canonical_principal_key(),
                                        axiom_clean: true,
                                    },
                                    recorded_at_unix: state.now_unix(),
                                });
                            }
                            DeterministicReceiptKind::Reproduced => {
                                let target = VoteTarget::claim(&paper_id, &occ_str)
                                    .map_err(|e| e.to_string())?;
                                state.seed_tier1_receipt(Tier1Receipt {
                                    target,
                                    artifact_sha256: *artifact_sha256,
                                    kind: Tier1ReceiptKind::Reproduction {
                                        runner_ref: rec.actor.canonical_principal_key(),
                                    },
                                    recorded_at_unix: state.now_unix(),
                                });
                            }
                            DeterministicReceiptKind::CheckFailed => {
                                let target = VoteTarget::claim(&paper_id, &occ_str)
                                    .map_err(|e| e.to_string())?;
                                state.seed_tier1_receipt(Tier1Receipt {
                                    target,
                                    artifact_sha256: *artifact_sha256,
                                    kind: Tier1ReceiptKind::FormalProof {
                                        verifier: rec.actor.canonical_principal_key(),
                                        axiom_clean: false,
                                    },
                                    recorded_at_unix: state.now_unix(),
                                });
                            }
                            DeterministicReceiptKind::Refuted => {
                                pending_votes.push(PendingHostedVote {
                                    provider: AuthProvider::GitHub,
                                    principal_id: format!(
                                        "host-refute-{}",
                                        sanitize_principal(&rec.actor.principal_id)
                                    ),
                                    verified_org: rec.actor.org_domain.clone(),
                                    body_json: obj(vec![
                                        (
                                            "artifact_sha256",
                                            JsonVal::Str(hex_encode_32(artifact_sha256)),
                                        ),
                                        (
                                            "counterexample_note",
                                            JsonVal::Str(
                                                "Tier-1 deterministic refutation receipt"
                                                    .to_string(),
                                            ),
                                        ),
                                        ("kind", JsonVal::Str("BackedDispute".to_string())),
                                        ("occ_id", JsonVal::Str(occ_str)),
                                        ("paper_id", JsonVal::Str(paper_id)),
                                    ]),
                                });
                            }
                        },
                        TrustEventKind::BackedEndorsement {
                            artifact_sha256,
                            repo_commit,
                            note,
                        } => {
                            pending_votes.push(PendingHostedVote {
                                provider: map_actor_provider(&rec.actor.provider),
                                principal_id: sanitize_principal(&rec.actor.principal_id),
                                verified_org: rec.actor.org_domain.clone(),
                                body_json: obj(vec![
                                    (
                                        "artifact_sha256",
                                        JsonVal::Str(hex_encode_32(artifact_sha256)),
                                    ),
                                    ("kind", JsonVal::Str("BackedEndorsement".to_string())),
                                    (
                                        "note",
                                        note.clone().map(JsonVal::Str).unwrap_or(JsonVal::Null),
                                    ),
                                    ("occ_id", JsonVal::Str(occ_str)),
                                    ("paper_id", JsonVal::Str(paper_id)),
                                    (
                                        "repo_or_log_ref",
                                        JsonVal::Str(
                                            repo_commit
                                                .clone()
                                                .unwrap_or_else(|| "trust-ledger-seed".to_string()),
                                        ),
                                    ),
                                ]),
                            });
                        }
                        TrustEventKind::BackedDispute {
                            counterexample_span,
                            artifact_sha256,
                            note,
                        } => {
                            pending_votes.push(PendingHostedVote {
                                provider: map_actor_provider(&rec.actor.provider),
                                principal_id: sanitize_principal(&rec.actor.principal_id),
                                verified_org: rec.actor.org_domain.clone(),
                                body_json: obj(vec![
                                    (
                                        "artifact_sha256",
                                        artifact_sha256
                                            .as_ref()
                                            .map(hex_encode_32)
                                            .map(JsonVal::Str)
                                            .unwrap_or(JsonVal::Null),
                                    ),
                                    (
                                        "counterexample_note",
                                        JsonVal::Str(note.clone().unwrap_or_else(|| {
                                            "Backed dispute seeded from TrustLedger".to_string()
                                        })),
                                    ),
                                    (
                                        "counterexample_span",
                                        counterexample_span
                                            .map(|(s, e)| JsonVal::Str(format!("{s}..{e}")))
                                            .unwrap_or(JsonVal::Null),
                                    ),
                                    ("kind", JsonVal::Str("BackedDispute".to_string())),
                                    ("occ_id", JsonVal::Str(occ_str)),
                                    ("paper_id", JsonVal::Str(paper_id)),
                                ]),
                            });
                        }
                        TrustEventKind::LightweightUpvote => {
                            pending_votes.push(PendingHostedVote {
                                provider: map_actor_provider(&rec.actor.provider),
                                principal_id: sanitize_principal(&rec.actor.principal_id),
                                verified_org: rec.actor.org_domain.clone(),
                                body_json: obj(vec![
                                    ("kind", JsonVal::Str("Upvote".to_string())),
                                    ("occ_id", JsonVal::Str(occ_str)),
                                    ("paper_id", JsonVal::Str(paper_id)),
                                ]),
                            });
                        }
                        TrustEventKind::PeerReviewBaseline {
                            venue,
                            rating,
                            decision,
                            ..
                        } => {
                            let entry = paper_reviews.entry(paper_id).or_insert_with(|| {
                                (venue.clone(), decision.clone(), BTreeMap::new())
                            });
                            entry.0 = venue.clone();
                            entry.1 = decision.clone();
                            entry.2.insert(
                                rec.actor.canonical_principal_key(),
                                rating.clamp(0.0, 10.0),
                            );
                        }
                    }
                }
            }
        }
    }

    for (paper_id, (venue, decision, ratings)) in paper_reviews {
        let count = ratings.len() as u32;
        let mean_rating = if count == 0 {
            0.0
        } else {
            ratings.values().sum::<f64>() / (count as f64)
        };
        state.seed_peer_baseline(
            paper_id,
            PeerReviewBaseline {
                venue,
                decision,
                mean_rating,
                review_count: count,
                forum_id: None,
            },
        );
    }

    let _ = hash256(b"seeded");
    Ok(())
}

fn sanitize_principal(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_control())
        .take(120)
        .collect();
    if cleaned.trim().is_empty() {
        "seeded-actor".to_string()
    } else {
        cleaned.trim().to_string()
    }
}

fn seed_pending_vote_in_memory(
    state: &HostedState,
    now_unix: u64,
    pv: &PendingHostedVote,
) -> Result<(), String> {
    use crate::hosted::VotePayload;
    let handle: String = pv.principal_id.chars().take(64).collect();
    let claims = ActorClaims::new(
        pv.provider,
        pv.principal_id.clone(),
        handle,
        pv.verified_org.clone(),
        now_unix.saturating_sub(5),
        now_unix.saturating_add(3600),
    );
    let target = VoteTarget::from_json(&pv.body_json).map_err(|e| e.to_string())?;
    let payload = VotePayload::from_json(&pv.body_json).map_err(|e| e.to_string())?;
    state.seed_verified_vote(&claims, target, payload);
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. MCP Tool Schemas & Dispatcher (`babelea serve` / `src/serve.rs`)
// ---------------------------------------------------------------------------

use crate::genius_query::GeniusQueryMode;
use crate::ingest::biba_manifest::BmanifestV3;
use crate::serve::sigma_rpc::resolve_bound_sidecar_path;
use crate::serve::tool_schema;

const MCP_MAX_TOP_K: usize = 4096;
const MCP_MAX_BUDGET_TOKENS: usize = 131_072;

/// Return MCP tool schemas for `babelea_genius_query`, `babelea_genius_frontier`, and
/// `babelea_genius_compose` on `babelea serve`.
pub fn genius_pipeline_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "babelea_genius_query",
            "Execute 4-mode ('explore', 'proof', 'counterexample', 'ml') academic retrieval and strict .bvocab token-budget packing over the bound .bpack + .bres shard, normalizing LaTeX <-> Unicode math relations, enforcing 24-band MinHash paraphrase damping, atomic premise closure, and optional TrustLedger min_tier / stale_context gating.",
            vec![
                ("query", "string", "Natural-language and/or LaTeX/Unicode mathematical query (e.g. 'ρ₂ ≤ α')."),
                ("mode", "string", "Query & packing mode: 'explore' (default) | 'proof' | 'counterexample' | 'ml'."),
                ("budget_tokens", "integer", "Strict maximum token budget for packed context including headers, premises, and evidence (default 512, max 131072)."),
                ("top_k", "integer", "Maximum candidate pool size before submodular packing (default 32, max 4096)."),
                ("ledger_path", "string", "Optional .jsonl TrustLedger filename inside the server's bound .bpack directory (defaults to '<pack_stem>.trust.jsonl' if present)."),
                ("min_tier", "integer", "Optional minimum Sybil-resistant trust tier gate (1 = DeterministicProof, 2 = BackedTrust, 3 = CommunityHype)."),
                ("scope", "string", "Optional experimental/formal scope filter (e.g. 'run.dtype=fp32,hw.gpu=a100')."),
            ],
            &["query"],
        ),
        tool_schema(
            "babelea_genius_frontier",
            "Analyze the bound .bpack + .bres dependency DAG (overlaid with an optional TrustLedger) in O(V+E) topological time without diamond double-counting to rank which unverified, retryable, or challenged prerequisite unlocks the most downstream theorems.",
            vec![
                ("ledger_path", "string", "Optional .jsonl TrustLedger filename inside the server's bound .bpack directory."),
                ("targets", "array", "Optional target claim occurrence IDs (decimal or 0x hex strings) to scope frontier analysis to."),
                ("limit", "integer", "Maximum ranked actionable frontier items to return (default 32)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_genius_compose",
            "Compose premise closures across one or more claims/papers in the bound .bpack + .bres corpus, resolve explicit cross-paper variable aliases and scope bindings, and detect contradictions + exact 1-minimal MUC occurrence IDs via Babelea Sigma.",
            vec![
                ("roots", "array", "Non-empty list of root occurrence IDs (decimal or 0x hex strings) to compose together."),
                ("aliases", "string", "Optional JSON array of cross-paper variable equivalence groups (e.g. '[[\"101:x\",\"202:y\"]]')."),
                ("scopes", "string", "Optional JSON object or array attaching scope bindings to occurrences (e.g. '{\"101\":\"run.dtype=fp32\"}')."),
            ],
            &["roots"],
        ),
    ]
}

/// Whether `method` is a Phase G6 Genius Pipeline JSON-RPC method.
pub fn is_genius_pipeline_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "babelea_genius_query"
            | "babelea/genius_query"
            | "babelea_genius_frontier"
            | "babelea/genius_frontier"
            | "babelea_genius_compose"
            | "babelea/genius_compose"
    )
}

/// Dispatch Phase G6 MCP tools (`babelea_genius_query`, `babelea_genius_frontier`,
/// `babelea_genius_compose`), returning `None` if `tool_name` is unrelated.
pub fn try_dispatch_genius_pipeline_tool<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    tool_name: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    match tool_name {
        "babelea_genius_query" | "babelea/genius_query" => {
            Some(handle_mcp_genius_query(engine, tokenizer, args))
        }
        "babelea_genius_frontier" | "babelea/genius_frontier" => {
            Some(handle_mcp_genius_frontier(engine, args))
        }
        "babelea_genius_compose" | "babelea/genius_compose" => {
            Some(handle_mcp_genius_compose(engine, args))
        }
        _ => None,
    }
}

fn resolve_confined_bound_research_bpack(engine: &OverlayEngine) -> Result<(PathBuf, String), String> {
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(
            "server is not bound to a .bpack path; refusing unbound genius corpus filesystem access"
                .to_string(),
        );
    };
    if let Ok(sym) = fs::symlink_metadata(bound_bpack) {
        if sym.file_type().is_symlink() {
            return Err("refusing bound .bpack: symlink paths are forbidden".to_string());
        }
    }
    let fname = bound_bpack
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| "invalid bound .bpack filename".to_string())?;
    let stem = bound_bpack
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "invalid bound .bpack file stem".to_string())?
        .to_string();

    let confined_bpack = resolve_bound_sidecar_path(engine, fname, "bpack_path", "bpack")?;
    let mpath = manifest_path_for(&confined_bpack);
    if mpath.exists()
        || fs::symlink_metadata(&mpath)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
    {
        let mname = mpath
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid .bmanifest filename".to_string())?;
        let confined_manifest =
            resolve_bound_sidecar_path(engine, mname, "bmanifest_path", "bmanifest")?;
        let manifest = BmanifestV3::load_from_path(&confined_manifest)
            .map_err(|e| format!("corrupted or invalid `.bmanifest`: {e}"))?;
        for entry in &manifest.entries {
            let sh_bp =
                resolve_bound_sidecar_path(engine, &entry.bpack_rel, "shard_bpack", "bpack")?;
            let sh_stem = sh_bp
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(|| "invalid shard stem".to_string())?;
            let bres_p = resolve_bound_sidecar_path(
                engine,
                &format!("{sh_stem}.bres"),
                "bres_path",
                "bres",
            )?;
            let bsrc_p = resolve_bound_sidecar_path(
                engine,
                &format!("{sh_stem}.bsrc"),
                "bsrc_path",
                "bsrc",
            )?;
            if !bres_p.is_file() {
                return Err(format!("missing research sidecar `{}`", bres_p.display()));
            }
            if !bsrc_p.is_file() {
                return Err(format!("missing source sidecar `{}`", bsrc_p.display()));
            }
        }
    } else {
        let bres_p =
            resolve_bound_sidecar_path(engine, &format!("{stem}.bres"), "bres_path", "bres")?;
        let bsrc_p =
            resolve_bound_sidecar_path(engine, &format!("{stem}.bsrc"), "bsrc_path", "bsrc")?;
        if !bres_p.is_file() {
            return Err(format!("missing research sidecar `{}`", bres_p.display()));
        }
        if !bsrc_p.is_file() {
            return Err(format!("missing source sidecar `{}`", bsrc_p.display()));
        }
    }

    Ok((confined_bpack, stem))
}

fn resolve_confined_optional_ledger(
    engine: &OverlayEngine,
    stem: &str,
    args: &JsonVal,
) -> Result<Option<TrustLedger>, String> {
    if let Some(raw_val) = args.get("ledger_path") {
        if !matches!(raw_val, JsonVal::Null) {
            let raw_str = raw_val
                .as_str()
                .ok_or_else(|| "field 'ledger_path' must be a string".to_string())?;
            let confined = resolve_bound_sidecar_path(engine, raw_str, "ledger_path", "jsonl")?;
            let ledger = TrustLedger::open_jsonl(&confined).map_err(|e| e.to_string())?;
            return Ok(Some(ledger));
        }
    }
    let default_name = format!("{stem}.trust.jsonl");
    let confined_default =
        resolve_bound_sidecar_path(engine, &default_name, "default_ledger_path", "jsonl")?;
    if confined_default.exists() {
        let ledger = TrustLedger::open_jsonl(&confined_default).map_err(|e| e.to_string())?;
        Ok(Some(ledger))
    } else {
        Ok(None)
    }
}

fn parse_mcp_usize_opt(
    args: &JsonVal,
    primary: &str,
    alias: Option<&str>,
    default: usize,
    max: usize,
) -> Result<usize, String> {
    let val_opt = args
        .get(primary)
        .or_else(|| alias.and_then(|a| args.get(a)));
    match val_opt {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_usize()
                .ok_or_else(|| format!("invalid '{primary}': expected non-negative integer"))?;
            Ok(n.min(max))
        }
    }
}

fn parse_mcp_occ_vec(
    val_opt: Option<&JsonVal>,
    field: &str,
    require_non_empty: bool,
) -> Result<Vec<u64>, String> {
    let Some(val) = val_opt else {
        if require_non_empty {
            return Err(format!("missing required '{field}'"));
        }
        return Ok(Vec::new());
    };
    if matches!(val, JsonVal::Null) {
        if require_non_empty {
            return Err(format!("missing required '{field}'"));
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(arr) = val.as_arr() {
        for item in arr {
            out.push(parse_occ_id_json(item, field)?);
        }
    } else if let Some(s) = val.as_str() {
        if !s.trim().is_empty() {
            out = parse_occ_id_csv(s, field)?;
        }
    } else {
        out.push(parse_occ_id_json(val, field)?);
    }
    if require_non_empty && out.is_empty() {
        return Err(format!("field '{field}' must contain at least one occurrence ID"));
    }
    Ok(out)
}

fn handle_mcp_genius_query<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let query = args
        .get("query")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required string 'query'".to_string())?;

    let mode = match args.get("mode") {
        None | Some(JsonVal::Null) => GeniusQueryMode::Explore,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => GeniusQueryMode::Explore,
        Some(JsonVal::Str(s)) => s.parse::<GeniusQueryMode>()?,
        Some(_) => return Err("optional field 'mode' must be a string".to_string()),
    };

    let budget_tokens =
        parse_mcp_usize_opt(args, "budget_tokens", Some("budget"), 512, MCP_MAX_BUDGET_TOKENS)?;
    let top_k = parse_mcp_usize_opt(args, "top_k", None, 32, MCP_MAX_TOP_K)?;

    let min_tier = match args.get("min_tier").or_else(|| args.get("min_trust_tier")) {
        None | Some(JsonVal::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "invalid 'min_tier': expected 1, 2, or 3".to_string())?;
            let tier = u8::try_from(n)
                .ok()
                .and_then(GeniusTrustTier::from_u8)
                .ok_or_else(|| format!("invalid 'min_tier' {n}: expected 1, 2, or 3"))?;
            Some(tier)
        }
    };

    let required_scope = match args.get("scope") {
        None | Some(JsonVal::Null) => ClaimScope::empty(),
        Some(JsonVal::Str(s)) => parse_flexible_claim_scope(s)?,
        Some(_) => return Err("optional field 'scope' must be a string".to_string()),
    };

    let (confined_bpack, stem) = resolve_confined_bound_research_bpack(engine)?;
    let ledger = resolve_confined_optional_ledger(engine, &stem, args)?;
    let loaded =
        load_genius_corpus_with_trust(&confined_bpack, ledger.as_ref(), min_tier, Some(engine))?;

    let opts = GeniusPackOptions::new(mode, budget_tokens)
        .with_top_k(top_k)
        .with_scope(required_scope);
    let (_, payload) = execute_genius_query(&loaded, query, &opts, tokenizer);
    Ok(payload)
}

fn handle_mcp_genius_frontier(engine: &OverlayEngine, args: &JsonVal) -> Result<JsonVal, String> {
    let targets = parse_mcp_occ_vec(args.get("targets"), "targets", false)?;
    let limit = parse_mcp_usize_opt(args, "limit", None, 32, MCP_MAX_TOP_K)?;

    let (confined_bpack, stem) = resolve_confined_bound_research_bpack(engine)?;
    let ledger = resolve_confined_optional_ledger(engine, &stem, args)?;
    let loaded = load_genius_corpus_with_trust(&confined_bpack, ledger.as_ref(), None, Some(engine))?;
    let (_, payload) = execute_genius_frontier(&loaded, &targets, limit)?;
    Ok(payload)
}

fn handle_mcp_genius_compose(engine: &OverlayEngine, args: &JsonVal) -> Result<JsonVal, String> {
    let roots = parse_mcp_occ_vec(args.get("roots"), "roots", true)?;
    let (confined_bpack, stem) = resolve_confined_bound_research_bpack(engine)?;
    let ledger = resolve_confined_optional_ledger(engine, &stem, args)?;
    let loaded = load_genius_corpus_with_trust(&confined_bpack, ledger.as_ref(), None, Some(engine))?;
    let (_, payload) =
        execute_genius_compose(&loaded, &roots, args.get("aliases"), args.get("scopes"))?;
    Ok(payload)
}
