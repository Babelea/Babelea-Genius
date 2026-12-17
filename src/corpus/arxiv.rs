//! Issue `#16`: arXiv OAI-PMH / Atom Per-Paper License Classification & Hosted
//! Redistribution Gate (`src/corpus/arxiv.rs`).
//!
//! ## Architectural & Legal Invariants
//! - Parses arXiv OAI-PMH (`<OAI-PMH>` -> `<record>` -> `<arXiv>` / `<arXivRaw>`) and
//!   Atom API (`<feed>` -> `<entry>`) XML feeds with a zero-dependency slice parser.
//! - Strictly classifies every paper's `<license>` URI (fail-closed) into:
//!   - [`ArxivLicenseClass::PermissiveRedistributable`] (`CC BY`, `CC BY-SA`, `CC0`, Public Domain)
//!   - [`ArxivLicenseClass::RestrictedNonExclusive`] (`arxiv.org/licenses/nonexclusive-distrib/1.0`,
//!     `CC BY-NC*`, `CC BY-ND*`, missing, or unknown URIs).
//! - Enforces [`IngestionMode`]:
//!   - Under [`IngestionMode::HostedPublicShard`], `PermissiveRedistributable` papers retain full
//!     LaTeX/HTML body spans, whereas `RestrictedNonExclusive` papers **structurally strip all
//!     full-text body prose**, emitting ONLY `CC0-1.0` bibliographic metadata, extracted structural
//!     anchor IDs (`Theorem 1`, `Lemma 2.3`, section headings), formal symbol signatures, and the
//!     external `https://arxiv.org/abs/<id>` pointer.
//!   - Under [`IngestionMode::LocalPersonalBuild`], full-text indexing is permitted when explicitly
//!     opted in by a local user.

use crate::corpus::{
    CorpusTrustBaselineEntry, LicenseProvenance, SpdxLicenseKind,
};
use crate::serve::bproof::{hash256, hex_encode_32};
use crate::serve::JsonVal;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Errors returned by the arXiv XML parser and ingestion pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArxivCorpusError {
    /// XML payload was empty or syntactically malformed.
    InvalidXml(String),
    /// No `<record>` or `<entry>` items with a valid arXiv identifier were found.
    MissingPaperId(String),
}

impl fmt::Display for ArxivCorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidXml(msg) => write!(f, "invalid arXiv XML: {msg}"),
            Self::MissingPaperId(msg) => write!(f, "missing arXiv paper identifier: {msg}"),
        }
    }
}

impl std::error::Error for ArxivCorpusError {}

/// Strict binary license classification governing hosted full-text redistribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArxivLicenseClass {
    /// Permissive license granting full-text redistribution (`CC BY`, `CC BY-SA`, `CC0`).
    PermissiveRedistributable,
    /// Non-redistributable / restricted license (`arXiv non-exclusive 1.0`, `CC BY-NC*`,
    /// `CC BY-ND*`, missing `<license>`, or any unrecognized license URI).
    RestrictedNonExclusive,
}

/// Policy enforcement mode for `.bpack` / `.bsrc` corpus shard construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestionMode {
    /// Hosted or publicly distributed shard: strictly strips full-text body spans
    /// for [`ArxivLicenseClass::RestrictedNonExclusive`] papers.
    HostedPublicShard,
    /// Local personal build on a single user's machine with explicit opt-in.
    LocalPersonalBuild,
}

/// Bibliographic metadata (`CC0-1.0`) parsed from arXiv OAI-PMH or Atom XML.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArxivMetadata {
    /// Base canonical arXiv identifier without version suffix (e.g. `"2503.12345"` or `"math/0211159"`).
    pub arxiv_id: String,
    /// Explicit version tag (e.g. `"v2"`, defaulting to `"v1"` when unversioned in OAI-PMH).
    pub version: String,
    /// Combined versioned arXiv identifier (e.g. `"2503.12345v2"`).
    pub versioned_id: String,
    /// Normalized paper title.
    pub title: String,
    /// Ordered list of author names.
    pub authors: Vec<String>,
    /// Primary arXiv subject category (e.g. `"cs.CL"`).
    pub primary_category: String,
    /// Deduplicated secondary arXiv subject categories (e.g. `["cs.AI", "stat.ML"]`).
    pub secondary_categories: Vec<String>,
    /// Raw `<license>` URI reported by arXiv, if any.
    pub license_uri: Option<String>,
    /// Strict fail-closed license classification.
    pub license_class: ArxivLicenseClass,
    /// Optional publication / submission timestamp from XML.
    pub published: Option<String>,
    /// Optional update timestamp from XML.
    pub updated: Option<String>,
    /// Canonical external abstract page URL (`https://arxiv.org/abs/<versioned_id>`).
    pub abs_url: String,
}

impl ArxivMetadata {
    /// Canonical base abstract URL without version suffix (`https://arxiv.org/abs/<arxiv_id>`).
    pub fn base_abs_url(&self) -> String {
        format!("https://arxiv.org/abs/{}", self.arxiv_id)
    }

    /// `CC0-1.0` bibliographic metadata provenance.
    pub fn bibliographic_provenance(&self) -> LicenseProvenance {
        LicenseProvenance::cc0_metadata(self.abs_url.clone())
    }

    /// Content license provenance reflecting the paper's actual `<license>` URI.
    pub fn content_provenance(&self) -> LicenseProvenance {
        let spdx_kind = classify_spdx_from_arxiv_uri(self.license_uri.as_deref());
        let permitted = self.license_class == ArxivLicenseClass::PermissiveRedistributable;
        let credit = if self.authors.is_empty() {
            None
        } else {
            Some(self.authors.join(", "))
        };
        LicenseProvenance {
            license_kind: spdx_kind,
            license_uri: self
                .license_uri
                .clone()
                .unwrap_or_else(|| "https://arxiv.org/licenses/nonexclusive-distrib/1.0/".to_string()),
            attribution_url: self.abs_url.clone(),
            attribution_credit: credit,
            hosted_fulltext_permitted: permitted,
        }
    }
}

/// Kind of structural anchor extracted from a paper's LaTeX or `ar5iv` HTML structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArxivAnchorKind {
    Section,
    Subsection,
    Theorem,
    Lemma,
    Proposition,
    Corollary,
    Definition,
    Assumption,
    Remark,
}

impl ArxivAnchorKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Section => "section",
            Self::Subsection => "subsection",
            Self::Theorem => "theorem",
            Self::Lemma => "lemma",
            Self::Proposition => "proposition",
            Self::Corollary => "corollary",
            Self::Definition => "definition",
            Self::Assumption => "assumption",
            Self::Remark => "remark",
        }
    }

    fn display_prefix(&self) -> &'static str {
        match self {
            Self::Section => "Section",
            Self::Subsection => "Subsection",
            Self::Theorem => "Theorem",
            Self::Lemma => "Lemma",
            Self::Proposition => "Proposition",
            Self::Corollary => "Corollary",
            Self::Definition => "Definition",
            Self::Assumption => "Assumption",
            Self::Remark => "Remark",
        }
    }
}

/// Non-prose structural anchor safe for hosted metadata indexing even when body prose is stripped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArxivStructuralAnchor {
    /// Canonical anchor ID (e.g. `"Theorem 1"`, `"Lemma 2.3"`, `"Section 2"`).
    pub anchor_id: String,
    /// Structural category.
    pub kind: ArxivAnchorKind,
    /// Optional short LaTeX `\label{...}` or HTML `id` token (e.g. `"thm:main"`).
    pub label: Option<String>,
    /// Short section heading title (only populated for `Section` / `Subsection` headings,
    /// never containing body paragraph prose or theorem statement prose).
    pub heading: Option<String>,
}

/// Formal mathematical macro or operator signature extracted from LaTeX preamble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArxivSymbolSignature {
    /// Command/symbol identifier (e.g. `"\\Regret"`, `"\\argmin"`, `"\\KL"`).
    pub symbol: String,
    /// Macro argument arity (`0` for constants/operators).
    pub arity: u8,
    /// Declaration kind (`"macro"` or `"operator"`).
    pub kind: String,
    /// Optional math expansion (populated ONLY when full-text retention is permitted;
    /// strictly `None` for `RestrictedNonExclusive` in `HostedPublicShard`).
    pub expansion: Option<String>,
}

/// Full-text span retained ONLY when permitted by license + [`IngestionMode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArxivTextSpan {
    /// Structural anchor owning this span (e.g. `"Section 1"`, `"Theorem 1"`, `"Document"`).
    pub anchor_id: String,
    /// Span role (`"section_prose"`, `"theorem_statement"`, `"proof"`, `"html_block"`).
    pub role: String,
    /// Full text content of the span.
    pub text: String,
}

/// Output of the license-enforcing arXiv ingestion pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArxivIngestedPaper {
    /// `CC0-1.0` bibliographic metadata.
    pub metadata: ArxivMetadata,
    /// Mode under which this record was ingested.
    pub ingestion_mode: IngestionMode,
    /// `true` iff full-text spans were retained in [`Self::body_spans`].
    pub full_text_retained: bool,
    /// `true` iff full-text source was stripped due to [`ArxivLicenseClass::RestrictedNonExclusive`]
    /// under [`IngestionMode::HostedPublicShard`].
    pub body_stripped_by_license_gate: bool,
    /// Structural anchors (`Theorem 1`, `Lemma 2.3`, section headings).
    pub structural_anchors: Vec<ArxivStructuralAnchor>,
    /// Extracted formal symbol / operator signatures.
    pub symbol_signatures: Vec<ArxivSymbolSignature>,
    /// Retained full-text body spans (**guaranteed empty** for `RestrictedNonExclusive` in `HostedPublicShard`).
    pub body_spans: Vec<ArxivTextSpan>,
    /// Canonical external pointer (`https://arxiv.org/abs/<versioned_id>`).
    pub external_abs_url: String,
    /// Mandatory bibliographic provenance (`CC0-1.0`).
    pub bibliographic_provenance: LicenseProvenance,
    /// Content license provenance (`CC-BY-4.0`, `arXiv-NonExclusive-1.0`, etc.).
    pub content_provenance: LicenseProvenance,
    /// Initial trust baseline ledger entry for this arXiv record.
    pub trust_entry: CorpusTrustBaselineEntry,
    /// SHA-256 digest of the emitted `.bsrc` payload for audit verification.
    pub emitted_bsrc_sha256: [u8; 32],
}

impl ArxivIngestedPaper {
    /// Render the license-compliant `.bsrc` source payload for shard indexing.
    ///
    /// For `RestrictedNonExclusive` papers under `HostedPublicShard`, this contains
    /// ONLY `CC0-1.0` bibliographic metadata, structural anchor IDs, symbol names,
    /// and the external `https://arxiv.org/abs/<id>` URL — **zero bytes of body prose**.
    pub fn to_bsrc_payload(&self) -> String {
        render_bsrc_payload(
            &self.metadata,
            self.full_text_retained,
            &self.structural_anchors,
            &self.symbol_signatures,
            &self.body_spans,
        )
    }

    /// Serialize this ingested paper into a deterministic API response [`JsonVal`].
    pub fn to_api_json(&self) -> JsonVal {
        let mut root = BTreeMap::new();
        root.insert(
            "arxiv_id".to_string(),
            JsonVal::Str(self.metadata.arxiv_id.clone()),
        );
        root.insert(
            "version".to_string(),
            JsonVal::Str(self.metadata.version.clone()),
        );
        root.insert(
            "versioned_id".to_string(),
            JsonVal::Str(self.metadata.versioned_id.clone()),
        );
        root.insert(
            "title".to_string(),
            JsonVal::Str(self.metadata.title.clone()),
        );
        root.insert(
            "authors".to_string(),
            JsonVal::Arr(
                self.metadata
                    .authors
                    .iter()
                    .cloned()
                    .map(JsonVal::Str)
                    .collect(),
            ),
        );
        root.insert(
            "primary_category".to_string(),
            JsonVal::Str(self.metadata.primary_category.clone()),
        );
        root.insert(
            "secondary_categories".to_string(),
            JsonVal::Arr(
                self.metadata
                    .secondary_categories
                    .iter()
                    .cloned()
                    .map(JsonVal::Str)
                    .collect(),
            ),
        );
        root.insert(
            "license_class".to_string(),
            JsonVal::Str(
                match self.metadata.license_class {
                    ArxivLicenseClass::PermissiveRedistributable => "PermissiveRedistributable",
                    ArxivLicenseClass::RestrictedNonExclusive => "RestrictedNonExclusive",
                }
                .to_string(),
            ),
        );
        root.insert(
            "full_text_retained".to_string(),
            JsonVal::Bool(self.full_text_retained),
        );
        root.insert(
            "body_stripped_by_license_gate".to_string(),
            JsonVal::Bool(self.body_stripped_by_license_gate),
        );
        root.insert(
            "external_abs_url".to_string(),
            JsonVal::Str(self.external_abs_url.clone()),
        );
        root.insert(
            "bibliographic_provenance".to_string(),
            self.bibliographic_provenance.to_json(),
        );
        root.insert(
            "content_provenance".to_string(),
            self.content_provenance.to_json(),
        );
        root.insert(
            "structural_anchors".to_string(),
            JsonVal::Arr(
                self.structural_anchors
                    .iter()
                    .map(|a| {
                        let mut m = BTreeMap::new();
                        m.insert("anchor_id".to_string(), JsonVal::Str(a.anchor_id.clone()));
                        m.insert(
                            "kind".to_string(),
                            JsonVal::Str(a.kind.as_str().to_string()),
                        );
                        m.insert(
                            "label".to_string(),
                            match &a.label {
                                Some(l) => JsonVal::Str(l.clone()),
                                None => JsonVal::Null,
                            },
                        );
                        m.insert(
                            "heading".to_string(),
                            match &a.heading {
                                Some(h) => JsonVal::Str(h.clone()),
                                None => JsonVal::Null,
                            },
                        );
                        JsonVal::Obj(m)
                    })
                    .collect(),
            ),
        );
        root.insert(
            "symbol_signatures".to_string(),
            JsonVal::Arr(
                self.symbol_signatures
                    .iter()
                    .map(|s| {
                        let mut m = BTreeMap::new();
                        m.insert("symbol".to_string(), JsonVal::Str(s.symbol.clone()));
                        m.insert("arity".to_string(), JsonVal::UInt(u64::from(s.arity)));
                        m.insert("kind".to_string(), JsonVal::Str(s.kind.clone()));
                        m.insert(
                            "expansion".to_string(),
                            match &s.expansion {
                                Some(e) => JsonVal::Str(e.clone()),
                                None => JsonVal::Null,
                            },
                        );
                        JsonVal::Obj(m)
                    })
                    .collect(),
            ),
        );
        root.insert(
            "body_spans".to_string(),
            JsonVal::Arr(
                self.body_spans
                    .iter()
                    .map(|sp| {
                        let mut m = BTreeMap::new();
                        m.insert("anchor_id".to_string(), JsonVal::Str(sp.anchor_id.clone()));
                        m.insert("role".to_string(), JsonVal::Str(sp.role.clone()));
                        m.insert("text".to_string(), JsonVal::Str(sp.text.clone()));
                        JsonVal::Obj(m)
                    })
                    .collect(),
            ),
        );
        root.insert(
            "emitted_bsrc_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.emitted_bsrc_sha256)),
        );
        JsonVal::Obj(root)
    }
}

// ---------------------------------------------------------------------------
// Strict Fail-Closed arXiv License Classifier
// ---------------------------------------------------------------------------

/// Strictly classify an arXiv `<license>` URI into [`ArxivLicenseClass`].
///
/// Fail-closed policy:
/// - `None`, empty, `arxiv.org/licenses/nonexclusive-distrib/*`, `by-nc*`, `by-nd*`,
///   or any unrecognized domain/path -> [`ArxivLicenseClass::RestrictedNonExclusive`].
/// - Only verified Creative Commons `CC BY` (`by/<ver>`), `CC BY-SA` (`by-sa/<ver>`),
///   `CC0` (`publicdomain/zero/1.0`), and `publicdomain/mark/1.0` URIs return
///   [`ArxivLicenseClass::PermissiveRedistributable`].
pub fn classify_arxiv_license(license_uri: Option<&str>) -> ArxivLicenseClass {
    let Some(raw) = license_uri else {
        return ArxivLicenseClass::RestrictedNonExclusive;
    };
    let normalized = normalize_license_uri(raw);
    if normalized.is_empty() {
        return ArxivLicenseClass::RestrictedNonExclusive;
    }

    // Explicit restriction check first (`by-nc`, `by-nd`, `nonexclusive-distrib`).
    if normalized.contains("by-nc")
        || normalized.contains("by-nd")
        || normalized.contains("nonexclusive-distrib")
    {
        return ArxivLicenseClass::RestrictedNonExclusive;
    }

    const PERMISSIVE_PREFIXES: &[&str] = &[
        "creativecommons.org/licenses/by/4.0",
        "creativecommons.org/licenses/by/3.0",
        "creativecommons.org/licenses/by/2.5",
        "creativecommons.org/licenses/by/2.0",
        "creativecommons.org/licenses/by/1.0",
        "creativecommons.org/licenses/by-sa/4.0",
        "creativecommons.org/licenses/by-sa/3.0",
        "creativecommons.org/licenses/by-sa/2.5",
        "creativecommons.org/licenses/by-sa/2.0",
        "creativecommons.org/licenses/by-sa/1.0",
        "creativecommons.org/publicdomain/zero/1.0",
        "creativecommons.org/publicdomain/mark/1.0",
    ];

    for &prefix in PERMISSIVE_PREFIXES {
        if normalized == prefix
            || normalized
                .strip_prefix(prefix)
                .map(|rest| rest == "/legalcode" || rest == "/deed" || rest.starts_with("/deed."))
                .unwrap_or(false)
        {
            return ArxivLicenseClass::PermissiveRedistributable;
        }
    }

    ArxivLicenseClass::RestrictedNonExclusive
}

fn classify_spdx_from_arxiv_uri(license_uri: Option<&str>) -> SpdxLicenseKind {
    let Some(raw) = license_uri else {
        return SpdxLicenseKind::UnknownRestricted;
    };
    let norm = normalize_license_uri(raw);
    if norm.is_empty() {
        return SpdxLicenseKind::UnknownRestricted;
    }
    if norm.contains("arxiv.org/licenses/nonexclusive-distrib") {
        return SpdxLicenseKind::ArxivNonExclusive1_0;
    }
    if norm.contains("creativecommons.org/publicdomain/zero/1.0") {
        return SpdxLicenseKind::Cc0_1_0;
    }
    if norm.starts_with("creativecommons.org/licenses/by/4.0") {
        return SpdxLicenseKind::CcBy4_0;
    }
    if norm.starts_with("creativecommons.org/licenses/by-sa/4.0") {
        return SpdxLicenseKind::CcBySa4_0;
    }
    if norm.contains("by-nc-nd") {
        return SpdxLicenseKind::CcRestricted("CC-BY-NC-ND".to_string());
    }
    if norm.contains("by-nc-sa") {
        return SpdxLicenseKind::CcRestricted("CC-BY-NC-SA".to_string());
    }
    if norm.contains("by-nc") {
        return SpdxLicenseKind::CcRestricted("CC-BY-NC".to_string());
    }
    if norm.contains("by-nd") {
        return SpdxLicenseKind::CcRestricted("CC-BY-ND".to_string());
    }
    if classify_arxiv_license(Some(raw)) == ArxivLicenseClass::PermissiveRedistributable {
        if norm.contains("by-sa/") {
            return SpdxLicenseKind::CcPermissiveOther("CC-BY-SA".to_string());
        }
        if norm.contains("publicdomain/mark") {
            return SpdxLicenseKind::CcPermissiveOther("CC-PDM-1.0".to_string());
        }
        return SpdxLicenseKind::CcPermissiveOther("CC-BY".to_string());
    }
    SpdxLicenseKind::UnknownRestricted
}

fn normalize_license_uri(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(&trimmed);
    let without_www = without_scheme
        .strip_prefix("www.")
        .unwrap_or(without_scheme);
    without_www.trim_end_matches('/').to_string()
}

// ---------------------------------------------------------------------------
// Zero-Dependency Streaming / Slice XML Parser for OAI-PMH & Atom Feeds
// ---------------------------------------------------------------------------

/// Auto-detect and parse either an arXiv OAI-PMH XML response or an arXiv Atom feed.
pub fn parse_arxiv_xml(xml: &str) -> Result<Vec<ArxivMetadata>, ArxivCorpusError> {
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err(ArxivCorpusError::InvalidXml("empty XML input".to_string()));
    }
    if trimmed.contains("<OAI-PMH")
        || trimmed.contains(":OAI-PMH")
        || trimmed.contains("<ListRecords")
        || trimmed.contains("<GetRecord")
        || trimmed.contains("<arXiv")
    {
        parse_arxiv_oai_pmh_xml(trimmed)
    } else if trimmed.contains("<feed") || trimmed.contains(":feed") || trimmed.contains("<entry") {
        parse_arxiv_atom_xml(trimmed)
    } else {
        Err(ArxivCorpusError::InvalidXml(
            "unrecognized XML root (expected OAI-PMH or Atom feed)".to_string(),
        ))
    }
}

/// Parse an arXiv OAI-PMH (`arXiv` or `arXivRaw` metadataPrefix) XML document.
pub fn parse_arxiv_oai_pmh_xml(xml: &str) -> Result<Vec<ArxivMetadata>, ArxivCorpusError> {
    let cleaned = strip_xml_comments(xml)?;
    let record_blocks = find_element_blocks(&cleaned, "record");
    let mut results = Vec::new();

    if !record_blocks.is_empty() {
        for rec in record_blocks {
            // Skip OAI-PMH deleted record headers (`<header status="deleted">`).
            if let Some((header_attrs, _)) = find_first_element(rec, "header") {
                if extract_xml_attr(header_attrs, "status")
                    .map(|s| s.eq_ignore_ascii_case("deleted"))
                    .unwrap_or(false)
                {
                    continue;
                }
            }
            if let Some(meta) = parse_single_oai_record(rec)? {
                results.push(meta);
            }
        }
    } else if let Some((_, arxiv_inner)) =
        find_first_element(&cleaned, "arXiv").or_else(|| find_first_element(&cleaned, "arXivRaw"))
    {
        if let Some(meta) = parse_oai_arxiv_block(arxiv_inner, None)? {
            results.push(meta);
        }
    } else {
        return Err(ArxivCorpusError::InvalidXml(
            "no <record> or <arXiv> blocks found in OAI-PMH XML".to_string(),
        ));
    }

    Ok(results)
}

fn parse_single_oai_record(record_xml: &str) -> Result<Option<ArxivMetadata>, ArxivCorpusError> {
    let header_id = find_first_element(record_xml, "header")
        .and_then(|(_, h_inner)| find_first_element(h_inner, "identifier"))
        .map(|(_, id_raw)| unescape_and_collapse_ws(id_raw));

    let arxiv_inner = find_first_element(record_xml, "arXiv")
        .or_else(|| find_first_element(record_xml, "arXivRaw"))
        .map(|(_, inner)| inner);

    let Some(inner) = arxiv_inner else {
        return Ok(None);
    };
    parse_oai_arxiv_block(inner, header_id.as_deref())
}

fn parse_oai_arxiv_block(
    inner: &str,
    fallback_oai_id: Option<&str>,
) -> Result<Option<ArxivMetadata>, ArxivCorpusError> {
    let raw_id = find_first_element(inner, "id")
        .map(|(_, s)| unescape_and_collapse_ws(s))
        .or_else(|| {
            fallback_oai_id.map(|oid| {
                oid.strip_prefix("oai:arXiv.org:")
                    .or_else(|| oid.strip_prefix("oai:arxiv.org:"))
                    .unwrap_or(oid)
                    .to_string()
            })
        })
        .ok_or_else(|| ArxivCorpusError::MissingPaperId("OAI-PMH record missing <id>".to_string()))?;

    let (base_id, inline_ver) = split_arxiv_id_and_version(&raw_id)?;

    // In `arXivRaw`, multiple `<version version="v1">...</version><version version="v2">...</version>`
    // blocks may appear; take the latest version attribute if present.
    let mut latest_ver: Option<String> = None;
    for (attrs, _) in find_all_elements(inner, "version") {
        if let Some(v) = extract_xml_attr(attrs, "version") {
            let vt = v.trim();
            if !vt.is_empty() {
                latest_ver = Some(normalize_version_tag(vt));
            }
        }
    }

    let version = latest_ver
        .or(inline_ver)
        .unwrap_or_else(|| "v1".to_string());
    let versioned_id = format!("{base_id}{version}");

    let title = find_first_element(inner, "title")
        .map(|(_, t)| unescape_and_collapse_ws(t))
        .unwrap_or_default();

    let authors = parse_oai_authors(inner);

    let categories_raw = find_first_element(inner, "categories")
        .map(|(_, c)| unescape_and_collapse_ws(c))
        .unwrap_or_default();
    let mut cat_iter = categories_raw
        .split_whitespace()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let primary_category = cat_iter.next().unwrap_or("unknown").to_string();
    let mut seen_cats = BTreeSet::new();
    seen_cats.insert(primary_category.clone());
    let mut secondary_categories = Vec::new();
    for c in cat_iter {
        if seen_cats.insert(c.to_string()) {
            secondary_categories.push(c.to_string());
        }
    }

    let license_uri = find_first_element(inner, "license")
        .map(|(_, l)| unescape_and_collapse_ws(l))
        .filter(|s| !s.is_empty());
    let license_class = classify_arxiv_license(license_uri.as_deref());

    let published = find_first_element(inner, "created")
        .map(|(_, d)| unescape_and_collapse_ws(d))
        .filter(|s| !s.is_empty());
    let updated = find_first_element(inner, "updated")
        .map(|(_, d)| unescape_and_collapse_ws(d))
        .filter(|s| !s.is_empty());

    let abs_url = format!("https://arxiv.org/abs/{versioned_id}");

    Ok(Some(ArxivMetadata {
        arxiv_id: base_id,
        version,
        versioned_id,
        title,
        authors,
        primary_category,
        secondary_categories,
        license_uri,
        license_class,
        published,
        updated,
        abs_url,
    }))
}

fn parse_oai_authors(inner: &str) -> Vec<String> {
    let Some((_, authors_block)) = find_first_element(inner, "authors") else {
        return Vec::new();
    };
    let author_elems = find_element_blocks(authors_block, "author");
    if !author_elems.is_empty() {
        let mut list = Vec::new();
        for a_xml in author_elems {
            if let Some((_, name_str)) = find_first_element(a_xml, "name") {
                let n = unescape_and_collapse_ws(name_str);
                if !n.is_empty() {
                    list.push(n);
                    continue;
                }
            }
            let forenames = find_first_element(a_xml, "forenames")
                .map(|(_, s)| unescape_and_collapse_ws(s))
                .unwrap_or_default();
            let keyname = find_first_element(a_xml, "keyname")
                .map(|(_, s)| unescape_and_collapse_ws(s))
                .unwrap_or_default();
            let suffix = find_first_element(a_xml, "suffix")
                .map(|(_, s)| unescape_and_collapse_ws(s))
                .unwrap_or_default();
            let mut full = String::new();
            if !forenames.is_empty() {
                full.push_str(&forenames);
            }
            if !keyname.is_empty() {
                if !full.is_empty() {
                    full.push(' ');
                }
                full.push_str(&keyname);
            }
            if !suffix.is_empty() {
                if !full.is_empty() {
                    full.push(' ');
                }
                full.push_str(&suffix);
            }
            if !full.is_empty() {
                list.push(full);
            }
        }
        return list;
    }

    // Plain comma-separated `<authors>Alice, Bob</authors>` fallback (arXivRaw).
    unescape_and_collapse_ws(authors_block)
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Parse an arXiv Atom 1.0 API feed (`<feed>` -> `<entry>`).
pub fn parse_arxiv_atom_xml(xml: &str) -> Result<Vec<ArxivMetadata>, ArxivCorpusError> {
    let cleaned = strip_xml_comments(xml)?;
    let entry_blocks = find_element_blocks(&cleaned, "entry");
    if entry_blocks.is_empty() {
        return Err(ArxivCorpusError::InvalidXml(
            "no <entry> elements found in Atom XML".to_string(),
        ));
    }

    let mut results = Vec::with_capacity(entry_blocks.len());
    for entry in entry_blocks {
        let raw_id_url = find_first_element(entry, "id")
            .map(|(_, s)| unescape_and_collapse_ws(s))
            .ok_or_else(|| {
                ArxivCorpusError::MissingPaperId("Atom <entry> missing <id>".to_string())
            })?;

        let extracted_id = extract_arxiv_id_from_url_or_raw(&raw_id_url);
        let (base_id, ver_opt) = split_arxiv_id_and_version(&extracted_id)?;
        let version = ver_opt.unwrap_or_else(|| "v1".to_string());
        let versioned_id = format!("{base_id}{version}");

        let title = find_first_element(entry, "title")
            .map(|(_, t)| unescape_and_collapse_ws(t))
            .unwrap_or_default();

        let mut authors = Vec::new();
        for a_block in find_element_blocks(entry, "author") {
            if let Some((_, name_raw)) = find_first_element(a_block, "name") {
                let n = unescape_and_collapse_ws(name_raw);
                if !n.is_empty() {
                    authors.push(n);
                }
            }
        }

        let mut primary_cat = find_first_element(entry, "primary_category")
            .and_then(|(attrs, _)| extract_xml_attr(attrs, "term"))
            .unwrap_or_default();

        let mut all_cats = Vec::new();
        for (attrs, _) in find_all_elements(entry, "category") {
            if let Some(term) = extract_xml_attr(attrs, "term") {
                let t = term.trim();
                if !t.is_empty() {
                    all_cats.push(t.to_string());
                }
            }
        }
        if primary_cat.is_empty() {
            primary_cat = all_cats
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());
        }

        let mut seen = BTreeSet::new();
        seen.insert(primary_cat.clone());
        let mut secondary_categories = Vec::new();
        for c in all_cats {
            if seen.insert(c.clone()) {
                secondary_categories.push(c);
            }
        }

        let mut license_uri = find_first_element(entry, "license")
            .map(|(_, l)| unescape_and_collapse_ws(l))
            .filter(|s| !s.is_empty());

        if license_uri.is_none() {
            for (attrs, _) in find_all_elements(entry, "link") {
                let is_lic = extract_xml_attr(attrs, "rel")
                    .map(|r| r.eq_ignore_ascii_case("license"))
                    .unwrap_or(false);
                if is_lic {
                    if let Some(href) = extract_xml_attr(attrs, "href") {
                        let h = unescape_xml_entities(href.trim());
                        if !h.is_empty() {
                            license_uri = Some(h);
                            break;
                        }
                    }
                }
            }
        }

        let license_class = classify_arxiv_license(license_uri.as_deref());
        let published = find_first_element(entry, "published")
            .map(|(_, d)| unescape_and_collapse_ws(d))
            .filter(|s| !s.is_empty());
        let updated = find_first_element(entry, "updated")
            .map(|(_, d)| unescape_and_collapse_ws(d))
            .filter(|s| !s.is_empty());
        let abs_url = format!("https://arxiv.org/abs/{versioned_id}");

        results.push(ArxivMetadata {
            arxiv_id: base_id,
            version,
            versioned_id,
            title,
            authors,
            primary_category: primary_cat,
            secondary_categories,
            license_uri,
            license_class,
            published,
            updated,
            abs_url,
        });
    }

    Ok(results)
}

fn extract_arxiv_id_from_url_or_raw(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(idx) = trimmed.find("/abs/") {
        return trimmed[idx + 5..].trim_matches('/').to_string();
    }
    if let Some(idx) = trimmed.find("/pdf/") {
        let s = trimmed[idx + 5..].trim_matches('/');
        return s.strip_suffix(".pdf").unwrap_or(s).to_string();
    }
    trimmed
        .strip_prefix("arXiv:")
        .or_else(|| trimmed.strip_prefix("arxiv:"))
        .unwrap_or(trimmed)
        .to_string()
}

/// Split `"2503.12345v2"` -> `("2503.12345", Some("v2"))`,
/// `"math/0211159v1"` -> `("math/0211159", Some("v1"))`,
/// `"2503.12345"` -> `("2503.12345", None)`.
pub fn split_arxiv_id_and_version(raw_id: &str) -> Result<(String, Option<String>), ArxivCorpusError> {
    let trimmed = raw_id.trim();
    if trimmed.is_empty() {
        return Err(ArxivCorpusError::MissingPaperId(
            "empty arXiv ID".to_string(),
        ));
    }
    if let Some(v_pos) = trimmed.rfind('v') {
        let after_v = &trimmed[v_pos + 1..];
        let before_v = &trimmed[..v_pos];
        if !before_v.is_empty()
            && !after_v.is_empty()
            && after_v.bytes().all(|b| b.is_ascii_digit())
            && before_v
                .bytes()
                .last()
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false)
        {
            return Ok((before_v.to_string(), Some(format!("v{after_v}"))));
        }
    }
    Ok((trimmed.to_string(), None))
}

fn normalize_version_tag(v: &str) -> String {
    let trimmed = v.trim();
    if trimmed.starts_with('v') || trimmed.starts_with('V') {
        format!("v{}", &trimmed[1..])
    } else {
        format!("v{trimmed}")
    }
}

// ---------------------------------------------------------------------------
// Hosted Redistribution Gate & Structural LaTeX / HTML Extraction
// ---------------------------------------------------------------------------

/// Ingest an arXiv paper's metadata and optional LaTeX / `ar5iv` HTML body under `mode`.
///
/// ## Redistribution Gate Contract
/// - When `metadata.license_class == ArxivLicenseClass::PermissiveRedistributable`:
///   retains full text spans in both `HostedPublicShard` and `LocalPersonalBuild`.
/// - When `metadata.license_class == ArxivLicenseClass::RestrictedNonExclusive`:
///   - In [`IngestionMode::HostedPublicShard`]: **structurally strips all full-text body
///     prose**, keeping ONLY `CC0-1.0` bibliographic metadata, extracted structural anchor
///     IDs (`Theorem 1`, `Lemma 2.3`, section headings), symbol names/arities (with macro
///     expansions stripped), and the external `https://arxiv.org/abs/<id>` URL pointer.
///   - In [`IngestionMode::LocalPersonalBuild`]: retains full-text spans for local-only
///     personal indexing.
pub fn ingest_arxiv_paper(
    metadata: &ArxivMetadata,
    raw_fulltext_source: Option<&str>,
    mode: IngestionMode,
) -> ArxivIngestedPaper {
    let retain_full_text = match (metadata.license_class, mode) {
        (ArxivLicenseClass::PermissiveRedistributable, _) => true,
        (ArxivLicenseClass::RestrictedNonExclusive, IngestionMode::LocalPersonalBuild) => true,
        (ArxivLicenseClass::RestrictedNonExclusive, IngestionMode::HostedPublicShard) => false,
    };

    let source_provided = raw_fulltext_source
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let body_stripped_by_license_gate = !retain_full_text && source_provided;

    let (structural_anchors, symbol_signatures, body_spans) = match raw_fulltext_source {
        Some(src) if !src.trim().is_empty() => {
            extract_structure_and_spans(src, retain_full_text)
        }
        _ => (Vec::new(), Vec::new(), Vec::new()),
    };

    // Defensive post-condition assertion: restricted hosted shards MUST NEVER retain body spans.
    let final_body_spans = if retain_full_text {
        body_spans
    } else {
        Vec::new()
    };
    let final_full_text_retained = retain_full_text && !final_body_spans.is_empty();

    let bibliographic_provenance = metadata.bibliographic_provenance();
    let content_provenance = metadata.content_provenance();
    let external_abs_url = metadata.abs_url.clone();

    let rendered_bsrc = render_bsrc_payload(
        metadata,
        final_full_text_retained,
        &structural_anchors,
        &symbol_signatures,
        &final_body_spans,
    );
    let emitted_bsrc_sha256 = hash256(rendered_bsrc.as_bytes());

    let trust_entry = CorpusTrustBaselineEntry::new(
        format!("arxiv-ingest-{}", metadata.versioned_id),
        format!("arxiv:{}", metadata.versioned_id),
        None,
        1, // Preprint baseline (Tier 1) until corroborated by peer-review (Tier 2) or Lean kernel (Tier 3).
        if final_full_text_retained {
            "arxiv_fulltext_ingested"
        } else {
            "arxiv_metadata_anchor_stub"
        },
        5_000,
        format!(
            "arXiv {} ({:?}, mode={:?}, anchors={}, full_text={})",
            metadata.versioned_id,
            metadata.license_class,
            mode,
            structural_anchors.len(),
            final_full_text_retained
        ),
        if final_full_text_retained {
            content_provenance.clone()
        } else {
            bibliographic_provenance.clone()
        },
    );

    ArxivIngestedPaper {
        metadata: metadata.clone(),
        ingestion_mode: mode,
        full_text_retained: final_full_text_retained,
        body_stripped_by_license_gate,
        structural_anchors,
        symbol_signatures,
        body_spans: final_body_spans,
        external_abs_url,
        bibliographic_provenance,
        content_provenance,
        trust_entry,
        emitted_bsrc_sha256,
    }
}

fn render_bsrc_payload(
    meta: &ArxivMetadata,
    full_text_retained: bool,
    anchors: &[ArxivStructuralAnchor],
    symbols: &[ArxivSymbolSignature],
    spans: &[ArxivTextSpan],
) -> String {
    let mut out = String::new();
    out.push_str(&format!("ARXIV_ID: {}\n", meta.versioned_id));
    out.push_str(&format!("TITLE: {}\n", meta.title));
    out.push_str(&format!("AUTHORS: {}\n", meta.authors.join("; ")));
    out.push_str(&format!("PRIMARY_CATEGORY: {}\n", meta.primary_category));
    if !meta.secondary_categories.is_empty() {
        out.push_str(&format!(
            "SECONDARY_CATEGORIES: {}\n",
            meta.secondary_categories.join(", ")
        ));
    }
    out.push_str("METADATA_LICENSE: CC0-1.0\n");
    out.push_str(&format!(
        "CONTENT_LICENSE_URI: {}\n",
        meta.license_uri
            .as_deref()
            .unwrap_or("https://arxiv.org/licenses/nonexclusive-distrib/1.0/")
    ));
    out.push_str(&format!("EXTERNAL_URL: {}\n", meta.abs_url));

    for anchor in anchors {
        out.push_str(&format!("ANCHOR [{}]: {}", anchor.kind.as_str(), anchor.anchor_id));
        if let Some(ref lbl) = anchor.label {
            out.push_str(&format!(" (label={lbl})"));
        }
        if let Some(ref h) = anchor.heading {
            out.push_str(&format!(" -- {h}"));
        }
        out.push('\n');
    }

    for sym in symbols {
        out.push_str(&format!(
            "SYMBOL [{}]: {}/{}",
            sym.kind, sym.symbol, sym.arity
        ));
        if full_text_retained {
            if let Some(ref exp) = sym.expansion {
                out.push_str(&format!(" := {exp}"));
            }
        }
        out.push('\n');
    }

    if full_text_retained {
        for sp in spans {
            out.push_str(&format!(
                "\n--- SPAN [{} | {}] ---\n{}\n",
                sp.anchor_id, sp.role, sp.text
            ));
        }
    }

    out
}

fn extract_structure_and_spans(
    src: &str,
    retain_full_text: bool,
) -> (
    Vec<ArxivStructuralAnchor>,
    Vec<ArxivSymbolSignature>,
    Vec<ArxivTextSpan>,
) {
    let trimmed = src.trim();
    if trimmed.contains("<html")
        || trimmed.contains("<article")
        || trimmed.contains("ltx_theorem")
        || trimmed.contains("ltx_section")
    {
        extract_from_ar5iv_html(trimmed, retain_full_text)
    } else {
        extract_from_latex(trimmed, retain_full_text)
    }
}

fn extract_from_latex(
    latex: &str,
    retain_full_text: bool,
) -> (
    Vec<ArxivStructuralAnchor>,
    Vec<ArxivSymbolSignature>,
    Vec<ArxivTextSpan>,
) {
    let mut anchors = Vec::new();
    let mut symbols = Vec::new();
    let mut spans = Vec::new();

    let mut sec_num = 0usize;
    let mut subsec_num = 0usize;
    let mut env_counters: BTreeMap<&'static str, usize> = BTreeMap::new();

    // Strip LaTeX `%` line comments (preserving `\%`).
    let mut clean_lines = Vec::new();
    for raw_line in latex.lines() {
        let stripped = strip_latex_comment(raw_line);
        clean_lines.push(stripped);
    }
    let clean_doc = clean_lines.join("\n");

    // 1. Extract symbol macro / operator declarations from `\newcommand`, `\renewcommand`, `\DeclareMathOperator`.
    extract_latex_symbols(&clean_doc, retain_full_text, &mut symbols);

    // 2. Scan sections, theorem-like environments, and prose blocks line-by-line / block-by-block.
    let mut current_section_anchor = "Document".to_string();
    let mut current_prose_buf = String::new();
    let mut active_env: Option<(ArxivAnchorKind, String, Option<String>, String)> = None;
    let mut active_proof_for: Option<(String, String)> = None;

    for line in &clean_lines {
        let t = line.trim();

        // Handle `\section{...}` / `\section*{...}` / `\subsection{...}`
        if let Some((is_sub, heading_raw, after_sec)) = parse_latex_section_cmd(t) {
            if retain_full_text && !current_prose_buf.trim().is_empty() {
                spans.push(ArxivTextSpan {
                    anchor_id: current_section_anchor.clone(),
                    role: "section_prose".to_string(),
                    text: current_prose_buf.trim().to_string(),
                });
            }
            current_prose_buf.clear();

            let inline_label = extract_first_latex_cmd_arg(t, "\\label").and_then(sanitize_label);
            let clean_heading = sanitize_heading(&heading_raw);
            let anchor_id = if is_sub {
                subsec_num += 1;
                if sec_num > 0 {
                    format!("Subsection {sec_num}.{subsec_num}")
                } else {
                    format!("Subsection {subsec_num}")
                }
            } else {
                sec_num += 1;
                subsec_num = 0;
                format!("Section {sec_num}")
            };
            let kind = if is_sub {
                ArxivAnchorKind::Subsection
            } else {
                ArxivAnchorKind::Section
            };
            anchors.push(ArxivStructuralAnchor {
                anchor_id: anchor_id.clone(),
                kind,
                label: inline_label,
                heading: if clean_heading.is_empty() {
                    None
                } else {
                    Some(clean_heading)
                },
            });
            current_section_anchor = anchor_id;
            if retain_full_text && !after_sec.trim().is_empty() {
                current_prose_buf.push_str(after_sec.trim());
                current_prose_buf.push('\n');
            }
            continue;
        }

        // Handle `\begin{proof}` .. `\end{proof}`
        if active_env.is_none() && active_proof_for.is_none() && t.contains("\\begin{proof}") {
            if retain_full_text && !current_prose_buf.trim().is_empty() {
                spans.push(ArxivTextSpan {
                    anchor_id: current_section_anchor.clone(),
                    role: "section_prose".to_string(),
                    text: current_prose_buf.trim().to_string(),
                });
            }
            current_prose_buf.clear();

            let after_begin = t
                .split_once("\\begin{proof}")
                .map(|(_, r)| r)
                .unwrap_or("");
            if let Some((proof_body, _)) = after_begin.split_once("\\end{proof}") {
                if retain_full_text && !proof_body.trim().is_empty() {
                    spans.push(ArxivTextSpan {
                        anchor_id: current_section_anchor.clone(),
                        role: "proof".to_string(),
                        text: proof_body.trim().to_string(),
                    });
                }
            } else {
                active_proof_for = Some((current_section_anchor.clone(), after_begin.to_string()));
            }
            continue;
        }

        if let Some((proof_anchor, mut proof_buf)) = active_proof_for.take() {
            if let Some((before_end, _)) = t.split_once("\\end{proof}") {
                proof_buf.push('\n');
                proof_buf.push_str(before_end);
                if retain_full_text && !proof_buf.trim().is_empty() {
                    spans.push(ArxivTextSpan {
                        anchor_id: proof_anchor,
                        role: "proof".to_string(),
                        text: proof_buf.trim().to_string(),
                    });
                }
            } else {
                proof_buf.push('\n');
                proof_buf.push_str(t);
                active_proof_for = Some((proof_anchor, proof_buf));
            }
            continue;
        }

        // Handle theorem-like environments: `\begin{theorem}`, `\begin{lemma}`, etc.
        if active_env.is_none() {
            if let Some((kind, env_name, after_begin)) = detect_latex_theorem_begin(t) {
                if retain_full_text && !current_prose_buf.trim().is_empty() {
                    spans.push(ArxivTextSpan {
                        anchor_id: current_section_anchor.clone(),
                        role: "section_prose".to_string(),
                        text: current_prose_buf.trim().to_string(),
                    });
                }
                current_prose_buf.clear();

                let count = env_counters.entry(kind.as_str()).or_insert(0);
                *count += 1;
                let anchor_id = if sec_num > 0 && matches!(kind, ArxivAnchorKind::Lemma) {
                    format!("{} {sec_num}.{}", kind.display_prefix(), *count)
                } else {
                    format!("{} {}", kind.display_prefix(), *count)
                };

                let end_tag = format!("\\end{{{env_name}}}");
                if let Some((env_body, _)) = after_begin.split_once(&end_tag) {
                    let lbl = extract_first_latex_cmd_arg(env_body, "\\label")
                        .and_then(sanitize_label);
                    anchors.push(ArxivStructuralAnchor {
                        anchor_id: anchor_id.clone(),
                        kind,
                        label: lbl,
                        heading: None,
                    });
                    if retain_full_text {
                        let cleaned_stmt = strip_label_commands(env_body);
                        if !cleaned_stmt.trim().is_empty() {
                            spans.push(ArxivTextSpan {
                                anchor_id: anchor_id.clone(),
                                role: "theorem_statement".to_string(),
                                text: cleaned_stmt.trim().to_string(),
                            });
                        }
                    }
                    current_section_anchor = anchor_id;
                } else {
                    let lbl = extract_first_latex_cmd_arg(after_begin, "\\label")
                        .and_then(sanitize_label);
                    active_env = Some((kind, anchor_id, lbl, format!("{env_name}\0{after_begin}")));
                }
                continue;
            }
        } else if let Some((kind, anchor_id, mut lbl, packed)) = active_env.take() {
            let (env_name, mut env_buf) = packed
                .split_once('\0')
                .map(|(n, b)| (n.to_string(), b.to_string()))
                .unwrap_or_else(|| ("theorem".to_string(), packed));
            let end_tag = format!("\\end{{{env_name}}}");
            if let Some((before_end, _)) = t.split_once(&end_tag) {
                env_buf.push('\n');
                env_buf.push_str(before_end);
                if lbl.is_none() {
                    lbl = extract_first_latex_cmd_arg(&env_buf, "\\label").and_then(sanitize_label);
                }
                anchors.push(ArxivStructuralAnchor {
                    anchor_id: anchor_id.clone(),
                    kind,
                    label: lbl,
                    heading: None,
                });
                if retain_full_text {
                    let cleaned_stmt = strip_label_commands(&env_buf);
                    if !cleaned_stmt.trim().is_empty() {
                        spans.push(ArxivTextSpan {
                            anchor_id: anchor_id.clone(),
                            role: "theorem_statement".to_string(),
                            text: cleaned_stmt.trim().to_string(),
                        });
                    }
                }
                current_section_anchor = anchor_id;
            } else {
                if lbl.is_none() {
                    lbl = extract_first_latex_cmd_arg(t, "\\label").and_then(sanitize_label);
                }
                env_buf.push('\n');
                env_buf.push_str(t);
                active_env = Some((kind, anchor_id, lbl, format!("{env_name}\0{env_buf}")));
            }
            continue;
        }

        // Accumulate general body prose ONLY when full text retention is authorized!
        if retain_full_text && !is_latex_boilerplate_line(t) {
            current_prose_buf.push_str(t);
            current_prose_buf.push('\n');
        }
    }

    if retain_full_text && !current_prose_buf.trim().is_empty() {
        spans.push(ArxivTextSpan {
            anchor_id: current_section_anchor,
            role: "section_prose".to_string(),
            text: current_prose_buf.trim().to_string(),
        });
    }

    (anchors, symbols, spans)
}

fn extract_from_ar5iv_html(
    html: &str,
    retain_full_text: bool,
) -> (
    Vec<ArxivStructuralAnchor>,
    Vec<ArxivSymbolSignature>,
    Vec<ArxivTextSpan>,
) {
    let mut anchors = Vec::new();
    let mut spans = Vec::new();

    // Extract HTML section headings (`<h1>`..`<h4>`).
    for tag in ["h1", "h2", "h3"] {
        for (attrs, inner) in find_all_elements(html, tag) {
            let text = sanitize_heading(&strip_html_tags(inner));
            if text.is_empty() {
                continue;
            }
            let id_attr = extract_xml_attr(attrs, "id").and_then(sanitize_label);
            let kind = if tag == "h3" {
                ArxivAnchorKind::Subsection
            } else {
                ArxivAnchorKind::Section
            };
            let anchor_id = format!("{} {}", kind.display_prefix(), anchors.len() + 1);
            anchors.push(ArxivStructuralAnchor {
                anchor_id,
                kind,
                label: id_attr,
                heading: Some(text),
            });
        }
    }

    // Extract `ar5iv` theorem blocks (`<div class="ltx_theorem ..." id="...">`).
    for (attrs, inner) in find_all_elements(html, "div") {
        let Some(class_val) = extract_xml_attr(attrs, "class") else {
            continue;
        };
        if !class_val.contains("ltx_theorem") {
            continue;
        }
        let kind = if class_val.contains("lemma") || class_val.contains("lem") {
            ArxivAnchorKind::Lemma
        } else if class_val.contains("prop") {
            ArxivAnchorKind::Proposition
        } else if class_val.contains("cor") {
            ArxivAnchorKind::Corollary
        } else if class_val.contains("def") {
            ArxivAnchorKind::Definition
        } else {
            ArxivAnchorKind::Theorem
        };
        let id_attr = extract_xml_attr(attrs, "id").and_then(sanitize_label);
        let title_tag = find_first_element(inner, "h6")
            .or_else(|| find_first_element(inner, "span"))
            .map(|(_, t)| strip_html_tags(t))
            .unwrap_or_default();
        let anchor_id = extract_canonical_theorem_title(&title_tag)
            .unwrap_or_else(|| format!("{} {}", kind.display_prefix(), anchors.len() + 1));

        anchors.push(ArxivStructuralAnchor {
            anchor_id: anchor_id.clone(),
            kind,
            label: id_attr,
            heading: None,
        });

        if retain_full_text {
            let full_block_text = strip_html_tags(inner);
            if !full_block_text.is_empty() {
                spans.push(ArxivTextSpan {
                    anchor_id,
                    role: "theorem_statement".to_string(),
                    text: full_block_text,
                });
            }
        }
    }

    if retain_full_text {
        for (_, p_inner) in find_all_elements(html, "p") {
            let p_text = strip_html_tags(p_inner);
            if !p_text.is_empty() {
                spans.push(ArxivTextSpan {
                    anchor_id: "Document".to_string(),
                    role: "html_block".to_string(),
                    text: p_text,
                });
            }
        }
    }

    (anchors, Vec::new(), spans)
}

fn extract_canonical_theorem_title(raw: &str) -> Option<String> {
    let mentions = crate::corpus::openreview::extract_academic_anchor_mentions(raw);
    mentions.into_iter().next()
}

fn strip_latex_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let mut backslashes = 0usize;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                backslashes += 1;
                j -= 1;
            }
            if backslashes % 2 == 0 {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn parse_latex_section_cmd(line: &str) -> Option<(bool, String, &str)> {
    for (cmd, is_sub) in [
        ("\\subsection*{", true),
        ("\\subsection{", true),
        ("\\section*{", false),
        ("\\section{", false),
    ] {
        if let Some(rest) = line.strip_prefix(cmd) {
            if let Some((arg, trailing)) = read_balanced_braces(rest) {
                return Some((is_sub, arg.to_string(), trailing));
            }
        }
    }
    None
}

fn detect_latex_theorem_begin(line: &str) -> Option<(ArxivAnchorKind, &'static str, &str)> {
    const ENVS: &[(&str, ArxivAnchorKind)] = &[
        ("theorem", ArxivAnchorKind::Theorem),
        ("thm", ArxivAnchorKind::Theorem),
        ("lemma", ArxivAnchorKind::Lemma),
        ("lem", ArxivAnchorKind::Lemma),
        ("proposition", ArxivAnchorKind::Proposition),
        ("prop", ArxivAnchorKind::Proposition),
        ("corollary", ArxivAnchorKind::Corollary),
        ("cor", ArxivAnchorKind::Corollary),
        ("definition", ArxivAnchorKind::Definition),
        ("defn", ArxivAnchorKind::Definition),
        ("assumption", ArxivAnchorKind::Assumption),
        ("remark", ArxivAnchorKind::Remark),
    ];

    for &(env, kind) in ENVS {
        let pat = format!("\\begin{{{env}}}");
        if let Some(pos) = line.find(&pat) {
            let after = &line[pos + pat.len()..];
            // Strip optional `[Short Name]` argument on `\begin{theorem}[...]` so prose in
            // optional brackets never leaks into restricted anchor records.
            let after_opt = if let Some(stripped) = after.trim_start().strip_prefix('[') {
                if let Some(close_bracket) = stripped.find(']') {
                    &stripped[close_bracket + 1..]
                } else {
                    after
                }
            } else {
                after
            };
            return Some((kind, env, after_opt));
        }
    }
    None
}

fn extract_latex_symbols(
    doc: &str,
    retain_full_text: bool,
    out: &mut Vec<ArxivSymbolSignature>,
) {
    let mut seen = BTreeSet::new();
    for (cmd_prefix, kind) in [
        ("\\newcommand", "macro"),
        ("\\renewcommand", "macro"),
        ("\\DeclareMathOperator*", "operator"),
        ("\\DeclareMathOperator", "operator"),
    ] {
        let mut cursor = doc;
        while let Some(pos) = cursor.find(cmd_prefix) {
            let after_cmd = &cursor[pos + cmd_prefix.len()..];
            // Ensure we didn't match `\DeclareMathOperator` prefix of `\DeclareMathOperator*` twice.
            if cmd_prefix == "\\DeclareMathOperator" && after_cmd.starts_with('*') {
                cursor = &after_cmd[1..];
                continue;
            }
            let trimmed = after_cmd.trim_start();
            let Some(after_open) = trimmed.strip_prefix('{') else {
                cursor = after_cmd;
                continue;
            };
            let Some((sym_raw, mut rest)) = read_balanced_braces(after_open) else {
                cursor = after_cmd;
                continue;
            };
            let sym = sym_raw.trim();
            if is_valid_latex_macro_name(sym) {
                rest = rest.trim_start();
                let mut arity = 0u8;
                if let Some(after_br) = rest.strip_prefix('[') {
                    if let Some(end_br) = after_br.find(']') {
                        arity = after_br[..end_br].trim().parse::<u8>().unwrap_or(0);
                        rest = after_br[end_br + 1..].trim_start();
                    }
                }
                // Optional default arg `[default]`
                if let Some(after_def) = rest.strip_prefix('[') {
                    if let Some(end_def) = after_def.find(']') {
                        rest = after_def[end_def + 1..].trim_start();
                    }
                }
                let expansion = if let Some(exp_open) = rest.strip_prefix('{') {
                    read_balanced_braces(exp_open).map(|(e, _)| e.trim().to_string())
                } else {
                    None
                };

                if seen.insert(sym.to_string()) {
                    out.push(ArxivSymbolSignature {
                        symbol: sym.to_string(),
                        arity,
                        kind: kind.to_string(),
                        expansion: if retain_full_text { expansion } else { None },
                    });
                }
            }
            cursor = after_cmd;
        }
    }
}

fn is_valid_latex_macro_name(sym: &str) -> bool {
    let Some(name) = sym.strip_prefix('\\') else {
        return false;
    };
    !name.is_empty()
        && name.len() <= 48
        && name.bytes().all(|b| b.is_ascii_alphabetic() || b == b'@')
}

fn read_balanced_braces(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut depth = 1usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&s[..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_first_latex_cmd_arg(s: &str, cmd: &str) -> Option<String> {
    let pat = format!("{cmd}{{");
    let pos = s.find(&pat)?;
    let after = &s[pos + pat.len()..];
    let (arg, _) = read_balanced_braces(after)?;
    Some(arg.trim().to_string())
}

fn strip_label_commands(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find("\\label{") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + "\\label{".len()..];
        if let Some((_, trailing)) = read_balanced_braces(after) {
            rest = trailing;
        } else {
            break;
        }
    }
    out.push_str(rest);
    out
}

fn sanitize_label(raw: String) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }
    if trimmed.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-' | b'.')
    }) {
        Some(trimmed.to_string())
    } else {
        None
    }
}

fn sanitize_heading(raw: &str) -> String {
    let without_labels = strip_label_commands(raw);
    let collapsed: String = without_labels
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.chars().count() <= 120 {
        collapsed
    } else {
        collapsed.chars().take(120).collect()
    }
}

fn is_latex_boilerplate_line(t: &str) -> bool {
    t.is_empty()
        || t.starts_with("\\documentclass")
        || t.starts_with("\\usepackage")
        || t.starts_with("\\newcommand")
        || t.starts_with("\\renewcommand")
        || t.starts_with("\\DeclareMathOperator")
        || t.starts_with("\\begin{document}")
        || t.starts_with("\\end{document}")
        || t.starts_with("\\maketitle")
}

// ---------------------------------------------------------------------------
// Low-level Zero-Dep XML Slice Helpers
// ---------------------------------------------------------------------------

fn strip_xml_comments(xml: &str) -> Result<String, ArxivCorpusError> {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        let Some(end) = after.find("-->") else {
            return Err(ArxivCorpusError::InvalidXml(
                "unterminated XML comment".to_string(),
            ));
        };
        rest = &after[end + 3..];
    }
    out.push_str(rest);
    Ok(out)
}

fn tag_local_name_matches(raw_tag_name: &str, target_local: &str) -> bool {
    let local = match raw_tag_name.rsplit_once(':') {
        Some((_, l)) => l,
        None => raw_tag_name,
    };
    local == target_local
}

fn scan_next_tag(s: &str, from: usize) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if s[i..].starts_with("<![CDATA[") {
                if let Some(end_cdata) = s[i + 9..].find("]]>") {
                    i += 9 + end_cdata + 3;
                    continue;
                }
                return None;
            }
            if s[i..].starts_with("<?") {
                if let Some(end_pi) = s[i + 2..].find("?>") {
                    i += 2 + end_pi + 2;
                    continue;
                }
                return None;
            }
            if s[i..].starts_with("<!") {
                if let Some(end_decl) = s[i + 2..].find('>') {
                    i += 2 + end_decl + 1;
                    continue;
                }
                return None;
            }
            // Scan until closing `>` respecting quoted attribute values.
            let mut j = i + 1;
            let mut quote: Option<u8> = None;
            while j < bytes.len() {
                let b = bytes[j];
                if let Some(q) = quote {
                    if b == q {
                        quote = None;
                    }
                } else if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some((i, j + 1));
                }
                j += 1;
            }
            return None;
        }
        i += 1;
    }
    None
}

fn split_tag_name_and_attrs(tag_inside: &str) -> (&str, &str, bool) {
    let trimmed = tag_inside.trim();
    let self_closing = trimmed.ends_with('/');
    let core = if self_closing {
        trimmed[..trimmed.len() - 1].trim_end()
    } else {
        trimmed
    };
    match core.find(|c: char| c.is_whitespace()) {
        Some(idx) => (&core[..idx], core[idx..].trim(), self_closing),
        None => (core, "", self_closing),
    }
}

/// Find all outer XML blocks (`<ns:local ...>...</ns:local>`) matching `local_name`,
/// returning the full element slice including opening and closing tags.
fn find_element_blocks<'a>(xml: &'a str, local_name: &str) -> Vec<&'a str> {
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some((open_start, open_end)) = scan_next_tag(xml, cursor) {
        let inside = &xml[open_start + 1..open_end - 1];
        if inside.starts_with('/') {
            cursor = open_end;
            continue;
        }
        let (name, _, self_closing) = split_tag_name_and_attrs(inside);
        if tag_local_name_matches(name, local_name) {
            if self_closing {
                blocks.push(&xml[open_start..open_end]);
                cursor = open_end;
                continue;
            }
            let mut depth = 1usize;
            let mut search_pos = open_end;
            let mut matched_end = None;
            while let Some((t_start, t_end)) = scan_next_tag(xml, search_pos) {
                let t_in = xml[t_start + 1..t_end - 1].trim();
                if let Some(close_name) = t_in.strip_prefix('/') {
                    if tag_local_name_matches(close_name.trim(), local_name) {
                        depth -= 1;
                        if depth == 0 {
                            matched_end = Some(t_end);
                            break;
                        }
                    }
                } else {
                    let (n2, _, sc2) = split_tag_name_and_attrs(t_in);
                    if !sc2 && tag_local_name_matches(n2, local_name) {
                        depth += 1;
                    }
                }
                search_pos = t_end;
            }
            if let Some(end_idx) = matched_end {
                blocks.push(&xml[open_start..end_idx]);
                cursor = end_idx;
                continue;
            }
        }
        cursor = open_end;
    }
    blocks
}

/// Find the first element matching `local_name` and return `(attributes_slice, inner_xml_slice)`.
fn find_first_element<'a>(xml: &'a str, local_name: &str) -> Option<(&'a str, &'a str)> {
    find_all_elements(xml, local_name).into_iter().next()
}

/// Find all elements matching `local_name` and return `(attributes_slice, inner_xml_slice)`.
fn find_all_elements<'a>(xml: &'a str, local_name: &str) -> Vec<(&'a str, &'a str)> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some((open_start, open_end)) = scan_next_tag(xml, cursor) {
        let inside = &xml[open_start + 1..open_end - 1];
        if inside.starts_with('/') {
            cursor = open_end;
            continue;
        }
        let (name, attrs, self_closing) = split_tag_name_and_attrs(inside);
        if tag_local_name_matches(name, local_name) {
            if self_closing {
                out.push((attrs, ""));
                cursor = open_end;
                continue;
            }
            let mut depth = 1usize;
            let mut search_pos = open_end;
            let mut close_pair = None;
            while let Some((t_start, t_end)) = scan_next_tag(xml, search_pos) {
                let t_in = xml[t_start + 1..t_end - 1].trim();
                if let Some(close_name) = t_in.strip_prefix('/') {
                    if tag_local_name_matches(close_name.trim(), local_name) {
                        depth -= 1;
                        if depth == 0 {
                            close_pair = Some((t_start, t_end));
                            break;
                        }
                    }
                } else {
                    let (n2, _, sc2) = split_tag_name_and_attrs(t_in);
                    if !sc2 && tag_local_name_matches(n2, local_name) {
                        depth += 1;
                    }
                }
                search_pos = t_end;
            }
            if let Some((c_start, c_end)) = close_pair {
                out.push((attrs, &xml[open_end..c_start]));
                cursor = c_end;
                continue;
            }
        }
        cursor = open_end;
    }
    out
}

fn extract_xml_attr(attrs: &str, attr_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        if i == name_start {
            break;
        }
        let found_name = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let q = bytes[i];
        if q != b'"' && q != b'\'' {
            continue;
        }
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != q {
            i += 1;
        }
        let val = &attrs[val_start..i];
        if i < bytes.len() {
            i += 1;
        }
        if tag_local_name_matches(found_name, attr_name) {
            return Some(unescape_xml_entities(val));
        }
    }
    None
}

fn strip_cdata(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find("<![CDATA[") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 9..];
        if let Some(end) = after.find("]]>") {
            out.push_str(&after[..end]);
            rest = &after[end + 3..];
        } else {
            out.push_str(after);
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn unescape_xml_entities(input: &str) -> String {
    let no_cdata = strip_cdata(input);
    let mut out = String::with_capacity(no_cdata.len());
    let mut rest = no_cdata.as_str();
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let ent = &after[..semi];
            let decoded = match ent {
                "lt" => Some('<'),
                "gt" => Some('>'),
                "amp" => Some('&'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
            } else {
                out.push('&');
                out.push_str(ent);
                out.push(';');
            }
            rest = &after[semi + 1..];
        } else {
            out.push('&');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn unescape_and_collapse_ws(s: &str) -> String {
    let unescaped = unescape_xml_entities(s);
    unescaped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            out.push(' ');
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    unescape_and_collapse_ws(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_license_classifier_fail_closed() {
        assert_eq!(
            classify_arxiv_license(Some("http://creativecommons.org/licenses/by/4.0/")),
            ArxivLicenseClass::PermissiveRedistributable
        );
        assert_eq!(
            classify_arxiv_license(Some("https://creativecommons.org/licenses/by-sa/4.0/")),
            ArxivLicenseClass::PermissiveRedistributable
        );
        assert_eq!(
            classify_arxiv_license(Some("http://creativecommons.org/publicdomain/zero/1.0/")),
            ArxivLicenseClass::PermissiveRedistributable
        );
        assert_eq!(
            classify_arxiv_license(Some("http://arxiv.org/licenses/nonexclusive-distrib/1.0/")),
            ArxivLicenseClass::RestrictedNonExclusive
        );
        assert_eq!(
            classify_arxiv_license(Some("http://creativecommons.org/licenses/by-nc-sa/4.0/")),
            ArxivLicenseClass::RestrictedNonExclusive
        );
        assert_eq!(
            classify_arxiv_license(Some("http://creativecommons.org/licenses/by-nd/4.0/")),
            ArxivLicenseClass::RestrictedNonExclusive
        );
        assert_eq!(
            classify_arxiv_license(None),
            ArxivLicenseClass::RestrictedNonExclusive
        );
        assert_eq!(
            classify_arxiv_license(Some("https://example.org/custom-license")),
            ArxivLicenseClass::RestrictedNonExclusive
        );
    }
}
