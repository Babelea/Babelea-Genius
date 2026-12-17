//! Phase G4 (`#14`, `#15`, `#16`, `#17`): License-Compliant Academic & Peer-Review
//! Corpus Pipelines.
//!
//! Provides zero-dependency, license-enforcing ingestion connectors and formal
//! verification auditors for:
//! - [`openreview`]: OpenReview API v2 & legacy v1 public forum connector
//!   (`CC0-1.0` submission metadata + `CC-BY-4.0` Official Reviews, Author
//!   Rebuttals, Meta-Reviews, and Paper Decisions) with strict `readers`
//!   `"everyone"` filtering and Tier-2 baseline trust mapping (`#15`).
//! - [`arxiv`]: arXiv OAI-PMH & Atom XML metadata parser, per-paper license
//!   classifier (`PermissiveRedistributable` vs `RestrictedNonExclusive`), and
//!   [`arxiv::IngestionMode`] hosted redistribution gate guaranteeing zero
//!   protected body-prose leakage into hosted `.bsrc` shards (`#16`).
//! - [`mathlib`]: Lean 4 / Mathlib4 (`Apache-2.0`) repository & `import` DAG
//!   batch indexer paired with [`mathlib::KernelAxiomAuditor`] (`#print axioms`
//!   kernel verification receipt runner rejecting `sorryAx` and unapproved
//!   custom axioms) (`#17`).

pub mod arxiv;
pub mod mathlib;
pub mod openreview;

use crate::serve::bproof::{hex_encode_32, Hasher256};
use crate::serve::{JsonVal, parse_json};
use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

pub use arxiv::{
    classify_arxiv_license, ingest_arxiv_paper, parse_arxiv_atom_xml, parse_arxiv_oai_pmh_xml,
     parse_arxiv_xml, ArxivAnchorKind, ArxivCorpusError, ArxivIngestedPaper, ArxivLicenseClass,
    ArxivMetadata, ArxivStructuralAnchor, ArxivSymbolSignature, ArxivTextSpan, IngestionMode,
};
pub use mathlib::{
    index_lean_repository, index_lean_virtual_files, parse_lakefile_lean, parse_lakefile_toml,
    parse_lean_toolchain, parse_print_axioms_output, path_to_lean_module_name, AxiomAuditReceipt,
    FormalKernelOutcome, KernelAxiomAuditor, KernelAuditorConfig, LakePackageSpec,
    LeanDeclKind, LeanDeclarationRecord, LeanImportDag, LeanModuleRecord, MathlibError,
    MathlibShardManifest, STANDARD_LEAN4_AXIOMS,
};
pub use openreview::{
    parse_openreview_forum_json, parse_rating_prefix, OpenReviewClientConfig, OpenReviewComment,
    OpenReviewDecision, OpenReviewError, OpenReviewForumThread, OpenReviewHttpClient,
    OpenReviewMetaReview, OpenReviewNoteKind, OpenReviewRebuttal, OpenReviewReview,
    OpenReviewSubmission, PaperDecisionOutcome, ReviewDiscussionThread,
};

/// Domain-separation prefix for [`CorpusTrustBaselineEntry`] SHA-256 commitments.
const TRUST_BASELINE_DOMAIN: &[u8] = b"BABELEA-CORPUS-TRUST-BASELINE-V1\0";

/// Default TCP connect timeout (3 seconds) for zero-dep corpus HTTP connectors.
pub const DEFAULT_CORPUS_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Default TCP read/write timeout (15 seconds) for zero-dep corpus HTTP connectors.
pub const DEFAULT_CORPUS_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Default maximum HTTP response body size (8 MiB) for corpus HTTP connectors.
pub const DEFAULT_CORPUS_MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_CHUNK_LINE_BYTES: usize = 1024;
const MAX_HTTP_INTERIM_RESPONSES: usize = 8;
const MAX_HTTP_TRAILER_LINES: usize = 64;

/// Canonical SPDX / corpus license classification attached to every ingested record.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SpdxLicenseKind {
    /// Creative Commons CC0 1.0 Universal Public Domain Dedication (`CC0-1.0`).
    Cc0_1_0,
    /// Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
    CcBy4_0,
    /// Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`).
    CcBySa4_0,
    /// Permissive Creative Commons legacy version (`CC-BY-*` / `CC-BY-SA-*` / Public Domain Mark).
    CcPermissiveOther(String),
    /// Apache License 2.0 (`Apache-2.0`), e.g. Lean 4 and Mathlib4.
    Apache2_0,
    /// arXiv.org perpetual, non-exclusive license to distribute (`arXiv-NonExclusive-1.0`).
    ArxivNonExclusive1_0,
    /// Non-commercial or no-derivatives Creative Commons license (`CC-BY-NC*` / `CC-BY-ND*`).
    CcRestricted(String),
    /// Unspecified, missing, or proprietary/unknown license (`Restricted-Unknown`).
    UnknownRestricted,
}

impl SpdxLicenseKind {
    /// Canonical SPDX or Babelea license identifier stored in `.bpack` / `.bres` metadata.
    pub fn spdx_id(&self) -> &str {
        match self {
            Self::Cc0_1_0 => "CC0-1.0",
            Self::CcBy4_0 => "CC-BY-4.0",
            Self::CcBySa4_0 => "CC-BY-SA-4.0",
            Self::CcPermissiveOther(id) => id.as_str(),
            Self::Apache2_0 => "Apache-2.0",
            Self::ArxivNonExclusive1_0 => "arXiv-NonExclusive-1.0",
            Self::CcRestricted(id) => id.as_str(),
            Self::UnknownRestricted => "LicenseRef-Restricted-Unknown",
        }
    }

    /// Returns `true` iff full-text redistribution in hosted public `.bpack` / `.bsrc`
    /// shards is legally permitted under this license.
    pub fn permits_hosted_fulltext(&self) -> bool {
        matches!(
            self,
            Self::Cc0_1_0
                | Self::CcBy4_0
                | Self::CcBySa4_0
                | Self::CcPermissiveOther(_)
                | Self::Apache2_0
        )
    }
}

/// Mandatory license and attribution provenance attached to every corpus item and trust signal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LicenseProvenance {
    /// Canonical SPDX / license identifier (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0`, etc.).
    pub license_kind: SpdxLicenseKind,
    /// Upstream license URI (e.g. `https://creativecommons.org/licenses/by/4.0/`).
    pub license_uri: String,
    /// Canonical upstream URL for attribution or external pointer resolution.
    pub attribution_url: String,
    /// Required attribution credit or signature group (e.g. OpenReview reviewer signature or authors).
    pub attribution_credit: Option<String>,
    /// Whether hosted public `.bsrc` full-text redistribution is permitted.
    pub hosted_fulltext_permitted: bool,
}

impl LicenseProvenance {
    /// Construct `CC0-1.0` provenance for public bibliographic submission metadata.
    pub fn cc0_metadata(attribution_url: impl Into<String>) -> Self {
        Self {
            license_kind: SpdxLicenseKind::Cc0_1_0,
            license_uri: "https://creativecommons.org/publicdomain/zero/1.0/".to_string(),
            attribution_url: attribution_url.into(),
            attribution_credit: None,
            hosted_fulltext_permitted: true,
        }
    }

    /// Construct `CC-BY-4.0` provenance with mandatory canonical URL and attribution signature/credit.
    pub fn cc_by_4_0(
        attribution_url: impl Into<String>,
        attribution_credit: impl Into<String>,
    ) -> Self {
        Self {
            license_kind: SpdxLicenseKind::CcBy4_0,
            license_uri: "https://creativecommons.org/licenses/by/4.0/".to_string(),
            attribution_url: attribution_url.into(),
            attribution_credit: Some(attribution_credit.into()),
            hosted_fulltext_permitted: true,
        }
    }

    /// Construct `Apache-2.0` provenance (e.g. Lean 4 / Mathlib4).
    pub fn apache_2_0(
        attribution_url: impl Into<String>,
        attribution_credit: Option<String>,
    ) -> Self {
        Self {
            license_kind: SpdxLicenseKind::Apache2_0,
            license_uri: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            attribution_url: attribution_url.into(),
            attribution_credit,
            hosted_fulltext_permitted: true,
        }
    }

    /// Serialize this provenance record as a deterministic [`JsonVal`] object.
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "spdx_id".to_string(),
            JsonVal::Str(self.license_kind.spdx_id().to_string()),
        );
        map.insert(
            "license_uri".to_string(),
            JsonVal::Str(self.license_uri.clone()),
        );
        map.insert(
            "attribution_url".to_string(),
            JsonVal::Str(self.attribution_url.clone()),
        );
        map.insert(
            "attribution_credit".to_string(),
            match &self.attribution_credit {
                Some(c) => JsonVal::Str(c.clone()),
                None => JsonVal::Null,
            },
        );
        map.insert(
            "hosted_fulltext_permitted".to_string(),
            JsonVal::Bool(self.hosted_fulltext_permitted),
        );
        JsonVal::Obj(map)
    }
}

/// Structured trust baseline signal emitted by corpus connectors for `TrustLedger` / `.bres`.
///
/// - OpenReview peer-review, rebuttal, meta-review, and decision signals emit `trust_tier = 2`
///   (Tier-2 peer-reviewed baseline).
/// - Lean 4 kernel `#print axioms` `FormalPass` receipts emit `trust_tier = 3`
///   (Tier-3 formally verified receipt), while kernel rejections emit `trust_tier = 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusTrustBaselineEntry {
    /// Deterministic identifier of this trust ledger entry.
    pub entry_id: String,
    /// Canonical document or module identifier (`openreview:<forum>`, `arxiv:<id>`, `lean4:<module>`).
    pub target_doc_id: String,
    /// Optional fine-grained section, theorem, or declaration anchor (`Theorem 1`, `Monoid.mul_one`).
    pub target_anchor_id: Option<String>,
    /// Trust tier (`0` = rejected/unverified, `2` = peer-review baseline, `3` = formal kernel verified).
    pub trust_tier: u8,
    /// Machine-readable signal category (`openreview_review`, `openreview_decision`, `lean4_formal_pass`, etc.).
    pub signal_kind: String,
    /// Normalized confidence score in basis points (`0..=10_000`).
    pub confidence_bp: u16,
    /// Concise human/agent audit summary.
    pub summary: String,
    /// Mandatory license and attribution provenance.
    pub provenance: LicenseProvenance,
    /// Domain-separated 256-bit SHA-256 commitment over all entry fields.
    pub commitment_sha256: [u8; 32],
}

impl CorpusTrustBaselineEntry {
    /// Build a [`CorpusTrustBaselineEntry`] and compute its deterministic SHA-256 commitment.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        entry_id: impl Into<String>,
        target_doc_id: impl Into<String>,
        target_anchor_id: Option<String>,
        trust_tier: u8,
        signal_kind: impl Into<String>,
        confidence_bp: u16,
        summary: impl Into<String>,
        provenance: LicenseProvenance,
    ) -> Self {
        let entry_id = entry_id.into();
        let target_doc_id = target_doc_id.into();
        let signal_kind = signal_kind.into();
        let confidence_bp = confidence_bp.min(10_000);
        let summary = summary.into();
        let commitment_sha256 = compute_trust_entry_commitment(
            &entry_id,
            &target_doc_id,
            target_anchor_id.as_deref(),
            trust_tier,
            &signal_kind,
            confidence_bp,
            &summary,
            &provenance,
        );
        Self {
            entry_id,
            target_doc_id,
            target_anchor_id,
            trust_tier,
            signal_kind,
            confidence_bp,
            summary,
            provenance,
            commitment_sha256,
        }
    }

    /// Lowercase 64-hex-character SHA-256 commitment digest.
    pub fn commitment_hex(&self) -> String {
        hex_encode_32(&self.commitment_sha256)
    }

    /// Verify that [`Self::commitment_sha256`] matches all fields of this entry.
    pub fn verify_commitment(&self) -> bool {
        let expected = compute_trust_entry_commitment(
            &self.entry_id,
            &self.target_doc_id,
            self.target_anchor_id.as_deref(),
            self.trust_tier,
            &self.signal_kind,
            self.confidence_bp,
            &self.summary,
            &self.provenance,
        );
        self.commitment_sha256 == expected
    }

    /// Serialize this trust entry into a deterministic [`JsonVal`].
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert("entry_id".to_string(), JsonVal::Str(self.entry_id.clone()));
        map.insert(
            "target_doc_id".to_string(),
            JsonVal::Str(self.target_doc_id.clone()),
        );
        map.insert(
            "target_anchor_id".to_string(),
            match &self.target_anchor_id {
                Some(a) => JsonVal::Str(a.clone()),
                None => JsonVal::Null,
            },
        );
        map.insert(
            "trust_tier".to_string(),
            JsonVal::UInt(u64::from(self.trust_tier)),
        );
        map.insert(
            "signal_kind".to_string(),
            JsonVal::Str(self.signal_kind.clone()),
        );
        map.insert(
            "confidence_bp".to_string(),
            JsonVal::UInt(u64::from(self.confidence_bp)),
        );
        map.insert("summary".to_string(), JsonVal::Str(self.summary.clone()));
        map.insert("provenance".to_string(), self.provenance.to_json());
        map.insert(
            "commitment_sha256".to_string(),
            JsonVal::Str(self.commitment_hex()),
        );
        JsonVal::Obj(map)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_trust_entry_commitment(
    entry_id: &str,
    target_doc_id: &str,
    target_anchor_id: Option<&str>,
    trust_tier: u8,
    signal_kind: &str,
    confidence_bp: u16,
    summary: &str,
    provenance: &LicenseProvenance,
) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(TRUST_BASELINE_DOMAIN);
    update_len_prefixed(&mut h, entry_id.as_bytes());
    update_len_prefixed(&mut h, target_doc_id.as_bytes());
    match target_anchor_id {
        Some(anchor) => {
            h.update(&[1u8]);
            update_len_prefixed(&mut h, anchor.as_bytes());
        }
        None => h.update(&[0u8]),
    }
    h.update(&[trust_tier]);
    update_len_prefixed(&mut h, signal_kind.as_bytes());
    h.update(&confidence_bp.to_le_bytes());
    update_len_prefixed(&mut h, summary.as_bytes());
    update_len_prefixed(&mut h, provenance.license_kind.spdx_id().as_bytes());
    update_len_prefixed(&mut h, provenance.license_uri.as_bytes());
    update_len_prefixed(&mut h, provenance.attribution_url.as_bytes());
    match &provenance.attribution_credit {
        Some(credit) => {
            h.update(&[1u8]);
            update_len_prefixed(&mut h, credit.as_bytes());
        }
        None => h.update(&[0u8]),
    }
    h.update(&[u8::from(provenance.hosted_fulltext_permitted)]);
    h.finalize()
}

pub(crate) fn update_len_prefixed(h: &mut Hasher256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

// ---------------------------------------------------------------------------
// Shared Zero-Dependency HTTP/1.1 TcpStream Client Helper
// ---------------------------------------------------------------------------

/// Errors produced by [`CorpusHttpClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusHttpError {
    /// Base URL is malformed or contains control characters.
    InvalidEndpoint(String),
    /// Only `http://` is supported by the zero-dependency `TcpStream` transport
    /// (use a local TLS-terminating proxy or mirror for `https://` upstreams).
    SchemeNotSupported(String),
    /// Non-loopback host rejected when `allow_non_loopback == false`.
    NonLoopbackForbidden { host: String },
    /// TCP connection establishment failed.
    ConnectFailed(String),
    /// Socket connect, read, or write timed out.
    Timeout(String),
    /// Low-level socket I/O error.
    IoError(String),
    /// Malformed HTTP/1.1 status line, headers, or chunked framing.
    MalformedHttp(String),
    /// Upstream returned a non-2xx HTTP status code.
    HttpStatus {
        status: u16,
        reason: String,
        body_preview: String,
    },
    /// Response body exceeded `max_response_bytes`.
    ResponseTooLarge { limit: usize },
    /// Response body could not be decoded as UTF-8 or valid JSON.
    DecodeError(String),
}

impl fmt::Display for CorpusHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint(msg) => write!(f, "invalid corpus HTTP endpoint: {msg}"),
            Self::SchemeNotSupported(scheme) => write!(
                f,
                "unsupported URL scheme '{scheme}'; zero-dep TcpStream client requires http:// (use local proxy for TLS)"
            ),
            Self::NonLoopbackForbidden { host } => {
                write!(f, "non-loopback host '{host}' blocked by SSRF guard")
            }
            Self::ConnectFailed(msg) => write!(f, "TCP connect failed: {msg}"),
            Self::Timeout(msg) => write!(f, "HTTP request timed out: {msg}"),
            Self::IoError(msg) => write!(f, "HTTP I/O error: {msg}"),
            Self::MalformedHttp(msg) => write!(f, "malformed HTTP/1.1 response: {msg}"),
            Self::HttpStatus {
                status,
                reason,
                body_preview,
            } => write!(f, "HTTP {status} {reason}: {body_preview}"),
            Self::ResponseTooLarge { limit } => {
                write!(f, "HTTP response exceeded max_response_bytes ({limit} bytes)")
            }
            Self::DecodeError(msg) => write!(f, "failed to decode HTTP payload: {msg}"),
        }
    }
}

impl std::error::Error for CorpusHttpError {}

/// Configuration for [`CorpusHttpClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusHttpConfig {
    /// Base `http://host:port[/prefix]` endpoint URL.
    pub base_url: String,
    /// TCP connect timeout.
    pub connect_timeout: Duration,
    /// TCP read and write timeout.
    pub read_timeout: Duration,
    /// Hard upper bound on HTTP response body size in bytes.
    pub max_response_bytes: usize,
    /// When `false` (default), restricts connections exclusively to loopback addresses.
    pub allow_non_loopback: bool,
    /// `Accept` header sent with HTTP GET requests.
    pub accept_header: String,
}

impl Default for CorpusHttpConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8080".to_string(),
            connect_timeout: DEFAULT_CORPUS_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_CORPUS_READ_TIMEOUT,
            max_response_bytes: DEFAULT_CORPUS_MAX_RESPONSE_BYTES,
            allow_non_loopback: false,
            accept_header: "application/json".to_string(),
        }
    }
}

/// Raw HTTP response returned by [`CorpusHttpClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusHttpResponse {
    pub status_code: u16,
    pub reason: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedHttpEndpoint {
    host: String,
    port: u16,
    is_ipv6_literal: bool,
    base_path: String,
}

impl ParsedHttpEndpoint {
    fn host_header(&self) -> String {
        if self.is_ipv6_literal {
            if self.port == 80 {
                format!("[{}]", self.host)
            } else {
                format!("[{}]:{}", self.host, self.port)
            }
        } else if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn resolve_addrs(&self, allow_non_loopback: bool) -> Result<Vec<SocketAddr>, CorpusHttpError> {
        let addrs: Vec<SocketAddr> = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| CorpusHttpError::ConnectFailed(format!("DNS resolution failed: {e}")))?
            .collect();
        if addrs.is_empty() {
            return Err(CorpusHttpError::ConnectFailed(format!(
                "no socket addresses resolved for {}:{}",
                self.host, self.port
            )));
        }
        if !allow_non_loopback {
            for addr in &addrs {
                if !addr.ip().is_loopback() {
                    return Err(CorpusHttpError::NonLoopbackForbidden {
                        host: format!("{} -> {}", self.host, addr.ip()),
                    });
                }
            }
        }
        Ok(addrs)
    }
}

/// RFC 3986 percent-encoding for URL query values.
pub fn url_percent_encode(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Zero-dependency HTTP/1.1 `TcpStream` client with strict timeouts and response size caps.
#[derive(Clone, Debug)]
pub struct CorpusHttpClient {
    config: CorpusHttpConfig,
    endpoint: ParsedHttpEndpoint,
}

impl CorpusHttpClient {
    /// Construct a validated HTTP/1.1 client from `config`.
    pub fn with_config(config: CorpusHttpConfig) -> Result<Self, CorpusHttpError> {
        if config.max_response_bytes == 0 {
            return Err(CorpusHttpError::InvalidEndpoint(
                "max_response_bytes must be > 0".to_string(),
            ));
        }
        if config.accept_header.trim().is_empty()
            || config.accept_header.chars().any(|c| c.is_control())
        {
            return Err(CorpusHttpError::InvalidEndpoint(
                "accept_header must be non-empty and must not contain CR/LF or control characters"
                    .to_string(),
            ));
        }
        let endpoint = parse_http_endpoint(&config.base_url, config.allow_non_loopback)?;
        Ok(Self { config, endpoint })
    }

    /// Return the client configuration.
    pub fn config(&self) -> &CorpusHttpConfig {
        &self.config
    }

    /// Perform an HTTP/1.1 `GET` request and return the raw response.
    pub fn get_raw(&self, path_and_query: &str) -> Result<CorpusHttpResponse, CorpusHttpError> {
        if path_and_query.is_empty() || !path_and_query.starts_with('/') {
            return Err(CorpusHttpError::InvalidEndpoint(
                "request path must start with '/'".to_string(),
            ));
        }
        if path_and_query
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(CorpusHttpError::InvalidEndpoint(
                "request path contains control or whitespace characters".to_string(),
            ));
        }

        let addrs = self.endpoint.resolve_addrs(self.config.allow_non_loopback)?;
        let mut last_err: Option<io::Error> = None;
        let mut stream_opt: Option<TcpStream> = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, self.config.connect_timeout) {
                Ok(s) => {
                    stream_opt = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let mut stream = match stream_opt {
            Some(s) => s,
            None => {
                let err = last_err.unwrap_or_else(|| {
                    io::Error::new(io::ErrorKind::NotConnected, "unable to connect")
                });
                return Err(classify_connect_err(err));
            }
        };

        stream
            .set_read_timeout(Some(self.config.read_timeout))
            .map_err(|e| CorpusHttpError::IoError(e.to_string()))?;
        stream
            .set_write_timeout(Some(self.config.read_timeout))
            .map_err(|e| CorpusHttpError::IoError(e.to_string()))?;

        let target = if self.endpoint.base_path.is_empty() {
            path_and_query.to_string()
        } else {
            format!("{}{}", self.endpoint.base_path, path_and_query)
        };

        let req = format!(
            "GET {target} HTTP/1.1\r\nHost: {}\r\nUser-Agent: Babelea-Corpus/0.4.0\r\nAccept: {}\r\nConnection: close\r\n\r\n",
            self.endpoint.host_header(),
            self.config.accept_header
        );
        stream.write_all(req.as_bytes()).map_err(classify_io_err)?;
        stream.flush().map_err(classify_io_err)?;

        read_bounded_http_response(&mut stream, self.config.max_response_bytes)
    }

    /// Perform an HTTP/1.1 `GET` request expecting a `2xx` UTF-8 text payload.
    pub fn get_text(&self, path_and_query: &str) -> Result<String, CorpusHttpError> {
        let resp = self.get_raw(path_and_query)?;
        if !(200..300).contains(&resp.status_code) {
            let preview = preview_str(&String::from_utf8_lossy(&resp.body));
            return Err(CorpusHttpError::HttpStatus {
                status: resp.status_code,
                reason: resp.reason,
                body_preview: preview,
            });
        }
        String::from_utf8(resp.body)
            .map_err(|e| CorpusHttpError::DecodeError(format!("non-UTF-8 response body: {e}")))
    }

    /// Perform an HTTP/1.1 `GET` request expecting a `2xx` JSON payload parsed via [`parse_json`].
    pub fn get_json(&self, path_and_query: &str) -> Result<JsonVal, CorpusHttpError> {
        let body = self.get_text(path_and_query)?;
        parse_json(&body).map_err(CorpusHttpError::DecodeError)
    }
}

fn parse_http_endpoint(
    base_url: &str,
    allow_non_loopback: bool,
) -> Result<ParsedHttpEndpoint, CorpusHttpError> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return Err(CorpusHttpError::InvalidEndpoint("empty URL".to_string()));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(CorpusHttpError::InvalidEndpoint(
            "URL contains control or whitespace characters".to_string(),
        ));
    }
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return Err(CorpusHttpError::InvalidEndpoint(
            "missing http:// scheme".to_string(),
        ));
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(CorpusHttpError::SchemeNotSupported(scheme.to_string()));
    }
    if rest.contains('?') || rest.contains('#') {
        return Err(CorpusHttpError::InvalidEndpoint(
            "base URL must not include query or fragment".to_string(),
        ));
    }
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(CorpusHttpError::InvalidEndpoint("missing host".to_string()));
    }
    if authority.contains('@') {
        return Err(CorpusHttpError::InvalidEndpoint(
            "userinfo (@) is not permitted in base URL".to_string(),
        ));
    }

    let (host, port, is_ipv6_literal) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(CorpusHttpError::InvalidEndpoint(
                "unclosed IPv6 bracket".to_string(),
            ));
        };
        let ipv6_str = &after_open[..close_idx];
        let ipv6: std::net::Ipv6Addr = ipv6_str.parse().map_err(|_| {
            CorpusHttpError::InvalidEndpoint(format!("invalid IPv6 literal '[{ipv6_str}]'"))
        })?;
        let trailing = &after_open[close_idx + 1..];
        let port = if trailing.is_empty() {
            80
        } else if let Some(p_str) = trailing.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| CorpusHttpError::InvalidEndpoint(format!("invalid port '{p_str}'")))?
        } else {
            return Err(CorpusHttpError::InvalidEndpoint(format!(
                "unexpected trailing authority '{trailing}'"
            )));
        };
        if port == 0 {
            return Err(CorpusHttpError::InvalidEndpoint(
                "port 0 is invalid".to_string(),
            ));
        }
        (ipv6.to_string(), port, true)
    } else {
        let (h, p) = match authority.rsplit_once(':') {
            Some((h_part, p_part)) => {
                let port = p_part.parse::<u16>().map_err(|_| {
                    CorpusHttpError::InvalidEndpoint(format!("invalid port '{p_part}'"))
                })?;
                (h_part, port)
            }
            None => (authority, 80),
        };
        if h.is_empty() || p == 0 {
            return Err(CorpusHttpError::InvalidEndpoint(
                "invalid host or port 0".to_string(),
            ));
        }
        (h.to_string(), p, false)
    };

    if !allow_non_loopback && !is_loopback_host(&host) {
        return Err(CorpusHttpError::NonLoopbackForbidden { host });
    }

    Ok(ParsedHttpEndpoint {
        host,
        port,
        is_ipv6_literal,
        base_path: raw_path.trim_end_matches('/').to_string(),
    })
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn classify_connect_err(e: io::Error) -> CorpusHttpError {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            CorpusHttpError::Timeout(e.to_string())
        }
        _ => CorpusHttpError::ConnectFailed(e.to_string()),
    }
}

fn classify_io_err(e: io::Error) -> CorpusHttpError {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            CorpusHttpError::Timeout(e.to_string())
        }
        _ => CorpusHttpError::IoError(e.to_string()),
    }
}

fn preview_str(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= 180 {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(180).collect();
        out.push_str("...");
        out
    }
}

fn read_bounded_http_response<R: Read>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<CorpusHttpResponse, CorpusHttpError> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut interim_count = 0usize;

    let (status_code, reason, headers, leftover) = loop {
        let header_end = loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                if pos + 4 <= MAX_HTTP_HEADER_BYTES {
                    break pos;
                }
                return Err(CorpusHttpError::MalformedHttp(
                    "HTTP response headers exceeded 64 KiB limit".to_string(),
                ));
            }
            if buf.len() >= MAX_HTTP_HEADER_BYTES {
                return Err(CorpusHttpError::MalformedHttp(
                    "HTTP response headers exceeded 64 KiB limit".to_string(),
                ));
            }
            let n = reader.read(&mut tmp).map_err(classify_io_err)?;
            if n == 0 {
                return Err(CorpusHttpError::MalformedHttp(
                    "EOF before end of HTTP response headers".to_string(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let (status_code, reason, headers) = {
            let header_str = std::str::from_utf8(&buf[..header_end]).map_err(|e| {
                CorpusHttpError::MalformedHttp(format!("invalid UTF-8 in headers: {e}"))
            })?;
            let mut lines = header_str.split("\r\n");
            let status_line = lines.next().ok_or_else(|| {
                CorpusHttpError::MalformedHttp("missing HTTP status line".to_string())
            })?;
            let (code, reason) = parse_http_status_line(status_line)?;
            let mut headers = BTreeMap::new();
            for line in lines {
                if line.is_empty() {
                    continue;
                }
                let Some((name, val)) = line.split_once(':') else {
                    return Err(CorpusHttpError::MalformedHttp(format!(
                        "malformed header line '{line}'"
                    )));
                };
                let key = name.trim().to_ascii_lowercase();
                let value = val.trim().to_string();
                headers
                    .entry(key)
                    .and_modify(|prev: &mut String| {
                        prev.push_str(", ");
                        prev.push_str(&value);
                    })
                    .or_insert(value);
            }
            (code, reason, headers)
        };

        buf.drain(..header_end + 4);
        if status_code == 101 {
            return Err(CorpusHttpError::MalformedHttp(
                "HTTP 101 Switching Protocols is unsupported".to_string(),
            ));
        }
        if (100..200).contains(&status_code) {
            interim_count += 1;
            if interim_count > MAX_HTTP_INTERIM_RESPONSES {
                return Err(CorpusHttpError::MalformedHttp(
                    "too many 1xx interim responses".to_string(),
                ));
            }
            continue;
        }
        break (status_code, reason, headers, buf);
    };

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| {
            v.split(',')
                .any(|t| t.trim().eq_ignore_ascii_case("chunked"))
        })
        .unwrap_or(false);

    let body = if status_code == 204 || status_code == 304 {
        Vec::new()
    } else if is_chunked {
        read_chunked(reader, leftover, max_body_bytes)?
    } else if let Some(cl_str) = headers.get("content-length") {
        let content_len: usize = cl_str.trim().parse().map_err(|_| {
            CorpusHttpError::MalformedHttp(format!("invalid Content-Length '{cl_str}'"))
        })?;
        if content_len > max_body_bytes {
            return Err(CorpusHttpError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        read_exact_cap(reader, leftover, content_len)?
    } else {
        read_eof_cap(reader, leftover, max_body_bytes)?
    };

    Ok(CorpusHttpResponse {
        status_code,
        reason,
        headers,
        body,
    })
}

fn parse_http_status_line(line: &str) -> Result<(u16, String), CorpusHttpError> {
    let mut parts = line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| CorpusHttpError::MalformedHttp("empty status line".to_string()))?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(CorpusHttpError::MalformedHttp(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| CorpusHttpError::MalformedHttp("missing status code".to_string()))?;
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CorpusHttpError::MalformedHttp(format!(
            "invalid HTTP status code '{code_str}'"
        )));
    }
    let code: u16 = code_str
        .parse()
        .map_err(|_| CorpusHttpError::MalformedHttp(format!("invalid status code '{code_str}'")))?;
    let reason = parts.next().unwrap_or("").trim().to_string();
    Ok((code, reason))
}

fn read_exact_cap<R: Read>(
    reader: &mut R,
    mut buf: Vec<u8>,
    expected_len: usize,
) -> Result<Vec<u8>, CorpusHttpError> {
    if buf.len() >= expected_len {
        buf.truncate(expected_len);
        return Ok(buf);
    }
    buf.reserve(expected_len - buf.len());
    let mut tmp = [0u8; 4096];
    while buf.len() < expected_len {
        let to_read = (expected_len - buf.len()).min(tmp.len());
        let n = reader.read(&mut tmp[..to_read]).map_err(classify_io_err)?;
        if n == 0 {
            return Err(CorpusHttpError::MalformedHttp(format!(
                "truncated HTTP body: expected {expected_len} bytes, got {}",
                buf.len()
            )));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(buf)
}

fn read_eof_cap<R: Read>(
    reader: &mut R,
    mut buf: Vec<u8>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, CorpusHttpError> {
    if buf.len() > max_body_bytes {
        return Err(CorpusHttpError::ResponseTooLarge {
            limit: max_body_bytes,
        });
    }
    let mut tmp = [0u8; 4096];
    loop {
        let n = reader.read(&mut tmp).map_err(classify_io_err)?;
        if n == 0 {
            break;
        }
        if buf.len().saturating_add(n) > max_body_bytes {
            return Err(CorpusHttpError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(buf)
}

struct ChunkBufReader<'a, R: Read> {
    inner: &'a mut R,
    buf: Vec<u8>,
    pos: usize,
}

impl<'a, R: Read> ChunkBufReader<'a, R> {
    fn new(inner: &'a mut R, initial: Vec<u8>) -> Self {
        Self {
            inner,
            buf: initial,
            pos: 0,
        }
    }

    fn read_line_crlf(&mut self, max_len: usize) -> Result<String, CorpusHttpError> {
        let mut line = Vec::new();
        loop {
            if self.pos < self.buf.len() {
                let b = self.buf[self.pos];
                self.pos += 1;
                line.push(b);
                if line.len() > max_len {
                    return Err(CorpusHttpError::MalformedHttp(
                        "chunk line exceeded maximum length".to_string(),
                    ));
                }
                if line.ends_with(b"\r\n") {
                    line.truncate(line.len() - 2);
                    return String::from_utf8(line).map_err(|e| {
                        CorpusHttpError::MalformedHttp(format!("invalid UTF-8 in chunk header: {e}"))
                    });
                }
            } else {
                self.refill()?;
            }
        }
    }

    fn read_exact_into(
        &mut self,
        out: &mut Vec<u8>,
        mut count: usize,
    ) -> Result<(), CorpusHttpError> {
        while count > 0 {
            let avail = self.buf.len().saturating_sub(self.pos);
            if avail > 0 {
                let take = avail.min(count);
                out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                count -= take;
            } else {
                self.refill()?;
            }
        }
        Ok(())
    }

    fn expect_crlf(&mut self) -> Result<(), CorpusHttpError> {
        let mut crlf = Vec::with_capacity(2);
        self.read_exact_into(&mut crlf, 2)?;
        if crlf != b"\r\n" {
            return Err(CorpusHttpError::MalformedHttp(
                "missing CRLF after chunk payload".to_string(),
            ));
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<(), CorpusHttpError> {
        self.buf.clear();
        self.pos = 0;
        let mut tmp = [0u8; 4096];
        let n = self.inner.read(&mut tmp).map_err(classify_io_err)?;
        if n == 0 {
            return Err(CorpusHttpError::MalformedHttp(
                "unexpected EOF while reading chunked HTTP body".to_string(),
            ));
        }
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(())
    }
}

fn read_chunked<R: Read>(
    reader: &mut R,
    leftover: Vec<u8>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, CorpusHttpError> {
    let mut br = ChunkBufReader::new(reader, leftover);
    let mut decoded = Vec::new();
    loop {
        let size_line = br.read_line_crlf(MAX_HTTP_CHUNK_LINE_BYTES)?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CorpusHttpError::MalformedHttp(format!(
                "invalid hex chunk size '{size_hex}'"
            )));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            CorpusHttpError::MalformedHttp(format!("invalid hex chunk size '{size_hex}'"))
        })?;
        if chunk_size == 0 {
            let mut trailers = 0usize;
            loop {
                let t = br.read_line_crlf(MAX_HTTP_CHUNK_LINE_BYTES)?;
                if t.is_empty() {
                    break;
                }
                trailers += 1;
                if trailers > MAX_HTTP_TRAILER_LINES {
                    return Err(CorpusHttpError::MalformedHttp(
                        "too many trailer lines in chunked response".to_string(),
                    ));
                }
            }
            break;
        }
        if decoded.len().saturating_add(chunk_size) > max_body_bytes {
            return Err(CorpusHttpError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        br.read_exact_into(&mut decoded, chunk_size)?;
        br.expect_crlf()?;
    }
    Ok(decoded)
}
