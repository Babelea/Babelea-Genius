//! Issue `#15`: OpenReview API v2 & Legacy API v1 Connector (`CC0-1.0` / `CC-BY-4.0`)
//! with Strict Public-`readers` Enforcement and Tier-2 Trust Baseline Mapping.
//!
//! ## Key Guarantees
//! 1. **Dual Schema Normalization**: Transparently parses both OpenReview API v2
//!    (`content.<field>.value`, integer epoch timestamps, `invitations` array) and
//!    legacy API v1 (`content.<field>` plain string/array, singular `invitation`).
//! 2. **Strict Public-Readers Gate**: Every note MUST explicitly contain `"everyone"`
//!    in `readers` (and MUST NOT exclude public access via `nonreaders` or `ddate`).
//!    Restricted/confidential notes (e.g., AC-only or PC-only notes) and any replies
//!    under them are deterministically dropped before storage.
//! 3. **Full Thread Hierarchy**: Reconstructs `forum -> review -> rebuttal -> comment`
//!    trees, extracts integer rating/confidence prefixes (`"8: Strong Accept"` -> `8`,
//!    `"4: Confident"` -> `4`), classifies `PaperDecisionOutcome`, and attaches mandatory
//!    `CC0-1.0` (submission metadata) and `CC-BY-4.0` (reviews/rebuttals/meta-reviews/decisions
//!    with canonical `https://openreview.net/forum?id=<forum>&noteId=<id>` attribution URL
//!    and signature group) provenance.

use crate::corpus::{
    url_percent_encode, CorpusHttpClient, CorpusHttpConfig, CorpusHttpError,
    CorpusTrustBaselineEntry, LicenseProvenance, DEFAULT_CORPUS_CONNECT_TIMEOUT,
    DEFAULT_CORPUS_MAX_RESPONSE_BYTES, DEFAULT_CORPUS_READ_TIMEOUT,
};
use crate::serve::{parse_json, JsonVal};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

/// Canonical upstream OpenReview forum base URL used for `CC0-1.0` / `CC-BY-4.0` attribution.
pub const OPENREVIEW_FORUM_BASE_URL: &str = "https://openreview.net/forum";

/// Errors returned by the OpenReview corpus connector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenReviewError {
    /// Failed to parse OpenReview JSON payload.
    JsonParse(String),
    /// Top-level JSON shape did not contain a `notes` array or valid note object.
    InvalidPayloadShape(String),
    /// Missing required `id` or `forum` identifier on a public note.
    MissingIdentifier(String),
    /// HTTP transport error when fetching from an OpenReview / proxy endpoint.
    Http(CorpusHttpError),
}

impl fmt::Display for OpenReviewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JsonParse(msg) => write!(f, "OpenReview JSON parse error: {msg}"),
            Self::InvalidPayloadShape(msg) => write!(f, "invalid OpenReview payload shape: {msg}"),
            Self::MissingIdentifier(msg) => write!(f, "missing OpenReview identifier: {msg}"),
            Self::Http(err) => write!(f, "OpenReview HTTP error: {err}"),
        }
    }
}

impl std::error::Error for OpenReviewError {}

impl From<CorpusHttpError> for OpenReviewError {
    fn from(value: CorpusHttpError) -> Self {
        Self::Http(value)
    }
}

/// Detected OpenReview API schema generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenReviewApiVersion {
    /// Legacy OpenReview API v1 (`invitation` string + plain `content.<field>` values).
    V1,
    /// OpenReview API v2 (`invitations` array + `{ "value": ... }` content wrappers).
    V2,
    /// Forum dump containing a mix of v1 and v2 notes.
    Mixed,
}

/// High-level semantic role of an OpenReview note within a paper's forum thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenReviewNoteKind {
    Submission,
    OfficialReview,
    AuthorRebuttal,
    MetaReview,
    Decision,
    PublicComment,
}

/// Normalized conference/journal decision classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PaperDecisionOutcome {
    AcceptOral,
    AcceptSpotlight,
    AcceptPoster,
    AcceptOther(String),
    Reject,
    Withdrawn,
    DeskRejected,
    Other(String),
}

impl PaperDecisionOutcome {
    /// Parse a decision string (e.g. `"Accept (Oral)"`, `"Accept (Poster)"`, `"Reject"`).
    pub fn from_raw(raw: &str) -> Self {
        let norm = raw.trim();
        let lower = norm.to_ascii_lowercase();
        if lower.contains("desk reject") {
            Self::DeskRejected
        } else if lower.contains("withdraw") {
            Self::Withdrawn
        } else if lower.contains("reject") {
            Self::Reject
        } else if lower.contains("accept") {
            if lower.contains("oral") {
                Self::AcceptOral
            } else if lower.contains("spotlight") || lower.contains("notable") {
                Self::AcceptSpotlight
            } else if lower.contains("poster") {
                Self::AcceptPoster
            } else {
                Self::AcceptOther(norm.to_string())
            }
        } else {
            Self::Other(norm.to_string())
        }
    }

    /// Returns `true` if the paper was accepted into the venue.
    pub fn is_accepted(&self) -> bool {
        matches!(
            self,
            Self::AcceptOral | Self::AcceptSpotlight | Self::AcceptPoster | Self::AcceptOther(_)
        )
    }

    /// Baseline Tier-2 confidence basis points (`0..=10_000`) associated with this decision.
    pub fn baseline_confidence_bp(&self) -> u16 {
        match self {
            Self::AcceptOral => 8_800,
            Self::AcceptSpotlight => 8_300,
            Self::AcceptPoster => 7_600,
            Self::AcceptOther(_) => 7_400,
            Self::Reject => 3_500,
            Self::Withdrawn => 3_000,
            Self::DeskRejected => 2_000,
            Self::Other(_) => 5_000,
        }
    }
}

/// Public submission bibliographic record (`CC0-1.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewSubmission {
    pub id: String,
    pub forum: String,
    pub number: Option<u64>,
    pub title: String,
    pub abstract_text: String,
    pub authors: Vec<String>,
    pub keywords: Vec<String>,
    pub venue: Option<String>,
    pub venueid: Option<String>,
    pub tl_dr: Option<String>,
    pub pdf_url: Option<String>,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC0-1.0` bibliographic metadata provenance.
    pub provenance: LicenseProvenance,
}

/// Public Official Review record (`CC-BY-4.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewReview {
    pub id: String,
    pub forum: String,
    pub replyto: Option<String>,
    pub title: Option<String>,
    /// Parsed integer rating prefix (e.g. `"8: Strong Accept"` -> `Some(8)`).
    pub rating: Option<i32>,
    pub rating_raw: Option<String>,
    /// Parsed integer confidence prefix (e.g. `"4: Confident"` -> `Some(4)`).
    pub confidence: Option<i32>,
    pub confidence_raw: Option<String>,
    pub summary: Option<String>,
    pub strengths: Option<String>,
    pub weaknesses: Option<String>,
    pub questions: Option<String>,
    pub limitations: Option<String>,
    pub soundness: Option<String>,
    pub presentation: Option<String>,
    pub contribution: Option<String>,
    /// Combined or legacy v1 main review body text.
    pub body: Option<String>,
    /// Extracted paper structural targets (`Theorem 1`, `Lemma 2`, `Section 3.1`) referenced in critique.
    pub referenced_anchors: Vec<String>,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC-BY-4.0` review attribution provenance.
    pub provenance: LicenseProvenance,
}

/// Public Author Rebuttal record (`CC-BY-4.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewRebuttal {
    pub id: String,
    pub forum: String,
    pub replyto: Option<String>,
    pub title: Option<String>,
    pub body: String,
    pub referenced_anchors: Vec<String>,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC-BY-4.0` rebuttal attribution provenance.
    pub provenance: LicenseProvenance,
}

/// Public Area Chair / Editor Meta-Review record (`CC-BY-4.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewMetaReview {
    pub id: String,
    pub forum: String,
    pub replyto: Option<String>,
    pub title: Option<String>,
    pub body: String,
    pub recommendation: Option<String>,
    pub confidence: Option<i32>,
    pub confidence_raw: Option<String>,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC-BY-4.0` meta-review attribution provenance.
    pub provenance: LicenseProvenance,
}

/// Public Paper Decision record (`CC-BY-4.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewDecision {
    pub id: String,
    pub forum: String,
    pub replyto: Option<String>,
    pub decision_raw: String,
    pub outcome: PaperDecisionOutcome,
    pub comment: Option<String>,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC-BY-4.0` decision attribution provenance.
    pub provenance: LicenseProvenance,
}

/// Public general/discussion comment record (`CC-BY-4.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewComment {
    pub id: String,
    pub forum: String,
    pub replyto: Option<String>,
    pub title: Option<String>,
    pub body: String,
    pub created_at_ms: Option<u64>,
    pub modified_at_ms: Option<u64>,
    pub invitations: Vec<String>,
    pub signatures: Vec<String>,
    /// Mandatory `CC-BY-4.0` comment attribution provenance.
    pub provenance: LicenseProvenance,
}

/// Linked discussion thread rooted at a single [`OpenReviewReview`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewDiscussionThread {
    pub review: OpenReviewReview,
    /// Direct and transitive author rebuttals replying within this review's subtree.
    pub author_rebuttals: Vec<OpenReviewRebuttal>,
    /// Additional public reviewer/AC follow-up comments within this review's subtree.
    pub followup_comments: Vec<OpenReviewComment>,
}

/// Reconstructed, license-annotated public OpenReview forum thread and Tier-2 trust signals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewForumThread {
    pub forum_id: String,
    pub api_version: OpenReviewApiVersion,
    pub submission: Option<OpenReviewSubmission>,
    pub reviews: Vec<OpenReviewReview>,
    pub rebuttals: Vec<OpenReviewRebuttal>,
    pub meta_reviews: Vec<OpenReviewMetaReview>,
    pub decision: Option<OpenReviewDecision>,
    pub public_comments: Vec<OpenReviewComment>,
    /// Adjacency map `parent_note_id -> ordered [child_note_ids]` across all public notes.
    pub children_by_parent: BTreeMap<String, Vec<String>>,
    /// Per-review linked subtrees pairing each Official Review with its Author Rebuttals.
    pub review_threads: Vec<ReviewDiscussionThread>,
    /// Author rebuttals posted directly on the root submission (`replyto == Some(forum_id)`).
    pub general_rebuttals: Vec<OpenReviewRebuttal>,
    /// Deterministic Tier-2 baseline trust entries emitted for `TrustLedger`.
    pub trust_entries: Vec<CorpusTrustBaselineEntry>,
    /// Count of restricted/non-`"everyone"` or deleted notes deterministically dropped.
    pub dropped_non_public_count: usize,
}

/// Extract leading integer score/confidence prefix from OpenReview rating strings
/// such as `"8: Strong Accept"` -> `Some(8)`, `"4: Confident"` -> `Some(4)`, `"-1: Reject"` -> `Some(-1)`.
pub fn parse_rating_prefix(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Strip optional leading label such as "Rating:" or "Score:" if present.
    let candidate = if let Some((prefix, rest)) = trimmed.split_once(':') {
        let p_trim = prefix.trim();
        if p_trim
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b' ' || b == b'_')
            && !p_trim.is_empty()
        {
            rest.trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let bytes = candidate.as_bytes();
    let mut idx = 0usize;
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        idx += 1;
    }
    let digit_start = idx;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == digit_start {
        return None;
    }
    // Next byte (if any) must be a delimiter (':', whitespace, '/', '.', '-', ')'), not an alphanumeric token.
    if let Some(&next_b) = bytes.get(idx) {
        if next_b.is_ascii_alphabetic() {
            return None;
        }
    }
    candidate[..idx].parse::<i32>().ok()
}

/// Canonical OpenReview forum URL (`https://openreview.net/forum?id=<forum>`).
pub fn canonical_openreview_forum_url(forum_id: &str) -> String {
    format!(
        "{OPENREVIEW_FORUM_BASE_URL}?id={}",
        url_percent_encode(forum_id)
    )
}

/// Canonical OpenReview note attribution URL (`https://openreview.net/forum?id=<forum>&noteId=<note_id>`).
pub fn canonical_openreview_note_url(forum_id: &str, note_id: &str) -> String {
    if forum_id == note_id {
        canonical_openreview_forum_url(forum_id)
    } else {
        format!(
            "{OPENREVIEW_FORUM_BASE_URL}?id={}&noteId={}",
            url_percent_encode(forum_id),
            url_percent_encode(note_id)
        )
    }
}

/// Verify strict OpenReview public access invariants on a raw note JSON object:
/// 1. Not marked deleted (`ddate` absent or null/0).
/// 2. `readers` is an array containing exact string `"everyone"`.
/// 3. `nonreaders` (if present and non-null) is an array that does NOT contain `"everyone"`, `"*"`, or `"~*"`.
pub fn is_publicly_readable_note(note: &JsonVal) -> bool {
    // 1. Deleted notes in OpenReview v2 carry a positive `ddate` timestamp.
    if let Some(ddate) = note.get("ddate") {
        match ddate {
            JsonVal::Null => {}
            JsonVal::UInt(0) => {}
            JsonVal::Num(n) if *n <= 0.0 => {}
            JsonVal::Bool(false) => {}
            _ => return false,
        }
    }

    // 2. `readers` MUST explicitly include `"everyone"`.
    let Some(readers) = note.get("readers").and_then(JsonVal::as_arr) else {
        return false;
    };
    let has_everyone = readers.iter().any(|r| r.as_str() == Some("everyone"));
    if !has_everyone {
        return false;
    }

    // 3. `nonreaders` MUST NOT exclude public readers or fail schema expectations.
    if let Some(nonreaders_val) = note.get("nonreaders") {
        if !matches!(nonreaders_val, JsonVal::Null) {
            let Some(nonreaders) = nonreaders_val.as_arr() else {
                return false;
            };
            for nr in nonreaders {
                let Some(s) = nr.as_str() else {
                    return false;
                };
                let trimmed = s.trim();
                if trimmed.eq_ignore_ascii_case("everyone")
                    || trimmed == "*"
                    || trimmed == "~*"
                    || trimmed.eq_ignore_ascii_case("all")
                {
                    return false;
                }
            }
        }
    }

    true
}

/// Parse an OpenReview API v2 or legacy API v1 JSON forum response into an
/// [`OpenReviewForumThread`], deterministically filtering out any non-public notes.
pub fn parse_openreview_forum_json(raw_json: &str) -> Result<OpenReviewForumThread, OpenReviewError> {
    let parsed = parse_json(raw_json).map_err(OpenReviewError::JsonParse)?;
    parse_openreview_forum_val(&parsed)
}

/// Parse an already-decoded [`JsonVal`] OpenReview forum payload.
pub fn parse_openreview_forum_val(root: &JsonVal) -> Result<OpenReviewForumThread, OpenReviewError> {
    let single_buf: [JsonVal; 1];
    let raw_notes: &[JsonVal] = if let Some(arr) = root.as_arr() {
        arr
    } else if let Some(obj) = root.as_obj() {
        if let Some(notes_arr) = obj.get("notes").and_then(JsonVal::as_arr) {
            notes_arr
        } else if obj.contains_key("id") && obj.contains_key("content") {
            single_buf = [root.clone()];
            &single_buf
        } else {
            return Err(OpenReviewError::InvalidPayloadShape(
                "expected top-level `notes` array or note object".to_string(),
            ));
        }
    } else {
        return Err(OpenReviewError::InvalidPayloadShape(
            "expected JSON object or array".to_string(),
        ));
    };

    let mut dropped_non_public_count = 0usize;
    let mut ephemeral_dropped_ids = BTreeSet::new();
    let mut public_raw_notes: Vec<&JsonVal> = Vec::new();

    // Pass 1: Enforce strict `readers: ["everyone"]` filter.
    for note in raw_notes {
        if !is_publicly_readable_note(note) {
            dropped_non_public_count += 1;
            if let Some(priv_id) = note.get("id").and_then(JsonVal::as_str) {
                ephemeral_dropped_ids.insert(priv_id.to_string());
            }
            continue;
        }
        public_raw_notes.push(note);
    }

    // Transitive reply guard: if any note replies directly or transitively to a
    // dropped non-public note (e.g., inside a confidential AC thread), drop it too
    // so private thread structure can never leak.
    if !ephemeral_dropped_ids.is_empty() {
        loop {
            let mut newly_dropped = 0usize;
            public_raw_notes.retain(|note| {
                let tainted = note
                    .get("replyto")
                    .and_then(JsonVal::as_str)
                    .map(|parent| ephemeral_dropped_ids.contains(parent))
                    .unwrap_or(false);
                if tainted {
                    if let Some(id) = note.get("id").and_then(JsonVal::as_str) {
                        ephemeral_dropped_ids.insert(id.to_string());
                    }
                    dropped_non_public_count += 1;
                    newly_dropped += 1;
                    false
                } else {
                    true
                }
            });
            if newly_dropped == 0 {
                break;
            }
        }
    }
    drop(ephemeral_dropped_ids);

    let mut saw_v1 = false;
    let mut saw_v2 = false;
    let mut forum_id_opt: Option<String> = None;

    let mut submission: Option<OpenReviewSubmission> = None;
    let mut reviews: Vec<OpenReviewReview> = Vec::new();
    let mut rebuttals: Vec<OpenReviewRebuttal> = Vec::new();
    let mut meta_reviews: Vec<OpenReviewMetaReview> = Vec::new();
    let mut decision: Option<OpenReviewDecision> = None;
    let mut public_comments: Vec<OpenReviewComment> = Vec::new();
    let mut children_by_parent: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for note in public_raw_notes {
        let id = note
            .get("id")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| OpenReviewError::MissingIdentifier("public note missing `id`".to_string()))?
            .to_string();

        let forum = note
            .get("forum")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(id.as_str())
            .to_string();

        if forum_id_opt.is_none() {
            forum_id_opt = Some(forum.clone());
        }

        let replyto = note
            .get("replyto")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if let Some(ref parent) = replyto {
            children_by_parent
                .entry(parent.clone())
                .or_default()
                .push(id.clone());
        }

        let (invitations, note_is_v2_inv) = extract_invitations(note);
        let content = note.get("content");
        let note_is_v2_content = content.map(is_v2_content_object).unwrap_or(false);
        if note_is_v2_inv || note_is_v2_content {
            saw_v2 = true;
        } else {
            saw_v1 = true;
        }

        let signatures = extract_signatures(note);
        let signature_credit = if signatures.is_empty() {
            "OpenReview Public Contributor".to_string()
        } else {
            signatures.join(", ")
        };

        let created_at_ms = note
            .get("tcdate")
            .and_then(JsonVal::as_u64)
            .or_else(|| note.get("cdate").and_then(JsonVal::as_u64));
        let modified_at_ms = note
            .get("tmdate")
            .and_then(JsonVal::as_u64)
            .or_else(|| note.get("mdate").and_then(JsonVal::as_u64));
        let number = note.get("number").and_then(JsonVal::as_u64);

        let kind = classify_note_kind(&id, &forum, replyto.as_deref(), &invitations, &signatures, content);
        let note_url = canonical_openreview_note_url(&forum, &id);

        match kind {
            OpenReviewNoteKind::Submission => {
                let title = content_first_str(content, &["title"]).unwrap_or_default();
                let abstract_text =
                    content_first_str(content, &["abstract", "summary"]).unwrap_or_default();
                let authors = content_str_list(content, "authors");
                let keywords = content_str_list(content, "keywords");
                let venue = content_first_str(content, &["venue"]);
                let venueid = content_first_str(content, &["venueid"]);
                let tl_dr = content_first_str(content, &["TL;DR", "tl;dr", "one-sentence_summary"]);
                let pdf_url = content_first_str(content, &["pdf"]);
                let provenance = LicenseProvenance::cc0_metadata(canonical_openreview_forum_url(&forum));

                submission = Some(OpenReviewSubmission {
                    id,
                    forum,
                    number,
                    title,
                    abstract_text,
                    authors,
                    keywords,
                    venue,
                    venueid,
                    tl_dr,
                    pdf_url,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
            OpenReviewNoteKind::OfficialReview => {
                let title = content_first_str(content, &["title"]);
                let rating_raw = content_first_scalar_str(
                    content,
                    &["rating", "recommendation", "overall_recommendation", "score"],
                );
                let rating = rating_raw.as_deref().and_then(parse_rating_prefix);
                let confidence_raw = content_first_scalar_str(content, &["confidence"]);
                let confidence = confidence_raw.as_deref().and_then(parse_rating_prefix);

                let summary = content_first_str(
                    content,
                    &["summary", "summary_of_the_paper", "paper_summary"],
                );
                let strengths = content_first_str(content, &["strengths", "strength"]);
                let weaknesses = content_first_str(
                    content,
                    &["weaknesses", "weakness", "strength_and_weaknesses", "strengths_and_weaknesses"],
                );
                let questions = content_first_str(content, &["questions", "clarification_questions"]);
                let limitations = content_first_str(content, &["limitations", "flag_for_ethics_review"]);
                let soundness = content_first_scalar_str(content, &["soundness", "correctness"]);
                let presentation = content_first_scalar_str(content, &["presentation", "clarity"]);
                let contribution = content_first_scalar_str(content, &["contribution", "originality"]);
                let body = content_first_str(content, &["review", "main_review", "comment"]);

                let mut combined_critique = String::new();
                for part in [&weaknesses, &questions, &body, &summary]
                    .into_iter()
                    .flatten()
                {
                    combined_critique.push_str(part);
                    combined_critique.push('\n');
                }
                let referenced_anchors = extract_academic_anchor_mentions(&combined_critique);
                let provenance = LicenseProvenance::cc_by_4_0(note_url, signature_credit);

                reviews.push(OpenReviewReview {
                    id,
                    forum,
                    replyto,
                    title,
                    rating,
                    rating_raw,
                    confidence,
                    confidence_raw,
                    summary,
                    strengths,
                    weaknesses,
                    questions,
                    limitations,
                    soundness,
                    presentation,
                    contribution,
                    body,
                    referenced_anchors,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
            OpenReviewNoteKind::AuthorRebuttal => {
                let title = content_first_str(content, &["title"]);
                let body = content_first_str(
                    content,
                    &["rebuttal", "comment", "response", "author_response"],
                )
                .unwrap_or_default();
                let referenced_anchors = extract_academic_anchor_mentions(&body);
                let provenance = LicenseProvenance::cc_by_4_0(note_url, signature_credit);

                rebuttals.push(OpenReviewRebuttal {
                    id,
                    forum,
                    replyto,
                    title,
                    body,
                    referenced_anchors,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
            OpenReviewNoteKind::MetaReview => {
                let title = content_first_str(content, &["title"]);
                let body = content_first_str(
                    content,
                    &[
                        "metareview",
                        "meta_review",
                        "comment",
                        " justification_for_why_not_higher_score",
                    ],
                )
                .unwrap_or_default();
                let recommendation = content_first_scalar_str(content, &["recommendation"]);
                let confidence_raw = content_first_scalar_str(content, &["confidence"]);
                let confidence = confidence_raw.as_deref().and_then(parse_rating_prefix);
                let provenance = LicenseProvenance::cc_by_4_0(note_url, signature_credit);

                meta_reviews.push(OpenReviewMetaReview {
                    id,
                    forum,
                    replyto,
                    title,
                    body,
                    recommendation,
                    confidence,
                    confidence_raw,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
            OpenReviewNoteKind::Decision => {
                let decision_raw =
                    content_first_scalar_str(content, &["decision", "recommendation"])
                        .unwrap_or_else(|| "Pending".to_string());
                let outcome = PaperDecisionOutcome::from_raw(&decision_raw);
                let comment = content_first_str(content, &["comment", "metareview"]);
                let provenance = LicenseProvenance::cc_by_4_0(note_url, signature_credit);

                decision = Some(OpenReviewDecision {
                    id,
                    forum,
                    replyto,
                    decision_raw,
                    outcome,
                    comment,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
            OpenReviewNoteKind::PublicComment => {
                let title = content_first_str(content, &["title"]);
                let body = content_first_str(content, &["comment", "response", "review"])
                    .unwrap_or_default();
                let provenance = LicenseProvenance::cc_by_4_0(note_url, signature_credit);

                public_comments.push(OpenReviewComment {
                    id,
                    forum,
                    replyto,
                    title,
                    body,
                    created_at_ms,
                    modified_at_ms,
                    invitations,
                    signatures,
                    provenance,
                });
            }
        }
    }

    // Deterministic ordering by creation timestamp then ID.
    reviews.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
    rebuttals.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
    meta_reviews.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
    public_comments.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
    for children in children_by_parent.values_mut() {
        children.sort();
        children.dedup();
    }

    let forum_id = forum_id_opt.unwrap_or_default();
    let api_version = match (saw_v1, saw_v2) {
        (true, true) => OpenReviewApiVersion::Mixed,
        (true, false) => OpenReviewApiVersion::V1,
        _ => OpenReviewApiVersion::V2,
    };

    // Build per-review linked discussion threads (direct + transitive reply subtrees).
    let rebuttal_by_id: BTreeMap<&str, &OpenReviewRebuttal> =
        rebuttals.iter().map(|r| (r.id.as_str(), r)).collect();
    let comment_by_id: BTreeMap<&str, &OpenReviewComment> =
        public_comments.iter().map(|c| (c.id.as_str(), c)).collect();

    let mut assigned_rebuttal_ids = BTreeSet::new();
    let mut review_threads = Vec::with_capacity(reviews.len());
    for rev in &reviews {
        let descendants = collect_descendant_ids(&rev.id, &children_by_parent);
        let mut thread_rebuttals = Vec::new();
        let mut thread_comments = Vec::new();
        for desc_id in &descendants {
            if let Some(reb) = rebuttal_by_id.get(desc_id.as_str()) {
                assigned_rebuttal_ids.insert(reb.id.clone());
                thread_rebuttals.push((*reb).clone());
            } else if let Some(cmt) = comment_by_id.get(desc_id.as_str()) {
                thread_comments.push((*cmt).clone());
            }
        }
        thread_rebuttals.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
        thread_comments.sort_by(|a, b| (a.created_at_ms, &a.id).cmp(&(b.created_at_ms, &b.id)));
        review_threads.push(ReviewDiscussionThread {
            review: rev.clone(),
            author_rebuttals: thread_rebuttals,
            followup_comments: thread_comments,
        });
    }

    let general_rebuttals: Vec<OpenReviewRebuttal> = rebuttals
        .iter()
        .filter(|r| !assigned_rebuttal_ids.contains(&r.id))
        .cloned()
        .collect();

    let trust_entries = build_tier2_trust_entries(
        &forum_id,
        submission.as_ref(),
        &review_threads,
        &general_rebuttals,
        &meta_reviews,
        decision.as_ref(),
    );

    Ok(OpenReviewForumThread {
        forum_id,
        api_version,
        submission,
        reviews,
        rebuttals,
        meta_reviews,
        decision,
        public_comments,
        children_by_parent,
        review_threads,
        general_rebuttals,
        trust_entries,
        dropped_non_public_count,
    })
}

fn collect_descendant_ids(
    root_id: &str,
    children_by_parent: &BTreeMap<String, Vec<String>>,
) -> Vec<String> {
    let mut visited = BTreeSet::new();
    let mut queue = Vec::new();
    if let Some(direct) = children_by_parent.get(root_id) {
        for ch in direct {
            if visited.insert(ch.clone()) {
                queue.push(ch.clone());
            }
        }
    }
    let mut idx = 0usize;
    while idx < queue.len() {
        let cur = queue[idx].clone();
        idx += 1;
        if let Some(next_children) = children_by_parent.get(&cur) {
            for ch in next_children {
                if visited.insert(ch.clone()) {
                    queue.push(ch.clone());
                }
            }
        }
    }
    queue
}

fn build_tier2_trust_entries(
    forum_id: &str,
    submission: Option<&OpenReviewSubmission>,
    review_threads: &[ReviewDiscussionThread],
    general_rebuttals: &[OpenReviewRebuttal],
    meta_reviews: &[OpenReviewMetaReview],
    decision: Option<&OpenReviewDecision>,
) -> Vec<CorpusTrustBaselineEntry> {
    if forum_id.is_empty() {
        return Vec::new();
    }
    let doc_id = format!("openreview:{forum_id}");
    let mut entries = Vec::new();

    if let Some(sub) = submission {
        entries.push(CorpusTrustBaselineEntry::new(
            format!("or-sub-{}", sub.id),
            &doc_id,
            None,
            2,
            "openreview_submission_metadata",
            5_000,
            format!(
                "OpenReview public submission '{}' ({} authors)",
                sub.title,
                sub.authors.len()
            ),
            sub.provenance.clone(),
        ));
    }

    for thread in review_threads {
        let rev = &thread.review;
        let rating_bp = rating_to_confidence_bp(rev.rating, rev.confidence);
        // Rebuttal engagement bonus (+300 bp capped at 9,500) when authors explicitly replied.
        let has_rebuttal = !thread.author_rebuttals.is_empty() || !general_rebuttals.is_empty();
        let adjusted_bp = if has_rebuttal {
            (rating_bp + 300).min(9_500)
        } else {
            rating_bp
        };
        let rating_label = rev
            .rating_raw
            .as_deref()
            .unwrap_or("unscored");
        let conf_label = rev
            .confidence_raw
            .as_deref()
            .unwrap_or("unspecified");

        entries.push(CorpusTrustBaselineEntry::new(
            format!("or-rev-{}", rev.id),
            &doc_id,
            None,
            2,
            "openreview_official_review",
            adjusted_bp,
            format!(
                "Official Review {} (rating: {}, confidence: {}, rebuttals: {})",
                rev.id,
                rating_label,
                conf_label,
                thread.author_rebuttals.len()
            ),
            rev.provenance.clone(),
        ));

        // Emit fine-grained section/theorem anchor trust signals when the review references
        // specific theorems/lemmas/sections in its critique or questions.
        for anchor in &rev.referenced_anchors {
            let anchor_addressed = thread
                .author_rebuttals
                .iter()
                .chain(general_rebuttals.iter())
                .any(|reb| {
                    reb.referenced_anchors
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(anchor))
                });
            let anchor_bp = if anchor_addressed {
                (adjusted_bp + 200).min(9_500)
            } else {
                adjusted_bp.saturating_sub(400)
            };
            let slug = slugify_anchor(anchor);
            entries.push(CorpusTrustBaselineEntry::new(
                format!("or-rev-{}-anchor-{slug}", rev.id),
                &doc_id,
                Some(anchor.clone()),
                2,
                if anchor_addressed {
                    "openreview_anchor_critique_rebutted"
                } else {
                    "openreview_anchor_critique_open"
                },
                anchor_bp,
                format!(
                    "Peer-review critique on {anchor} from {} (rebutted: {anchor_addressed})",
                    rev.id
                ),
                rev.provenance.clone(),
            ));
        }

        for reb in &thread.author_rebuttals {
            entries.push(CorpusTrustBaselineEntry::new(
                format!("or-reb-{}", reb.id),
                &doc_id,
                None,
                2,
                "openreview_author_rebuttal",
                adjusted_bp,
                format!("Author Rebuttal {} replying to review {}", reb.id, rev.id),
                reb.provenance.clone(),
            ));
        }
    }

    for reb in general_rebuttals {
        entries.push(CorpusTrustBaselineEntry::new(
            format!("or-reb-{}", reb.id),
            &doc_id,
            None,
            2,
            "openreview_author_rebuttal",
            6_000,
            format!("General Author Rebuttal {} on forum {}", reb.id, forum_id),
            reb.provenance.clone(),
        ));
    }

    for mr in meta_reviews {
        let mr_bp = mr
            .recommendation
            .as_deref()
            .map(|r| PaperDecisionOutcome::from_raw(r).baseline_confidence_bp())
            .unwrap_or(6_500);
        entries.push(CorpusTrustBaselineEntry::new(
            format!("or-meta-{}", mr.id),
            &doc_id,
            None,
            2,
            "openreview_metareview",
            mr_bp,
            format!("Meta-Review {} ({})", mr.id, mr.recommendation.as_deref().unwrap_or("summary")),
            mr.provenance.clone(),
        ));
    }

    if let Some(dec) = decision {
        entries.push(CorpusTrustBaselineEntry::new(
            format!("or-dec-{}", dec.id),
            &doc_id,
            None,
            2,
            "openreview_decision",
            dec.outcome.baseline_confidence_bp(),
            format!("Paper Decision: {}", dec.decision_raw),
            dec.provenance.clone(),
        ));
    }

    entries
}

fn rating_to_confidence_bp(rating: Option<i32>, confidence: Option<i32>) -> u16 {
    let base: i32 = match rating {
        Some(r) if r >= 9 => 8_800,
        Some(8) => 8_200,
        Some(7) => 7_500,
        Some(6) => 6_700,
        Some(5) => 5_500,
        Some(4) => 4_300,
        Some(3) => 3_200,
        Some(r) if r <= 2 => 2_200,
        _ => 5_500,
    };
    let weight_adj: i32 = match confidence {
        Some(c) if c >= 5 => 300,
        Some(4) => 150,
        Some(3) => 0,
        Some(c) if c <= 2 => -200,
        _ => 0,
    };
    (base + weight_adj).clamp(1_000, 9_500) as u16
}

fn slugify_anchor(anchor: &str) -> String {
    let mut out = String::with_capacity(anchor.len());
    for ch in anchor.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

fn extract_invitations(note: &JsonVal) -> (Vec<String>, bool) {
    if let Some(arr) = note.get("invitations").and_then(JsonVal::as_arr) {
        let list: Vec<String> = arr
            .iter()
            .filter_map(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        return (list, true);
    }
    if let Some(s) = note.get("invitation").and_then(JsonVal::as_str) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return (vec![trimmed.to_string()], false);
        }
    }
    (Vec::new(), false)
}

fn extract_signatures(note: &JsonVal) -> Vec<String> {
    if let Some(arr) = note.get("signatures").and_then(JsonVal::as_arr) {
        let sigs: Vec<String> = arr
            .iter()
            .filter_map(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !sigs.is_empty() {
            return sigs;
        }
    }
    if let Some(tauthor) = note.get("tauthor").and_then(JsonVal::as_str) {
        let trimmed = tauthor.trim();
        if !trimmed.is_empty() {
            return vec![trimmed.to_string()];
        }
    }
    Vec::new()
}

fn is_v2_content_object(content: &JsonVal) -> bool {
    let Some(map) = content.as_obj() else {
        return false;
    };
    map.values().any(|v| {
        v.as_obj()
            .map(|inner| inner.contains_key("value"))
            .unwrap_or(false)
    })
}

fn unwrap_v2_or_v1<'a>(content: Option<&'a JsonVal>, key: &str) -> Option<&'a JsonVal> {
    let obj = content?.as_obj()?;
    let field = obj.get(key)?;
    if let Some(inner_obj) = field.as_obj() {
        if let Some(val) = inner_obj.get("value") {
            return Some(val);
        }
    }
    Some(field)
}

fn content_first_str(content: Option<&JsonVal>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(val) = unwrap_v2_or_v1(content, key) {
            if let Some(s) = val.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn content_first_scalar_str(content: Option<&JsonVal>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(val) = unwrap_v2_or_v1(content, key) {
            match val {
                JsonVal::Str(s) => {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
                JsonVal::UInt(u) => return Some(u.to_string()),
                JsonVal::Num(n) if n.is_finite() => {
                    if n.fract() == 0.0 {
                        return Some(format!("{}", *n as i64));
                    }
                    return Some(format!("{n}"));
                }
                _ => {}
            }
        }
    }
    None
}

fn content_str_list(content: Option<&JsonVal>, key: &str) -> Vec<String> {
    let Some(val) = unwrap_v2_or_v1(content, key) else {
        return Vec::new();
    };
    if let Some(arr) = val.as_arr() {
        return arr
            .iter()
            .filter_map(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
    }
    if let Some(s) = val.as_str() {
        return s
            .split([',', ';'])
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect();
    }
    Vec::new()
}

fn classify_note_kind(
    id: &str,
    forum: &str,
    replyto: Option<&str>,
    invitations: &[String],
    signatures: &[String],
    content: Option<&JsonVal>,
) -> OpenReviewNoteKind {
    let inv_lower: Vec<String> = invitations.iter().map(|s| s.to_ascii_lowercase()).collect();
    let sig_lower: Vec<String> = signatures.iter().map(|s| s.to_ascii_lowercase()).collect();

    // 1. Root submission check
    let is_root = id == forum && replyto.is_none();
    let has_submission_inv = inv_lower.iter().any(|inv| {
        inv.ends_with("/submission")
            || inv.ends_with("/-/submission")
            || inv.ends_with("/-/blind_submission")
            || inv.contains("/-/paper")
    });
    if is_root
        || (replyto.is_none()
            && (has_submission_inv
                || (content_first_str(content, &["abstract"]).is_some()
                    && content_first_str(content, &["title"]).is_some())))
    {
        return OpenReviewNoteKind::Submission;
    }

    // 2. Decision check
    let has_decision_inv = inv_lower
        .iter()
        .any(|inv| inv.contains("decision") && !inv.contains("review"));
    if has_decision_inv || unwrap_v2_or_v1(content, "decision").is_some() {
        return OpenReviewNoteKind::Decision;
    }

    // 3. Meta-Review check
    let has_metareview_inv = inv_lower
        .iter()
        .any(|inv| inv.contains("meta_review") || inv.contains("metareview"));
    if has_metareview_inv
        || unwrap_v2_or_v1(content, "metareview").is_some()
        || unwrap_v2_or_v1(content, "meta_review").is_some()
    {
        return OpenReviewNoteKind::MetaReview;
    }

    // 4. Official Review check
    let has_review_inv = inv_lower.iter().any(|inv| {
        (inv.contains("official_review") || inv.ends_with("/review"))
            && !inv.contains("rebuttal")
    });
    let has_review_fields = content_first_scalar_str(
        content,
        &["rating", "recommendation", "overall_recommendation"],
    )
    .is_some()
        && (content_first_str(content, &["review", "main_review", "weaknesses", "strengths"])
            .is_some());
    if has_review_inv || has_review_fields {
        return OpenReviewNoteKind::OfficialReview;
    }

    // 5. Author Rebuttal check
    let has_rebuttal_inv = inv_lower
        .iter()
        .any(|inv| inv.contains("rebuttal") || inv.contains("author_response"));
    let signed_by_authors = sig_lower
        .iter()
        .any(|sig| sig.ends_with("/authors") || sig == "authors" || sig.contains("/author"));
    if has_rebuttal_inv || signed_by_authors || unwrap_v2_or_v1(content, "rebuttal").is_some() {
        return OpenReviewNoteKind::AuthorRebuttal;
    }

    OpenReviewNoteKind::PublicComment
}

/// Deterministically extract canonical paper anchors (`Theorem 1`, `Lemma 2.3`, `Proposition 4`,
/// `Corollary 1.2`, `Definition 2`, `Assumption 1`, `Section 3.2`, `Equation 5`) mentioned in text.
pub fn extract_academic_anchor_mentions(text: &str) -> Vec<String> {
    const PREFIXES: &[(&str, &str)] = &[
        ("theorem", "Theorem"),
        ("thm.", "Theorem"),
        ("thm", "Theorem"),
        ("lemma", "Lemma"),
        ("lem.", "Lemma"),
        ("proposition", "Proposition"),
        ("prop.", "Proposition"),
        ("corollary", "Corollary"),
        ("cor.", "Corollary"),
        ("definition", "Definition"),
        ("def.", "Definition"),
        ("assumption", "Assumption"),
        ("section", "Section"),
        ("sec.", "Section"),
        ("appendix", "Appendix"),
    ];

    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut found = BTreeSet::new();
    for window in tokens.windows(2) {
        let w0 = window[0].trim_matches(|c: char| {
            matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '"' | '\'')
        });
        let w0_lower = w0.to_ascii_lowercase();
        let Some(&(_, canonical_kind)) = PREFIXES.iter().find(|&&(p, _)| p == w0_lower) else {
            continue;
        };

        let raw_num = window[1].trim_matches(|c: char| {
            matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '?' | '!' | '"' | '\'')
        });
        let clean_num = raw_num.trim_end_matches('.');
        if is_anchor_number_token(clean_num) {
            found.insert(format!("{canonical_kind} {clean_num}"));
        }
    }
    found.into_iter().collect()
}

fn is_anchor_number_token(tok: &str) -> bool {
    if tok.is_empty() || tok.len() > 16 {
        return false;
    }
    let first = tok.as_bytes()[0];
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    let has_digit_or_upper_appendix = tok.bytes().any(|b| b.is_ascii_digit())
        || (tok.len() <= 3 && tok.bytes().all(|b| b.is_ascii_uppercase()));
    has_digit_or_upper_appendix
        && tok
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
}

// ---------------------------------------------------------------------------
// Zero-Dependency OpenReview HTTP/1.1 Client
// ---------------------------------------------------------------------------

/// Configuration for [`OpenReviewHttpClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReviewClientConfig {
    /// Base HTTP endpoint URL (e.g. `http://127.0.0.1:18080` local mirror/proxy).
    pub base_url: String,
    /// Notes path prefix on the endpoint (default: `"/notes"` for OpenReview API v2/v1).
    pub notes_path: String,
    /// TCP connect timeout.
    pub connect_timeout: Duration,
    /// Socket read/write timeout.
    pub read_timeout: Duration,
    /// Maximum allowed HTTP response body size in bytes.
    pub max_response_bytes: usize,
    /// Allow non-loopback endpoints when connecting to an explicit internal mirror.
    pub allow_non_loopback: bool,
}

impl Default for OpenReviewClientConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:18080".to_string(),
            notes_path: "/notes".to_string(),
            connect_timeout: DEFAULT_CORPUS_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_CORPUS_READ_TIMEOUT,
            max_response_bytes: DEFAULT_CORPUS_MAX_RESPONSE_BYTES,
            allow_non_loopback: false,
        }
    }
}

/// Zero-dependency `TcpStream` HTTP/1.1 client for OpenReview API v2 / v1 endpoints.
#[derive(Clone, Debug)]
pub struct OpenReviewHttpClient {
    config: OpenReviewClientConfig,
    http: CorpusHttpClient,
}

impl OpenReviewHttpClient {
    /// Create a client targeting `base_url` with default timeouts and size limits.
    pub fn new(base_url: impl Into<String>) -> Result<Self, OpenReviewError> {
        Self::with_config(OpenReviewClientConfig {
            base_url: base_url.into(),
            ..OpenReviewClientConfig::default()
        })
    }

    /// Create a client with explicit [`OpenReviewClientConfig`].
    pub fn with_config(config: OpenReviewClientConfig) -> Result<Self, OpenReviewError> {
        let http = CorpusHttpClient::with_config(CorpusHttpConfig {
            base_url: config.base_url.clone(),
            connect_timeout: config.connect_timeout,
            read_timeout: config.read_timeout,
            max_response_bytes: config.max_response_bytes,
            allow_non_loopback: config.allow_non_loopback,
            accept_header: "application/json".to_string(),
        })?;
        Ok(Self { config, http })
    }

    /// Fetch and parse a full public OpenReview forum thread (`GET /notes?forum=<forum_id>`).
    pub fn fetch_forum_thread(&self, forum_id: &str) -> Result<OpenReviewForumThread, OpenReviewError> {
        let trimmed = forum_id.trim();
        if trimmed.is_empty() {
            return Err(OpenReviewError::MissingIdentifier(
                "forum_id must not be empty".to_string(),
            ));
        }
        let path_prefix = if self.config.notes_path.starts_with('/') {
            self.config.notes_path.as_str()
        } else {
            "/notes"
        };
        let path_and_query = format!("{path_prefix}?forum={}", url_percent_encode(trimmed));
        let json = self.http.get_json(&path_and_query)?;
        parse_openreview_forum_val(&json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_rating_prefix_variants() {
        assert_eq!(parse_rating_prefix("8: Strong Accept"), Some(8));
        assert_eq!(parse_rating_prefix("4: Confident, but not absolutely certain"), Some(4));
        assert_eq!(parse_rating_prefix("10: Award quality"), Some(10));
        assert_eq!(parse_rating_prefix("-1: Reject"), Some(-1));
        assert_eq!(parse_rating_prefix("6"), Some(6));
        assert_eq!(parse_rating_prefix("Rating: 7 / 10"), Some(7));
        assert_eq!(parse_rating_prefix("Accept (Oral)"), None);
    }

    #[test]
    fn test_public_readers_gate_strictness() {
        let ok = parse_json(r#"{"id":"n1","readers":["everyone"]}"#).unwrap();
        assert!(is_publicly_readable_note(&ok));

        let restricted = parse_json(
            r#"{"id":"n2","readers":["ICLR.cc/2025/Conference/Program_Chairs","ICLR.cc/2025/Conference/Submission1/Area_Chairs"]}"#,
        )
        .unwrap();
        assert!(!is_publicly_readable_note(&restricted));

        let missing = parse_json(r#"{"id":"n3"}"#).unwrap();
        assert!(!is_publicly_readable_note(&missing));

        let excluded = parse_json(
            r#"{"id":"n4","readers":["everyone"],"nonreaders":["everyone"]}"#,
        )
        .unwrap();
        assert!(!is_publicly_readable_note(&excluded));

        let deleted = parse_json(
            r#"{"id":"n5","readers":["everyone"],"ddate":1730000000123}"#,
        )
        .unwrap();
        assert!(!is_publicly_readable_note(&deleted));
    }
}
