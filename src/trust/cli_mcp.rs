//! Issue #13: Shared CLI subcommand runners (`genius-trust-verify`,
//! `genius-trust-inspect`, `genius-endorse`, `genius-verify-receipt`) and
//! `babelea serve` MCP tool integration (`babelea_genius_trust_inspect`,
//! `babelea_genius_endorse`).
//!
//! Security guarantees:
//! - Both CLI and MCP execute the exact same [`inspect_trust_ledger`] and
//!   [`apply_community_endorsement`] kernels, producing identical [`TrustSummary`]
//!   and `ledger_head_sha256` outputs.
//! - MCP strictly forbids forging Tier-1 host [`DeterministicReceiptKind`] entries
//!   (`FormalPass`, `Reproduced`, `Refuted`, `CheckFailed`) or impersonating
//!   `ActorRole::HostVerifier`: Tier-1 receipts can only be appended through the
//!   trusted host CLI `genius-verify-receipt` API.
//! - All MCP filesystem accesses to `.jsonl` ledgers are confined to the server's
//!   bound `.bpack` directory via `resolve_bound_sidecar_path` (blocking `..`
//!   traversal and symlinks).

use super::ledger::{
    ActorIdentity, ActorRole, DeterministicReceiptKind, OccId, TrustEventKind, TrustLedger,
    TrustLedgerError, TrustTarget, DEFAULT_CLAIM_SCOPE, ZERO_SHA256,
};
use super::scoring::{evaluate_claim_with_deps, GeniusTrustTier, TrustSummary};
use crate::overlay::OverlayEngine;
use crate::serve::bproof::{hex_decode_32, hex_encode_32};
use crate::serve::sigma_rpc::resolve_bound_sidecar_path;
use crate::serve::{obj, tool_schema, JsonVal};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Request & Response DTOs shared across CLI and MCP
// ---------------------------------------------------------------------------

/// Tier-2 / Tier-3 community vote kind accepted by `genius-endorse` and MCP `babelea_genius_endorse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndorseActionKind {
    Upvote,
    Endorse,
    Dispute,
}

impl EndorseActionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Upvote => "upvote",
            Self::Endorse => "endorse",
            Self::Dispute => "dispute",
        }
    }

    /// Parse community action kind, explicitly detecting Tier-1 receipt forgery attempts.
    pub fn parse_strict(raw: &str) -> Result<Self, TrustLedgerError> {
        let norm = raw.trim().to_ascii_lowercase();
        match norm.as_str() {
            "upvote" | "lightweight_upvote" => Ok(Self::Upvote),
            "endorse" | "backed_endorsement" => Ok(Self::Endorse),
            "dispute" | "backed_dispute" => Ok(Self::Dispute),
            "formal_pass"
            | "formalpass"
            | "reproduced"
            | "refuted"
            | "check_failed"
            | "checkfailed"
            | "deterministic_receipt"
            | "receipt"
            | "verify_receipt"
            | "peer_review_baseline" => Err(TrustLedgerError::ForbiddenMcpReceiptForgery {
                attempted: raw.trim().to_string(),
            }),
            _ => Err(TrustLedgerError::SchemaError {
                line: 0,
                message: format!(
                    "invalid endorse kind '{}': expected 'upvote', 'endorse', or 'dispute'",
                    raw.trim()
                ),
            }),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrustInspectRequest {
    pub occ_id: OccId,
    pub scope: Option<String>,
    pub context_sha256: Option<[u8; 32]>,
    pub min_tier: Option<GeniusTrustTier>,
    pub deps: BTreeMap<OccId, Vec<OccId>>,
    pub context_map: BTreeMap<OccId, [u8; 32]>,
    pub paper_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrustInspectOutput {
    pub valid_chain: bool,
    pub epochs: u64,
    pub ledger_head_sha256: [u8; 32],
    pub min_tier: Option<GeniusTrustTier>,
    pub meets_min_tier: bool,
    pub summary: TrustSummary,
}

impl TrustInspectOutput {
    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("epochs", JsonVal::UInt(self.epochs)),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&self.ledger_head_sha256)),
            ),
            ("meets_min_tier", JsonVal::Bool(self.meets_min_tier)),
            (
                "min_tier",
                match self.min_tier {
                    Some(t) => JsonVal::UInt(t.as_u8() as u64),
                    None => JsonVal::Null,
                },
            ),
            (
                "occ_id",
                match self.summary.occ_id {
                    Some(id) => JsonVal::UInt(id),
                    None => JsonVal::Null,
                },
            ),
            ("summary", self.summary.to_json()),
            ("valid_chain", JsonVal::Bool(self.valid_chain)),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct CommunityEndorseRequest {
    pub occ_ids: Vec<OccId>,
    pub scope: String,
    pub context_sha256: [u8; 32],
    pub actor: ActorIdentity,
    pub action: EndorseActionKind,
    pub artifact_sha256: Option<[u8; 32]>,
    pub repo_commit: Option<String>,
    pub counterexample_span: Option<(u64, u64)>,
    pub note: Option<String>,
}

#[derive(Clone, Debug)]
pub struct HostVerifyReceiptRequest {
    pub occ_ids: Vec<OccId>,
    pub scope: String,
    pub context_sha256: [u8; 32],
    pub actor: ActorIdentity,
    pub outcome: DeterministicReceiptKind,
    pub plan_sha256: [u8; 32],
    pub artifact_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrustMutationOutput {
    pub epoch: u64,
    pub kind_label: String,
    pub occ_ids: Vec<OccId>,
    pub record_sha256: [u8; 32],
    pub ledger_head_sha256: [u8; 32],
    pub summary: TrustSummary,
}

impl TrustMutationOutput {
    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("epoch", JsonVal::UInt(self.epoch)),
            ("kind", JsonVal::Str(self.kind_label.clone())),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&self.ledger_head_sha256)),
            ),
            (
                "occ_ids",
                JsonVal::Arr(self.occ_ids.iter().map(|&id| JsonVal::UInt(id)).collect()),
            ),
            (
                "record_sha256",
                JsonVal::Str(hex_encode_32(&self.record_sha256)),
            ),
            ("summary", self.summary.to_json()),
        ])
    }
}

// ---------------------------------------------------------------------------
// Shared Core Execution Kernels (used identically by CLI and MCP)
// ---------------------------------------------------------------------------

/// Verify `ledger` integrity and compute the exact [`TrustInspectOutput`] for `req`.
pub fn inspect_trust_ledger(
    ledger: &TrustLedger,
    req: &TrustInspectRequest,
) -> Result<TrustInspectOutput, TrustLedgerError> {
    ledger.verify_chain()?;
    let ctx_map_opt = if req.context_map.is_empty() {
        None
    } else {
        Some(&req.context_map)
    };
    let summary = evaluate_claim_with_deps(
        ledger,
        req.occ_id,
        req.scope.as_deref(),
        req.context_sha256.as_ref(),
        &req.deps,
        ctx_map_opt,
        req.paper_id.as_deref(),
    );
    let meets_min_tier = match req.min_tier {
        Some(tier) => summary.meets_min_tier(tier),
        None => !summary.disputed_or_refuted && !summary.stale_context,
    };
    Ok(TrustInspectOutput {
        valid_chain: true,
        epochs: ledger.head_epoch(),
        ledger_head_sha256: ledger.head_sha256(),
        min_tier: req.min_tier,
        meets_min_tier,
        summary,
    })
}

/// Inspect a `.jsonl` ledger file on disk (failing closed if missing or tampered).
pub fn inspect_trust_ledger_file(
    path: &Path,
    req: &TrustInspectRequest,
) -> Result<TrustInspectOutput, TrustLedgerError> {
    let ledger = TrustLedger::open_jsonl(path)?;
    inspect_trust_ledger(&ledger, req)
}

/// Append a Tier-2 or Tier-3 community vote (`upvote` / `endorse` / `dispute`)
/// to an in-memory [`TrustLedger`] and return the updated [`TrustMutationOutput`].
pub fn apply_community_endorsement(
    ledger: &mut TrustLedger,
    req: &CommunityEndorseRequest,
) -> Result<TrustMutationOutput, TrustLedgerError> {
    ledger.verify_chain()?;
    if req.actor.role == ActorRole::HostVerifier
        || req.actor.provider.eq_ignore_ascii_case("host")
    {
        return Err(TrustLedgerError::ForbiddenMcpReceiptForgery {
            attempted: format!("host verifier actor '{}'", req.actor.canonical_principal_key()),
        });
    }

    let next_epoch = ledger.head_epoch() + 1;
    let target =
        TrustTarget::claim_occurrences(req.occ_ids.clone(), req.scope.clone(), req.context_sha256)?;
    let TrustTarget::ClaimOccurrences {
        occ_ids: ref norm_occ_ids,
        scope: ref norm_scope,
        ..
    } = target
    else {
        unreachable!()
    };
    let primary_occ = norm_occ_ids[0];
    let norm_scope_owned = norm_scope.clone();
    let norm_occs_owned = norm_occ_ids.clone();

    let event_kind = match req.action {
        EndorseActionKind::Upvote => TrustEventKind::LightweightUpvote,
        EndorseActionKind::Endorse => {
            let art = req.artifact_sha256.ok_or(TrustLedgerError::ZeroDigest {
                epoch: next_epoch,
                field: "artifact_sha256",
            })?;
            if art == ZERO_SHA256 {
                return Err(TrustLedgerError::ZeroDigest {
                    epoch: next_epoch,
                    field: "artifact_sha256",
                });
            }
            TrustEventKind::BackedEndorsement {
                artifact_sha256: art,
                repo_commit: req.repo_commit.clone(),
                note: req.note.clone(),
            }
        }
        EndorseActionKind::Dispute => TrustEventKind::BackedDispute {
            counterexample_span: req.counterexample_span,
            artifact_sha256: req.artifact_sha256,
            note: req.note.clone(),
        },
    };

    let rec_sha = ledger
        .append(target, req.actor.clone(), event_kind)?
        .record_sha256;
    let head_sha = ledger.head_sha256();
    let summary = evaluate_claim_with_deps(
        ledger,
        primary_occ,
        Some(&norm_scope_owned),
        Some(&req.context_sha256),
        &(),
        None,
        None,
    );
    Ok(TrustMutationOutput {
        epoch: ledger.head_epoch(),
        kind_label: req.action.as_str().to_string(),
        occ_ids: norm_occs_owned,
        record_sha256: rec_sha,
        ledger_head_sha256: head_sha,
        summary,
    })
}

/// Open (or create) `path`, verify its chain, append a Tier-2/3 endorsement, and persist atomically.
pub fn apply_community_endorsement_file(
    path: &Path,
    req: &CommunityEndorseRequest,
) -> Result<TrustMutationOutput, TrustLedgerError> {
    let _guard = super::ledger::LedgerFileLock::acquire(path)?;
    let mut ledger = TrustLedger::open_or_create_jsonl(path)?;
    let out = apply_community_endorsement(&mut ledger, req)?;
    ledger.write_jsonl_atomic(path)?;
    Ok(out)
}

/// Trusted host-only API (`genius-verify-receipt` CLI): append a Tier-1
/// [`TrustEventKind::DeterministicReceipt`] and return [`TrustMutationOutput`].
/// Never exposed via MCP.
pub fn apply_host_verify_receipt(
    ledger: &mut TrustLedger,
    req: &HostVerifyReceiptRequest,
) -> Result<TrustMutationOutput, TrustLedgerError> {
    ledger.verify_chain()?;
    let target =
        TrustTarget::claim_occurrences(req.occ_ids.clone(), req.scope.clone(), req.context_sha256)?;
    let TrustTarget::ClaimOccurrences {
        occ_ids: ref norm_occ_ids,
        scope: ref norm_scope,
        ..
    } = target
    else {
        unreachable!()
    };
    let primary_occ = norm_occ_ids[0];
    let norm_scope_owned = norm_scope.clone();
    let norm_occs_owned = norm_occ_ids.clone();

    let kind = TrustEventKind::DeterministicReceipt {
        kind: req.outcome,
        plan_sha256: req.plan_sha256,
        artifact_sha256: req.artifact_sha256,
    };
    let rec_sha = ledger
        .append(target, req.actor.clone(), kind)?
        .record_sha256;
    let head_sha = ledger.head_sha256();
    let summary = evaluate_claim_with_deps(
        ledger,
        primary_occ,
        Some(&norm_scope_owned),
        Some(&req.context_sha256),
        &(),
        None,
        None,
    );
    Ok(TrustMutationOutput {
        epoch: ledger.head_epoch(),
        kind_label: req.outcome.as_str().to_string(),
        occ_ids: norm_occs_owned,
        record_sha256: rec_sha,
        ledger_head_sha256: head_sha,
        summary,
    })
}

/// Trusted host-only file persistence wrapper for `genius-verify-receipt`.
pub fn apply_host_verify_receipt_file(
    path: &Path,
    req: &HostVerifyReceiptRequest,
) -> Result<TrustMutationOutput, TrustLedgerError> {
    let _guard = super::ledger::LedgerFileLock::acquire(path)?;
    let mut ledger = TrustLedger::open_or_create_jsonl(path)?;
    let out = apply_host_verify_receipt(&mut ledger, req)?;
    ledger.write_jsonl_atomic(path)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Parsing helpers shared across CLI flags and MCP JSON arguments
// ---------------------------------------------------------------------------

pub fn parse_hex32_arg(raw: &str, field: &str) -> Result<[u8; 32], String> {
    hex_decode_32(raw.trim()).map_err(|e| format!("invalid {field}: {e}"))
}

pub fn parse_occ_list_str(raw: &str, field: &str) -> Result<Vec<OccId>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let id = t
            .parse::<OccId>()
            .map_err(|_| format!("invalid {field} '{t}': expected unsigned 64-bit integer"))?;
        out.push(id);
    }
    if out.is_empty() {
        return Err(format!("missing non-empty {field}"));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

pub fn parse_span_spec(raw: &str, field: &str) -> Result<(u64, u64), String> {
    let trimmed = raw.trim();
    let (a, b) = trimmed
        .split_once("..")
        .or_else(|| trimmed.split_once(':'))
        .or_else(|| trimmed.split_once(','))
        .ok_or_else(|| format!("invalid {field} '{trimmed}': expected '<start>..<end>'"))?;
    let start = a
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid start offset in {field} '{trimmed}'"))?;
    let end = b
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid end offset in {field} '{trimmed}'"))?;
    if start >= end {
        return Err(format!(
            "invalid {field} '{trimmed}': expected start < end"
        ));
    }
    Ok((start, end))
}

/// Parse `--dep <occ:prem1,prem2>` edge specification.
pub fn parse_dep_edge_spec(raw: &str) -> Result<(OccId, Vec<OccId>), String> {
    let (lhs, rhs) = raw
        .trim()
        .split_once(':')
        .ok_or_else(|| format!("invalid --dep '{raw}': expected '<occ_id>:<prem1,prem2>'"))?;
    let occ = lhs
        .trim()
        .parse::<OccId>()
        .map_err(|_| format!("invalid dependent occ_id in --dep '{raw}'"))?;
    let prems = parse_occ_list_str(rhs, "--dep premises")?;
    Ok((occ, prems))
}

// ---------------------------------------------------------------------------
// MCP Tool Schemas & Dispatcher (`src/serve.rs` integration)
// ---------------------------------------------------------------------------

/// Return MCP tool schemas for Babelea-Genius Phase G3 trust inspection & community endorsement.
/// Note: Host `genius-verify-receipt` is intentionally NOT exposed over MCP.
pub fn genius_trust_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "babelea_genius_trust_inspect",
            "Verify the SHA-256 hash-chained TrustLedger and return the 3-tier Sybil-resistant TrustSummary (Tier 1 DeterministicProof, Tier 2 BackedTrust with sqrt(org) damping, Tier 3 isolated CommunityHype), stale_context invalidation, transitive dependency demotion, and ledger_head_sha256.",
            vec![
                ("ledger_path", "string", "Optional .jsonl ledger filename inside the server's bound .bpack directory (defaults to '<pack_stem>.trust.jsonl')."),
                ("occ", "integer", "Target claim occurrence ID (64-bit unsigned integer; decimal string or 'occ_id' alias also accepted)."),
                ("scope", "string", "Optional claim scope filter (e.g. 'claim', 'theorem', 'experiment_table')."),
                ("context_sha256", "string", "Optional 64-char hex SHA-256 digest of the current premise closure to check for stale_context invalidation."),
                ("min_tier", "integer", "Optional minimum required trust tier gate (1 = DeterministicProof, 2 = BackedTrust, 3 = CommunityHype)."),
                ("paper_id", "string", "Optional enclosing paper identifier for inheriting OpenReview peer-review baselines."),
                ("dependencies", "array", "Optional dependency edges formatted as '<occ_id>:<prem1>,<prem2>' for transitive refutation/dispute demotion."),
            ],
            &["occ"],
        ),
        tool_schema(
            "babelea_genius_endorse",
            "Append an authenticated Tier-2 ('endorse' / 'dispute') or Tier-3 ('upvote') community record to the bound SHA-256 TrustLedger. Tier-1 deterministic host receipts ('formal_pass', 'reproduced', 'refuted', 'check_failed') are strictly forbidden over MCP.",
            vec![
                ("ledger_path", "string", "Optional .jsonl ledger filename inside the server's bound .bpack directory (defaults to '<pack_stem>.trust.jsonl')."),
                ("occ", "integer", "Target claim occurrence ID (64-bit unsigned integer; decimal string or 'occ_ids' array also accepted)."),
                ("scope", "string", "Optional claim scope label (defaults to 'claim')."),
                ("context_sha256", "string", "Required 64-char hex SHA-256 digest of the bound premise closure."),
                ("actor", "string", "Actor identity formatted as '<provider>:<id>[:<org>[:<role>]]' (host verifier role is forbidden)."),
                ("kind", "string", "Community vote kind: 'upvote' | 'endorse' | 'dispute' (Tier-1 receipt outcomes are strictly rejected)."),
                ("artifact_sha256", "string", "64-char non-zero hex SHA-256 digest of reproduction log/artifact (required for 'endorse', optional for 'dispute')."),
                ("repo_commit", "string", "Optional git commit SHA for 'endorse'."),
                ("counterexample_span", "string", "Optional byte span '<start>..<end>' for 'dispute'."),
                ("note", "string", "Optional human-readable verification or counterexample note."),
            ],
            &["occ", "context_sha256", "actor", "kind"],
        ),
    ]
}

/// Whether `method` is a Phase G3 Genius Trust JSON-RPC method (including blocked receipt forgery routes).
pub fn is_genius_trust_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "babelea_genius_trust_inspect"
            | "babelea/genius_trust_inspect"
            | "babelea_genius_endorse"
            | "babelea/genius_endorse"
            | "babelea_genius_verify_receipt"
            | "babelea/genius_verify_receipt"
            | "genius_verify_receipt"
    )
}

/// Resolve a bound `.jsonl` ledger path inside `engine.bpack_path().parent()`.
fn resolve_mcp_ledger_path(engine: &OverlayEngine, args: &JsonVal) -> Result<PathBuf, String> {
    if let Some(raw_val) = args.get("ledger_path") {
        if !matches!(raw_val, JsonVal::Null) {
            let raw_str = raw_val
                .as_str()
                .ok_or_else(|| "field 'ledger_path' must be a string".to_string())?;
            return resolve_bound_sidecar_path(engine, raw_str, "ledger_path", "jsonl");
        }
    }
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(
            "server is not bound to a .bpack path; refusing unbound ledger filesystem access"
                .to_string(),
        );
    };
    let stem = bound_bpack
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "invalid bound .bpack filename".to_string())?;
    let default_name = format!("{stem}.trust.jsonl");
    resolve_bound_sidecar_path(engine, &default_name, "default_ledger_path", "jsonl")
}

fn parse_mcp_occ_single(args: &JsonVal) -> Result<OccId, String> {
    let val = args
        .get("occ")
        .or_else(|| args.get("occ_id"))
        .ok_or_else(|| "missing required 'occ' (unsigned 64-bit occurrence ID)".to_string())?;
    parse_occ_json_val(val, "occ")
}

fn parse_mcp_occ_list(args: &JsonVal) -> Result<Vec<OccId>, String> {
    if let Some(arr) = args.get("occ_ids").and_then(JsonVal::as_arr) {
        if arr.is_empty() {
            return Err("field 'occ_ids' must be non-empty".to_string());
        }
        let mut ids = Vec::with_capacity(arr.len());
        for v in arr {
            ids.push(parse_occ_json_val(v, "occ_ids")?);
        }
        ids.sort_unstable();
        ids.dedup();
        return Ok(ids);
    }
    if let Some(v) = args.get("occ").or_else(|| args.get("occ_id")) {
        if let Some(s) = v.as_str() {
            if s.contains(',') {
                return parse_occ_list_str(s, "occ");
            }
        }
        return Ok(vec![parse_occ_json_val(v, "occ")?]);
    }
    Err("missing required 'occ' or 'occ_ids'".to_string())
}

fn parse_occ_json_val(val: &JsonVal, field: &str) -> Result<OccId, String> {
    match val {
        JsonVal::UInt(u) => Ok(*u),
        JsonVal::Num(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= (u64::MAX as f64) => {
            Ok(*n as u64)
        }
        JsonVal::Str(s) => {
            let t = s.trim();
            if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) {
                t.parse::<u64>()
                    .map_err(|_| format!("invalid 64-bit integer for '{field}'"))
            } else {
                Err(format!(
                    "invalid '{field}': expected unsigned 64-bit integer"
                ))
            }
        }
        _ => Err(format!(
            "invalid '{field}': expected unsigned 64-bit integer"
        )),
    }
}

/// Dispatch Phase G3 MCP tools (`babelea_genius_trust_inspect`, `babelea_genius_endorse`),
/// returning `None` if `tool_name` is unrelated.
pub fn try_dispatch_genius_trust_tool(
    engine: &OverlayEngine,
    tool_name: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    match tool_name {
        "babelea_genius_verify_receipt"
        | "babelea/genius_verify_receipt"
        | "genius_verify_receipt" => Some(Err(
            TrustLedgerError::ForbiddenMcpReceiptForgery {
                attempted: tool_name.to_string(),
            }
            .to_string(),
        )),
        "babelea_genius_trust_inspect" | "babelea/genius_trust_inspect" => {
            Some(handle_mcp_trust_inspect(engine, args))
        }
        "babelea_genius_endorse" | "babelea/genius_endorse" => {
            Some(handle_mcp_endorse(engine, args))
        }
        _ => None,
    }
}

fn handle_mcp_trust_inspect(engine: &OverlayEngine, args: &JsonVal) -> Result<JsonVal, String> {
    let occ_id = parse_mcp_occ_single(args)?;
    let scope = match args.get("scope") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(s.trim().to_string()),
        Some(_) => return Err("optional field 'scope' must be a string".to_string()),
    };
    let context_sha256 = match args.get("context_sha256") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(parse_hex32_arg(s, "context_sha256")?),
        Some(_) => return Err("optional field 'context_sha256' must be a hex string".to_string()),
    };
    let min_tier = match args.get("min_tier").or_else(|| args.get("min_trust_tier")) {
        None | Some(JsonVal::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "invalid 'min_tier': expected 1, 2, or 3".to_string())?;
            let t = u8::try_from(n)
                .ok()
                .and_then(GeniusTrustTier::from_u8)
                .ok_or_else(|| format!("invalid 'min_tier' {n}: expected 1, 2, or 3"))?;
            Some(t)
        }
    };
    let paper_id = match args.get("paper_id") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(s.trim().to_string()),
        Some(_) => return Err("optional field 'paper_id' must be a string".to_string()),
    };

    let mut deps: BTreeMap<OccId, Vec<OccId>> = BTreeMap::new();
    if let Some(dep_val) = args.get("dependencies") {
        if let Some(arr) = dep_val.as_arr() {
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    "elements of 'dependencies' array must be '<occ>:<prem1>,<prem2>' strings"
                        .to_string()
                })?;
                let (k, v) = parse_dep_edge_spec(s)?;
                deps.entry(k).or_default().extend(v);
            }
        } else if let Some(map) = dep_val.as_obj() {
            for (k_str, v_val) in map {
                let k = k_str.trim().parse::<OccId>().map_err(|_| {
                    format!("invalid occ_id key '{k_str}' in 'dependencies' object")
                })?;
                let arr = v_val.as_arr().ok_or_else(|| {
                    format!("'dependencies.{k_str}' must be an array of premise occ_ids")
                })?;
                let mut prems = Vec::with_capacity(arr.len());
                for pv in arr {
                    prems.push(parse_occ_json_val(pv, "dependencies")?);
                }
                deps.entry(k).or_default().extend(prems);
            }
        } else if !matches!(dep_val, JsonVal::Null) {
            return Err("optional field 'dependencies' must be an array or object".to_string());
        }
    }
    for list in deps.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    let req = TrustInspectRequest {
        occ_id,
        scope,
        context_sha256,
        min_tier,
        deps,
        context_map: BTreeMap::new(),
        paper_id,
    };

    if let Some(inline_val) = args.get("ledger_jsonl") {
        if !matches!(inline_val, JsonVal::Null) {
            let raw_jsonl = inline_val
                .as_str()
                .ok_or_else(|| "field 'ledger_jsonl' must be a string".to_string())?;
            let ledger = TrustLedger::from_jsonl_str(raw_jsonl).map_err(|e| e.to_string())?;
            let out = inspect_trust_ledger(&ledger, &req).map_err(|e| e.to_string())?;
            return Ok(out.to_json());
        }
    }

    let ledger_path = resolve_mcp_ledger_path(engine, args)?;
    let out = inspect_trust_ledger_file(&ledger_path, &req).map_err(|e| e.to_string())?;
    Ok(out.to_json())
}

fn handle_mcp_endorse(engine: &OverlayEngine, args: &JsonVal) -> Result<JsonVal, String> {
    // Reject any Tier-1 host receipt parameters smuggled into MCP endorse calls.
    for forbidden_key in ["outcome", "plan_sha256", "receipt_kind", "deterministic_receipt"] {
        if let Some(v) = args.get(forbidden_key) {
            if !matches!(v, JsonVal::Null) {
                return Err(TrustLedgerError::ForbiddenMcpReceiptForgery {
                    attempted: format!("forbidden parameter '{forbidden_key}'"),
                }
                .to_string());
            }
        }
    }

    let raw_kind = args
        .get("kind")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required string 'kind'".to_string())?;
    let action = EndorseActionKind::parse_strict(raw_kind).map_err(|e| e.to_string())?;

    let occ_ids = parse_mcp_occ_list(args)?;
    let scope = args
        .get("scope")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_CLAIM_SCOPE)
        .to_string();

    let ctx_hex = args
        .get("context_sha256")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required 64-char hex 'context_sha256'".to_string())?;
    let context_sha256 = parse_hex32_arg(ctx_hex, "context_sha256")?;

    let actor_spec = args
        .get("actor")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required string 'actor' ('<provider>:<id>[:<org>]')".to_string())?;
    let default_role = match action {
        EndorseActionKind::Upvote => ActorRole::Community,
        EndorseActionKind::Endorse | EndorseActionKind::Dispute => ActorRole::Researcher,
    };
    let actor = ActorIdentity::parse_spec(actor_spec, default_role).map_err(|e| e.to_string())?;
    if actor.role == ActorRole::HostVerifier || actor.provider.eq_ignore_ascii_case("host") {
        return Err(TrustLedgerError::ForbiddenMcpReceiptForgery {
            attempted: format!("host actor '{actor_spec}'"),
        }
        .to_string());
    }

    let artifact_sha256 = match args.get("artifact_sha256") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(parse_hex32_arg(s, "artifact_sha256")?),
        Some(_) => return Err("optional field 'artifact_sha256' must be a hex string".to_string()),
    };
    let repo_commit = match args.get("repo_commit") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(s.trim().to_string()),
        Some(_) => return Err("optional field 'repo_commit' must be a string".to_string()),
    };
    let counterexample_span = match args.get("counterexample_span") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(parse_span_spec(s, "counterexample_span")?),
        Some(JsonVal::Arr(arr)) if arr.len() == 2 => {
            let s = parse_occ_json_val(&arr[0], "counterexample_span[0]")?;
            let e = parse_occ_json_val(&arr[1], "counterexample_span[1]")?;
            if s >= e {
                return Err("invalid 'counterexample_span': expected start < end".to_string());
            }
            Some((s, e))
        }
        Some(_) => {
            return Err(
                "optional field 'counterexample_span' must be '<start>..<end>' or [start, end]"
                    .to_string(),
            )
        }
    };
    let note = match args.get("note") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
        Some(JsonVal::Str(s)) => Some(s.to_string()),
        Some(_) => return Err("optional field 'note' must be a string".to_string()),
    };

    let ledger_path = resolve_mcp_ledger_path(engine, args)?;
    let req = CommunityEndorseRequest {
        occ_ids,
        scope,
        context_sha256,
        actor,
        action,
        artifact_sha256,
        repo_commit,
        counterexample_span,
        note,
    };
    let out = apply_community_endorsement_file(&ledger_path, &req).map_err(|e| e.to_string())?;
    Ok(out.to_json())
}
