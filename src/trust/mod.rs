//! Phase G3 (`#10`, `#11`, `#12`, `#13`): Verification-Backed Community `TrustLedger`,
//! 3-Tier Sybil-Resistant Trust Scoring, and CLI / MCP Integration.
//!
//! Submodules:
//! - [`ledger`] (`#11`): Append-only canonical JSONL SHA-256 hash-chained [`TrustLedger`]
//!   reusing hardware SHA-NI accelerated [`crate::serve::bproof::Hasher256`], $O(N)$
//!   fail-closed `verify_chain()`, and `stale_context` premise-closure invalidation.
//! - [`scoring`] (`#12`): 3-Tier Sybil-Resistant [`TrustSummary`] separating
//!   Tier 1 (`DeterministicProof`), Tier 2 (`BackedTrust` with per-principal latest-action
//!   deduplication and `sqrt(count)` per-`org_domain` damping), and Tier 3 (`CommunityHype`
//!   logarithmic trend signal strictly isolated from `proof_eligible` and Tier 1/2 scores),
//!   plus transitive dependency demotion across premise graphs.
//! - [`cli_mcp`] (`#13`): Shared execution kernels for CLI (`genius-trust-verify`,
//!   `genius-trust-inspect`, `genius-endorse`, `genius-verify-receipt`) and `babelea serve`
//!   MCP tools (`babelea_genius_trust_inspect`, `babelea_genius_endorse`) with strict
//!   MCP Tier-1 receipt forgery prevention and bound sidecar path confinement.

pub mod cli_mcp;
pub mod ledger;
pub mod scoring;

pub use cli_mcp::{
    apply_community_endorsement, apply_community_endorsement_file, apply_host_verify_receipt,
    apply_host_verify_receipt_file, genius_trust_tool_schemas, inspect_trust_ledger,
    inspect_trust_ledger_file, is_genius_trust_rpc_method, try_dispatch_genius_trust_tool,
    CommunityEndorseRequest, EndorseActionKind, HostVerifyReceiptRequest, TrustInspectOutput,
    TrustInspectRequest, TrustMutationOutput,
};
pub use ledger::{
    compute_premise_closure_sha256, ActorIdentity, ActorRole, ClaimVerificationState,
    DeterministicReceiptKind, OccId, TrustEventKind, TrustLedger, TrustLedgerError, TrustRecord,
    TrustTarget, DEFAULT_CLAIM_SCOPE, GENESIS_PREV_SHA256, TRUST_LEDGER_VERSION, ZERO_SHA256,
};
pub use scoring::{
    evaluate_batch_with_deps, evaluate_claim_with_deps, evaluate_trust_summary, GeniusTrustTier,
    PremiseDependencies, TrustSummary, TIER1_FORMAL_PASS_WEIGHT, TIER1_REFUTED_PENALTY,
    TIER1_REPRODUCED_WEIGHT,
};
