# Babelea-Genius v0.4.0 — Technical Specification & Operator Handbook

**English** | [日本語 (`docs/GENIUS.ja.md`)](GENIUS.ja.md) · [Core Babelea Σ Spec (`docs/SPEC.md`)](SPEC.md)

**Babelea-Genius** (`v0.4.0`) extends the zero-dependency **Babelea Σ** engine (`0` default external crates, Rust 1.85+) into a deterministic academic and formal-verification knowledge platform for **arXiv / LaTeX / `ar5iv` HTML**, **Lean 4 / Mathlib4**, **OpenReview**, and **3-Tier Verification-Backed Community Trust**.

---

## 1. End-to-End Architecture (Phases G1–G5)

1. **Phase G1 — Structural Academic & Formal Proof IR (`src/ingest/html_clean.rs`, `src/research/`)**:
   - **Linear-Time Scientific HTML Normalization (`html_clean.rs`)**: Single-pass $O(|\text{HTML}|)$ state machine (`MAX_RESEARCH_HTML_BYTES = 32 MiB`, `MAX_ENTITY_LOOKAHEAD = 12`) stripping navigation chrome and duplicate visual/assistive math DOM trees (`katex-html`, `MJX_Assistive_MathML`, `mjx-assistive-mml`, `MathJax_Preview`, `aria-hidden="true"`, `ltx_role_QED`) while restoring single canonical `$LaTeX$` / `$$LaTeX$$` spans from `ar5iv`/LaTeXML (`<math alttext="...">`) and KaTeX/MathJax (`<annotation encoding="application/x-tex">`), preserving `#fragment` theorem anchors (`HtmlTheoremAnchor`), and screening untrusted inputs through `IngestGate`.
   - **`ResearchDocIR` (`research/ir.rs`)**: Multi-file LaTeX (`\begin{document}`, single-line `\input{...}` / `\include{...}` up to `MAX_IMPORT_DEPTH = 16` with fail-closed rejection of `..`, absolute paths, `~`, Windows drive prefixes, NUL bytes, and cycles), safe non-recursive zero-argument preamble symbol macro expansion (`MAX_PREAMBLE_BYTES = 32 KiB`, zero arbitrary TeX execution), cross-file `\label` -> `By \Cref{...}` / `% babelea:requires` premise edges (`DependencyKind::Requires`) vs informational `\ref` (`DependencyKind::RefersTo`), and deterministic 64-bit `occ_id` assignment.
   - **Lean 4 Lexical & Taint Analyzer (`research/lean.rs`, `LEAN_EXTRACTOR_ID = "research-lean/1"`)**: Tracks `namespace` (including dotted `namespace A.B`), `section`, `mutual`, and `end`; ignores `--` comments, nested `/- ... -/` block comments, char literals (`'a'` vs derivative `(f + g)'`), French quotes (`«...»`), `"..."` strings, and `r#"..."#` raw strings while descending into `{expr}` interpolations inside `s!"..."` / `m!"..."` / `f!"..."` (`MAX_INTERP_DEPTH = 64`). Propagates `UNPROVED_HOLE` (`sorry`, `admit`, `sorryAx`) and `UNTRUSTED_AXIOM` (`axiom`, `constant`, `opaque`, `extern`, `implemented_by`, `native_decide`) transitively across `Requires` edges.
2. **Phase G2 — Math Relation Index, Premise Closure, 4-Mode Packer & Σ Bridge (`src/genius_query/`)**:
   - **`MathRelIndex` (`math_rel.rs`)**: Bidirectional LaTeX ↔ Unicode symbol, Greek, blackboard (`\mathbb{R}` ↔ `ℝ`), subscript/superscript (`\rho_{2}` ↔ `\rho_2` ↔ `ρ₂`, `x^{-1}` ↔ `x⁻¹`), and reversed/chained inequality canonicalization (`x < y` ↔ `y > x`, `a \le b` ↔ `b \ge a`, `A \supset B` ↔ `B \subset A`) over `MathRelOp` (`Lt`, `Le`, `Eq`, `Ne`, `In`, `NotIn`, `Subset`, `SubsetEq`, `Approx`, `Equiv`).
   - **`ColdStartIndex` (`cold_start.rs`)**: 24-band MinHash LSH sketch (`MINHASH_BANDS = 24`, `BUCKET_LIMIT = 64`) down-weighting repetitive paraphrase citations of famous theorems in `Explore` mode while strictly protecting distinct `CopyKey` combinations (`role`, `premise_conditions`, `scope_bindings`, polarity, constants, and units).
   - **Premise Closure Digest (`context.rs`)**: `compute_context_sha256` computes a deterministic topological SHA-256 digest over mandatory `Requires` / `CaseOf` / `Defines` prerequisites—invariant to unrelated papers, yet sensitive to 1-bit changes in any transitive prerequisite's text, scope, tombstone state, or taint flags.
   - **4-Mode Strict Token-Budget Packer (`packer.rs`)**: Operates directly in `Tokenizer` (`.bvocab` / `O200kTokenizer`) space (`used_tokens <= budget_tokens` verified via exact `encode_text` token count; partial premise closures roll back atomically):
     - `explore`: Broad discovery with `ColdStartIndex` paraphrase damping.
     - `proof`: Strictly excludes tombstoned claims, any `ALL_PROOF_DISQUALIFYING_FLAGS`, vacuous premises, or unverified/refuted prerequisites.
     - `counterexample`: Prioritizes refuted, challenged, and negative-evidence claims.
     - `ml`: Prioritizes scoped experimental reproducibility claims (e.g., `run.dtype=fp32`).
   - **Babelea Σ Solver Bridge (`sigma_bridge.rs`)**: Zero duplicate solver—lowers 12-decimal fixed-point order constraints, cross-paper explicit variable aliases (`ScopedVar { binder_occ, symbol }` in `PremiseCheckRequest`), and categorical scope bindings directly into Babelea Σ `TypedConstraintAtom` / `DifferenceConstraint` (`check_neighborhood_satisfiability` + `extract_minimal_unsat_core`) for 1-minimal MUC extraction, `vacuous` premise detection, and non-double-counting diamond-DAG `FrontierReport` (`restored` & `newly_ready`).
3. **Phase G3 — Hash-Chained `TrustLedger` & 3-Tier Sybil-Resistant Scoring (`src/trust/`)**: Append-only canonical JSONL SHA-256 hash chain, `stale_context` invalidation, 3-Tier trust vector, and cycle-safe BFS transitive dependency demotion.
4. **Phase G4 — License-Compliant Corpus Connectors (`src/corpus/`)**: OpenReview API v2/v1 (`CC0-1.0` / `CC-BY-4.0`), arXiv OAI-PMH/Atom per-paper license gate, and Mathlib4 `Apache-2.0` `import` DAG + `KernelAxiomAuditor`.
5. **Phase G5 — Hosted HTTP/1.1 & Streamable MCP Platform (`src/hosted/`)**: Bounded-threadpool `HostedGateway`, RFC 2104 HMAC-SHA256 `SignedActorToken`, `VoteStore`, `TokenBucketRateLimiter`, `AuditLog`, and Shields.io claim badges.

---

## 2. `.bres` v1 Binary Wire Format & Multi-Shard Storage

Every research shard consists of a tightly coupled triad written atomically (`temp -> sync_all -> rename`) and cross-verified fail-closed on open:

- `<shard>.bsrc`: Extracted UTF-8 document corpus (`\n\n`-separated sorted `ResearchDocIR::extracted` payloads).
- `<shard>.bpack`: Zero-copy `mmap` `.bpack` v2 token/posting index where every occurrence's `FactId == occ_id` (1-to-1 dense ID alignment).
- `<shard>.bres`: Structural occurrence, uncertainty/taint, scope-path, and dependency-edge sidecar committed via SHA-256 (`Hasher256`).

### 2.1 `.bres` v1 Byte Layout (Little-Endian)

All variable-length counts and string lengths use `u32` little-endian (`put_len` / `put_str`: `u32` byte length followed by UTF-8 bytes).

| Section / Field | Width / Type | Description |
|---|---|---|
| `magic` | `[u8; 8]` | Fixed magic `BRES\x01\x00\x00\x00` (`BRES_MAGIC`). |
| `expected_bpack_sha256` | `[u8; 32]` | Exact SHA-256 digest of the paired `<shard>.bpack` file bytes. |
| `expected_bsrc_sha256` | `[u8; 32]` | Exact SHA-256 digest of the paired `<shard>.bsrc` UTF-8 bytes. |
| `num_docs` | `u32` (LE) | Number of strictly ascending `doc_id`-sorted `ResearchDocIR` records. |
| `docs[0..num_docs]` | Variable | Sequence of `DocRecord` entries (see below). |
| `trailer_sha256` | `[u8; 32]` | SHA-256 checksum over all preceding bytes `0..(len - 32)`. |

Each **`DocRecord`** encodes:

1. `doc_id`: `len: u32` + UTF-8 bytes (strictly sorted ascending, non-empty).
2. `source_sha256`: `[u8; 32]` raw upstream file digest.
3. `extracted_sha256`: `[u8; 32]` SHA-256 of `extracted` (verified against `.bsrc` slice `[doc_base .. doc_base + doc_len]`).
4. `extractor_id`: `len: u32` + UTF-8 bytes (e.g., `"research-latex/1"`, `"research-lean/1"`).
5. `structure_version`: `u32` (`STRUCTURE_VERSION = 1`).
6. `doc_len`: `u32` byte length of `extracted` inside `<shard>.bsrc`.
7. `num_occs`: `u32` followed by `num_occs` **`OccurrenceRecord`** entries:
   - `occ_id`: `u64` (deterministic lower-64-bit LE digest of domain-separated `doc_id`, role, span/text).
   - `byte_span.0`: `u32`, `byte_span.1`: `u32` (half-open UTF-8 byte offsets within `extracted`, `s0 < s1`).
   - `role`: `u8` (`0=Theorem`, `1=Lemma`, `2=Proposition`, `3=Corollary`, `4=Assumption`, `5=Definition`, `6=Proof`, `7=Prose`, `8=CaseClause`, `9=TableCell`, `10=ExperimentResult`).
   - `uncertainty_flags`: `u16` bitmask (see §2.2).
   - `scope_depth`: `u32` (`<= 256`) followed by `scope_depth` length-prefixed UTF-8 `scope_path` segments.
8. `num_edges`: `u32` followed by `num_edges` **`EdgeRecord`** entries:
   - `from_occ`: `u64`
   - `to_occ`: `u64`
   - `kind`: `u8` (`0=Requires`, `1=Defines`, `2=CaseOf`, `3=ExceptionTo`, `4=ProofLocal`, `5=RefersTo`, `6=TableCondition`).

### 2.2 Uncertainty & Formal Proof Taint Bitmask (`u16`)

| Bit | Constant | Meaning |
|---:|---|---|
| `1 << 0` (`0x0001`) | `OCR_AMBIGUOUS` | `\u{FFFD}` replacement char or broken OCR math observed. |
| `1 << 1` (`0x0002`) | `UNRESOLVED_REF` | Unresolved `\ref` / `\Cref` / `% babelea:requires` / HTML anchor / Lean symbol. |
| `1 << 2` (`0x0004`) | `PROOF_LOCAL` | Proof-body step (`\begin{proof}` or Lean `example`), ineligible as external premise. |
| `1 << 3` (`0x0008`) | `TRUNCATED_SPAN` | Unclosed formal environment or truncated group span. |
| `1 << 4` (`0x0010`) | `MACRO_UNEXPANDED` | Parameterized or untrusted TeX macro left unexpanded in statement text. |
| `1 << 5` (`0x0020`) | `UNPROVED_HOLE` / `TAINT_SORRY` | Direct or transitive Lean 4 `sorry`, `admit`, or `sorryAx`. |
| `1 << 6` (`0x0040`) | `UNTRUSTED_AXIOM` / `TAINT_UNAUDITED_AXIOM` | Direct or transitive Lean 4 `axiom`, `constant`, `opaque`, `extern`, `implemented_by`, or `native_decide`. |

### 2.3 Multi-Shard Partitioning (`ShardConfig` & `MultiShardResearchStore`)

`ShardConfig::default()` partitions large corpora cleanly across multiple shards (`max_docs_per_shard = 4,096`, `max_extracted_bytes_per_shard = 64 MiB`, `max_occurrences_per_shard = 250,000`). When shard count `K > 1`, `MultiShardResearchStore` emits a `BmanifestV3` `<anchor>.bmanifest` file so `OverlayEngine` mounts the entire shard set natively, verifies cross-shard `edge.to_occ` targets globally, and reflects live `.btomb` / `OverlayEngine` tombstones in `is_dead`, `proof_eligible`, and `search_multi_shard_block_max_wand`.

---

## 3. 3-Tier `TrustLedger` Schema & Sybil / Taint Rules

`TrustLedger` (`src/trust/ledger.rs`) is an append-only, canonical sorted-key JSONL ledger (`TRUST_LEDGER_VERSION = 1`). Every line `k` (`epoch = 1..=N`) is domain-separated by `BABELEA-GENIUS-TRUST-LEDGER-V1\0` and chained via hardware SHA-NI accelerated `Hasher256`:

- Genesis (`epoch == 1`): `previous_sha256 = "0000...0000"` (`GENESIS_PREV_SHA256`).
- Subsequent (`epoch == k`): `previous_sha256 = records[k - 2].record_sha256`.
- `verify_chain()` runs in $O(N)$ and fails closed on any 1-byte edit, non-canonical JSON formatting/whitespace, epoch gap/reordering, broken `previous_sha256`, zeroed `plan_sha256` / `artifact_sha256`, or unbacked `BackedDispute`.

### 3.1 Canonical `TrustRecord` JSONL Schema

```json
{
  "actor": {
    "org_domain": "kyoto-u.ac.jp",
    "principal_id": "0000-0002-1825-0097",
    "provider": "orcid",
    "role": "researcher"
  },
  "epoch": 1,
  "kind": {
    "artifact_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854",
    "note": "Reproduced Table 2 under fp32 seed=42",
    "repo_commit": "bdfac2e",
    "type": "backed_endorsement"
  },
  "previous_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "record_sha256": "<64-hex-lower-sha256>",
  "recorded_at": 1797494400,
  "target": {
    "context_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "occ_ids": [12849018293847102],
    "scope": "claim",
    "type": "claim_occurrences"
  },
  "version": 1
}
```

Supported `TrustEventKind` variants:
1. `DeterministicReceipt` (`formal_pass`, `reproduced`, `refuted`, `check_failed`): requires non-zero `plan_sha256` and non-zero `artifact_sha256`.
2. `PeerReviewBaseline`: OpenReview `venue`, `rating`, `confidence`, `decision`, and `review_url`.
3. `BackedEndorsement`: requires non-zero `artifact_sha256` (plus optional `repo_commit`, `note`).
4. `BackedDispute`: requires non-zero `artifact_sha256` and/or valid `counterexample_span` (`start < end`).
5. `LightweightUpvote`: idempotent Tier-3 community signal.

### 3.2 3-Tier Sybil-Resistant Scoring & Demotion Invariants (`src/trust/scoring.rs`)

| Tier | Enum Variant | Formula & Anti-Sybil Rules | Affects `proof_eligible`? |
|---|---|---|---|
| **Tier 1** | `DeterministicProof` | Deduplicated per `(principal, plan_sha256)`: `TIER1_FORMAL_PASS_WEIGHT (+2.0)` + `TIER1_REPRODUCED_WEIGHT (+1.0)` − `TIER1_REFUTED_PENALTY (3.0)`. Host-only (`genius-verify-receipt` / admin scope); strictly blocked over public MCP. | **Yes** (`FormalPass` / `Reproduced` enables; `Refuted` revokes). |
| **Tier 2** | `BackedTrust` | OpenReview `PeerReviewBaseline` + `BackedEndorsement` / `BackedDispute`. Latest action per `<provider>:<principal_id>` wins. Grouped by `org_domain` and sublinearly damped by $\sqrt{\text{count}}$ per domain (principals omitting `org_domain` share `"__unaffiliated__"` so omission cannot bypass damping). | **Yes** (unresolved `BackedDispute` marks `disputed_or_refuted = true` and revokes `proof_eligible`). |
| **Tier 3** | `CommunityHype` | Idempotent per-principal `LightweightUpvote` scaled logarithmically as $\ln(1 + \text{count})$ for trend sorting. | **Never** (even $100{,}000+$ Sybil upvotes alter `tier1_score`, `tier2_score`, and `proof_eligible` by `0` bits). |

Additional soundness rules:
- **Premise-Closure Drift (`stale_context`)**: When a claim's current `context_sha256` diverges from the `context_sha256` bound in prior receipts (e.g., an upstream assumption changed), `stale_context` flips to `true` and `proof_eligible` is revoked until re-verified.
- **Transitive Dependency Demotion**: Cycle-safe BFS over `PremiseDependencies` propagates any upstream `Refuted` receipt or unresolved Tier-2 `BackedDispute` to all downstream corollaries/theorems (`disputed_or_refuted = true`, `proof_eligible = false`) while leaving independent sibling theorems untouched.

---

## 4. Corpus Licensing Matrix & Redistribution Gate (`src/corpus/`)

Every ingested corpus item carries a mandatory `LicenseProvenance` (`SpdxLicenseKind`, `license_uri`, `attribution_url`, `attribution_credit`, `hosted_fulltext_permitted`).

| Source Corpus | Upstream License / Condition | `SpdxLicenseKind` | `HostedPublicShard` Behavior | `LocalPersonalBuild` Behavior |
|---|---|---|---|---|
| **OpenReview Submissions** | `readers` includes `"everyone"`, no `nonreaders`/`ddate` | `CC0-1.0` | Retained with canonical `https://openreview.net/forum?id=<forum>` pointer | Full retention |
| **OpenReview Reviews / Rebuttals / Meta-Reviews / Decisions** | `readers` includes `"everyone"` (AC/PC confidential notes & reply subtrees dropped) | `CC-BY-4.0` | Full discussion tree retained with `noteId` URL & reviewer signature attribution | Full retention |
| **arXiv Permissive Papers** | `CC BY`, `CC BY-SA`, `CC0`, Public Domain (`PermissiveRedistributable`) | `CC-BY-4.0` / `CC-BY-SA-4.0` / `CC0-1.0` | Full LaTeX / `ar5iv` prose, theorem statements, and proofs retained | Full retention |
| **arXiv Non-Exclusive / NC / ND / Unknown** | `arxiv.org/licenses/nonexclusive-distrib/1.0`, `CC BY-NC*`, `CC BY-ND*`, or missing `<license>` (`RestrictedNonExclusive`) | `arXiv-NonExclusive-1.0` / `CcRestricted` / `UnknownRestricted` | **Full-text prose, theorem bodies, and proofs structurally stripped**; emits ONLY `CC0-1.0` bibliographic metadata, structural anchor IDs (`Theorem 1`, `Section 2`), symbol `(name, arity)` signatures, and `https://arxiv.org/abs/<id>` | Full-text indexing permitted only on explicit local user opt-in |
| **Lean 4 / Mathlib4** | Standard Mathlib4 / Lake repositories | `Apache-2.0` | Full formal declarations, `import` DAG, `MathlibShardManifest`, and `#print axioms` receipts retained | Full retention |

### Lean 4 Trusted `KernelAxiomAuditor` (`src/corpus/mathlib.rs`)

`KernelAxiomAuditor` validates module and declaration identifiers against injection, writes an isolated temporary harness (`import <Module>\n#print axioms <DeclName>\n`), runs the `lean` kernel subprocess under `DEFAULT_LEAN_AUDIT_TIMEOUT = 30s` and `DEFAULT_LEAN_MAX_OUTPUT_BYTES = 256 KiB`, and issues `FormalKernelOutcome::FormalPass` **if and only if**:
1. Process exits with code `0` and zero kernel/compiler error diagnostics.
2. Target declaration's `#print axioms` stanza is explicitly observed.
3. Every printed axiom is in `STANDARD_LEAN4_AXIOMS` (`Classical.choice`, `Quot.sound`, `propext`) or an explicit non-`sorryAx` allowlist (`sorryAx` is unconditionally rejected).

---

## 5. Hosted HTTP API & `SignedActorToken` Authentication (`src/hosted/`)

`HostedGateway` (`GatewayConfig::default()`: `8` worker threads, `max_queue_depth = 256` [`503` + `Retry-After: 1` when saturated], `max_header_bytes = 16 KiB` [`431`], `max_body_bytes = 1 MiB` [`413`], `5s` socket read/write timeouts, `TokenBucketRateLimiter` `capacity = 60`, `refill_per_sec = 10.0` [`429` + `Retry-After`]) serves read-only multi-shard `OverlayEngine` readers and tamper-evident trust mutations.

### 5.1 `SignedActorToken` Wire Format (`Authorization: Bearer <token>`)

```text
bg1.<base64url_nopad(canonical_claims_json)>.<64_lower_hex_hmac_sha256>
```

- **Signing Input**: ASCII bytes of `"bg1." || payload_b64url`, authenticated via pure-Rust RFC 2104 `hmac_sha256(auth_secret, signing_input)` and verified in constant time via `ct_eq_32` (`std::hint::black_box`).
- **`ActorClaims` JSON Payload**:
  ```json
  {
    "display_handle": "alice-math",
    "expires_at_unix": 1797580800,
    "is_admin": false,
    "issued_at_unix": 1797494400,
    "principal_id": "0000-0002-1825-0097",
    "provider": "orcid",
    "verified_org": "kyoto-u.ac.jp"
  }
  ```
- **Supported `AuthProvider`s**: `"github"`, `"orcid"`, `"openreview"`.
- **Clock Skew & Expiry**: Rejects tokens with `issued_at_unix > now_unix + 60` (`401 token_not_yet_valid`) or `now_unix >= expires_at_unix` (`401 token_expired`).
- **Anti-Spoofing Enforcement**: Any query parameter (`?actor=...`, `?--actor=...`), header (`X-Actor`), or JSON body field (`actor`, `provider`, `principal_id`) that disagrees with the signed `Bearer` token is rejected with `403 Forbidden` (`spoofed_actor_forbidden`).

### 5.2 Hosted HTTP Endpoints

| Method & Path | Auth | Description |
|---|---|---|
| `GET /healthz` | Public | Returns atomic `SnapshotGeneration` (`status`, `service`, `epoch`, `shard_count`, `shard_sha256`, `ledger_head_sha256`). |
| `POST /mcp` | Public (Read-Only) | Streamable HTTP / JSON-RPC 2.0 MCP endpoint (batch up to 32, SSE `Accept: text/event-stream` supported) with zero-I/O `BproofCertificate` issuance. Blocks all destructive/write RPCs (`upsert`, `tombstone`, `compact`, `web_search`, `out_proof_path`) with `403` / `-32003`. |
| `POST /v1/votes` | `Bearer` (`SignedActorToken`) | Idempotent upsert per `(provider, principal_id, target)` of `BackedEndorsement` (requires non-zero `artifact_sha256` + `repo_or_log_ref`), `BackedDispute` (requires `counterexample_note` + optional `counterexample_span` / `artifact_sha256`), or `Upvote`. Appends to `AuditLog`. |
| `DELETE /v1/votes` | `Bearer` (`SignedActorToken`) | Revokes the caller's vote on `{ "paper_id": "...", "occ_id": "..." }` (body or query params) and records `vote.revoke` in `AuditLog`. |
| `POST /v1/admin/receipts` | `Bearer` (`is_admin: true`) | Appends Tier-1 `formal_proof` (`verifier`, `axiom_clean`, `artifact_sha256`), `reproduction` (`runner_ref`, `artifact_sha256`), or `peer_review` (`venue`, `decision`, `mean_rating`, `review_count`) receipts (`403 insufficient_scope` if `!is_admin`). |
| `GET /v1/papers/<id>/trust` | Public | Single-request paper trust aggregation: OpenReview baseline, clean vs tainted Tier-1 counts, Tier-2 endorsements/disputes, Tier-3 upvotes, `claim_dispute_warnings`, and `SnapshotGeneration`. |
| `GET /v1/claims/<occ_id>/badge` | Public | Shields.io Endpoint JSON (`schemaVersion: 1`, `label: "Babelea-Genius"`, `message`: `"disputed"` \| `"formal verified"` \| `"reproduced (N)"` \| `"unverified"`, plus deterministic `color`). |
| `GET /v1/audit` | Public | Runs `verify_audit_chain()` from genesis over the `BABELEA-GENIUS-AUDIT-V1` SHA-256 chain and returns `verified_entries`, `latest_epoch`, `head_sha256`, and entries. |

---

## 6. End-to-End Operator Workflows (CLI & MCP)

### 6.1 Local Corpus Build, Cross-Paper MUC Check & Frontier Discovery

```bash
# 1. Ingest arXiv LaTeX/ar5iv + Lean 4 corpus into multi-shard .bpack/.bsrc/.bres
babelea genius-build ./corpora/arxiv_mathlib ./shards/genius.bpack \
  --mode hosted-public

# 2. Pack strict Proof-mode context under a hard 512-token budget
babelea genius-query ./shards/genius.bpack "spectral gap \lambda_2 > 0" \
  --mode proof --budget 512 --top-k 16 --json

# 3. Compose premises across two papers with explicit variable aliasing (PaperA x == PaperB \eta)
babelea genius-compose ./shards/genius.bpack \
  --roots 1049281726354,8827364519283 \
  --aliases '[[{"binder_occ":"1049281726354","symbol":"x"},{"binder_occ":"8827364519283","symbol":"\\eta"}]]' \
  --json

# 4. Rank unverified prerequisites on the diamond-DAG verification frontier
babelea genius-frontier ./shards/genius.bpack --limit 10 --json

# 5. Audit Lean 4 declarations with #print axioms and record Tier-1 receipts
babelea genius-audit-lean \
  --work-dir ./corpora/mathlib4 \
  --module Mathlib.Algebra.Group.Basic \
  --decl mul_inv_cancel \
  --ledger ./shards/genius.trust.jsonl --json
```

### 6.2 Trust Ledger Verification & Hosted Gateway Deployment

```bash
# Verify JSONL hash-chain integrity offline
babelea genius-trust-verify ./shards/genius.trust.jsonl --json

# Launch the multi-threaded HostedGateway on port 8080
BABELEA_GENIUS_AUTH_SECRET="$(openssl rand -hex 32)" \
  babelea genius-serve-hosted ./shards/genius.bpack \
  --bind 127.0.0.1:8080 \
  --workers 8 \
  --ledger ./shards/genius.trust.jsonl

# Submit an authenticated Tier-2 BackedEndorsement
curl -sS -X POST http://127.0.0.1:8080/v1/votes \
  -H "Authorization: Bearer ${RESEARCHER_BG1_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "paper_id": "2503.12345v2",
    "occ_id": "12849018293847102",
    "kind": "BackedEndorsement",
    "artifact_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854",
    "repo_or_log_ref": "https://github.com/example/repro-2503-12345/actions/runs/991",
    "note": "Bit-exact reproduction on Linux x86_64"
  }'

# Query paper trust summary & Shields.io claim badge
curl -sS http://127.0.0.1:8080/v1/papers/2503.12345v2/trust
curl -sS http://127.0.0.1:8080/v1/claims/12849018293847102/badge
```

### 6.3 Bound MCP Server Tools (`babelea serve` & `POST /mcp`)

| MCP Tool | Required Args | Optional Args | Security & Confinement |
|---|---|---|---|
| `babelea_genius_query` | `query` | `mode`, `budget_tokens`, `top_k`, `ledger_path`, `min_tier`, `scope` | Confined to bound `.bpack` dir (`resolve_bound_sidecar_path`); enforces `used_tokens <= budget_tokens`. |
| `babelea_genius_frontier` | *(none)* | `ledger_path`, `targets`, `limit` | O(V+E) diamond-DAG non-double-counting frontier over bound `.bres` + `.jsonl`. |
| `babelea_genius_compose` | `roots` | `aliases`, `scopes` | Lowers cross-paper variable aliases & scopes to Babelea Σ `unsat_engine` MUC. |
| `babelea_genius_trust_inspect` | `occ_id` | `scope`, `context_sha256`, `min_tier`, `paper_id`, `deps`, `ledger_path` | Full $O(N)$ SHA-256 chain audit + 3-Tier Sybil-resistant `TrustSummary`. |
| `babelea_genius_endorse` | `occ_id`, `context_sha256`, `actor`, `action` | `scope`, `artifact_sha256`, `repo_commit`, `counterexample_span`, `note`, `ledger_path` | Tier-2/3 only; strictly rejects `HostVerifier` / Tier-1 receipt forgery. |
