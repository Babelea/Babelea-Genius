<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea-Genius" width="128" height="128" />
</p>

<h1 align="center">Babelea-Genius</h1>

<p align="center">
  <strong>Deterministic Token-Space Academic &amp; Formal-Verification Knowledge Engine</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/Babelea/Babelea-Genius/actions/workflows/ci.yml"><img src="https://github.com/Babelea/Babelea-Genius/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Rust-1.85%2B-orange.svg" alt="Rust 1.85+" />
  <img src="https://img.shields.io/badge/Default%20Deps-0%20External%20Crates-success.svg" alt="0 External Crates" />
</p>

<p align="center"><strong>English</strong> | <a href="README.ja.md">日本語</a> · <a href="docs/GENIUS.md">Genius Spec &amp; Operator Handbook</a> · <a href="docs/SPEC.md">Core Babelea Σ Spec</a></p>

---

**Babelea-Genius** (`v0.4.0`) is a deterministic token-space academic and formal-verification knowledge engine built on the zero-dependency **Babelea v0.4.0 (Σ)** core (`0` external crates in the default build, `0` neural embedding weights, `0` LLM calls inside the engine).

Unlike vector RAG pipelines that flatten mathematical structure, blur hypothesis boundaries, and treat unverified preprints identically to kernel-checked theorems, Babelea-Genius preserves **formal theorem/premise DAGs**, **Lean 4 kernel taint and `#print axioms` receipts**, **per-paper redistribution licenses**, and **Sybil-resistant 3-Tier verification trust** across:

- **arXiv / LaTeX / `ar5iv` HTML**: Linear-time $O(N)$ scientific HTML TeX restoration, multi-file LaTeX `\input` / `\Cref` premise graphs (`ResearchDocIR`), and fail-closed per-paper redistribution gating (`PermissiveRedistributable` vs `RestrictedNonExclusive`).
- **Lean 4 / Mathlib4 (`Apache-2.0`)**: Comment- and string-interpolation-aware lexical analysis, transitive `sorry` / `axiom` / `native_decide` taint propagation, `import` DAG indexing, and isolated `lean` kernel `#print axioms` receipt auditing (`KernelAxiomAuditor`).
- **OpenReview (`CC0-1.0` / `CC-BY-4.0`)**: Dual API v2/v1 forum ingestion enforcing `readers: ["everyone"]` public-only filtering, review-to-rebuttal thread reconstruction, and Tier-2 peer-review trust baselines.
- **3-Tier Verification-Backed Community Trust**: Hardware SHA-NI accelerated SHA-256 hash-chained `TrustLedger` strictly separating **Tier 1 (`DeterministicProof`)**, **Tier 2 (`BackedTrust` with $\sqrt{n}$ organization-domain damping)**, and **Tier 3 (`CommunityHype`, isolated from `proof_eligible`)**.

## Architecture Overview (Phases G1–G5)

| Phase | Module(s) | Core Capabilities |
|---|---|---|
| **G1: Academic & Formal IR** | `src/ingest/html_clean.rs`<br>`src/research/` | $O(N)$ `ar5iv` / LaTeXML / KaTeX / MathJax `$LaTeX$` restoration + `IngestGate` screening; multi-file LaTeX `ResearchDocIR` (`\input`, `\Cref` `DependencyKind::Requires` DAG, 11 `OccurrenceRole`s, 7 uncertainty/taint bitflags); Lean 4 `sorry`/`axiom`/`native_decide` transitive taint propagation; multi-shard `.bres` + `.bsrc` + `.bpack` storage (`MultiShardResearchStore`, `ShardConfig`, `BmanifestV3`). |
| **G2: Math Query, Budget Packer & Σ Bridge** | `src/genius_query/` | `MathRelIndex` (LaTeX↔Unicode Greek/blackboard/script normalization & flipped inequality canonicalization `x < y` ↔ `y > x`); 24-band MinHash LSH `ColdStartIndex` paraphrase suppression; `context_sha256` transitive premise-closure digest; 4-mode `.bvocab` / `O200kTokenizer` strict token-budget packer (`explore`, `proof`, `counterexample`, `ml`); cross-paper variable-alias MUC + `vacuous` premise detection + diamond-DAG verification frontier wired directly to Babelea Σ `unsat_engine` & `muc_trace`. |
| **G3: 3-Tier `TrustLedger`** | `src/trust/` | Hardware SHA-NI accelerated (`Hasher256`) canonical JSONL SHA-256 hash-chained `TrustLedger` (`verify_chain()`, automatic `stale_context` invalidation when `context_sha256` drifts) and Sybil-resistant `TrustSummary`: **Tier 1 `DeterministicProof`** (`FormalPass`, `Reproduced`, minus `Refuted`), **Tier 2 `BackedTrust`** (OpenReview baseline + artifact/span-backed votes with per-principal dedup & $\sqrt{n}$ `org_domain` damping), **Tier 3 `CommunityHype`** ($\ln(1+n)$ isolated from `proof_eligible`), plus transitive dependency demotion. |
| **G4: License-Compliant Corpora** | `src/corpus/` | OpenReview API v2/v1 connector (`readers: ["everyone"]` enforced, `CC0-1.0` metadata + `CC-BY-4.0` attribution); arXiv OAI-PMH & Atom per-paper license gate (`HostedPublicShard` structurally strips full-text prose on non-CC papers while retaining `CC0-1.0` metadata + theorem/section anchors + symbol signatures); Mathlib4 `import` DAG indexer + `lean` kernel `#print axioms` auditor (`KernelAxiomAuditor`). |
| **G5: Hosted Gateway & Auth** | `src/hosted/` | Pure-Rust bounded-threadpool HTTP/1.1 & Streamable MCP `HostedGateway` (`GET /healthz`, `POST /mcp`, `POST /v1/votes`, `DELETE /v1/votes`, `POST /v1/admin/receipts`, `GET /v1/papers/<id>/trust`, `GET /v1/claims/<occ_id>/badge`, `GET /v1/audit`); RFC 2104 HMAC-SHA256 `SignedActorToken` (`GitHub` / `Orcid` / `OpenReview`, constant-time `ct_eq_32`, anti-spoofing `403`); token-bucket rate limiting (`429` + `Retry-After`); SHA-256 hash-chained `AuditLog`. |

## Installation

Requires **Rust 1.85+** (Edition 2021). The crate name remains `babelea` for 100% drop-in compatibility with existing binaries, Rust imports, C ABI (`libbabelea`), and Hermes / Claude Code MCP setups.

```bash
# Zero-external-dependency default build (CLI + stdio/HTTP MCP server)
cargo install --git https://github.com/Babelea/Babelea-Genius --no-default-features

# Add as a Rust library dependency
cargo add babelea --git https://github.com/Babelea/Babelea-Genius --no-default-features
```

*(Optional: enable `--features tiktoken` if `tiktoken-rs` BPE compatibility wrappers are needed alongside the built-in zero-dep `O200kTokenizer` and `.bvocab` tokenizers.)*

## Unified CLI Subcommands

Babelea-Genius extends the `babelea` binary with 10 unified academic, formal-audit, trust-ledger, and hosted-gateway subcommands:

| Subcommand | Purpose |
|---|---|
| `babelea genius-build` | Extract LaTeX / `ar5iv` HTML / Markdown / Lean 4 sources into multi-shard `.bpack` + `.bsrc` + `.bres` (`MultiShardResearchStore`) with license gating (`HostedPublicShard` / `LocalPersonalBuild`). |
| `babelea genius-query` | Execute 4-mode (`explore`, `proof`, `counterexample`, `ml`) math-aware retrieval (`MathRelIndex` + `ColdStartIndex`) and strict token-budget premise-closure packing (`used_tokens <= budget_tokens`). |
| `babelea genius-compose` | Check cross-paper premise satisfiability across variable aliases (`ScopedVar`) and scope bindings via Babelea Σ `unsat_engine`, returning 1-minimal MUC occurrence IDs on contradiction. |
| `babelea genius-frontier` | Compute the non-double-counting diamond-DAG verification frontier (`restored` and `newly_ready` claim counts per candidate prerequisite). |
| `babelea genius-audit-lean` | Index a Lean 4 / Mathlib4 repository (`import` DAG + `MathlibShardManifest`) and run isolated `lean` kernel `#print axioms` audits (`KernelAxiomAuditor`), rejecting `sorryAx` and unapproved custom axioms. |
| `babelea genius-serve-hosted` | Run the multi-threaded HTTP/1.1 & Streamable MCP `HostedGateway` over read-only multi-shard `OverlayEngine` packs with `SignedActorToken` auth, rate limiting, and `AuditLog`. |
| `babelea genius-trust-verify` | Verify $O(N)$ canonical JSONL integrity, epoch monotonicity, and SHA-256 hash-chain links of a `<ledger.jsonl>` file (`verify_chain()`). |
| `babelea genius-trust-inspect` | Evaluate a claim's 3-Tier Sybil-resistant `TrustSummary`, `stale_context` premise-closure drift, minimum tier gate (`--min-tier 1\|2\|3`), and transitive dependency demotion. |
| `babelea genius-endorse` | Append a community Tier-2 (`endorse` / `dispute` with non-zero `artifact_sha256` or `counterexample_span`) or Tier-3 (`upvote`) record to `<ledger.jsonl>`. |
| `babelea genius-verify-receipt` | Host-only trusted verifier command appending Tier-1 deterministic receipts (`formal_pass`, `reproduced`, `refuted`, `check_failed`) with non-zero `plan_sha256` and `artifact_sha256`. |

### Quickstart Workflow

```bash
# 1. Build a multi-shard research store (.bpack + .bsrc + .bres)
babelea genius-build ./corpus/papers ./store/research.bpack --mode hosted-public

# 2. Query in strict Proof mode (excludes sorry/axiom taint, OCR ambiguity, and unresolved refs)
babelea genius-query ./store/research.bpack "\rho_2 \le 1 - \varepsilon" \
  --mode proof --budget 512 --json

# 3. Record a host Tier-1 formal verification receipt & inspect 3-Tier trust
babelea genius-verify-receipt ./store/research.trust.jsonl \
  --occ 12849018293847102 --scope theorem \
  --context-sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 \
  --outcome formal_pass \
  --plan-sha256 4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a \
  --artifact-sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854 \
  --json

babelea genius-trust-inspect ./store/research.trust.jsonl \
  --occ 12849018293847102 --min-tier 1 --json
```

## MCP Tools (`babelea serve` & Hosted `POST /mcp`)

When running `babelea serve <pack.bpack>` (stdio JSON-RPC 2.0) or `babelea genius-serve-hosted` (Streamable HTTP `POST /mcp`), Babelea-Genius exposes 5 domain tools alongside the core Babelea / Σ MCP suite (all 64-bit `occ_id` / `fact_id` values are V8-safe; Tier-1 receipt forgery over MCP is fail-closed blocked):

- **`babelea_genius_query`**: 4-mode (`explore`, `proof`, `counterexample`, `ml`) math-canonicalized retrieval and exact token-budget premise-closure packing.
- **`babelea_genius_frontier`**: Diamond-DAG verification frontier ranking high-leverage unverified prerequisites by `restored` and `newly_ready` downstream claims.
- **`babelea_genius_compose`**: Cross-paper premise composition, scoped variable aliasing, `vacuous` premise detection, and 1-minimal MUC contradiction extraction.
- **`babelea_genius_trust_inspect`**: Verify the bound `<stem>.trust.jsonl` hash chain and compute the 3-Tier Sybil-resistant `TrustSummary`.
- **`babelea_genius_endorse`**: Record path-confined Tier-2 (`endorse` / `dispute`) or Tier-3 (`upvote`) community trust events (strictly rejecting Tier-1 `HostVerifier` impersonation or `formal_pass` forgery).

```json
{
  "mcpServers": {
    "babelea-genius": {
      "command": "babelea",
      "args": [
        "serve",
        "~/.babelea/research.bpack",
        "--wal",
        "~/.babelea/research.bwal",
        "--auto-compact",
        "2048"
      ]
    }
  }
}
```

## Verified `--release` Benchmarks & Guarantees

| Metric / Suite | Verified Figure | Notes |
|---|---:|---|
| **Default External Crates** | **`0`** | Pure Rust 1.85 `std` (`--no-default-features`); hardware SHA-NI `Hasher256` |
| **7D Babelea Σ Composite Score** | **`100.00%`** | Deterministic 7-dimension epistemic diff/merge, MUC, Bproof & budget suite |
| **`Bproof` Offline Verification (`p50`)** | **`4.78 µs`** | Zero-I/O Merkle page & span authenticity verification (`verify_bproof_offline`) |
| **5k-Fact Token-Space Query (`p50`)** | **`109 µs`** | Block-Max WAND + submodular token-budget packing |
| **LoCoMo** (`1,978` questions, 500-tok budget) | **`88.1%` / `91.6%` / `96.4%`** | `TURN` / `MEAN` / `SESSION` (`o200k_base`, `0` neural weights) |
| **LongMemEval-S** (`479` questions, 500-tok budget) | **`96.9%` / `97.9%` / `98.2%`** | `TURN` / `MEAN` / `SESSION` (`o200k_base`, `0` neural weights) |

## Documentation

- [**Babelea-Genius Specification & Operator Handbook (EN)**](docs/GENIUS.md) — `.bres` binary wire format, 3-Tier `TrustLedger` JSONL schema & Sybil/taint rules, corpus licensing matrix, Hosted HTTP API & `SignedActorToken` contract, and end-to-end CLI/MCP workflows.
- [**Babelea-Genius 技術仕様書・運用ハンドブック (JA)**](docs/GENIUS.ja.md) — 日本語版詳細技術仕様および運用ガイド。
- [**Core Babelea Architecture & Specification**](docs/SPEC.md) — `.bpack` v2, `.bmem` v3, 3-tier LSM `OverlayEngine`, and Babelea Σ internals.
- [**Integrations**](integrations/README.md) — Hermes Agent, Claude Code, and MCP setup.
- [**Changelog**](CHANGELOG.md) · [**Contributing**](CONTRIBUTING.md) · [**Security**](SECURITY.md)

## License

[MIT](LICENSE)
