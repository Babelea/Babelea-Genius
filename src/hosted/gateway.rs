//! Issue #19: Multi-Threaded HTTP/1.1 & Streamable MCP Gateway (`src/hosted/gateway.rs`).
//!
//! Exposes a pure-Rust bounded-threadpool HTTP/1.1 server over read-only multi-shard
//! [`OverlayEngine`] readers (`Arc<RwLock<OverlayEngine>>`):
//! - Enforces strict HTTP header/body byte caps (`413 Payload Too Large` on overflow) and
//!   socket read/write timeouts.
//! - `GET /healthz`: atomic snapshot generation (`shard_sha256` + `ledger_head_sha256` + `epoch`).
//! - `POST /mcp`: concurrent read-only JSON-RPC 2.0 / Streamable MCP execution across
//!   multi-shard `OverlayEngine` readers with deterministic [`BproofCertificate`] provenance,
//!   blocking all unauthenticated or destructive write RPC methods (`403 Forbidden`).
//! - `POST /v1/votes`, `DELETE /v1/votes`, `POST /v1/admin/receipts`,
//!   `GET /v1/papers/<paper_id>/trust`, `GET /v1/claims/<occ_id>/badge`, `GET /v1/audit`.

use crate::fact::FactId;
use crate::hosted::api::{
    AdminReceiptSubmission, AuditChainError, AuditEntry, AuditLog, AuditVerifyReport,
    PeerReviewBaseline, RateLimitConfig, RateLimitDecision, Tier1Receipt, TokenBucketRateLimiter,
    TrustRegistry,
};
use crate::hosted::auth::{ActorClaims, AuthError, SignedActorToken};
use crate::hosted::votes::{VotePayload, VoteStore, VoteTarget};
use crate::memory::MemoryConfig;
use crate::overlay::{OverlayEngine, OverlayHit, OverlaySearchStats, OverlaySource};
use crate::pack::{
    assess_hit_confidence, gate_pack_text, PackConfidence, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use crate::reasoning::{reason_over_pack, render_intrinsic_premise};
use crate::repack::{Checkpoint, RepackRequest};
use crate::serve::bproof::{
    check_fact_bitemporal_window, hex_decode, hex_decode_32, hex_encode, hex_encode_32,
    lookup_engine_fact_span, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofSpanInput, BproofVerifyContext, BsrcMerkleTree, Hasher256, BPROOF_HEADER_BYTES,
    BPROOF_PAGE_SIZE, BPROOF_SPAN_BYTES, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L3_SOVEREIGN,
};
use crate::serve::sigma_bench::run_sigma_benchmark_suite;
use crate::serve::sigma_rpc::{
    SigmaFeatureToggles, DEFAULT_SIGMA_BENCH_SEED, MAX_RPC_PROOF_BATCH,
};
use crate::serve::{handle_rpc_line, parse_json, JsonVal};
use crate::text_norm::DEFAULT_DEDUP_THRESHOLD;
use crate::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HOSTED_TOP_K: usize = 256;
const MAX_HOSTED_BUDGET_TOKENS: usize = 32_768;
const MAX_JSONRPC_BATCH_ITEMS: usize = 32;

/// Configuration for [`HostedGateway`].
#[derive(Clone, Debug)]
pub struct GatewayConfig {
    /// Bind address (e.g. `"127.0.0.1:0"` or `"127.0.0.1:8080"`).
    pub bind_addr: String,
    /// Fixed number of worker threads in the bounded HTTP pool (`>= 1`).
    pub worker_threads: usize,
    /// Maximum queued accepted connections awaiting a worker (`>= 1`).
    pub max_queue_depth: usize,
    /// Maximum raw HTTP header block size in bytes before `\r\n\r\n`.
    pub max_header_bytes: usize,
    /// Maximum HTTP request body size in bytes (`413 Payload Too Large` when exceeded).
    pub max_body_bytes: usize,
    /// Per-socket read timeout.
    pub read_timeout: Duration,
    /// Per-socket write timeout.
    pub write_timeout: Duration,
    /// Maximum sequential HTTP/1.1 keep-alive requests served per TCP connection.
    pub max_keepalive_requests: usize,
    /// Token-bucket rate limiter settings.
    pub rate_limit: RateLimitConfig,
    /// Host HMAC-SHA256 secret key used to verify [`SignedActorToken`] `Bearer` credentials.
    pub auth_secret: Vec<u8>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".to_string(),
            worker_threads: 8,
            max_queue_depth: 256,
            max_header_bytes: 16 * 1024,
            max_body_bytes: 1024 * 1024,
            read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(5),
            max_keepalive_requests: 32,
            rate_limit: RateLimitConfig::default(),
            auth_secret: b"babelea-genius-default-dev-secret-override-in-prod".to_vec(),
        }
    }
}

/// Atomic snapshot triple exposed by `GET /healthz`, `POST /mcp`, and trust endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotGeneration {
    pub epoch: u64,
    pub shard_sha256: [u8; 32],
    pub ledger_head_sha256: [u8; 32],
}

impl SnapshotGeneration {
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert("epoch".to_string(), JsonVal::UInt(self.epoch));
        map.insert(
            "shard_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.shard_sha256)),
        );
        map.insert(
            "ledger_head_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.ledger_head_sha256)),
        );
        JsonVal::Obj(map)
    }
}

/// One read-optimized [`OverlayEngine`] shard mounted in [`HostedGateway`].
pub struct HostedShard {
    pub shard_id: String,
    pub engine: Arc<RwLock<OverlayEngine>>,
    pub bsrc_bytes: Option<Arc<Vec<u8>>>,
    pub merkle_tree: Option<Arc<BsrcMerkleTree>>,
    shard_sha256: RwLock<[u8; 32]>,
}

impl HostedShard {
    /// Wrap a shared [`OverlayEngine`] shard; automatically loads a non-symlink sibling `.bsrc`
    /// if the engine was opened from a disk `.bpack` path.
    pub fn new(shard_id: impl Into<String>, engine: Arc<RwLock<OverlayEngine>>) -> Self {
        let shard_id = shard_id.into();
        let auto_bsrc = {
            let guard = engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            load_confined_default_bsrc(&guard)
        };
        match auto_bsrc {
            Some(bytes) => Self::with_bsrc(shard_id, engine, bytes),
            None => {
                let digest = {
                    let guard = engine
                        .read()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    compute_engine_shard_sha256(&shard_id, &guard, None)
                };
                Self {
                    shard_id,
                    engine,
                    bsrc_bytes: None,
                    merkle_tree: None,
                    shard_sha256: RwLock::new(digest),
                }
            }
        }
    }

    /// Wrap an [`OverlayEngine`] shard together with raw `.bsrc` source bytes for zero-I/O
    /// deterministic [`BproofCertificate`] issuance on `POST /mcp`.
    pub fn with_bsrc(
        shard_id: impl Into<String>,
        engine: Arc<RwLock<OverlayEngine>>,
        bsrc_bytes: Vec<u8>,
    ) -> Self {
        let shard_id = shard_id.into();
        let tree = BsrcMerkleTree::build(&bsrc_bytes);
        let root = tree.root();
        let digest = {
            let guard = engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            compute_engine_shard_sha256(&shard_id, &guard, Some(&root))
        };
        Self {
            shard_id,
            engine,
            bsrc_bytes: Some(Arc::new(bsrc_bytes)),
            merkle_tree: Some(Arc::new(tree)),
            shard_sha256: RwLock::new(digest),
        }
    }

    pub fn shard_sha256(&self) -> [u8; 32] {
        *self
            .shard_sha256
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn refresh_digest(&self) -> [u8; 32] {
        let root = self.merkle_tree.as_ref().map(|t| t.root());
        let new_digest = {
            let guard = self
                .engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            compute_engine_shard_sha256(&self.shard_id, &guard, root.as_ref())
        };
        let mut w = self
            .shard_sha256
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *w = new_digest;
        new_digest
    }
}

fn load_confined_default_bsrc(engine: &OverlayEngine) -> Option<Vec<u8>> {
    let bound_bpack = engine.bpack_path()?;
    let bsrc_path = bound_bpack.with_extension("bsrc");
    let sym = std::fs::symlink_metadata(&bsrc_path).ok()?;
    if sym.file_type().is_symlink() || !sym.file_type().is_file() {
        return None;
    }
    let raw = std::fs::read(&bsrc_path).ok()?;
    crate::bpack::decode_bsrc_payload_bytes(raw).ok()
}

/// Compute a deterministic SHA-256 commitment over all `.bpack` shards, tombstones,
/// manifest generation, delta layer count, and optional `.bsrc` Merkle root in `engine`.
pub fn compute_engine_shard_sha256(
    shard_id: &str,
    engine: &OverlayEngine,
    bsrc_merkle_root: Option<&[u8; 32]>,
) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(b"BABELEA-GENIUS-HOSTED-SHARD-V1\0");
    h.update(&(shard_id.len() as u64).to_le_bytes());
    h.update(shard_id.as_bytes());
    h.update(&engine.manifest_generation().to_le_bytes());
    h.update(&(engine.num_shards() as u64).to_le_bytes());
    for sh in engine.shards() {
        h.update(&sh.shard_id.to_le_bytes());
        h.update(&[sh.level]);
        let hdr = sh.bpack.header();
        h.update(&hdr.magic);
        h.update(&hdr.version.to_le_bytes());
        h.update(&hdr.flags.to_le_bytes());
        h.update(&hdr.tokenizer_hash.to_le_bytes());
        h.update(&hdr.num_facts.to_le_bytes());
        h.update(&hdr.num_entities.to_le_bytes());
        h.update(&hdr.num_sections.to_le_bytes());
        h.update(&hdr.doc_count.to_le_bytes());
        h.update(&hdr.checksum.to_le_bytes());
        h.update(&(sh.tombstone.dead_count() as u64).to_le_bytes());
        let sample_limit = sh.bpack.num_facts().min(4096);
        for dense_id in 0..sample_limit {
            let alive = u8::from(!sh.tombstone.is_dead(dense_id));
            h.update(&[alive]);
            if let Some(meta) = sh.bpack.fact_meta(dense_id) {
                h.update(&meta.fact_id_hash.to_le_bytes());
                h.update(&meta.span_start.to_le_bytes());
                h.update(&meta.span_end.to_le_bytes());
            }
        }
    }
    let st = engine.stats();
    h.update(&(st.delta_facts as u64).to_le_bytes());
    h.update(&(st.total_live as u64).to_le_bytes());
    match bsrc_merkle_root {
        Some(root) => {
            h.update(&[1u8]);
            h.update(root);
        }
        None => h.update(&[0u8]),
    }
    h.finalize()
}

fn compute_aggregate_shards_sha256(shards: &[HostedShard]) -> [u8; 32] {
    if shards.len() == 1 {
        return shards[0].shard_sha256();
    }
    let mut h = Hasher256::new();
    h.update(b"BABELEA-GENIUS-MULTI-SHARD-SET-V1\0");
    h.update(&(shards.len() as u64).to_le_bytes());
    for sh in shards {
        h.update(&(sh.shard_id.len() as u64).to_le_bytes());
        h.update(sh.shard_id.as_bytes());
        h.update(&sh.shard_sha256());
    }
    h.finalize()
}

struct MutableLedgerState {
    votes: VoteStore,
    trust: TrustRegistry,
    audit: AuditLog,
}

/// Shared concurrent server state backing [`HostedGateway`].
pub struct HostedState {
    config: GatewayConfig,
    shards: Vec<HostedShard>,
    o200k: O200kTokenizer,
    naive: NaiveTokenizer,
    limiter: TokenBucketRateLimiter,
    ledger: RwLock<MutableLedgerState>,
    snapshot: RwLock<SnapshotGeneration>,
    clock_override_unix: AtomicU64,
}

impl HostedState {
    pub fn new(shards: Vec<HostedShard>, config: GatewayConfig) -> Self {
        let agg_shard_sha = compute_aggregate_shards_sha256(&shards);
        let limiter = TokenBucketRateLimiter::new(config.rate_limit);
        let init_snap = SnapshotGeneration {
            epoch: 0,
            shard_sha256: agg_shard_sha,
            ledger_head_sha256: [0u8; 32],
        };
        Self {
            config,
            shards,
            o200k: O200kTokenizer::new(),
            naive: NaiveTokenizer,
            limiter,
            ledger: RwLock::new(MutableLedgerState {
                votes: VoteStore::new(),
                trust: TrustRegistry::new(),
                audit: AuditLog::new(),
            }),
            snapshot: RwLock::new(init_snap),
            clock_override_unix: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> &GatewayConfig {
        &self.config
    }

    pub fn shards(&self) -> &[HostedShard] {
        &self.shards
    }

    pub fn rate_limiter(&self) -> &TokenBucketRateLimiter {
        &self.limiter
    }

    /// Override Unix timestamp used for token expiry and audit timestamps (`0` = real wall clock).
    pub fn set_clock_override_unix(&self, unix_secs: u64) {
        self.clock_override_unix.store(unix_secs, Ordering::SeqCst);
    }

    pub fn now_unix(&self) -> u64 {
        let ov = self.clock_override_unix.load(Ordering::SeqCst);
        if ov != 0 {
            return ov;
        }
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    /// Read the current atomic `(epoch, shard_sha256, ledger_head_sha256)` snapshot.
    pub fn snapshot(&self) -> SnapshotGeneration {
        *self
            .snapshot
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Verify the entire SHA-256 hash-chained audit ledger from genesis.
    pub fn verify_audit_chain(&self) -> Result<AuditVerifyReport, AuditChainError> {
        let guard = self
            .ledger
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.audit.verify_audit_chain()
    }

    /// Return a cloned snapshot of all audit entries for offline inspection.
    pub fn audit_entries(&self) -> Vec<AuditEntry> {
        let guard = self
            .ledger
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.audit.entries().to_vec()
    }

    /// Programmatically seed an OpenReview / venue peer-review baseline and record it in the audit chain.
    pub fn seed_peer_baseline(
        &self,
        paper_id: impl Into<String>,
        baseline: PeerReviewBaseline,
    ) -> AuditEntry {
        let paper_id = paper_id.into();
        let sub = AdminReceiptSubmission::PeerBaseline {
            paper_id: paper_id.clone(),
            baseline,
        };
        let payload_hash = sub.payload_sha256();
        let target = sub.canonical_target();
        let action = sub.audit_action();
        let now = self.now_unix();

        let mut lg = self
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lg.trust.apply_admin_submission(sub, now);
        let entry = lg
            .audit
            .append(now, "system:bootstrap", action, target, payload_hash);
        self.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        entry
    }

    /// Programmatically seed a verified Tier-2/Tier-3 vote from a local [`crate::trust::TrustLedger`]
    /// into [`HostedState`] at bootstrap without consuming public rate-limit tokens or opening loopback sockets.
    pub fn seed_verified_vote(
        &self,
        claims: &ActorClaims,
        target: VoteTarget,
        payload: VotePayload,
    ) -> AuditEntry {
        let now = self.now_unix();
        let action = payload.kind().audit_action();
        let mut lg = self
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let outcome = lg
            .votes
            .upsert_vote(claims, target.clone(), payload, now);
        let payload_sha = outcome.vote.record_sha256();
        let entry = lg.audit.append(
            now,
            claims.canonical_actor(),
            action,
            target.canonical_key(),
            payload_sha,
        );
        self.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        entry
    }

    /// Programmatically record a Tier-1 verification receipt and append it to the audit chain.
    pub fn seed_tier1_receipt(&self, receipt: Tier1Receipt) -> AuditEntry {
        let payload_hash = receipt.digest_sha256();
        let target = receipt.target.canonical_key();
        let action = if receipt.is_reproduction() {
            "admin.receipt.reproduction"
        } else {
            "admin.receipt.formal_proof"
        };
        let now = self.now_unix();
        let mut lg = self
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lg.trust.record_tier1_receipt(receipt);
        let entry = lg
            .audit
            .append(now, "system:bootstrap", action, target, payload_hash);
        self.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        entry
    }

    /// Execute an admin-only stdio-compatible JSON-RPC line on a specific shard via
    /// [`crate::serve::handle_rpc_line`], atomically refreshing `shard_sha256` and recording
    /// an audit entry. Strictly requires `admin_claims.is_admin == true`.
    pub fn execute_admin_shard_rpc(
        &self,
        admin_claims: &ActorClaims,
        shard_index: usize,
        rpc_line: &str,
    ) -> Result<Option<String>, AuthError> {
        if !admin_claims.is_admin {
            return Err(AuthError::ForbiddenScope("admin"));
        }
        let Some(shard) = self.shards.get(shard_index) else {
            return Ok(None);
        };
        let resp = {
            let mut eng = shard
                .engine
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let use_naive = eng.base().verify_tokenizer(&self.naive)
                && !eng.base().verify_tokenizer(&self.o200k);
            if use_naive {
                handle_rpc_line(&mut eng, &self.naive, rpc_line)
            } else {
                handle_rpc_line(&mut eng, &self.o200k, rpc_line)
            }
        };
        let _ = shard.refresh_digest();
        let new_agg_sha = compute_aggregate_shards_sha256(&self.shards);
        let payload_sha = crate::serve::bproof::hash256(rpc_line.as_bytes());
        let now = self.now_unix();
        let mut lg = self
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = lg.audit.append(
            now,
            admin_claims.canonical_actor(),
            "admin.shard.rpc",
            format!("shard:{}", shard.shard_id),
            payload_sha,
        );
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        snap.epoch = entry.epoch;
        snap.shard_sha256 = new_agg_sha;
        snap.ledger_head_sha256 = entry.entry_sha256;
        Ok(resp)
    }

    fn publish_ledger_snapshot(&self, epoch: u64, ledger_head_sha256: [u8; 32]) {
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        snap.epoch = epoch;
        snap.ledger_head_sha256 = ledger_head_sha256;
    }
}

// ---------------------------------------------------------------------------
// Bounded Worker Pool & HostedGateway Lifecycle
// ---------------------------------------------------------------------------

struct ConnQueue {
    queue: VecDeque<(TcpStream, SocketAddr)>,
    shutdown: bool,
}

/// Multi-threaded HTTP/1.1 & Streamable MCP gateway over read-only [`OverlayEngine`] shards.
pub struct HostedGateway {
    local_addr: SocketAddr,
    state: Arc<HostedState>,
    shutdown_flag: Arc<AtomicBool>,
    work_queue: Arc<(Mutex<ConnQueue>, Condvar)>,
    acceptor_thread: Option<JoinHandle<()>>,
    worker_threads: Vec<JoinHandle<()>>,
}

impl HostedGateway {
    /// Start [`HostedGateway`] over a single [`OverlayEngine`] shard.
    pub fn start_single(engine: OverlayEngine, config: GatewayConfig) -> io::Result<Self> {
        let shard = HostedShard::new("shard-0", Arc::new(RwLock::new(engine)));
        Self::start_shards(vec![shard], config)
    }

    /// Start [`HostedGateway`] over multiple read-only [`HostedShard`] readers.
    pub fn start_shards(shards: Vec<HostedShard>, config: GatewayConfig) -> io::Result<Self> {
        let state = Arc::new(HostedState::new(shards, config));
        Self::start_with_state(state)
    }

    /// Start [`HostedGateway`] backed by a pre-configured [`Arc<HostedState>`].
    pub fn start_with_state(state: Arc<HostedState>) -> io::Result<Self> {
        let listener = TcpListener::bind(&state.config.bind_addr)?;
        let local_addr = listener.local_addr()?;
        let num_workers = state.config.worker_threads.max(1);
        let max_queue_depth = state.config.max_queue_depth.max(1);

        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let work_queue = Arc::new((
            Mutex::new(ConnQueue {
                queue: VecDeque::with_capacity(max_queue_depth.min(1024)),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let mut worker_threads = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let q_clone = Arc::clone(&work_queue);
            let st_clone = Arc::clone(&state);
            let stop_clone = Arc::clone(&shutdown_flag);
            let handle = thread::Builder::new()
                .name(format!("babelea-hosted-w{idx}"))
                .spawn(move || worker_loop(st_clone, q_clone, stop_clone))?;
            worker_threads.push(handle);
        }

        let q_acc = Arc::clone(&work_queue);
        let stop_acc = Arc::clone(&shutdown_flag);
        let write_timeout = state.config.write_timeout;
        let acceptor_thread = thread::Builder::new()
            .name("babelea-hosted-accept".to_string())
            .spawn(move || accept_loop(listener, q_acc, stop_acc, max_queue_depth, write_timeout))?;

        Ok(Self {
            local_addr,
            state,
            shutdown_flag,
            work_queue,
            acceptor_thread: Some(acceptor_thread),
            worker_threads,
        })
    }

    /// Bound socket address (useful when started on ephemeral `"127.0.0.1:0"`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Bound TCP port.
    pub fn port(&self) -> u16 {
        self.local_addr.port()
    }

    /// Shared gateway state (`HostedState`).
    pub fn state(&self) -> &Arc<HostedState> {
        &self.state
    }

    /// Verify the tamper-evident SHA-256 hash-chained audit ledger.
    pub fn verify_audit_chain(&self) -> Result<AuditVerifyReport, AuditChainError> {
        self.state.verify_audit_chain()
    }

    /// Gracefully stop the acceptor and join all worker threads.
    pub fn shutdown(&mut self) {
        if !self.shutdown_flag.swap(true, Ordering::SeqCst) {
            let (lock, cvar) = &*self.work_queue;
            {
                let mut q = lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                q.shutdown = true;
            }
            cvar.notify_all();
            // Wake blocking `TcpListener::accept` immediately via loopback poke.
            let _ = TcpStream::connect_timeout(&self.local_addr, Duration::from_millis(100));
        }

        if let Some(acc) = self.acceptor_thread.take() {
            let _ = acc.join();
        }
        while let Some(w) = self.worker_threads.pop() {
            let _ = w.join();
        }
    }
}

impl Drop for HostedGateway {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn accept_loop(
    listener: TcpListener,
    work_queue: Arc<(Mutex<ConnQueue>, Condvar)>,
    shutdown_flag: Arc<AtomicBool>,
    max_queue_depth: usize,
    write_timeout: Duration,
) {
    while !shutdown_flag.load(Ordering::SeqCst) {
        let (mut stream, peer_addr) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
                continue;
            }
        };

        if shutdown_flag.load(Ordering::SeqCst) {
            break;
        }

        let (lock, cvar) = &*work_queue;
        let enqueued = {
            let mut q = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if q.shutdown {
                break;
            }
            if q.queue.len() >= max_queue_depth {
                false
            } else {
                q.queue.push_back((
                    match stream.try_clone() {
                        Ok(s) => s,
                        Err(_) => continue,
                    },
                    peer_addr,
                ));
                true
            }
        };

        if enqueued {
            cvar.notify_one();
        } else {
            let _ = stream.set_write_timeout(Some(write_timeout));
            let resp = HttpResponse::json(
                503,
                "Service Unavailable",
                json_obj(vec![(
                    "error",
                    JsonVal::Str("server_queue_saturated".to_string()),
                )]),
            )
            .with_header("Retry-After", "1");
            let _ = write_http_response(&mut stream, &resp, true);
        }
    }
}

fn worker_loop(
    state: Arc<HostedState>,
    work_queue: Arc<(Mutex<ConnQueue>, Condvar)>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let (lock, cvar) = &*work_queue;
    loop {
        let job = {
            let mut q = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while q.queue.is_empty() && !q.shutdown && !shutdown_flag.load(Ordering::SeqCst) {
                q = cvar
                    .wait(q)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            if q.queue.is_empty() && (q.shutdown || shutdown_flag.load(Ordering::SeqCst)) {
                return;
            }
            q.queue.pop_front()
        };

        if let Some((stream, peer_addr)) = job {
            serve_connection(&state, stream, peer_addr, &shutdown_flag);
        }
    }
}

// ---------------------------------------------------------------------------
// Strict Zero-Dependency HTTP/1.1 Wire Framing
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
    close_after: bool,
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    extra_headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn json(status: u16, reason: &'static str, payload: JsonVal) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            extra_headers: Vec::new(),
            body: payload.to_json_string().into_bytes(),
        }
    }

    fn raw_json_str(status: u16, reason: &'static str, raw_json: String) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            extra_headers: Vec::new(),
            body: raw_json.into_bytes(),
        }
    }

    fn sse_json_message(raw_json: &str) -> Self {
        let mut frame = String::with_capacity(raw_json.len() + 32);
        frame.push_str("event: message\ndata: ");
        frame.push_str(raw_json);
        frame.push_str("\n\n");
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream; charset=utf-8",
            extra_headers: vec![("Cache-Control".to_string(), "no-cache".to_string())],
            body: frame.into_bytes(),
        }
    }

    fn empty(status: u16, reason: &'static str) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            extra_headers: Vec::new(),
            body: Vec::new(),
        }
    }

    fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    fn error(status: u16, reason: &'static str, code: &str, message: &str) -> Self {
        Self::json(
            status,
            reason,
            json_obj(vec![
                ("error", JsonVal::Str(code.to_string())),
                ("message", JsonVal::Str(message.to_string())),
            ]),
        )
    }
}

enum ReadRequestOutcome {
    Ok(HttpRequest),
    CleanEof,
    ImmediateReject(HttpResponse),
}

fn serve_connection(
    state: &HostedState,
    mut stream: TcpStream,
    peer_addr: SocketAddr,
    shutdown_flag: &AtomicBool,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(state.config.read_timeout));
    let _ = stream.set_write_timeout(Some(state.config.write_timeout));

    let max_reqs = state.config.max_keepalive_requests.max(1);
    let mut leftover = Vec::new();

    for req_idx in 0..max_reqs {
        if shutdown_flag.load(Ordering::Relaxed) {
            break;
        }
        match read_one_http_request(
            &mut stream,
            &mut leftover,
            state.config.max_header_bytes,
            state.config.max_body_bytes,
        ) {
            ReadRequestOutcome::CleanEof => break,
            ReadRequestOutcome::ImmediateReject(resp) => {
                let _ = write_http_response(&mut stream, &resp, true);
                let _ = stream.shutdown(Shutdown::Write);
                drain_socket_gracefully(&mut stream);
                break;
            }
            ReadRequestOutcome::Ok(req) => {
                let is_last = req.close_after || (req_idx + 1 >= max_reqs);
                let resp = route_http_request(state, &req, peer_addr);
                let force_close = is_last || resp.status == 413;
                if write_http_response(&mut stream, &resp, force_close).is_err() || force_close {
                    break;
                }
            }
        }
    }
}

fn drain_socket_gracefully(stream: &mut TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut scratch = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 65_536 {
        match stream.read(&mut scratch) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    close_conn: bool,
) -> io::Result<()> {
    let conn_hdr = if close_conn { "close" } else { "keep-alive" };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\nX-Content-Type-Options: nosniff\r\n",
        resp.status,
        resp.reason,
        resp.content_type,
        resp.body.len(),
        conn_hdr
    );
    for (k, v) in &resp.extra_headers {
        if !k.contains(['\r', '\n']) && !v.contains(['\r', '\n']) {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if !resp.body.is_empty() {
        stream.write_all(&resp.body)?;
    }
    stream.flush()
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if i + 4 <= buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, i + 4));
        }
        if i + 2 <= buf.len() && &buf[i..i + 2] == b"\n\n" {
            return Some((i, i + 2));
        }
    }
    None
}

fn read_one_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> ReadRequestOutcome {
    let mut temp = [0u8; 4096];
    let (hdr_end, body_start) = loop {
        if let Some((he, bs)) = find_header_end(buf) {
            if he > max_header_bytes {
                return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                    431,
                    "Request Header Fields Too Large",
                    "headers_too_large",
                    "HTTP headers exceed configured maximum byte size",
                ));
            }
            break (he, bs);
        }
        if buf.len() > max_header_bytes {
            return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                431,
                "Request Header Fields Too Large",
                "headers_too_large",
                "HTTP headers exceed configured maximum byte size",
            ));
        }
        match stream.read(&mut temp) {
            Ok(0) => {
                if buf.is_empty() {
                    return ReadRequestOutcome::CleanEof;
                }
                return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                    400,
                    "Bad Request",
                    "incomplete_headers",
                    "unexpected EOF while reading HTTP headers",
                ));
            }
            Ok(n) => buf.extend_from_slice(&temp[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if buf.is_empty() {
                    return ReadRequestOutcome::CleanEof;
                }
                return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                    408,
                    "Request Timeout",
                    "request_timeout",
                    "socket read timed out while reading headers",
                ));
            }
            Err(_) => return ReadRequestOutcome::CleanEof,
        }
    };

    let header_str = match std::str::from_utf8(&buf[..hdr_end]) {
        Ok(s) => s,
        Err(_) => {
            return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                400,
                "Bad Request",
                "invalid_header_encoding",
                "HTTP headers must be valid ASCII/UTF-8",
            ))
        }
    };

    let mut lines = header_str.lines();
    let Some(req_line) = lines.next() else {
        return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
            400,
            "Bad Request",
            "empty_request_line",
            "missing HTTP request line",
        ));
    };
    let mut rl_parts = req_line.trim_end_matches('\r').split_whitespace();
    let (Some(method_raw), Some(target_raw), Some(version_raw)) =
        (rl_parts.next(), rl_parts.next(), rl_parts.next())
    else {
        return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
            400,
            "Bad Request",
            "malformed_request_line",
            "expected '<METHOD> <PATH> HTTP/1.x'",
        ));
    };
    if rl_parts.next().is_some()
        || (!version_raw.eq_ignore_ascii_case("HTTP/1.1")
            && !version_raw.eq_ignore_ascii_case("HTTP/1.0"))
    {
        return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
            400,
            "Bad Request",
            "unsupported_http_version",
            "only HTTP/1.0 and HTTP/1.1 are supported",
        ));
    }

    let mut headers = BTreeMap::new();
    let mut seen_content_length: Option<usize> = None;
    for raw_line in lines {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((name, val)) = line.split_once(':') else {
            return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                400,
                "Bad Request",
                "malformed_header",
                "header line missing ':' separator",
            ));
        };
        let key = name.trim().to_ascii_lowercase();
        let value = val.trim().to_string();
        if key == "content-length" {
            let Ok(parsed_len) = value.parse::<usize>() else {
                return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                    400,
                    "Bad Request",
                    "invalid_content_length",
                    "Content-Length must be a non-negative integer",
                ));
            };
            if let Some(prev) = seen_content_length {
                if prev != parsed_len {
                    return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                        400,
                        "Bad Request",
                        "conflicting_content_length",
                        "conflicting duplicate Content-Length headers",
                    ));
                }
            }
            seen_content_length = Some(parsed_len);
        }
        headers.insert(key, value);
    }

    let method = method_raw.to_ascii_uppercase();
    let (path_part, query_part) = match target_raw.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target_raw.to_string(), String::new()),
    };
    let is_http10 = version_raw.eq_ignore_ascii_case("HTTP/1.0");
    let conn_val = headers
        .get("connection")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let close_after = if is_http10 {
        !conn_val.contains("keep-alive")
    } else {
        conn_val.contains("close")
    };

    // Consume parsed header bytes from `buf`.
    buf.drain(..body_start);

    let raw_te = headers
        .get("transfer-encoding")
        .map(|s| s.trim().to_ascii_lowercase());
    if raw_te.is_some() && seen_content_length.is_some() {
        return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
            400,
            "Bad Request",
            "ambiguous_framing",
            "requests must not combine Transfer-Encoding with Content-Length (RFC 9112 section 6.1)",
        ));
    }
    let is_chunked = match raw_te.as_deref() {
        None => false,
        Some("chunked") => true,
        Some(_) => {
            return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                501,
                "Not Implemented",
                "unsupported_transfer_encoding",
                "only Transfer-Encoding: chunked is supported",
            ));
        }
    };

    let body = if is_chunked {
        match read_chunked_body(stream, buf, max_body_bytes) {
            Ok(b) => b,
            Err(resp) => return ReadRequestOutcome::ImmediateReject(resp),
        }
    } else if let Some(cl) = seen_content_length {
        if cl > max_body_bytes {
            return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                413,
                "Payload Too Large",
                "payload_too_large",
                &format!("Content-Length {cl} exceeds max_body_bytes ({max_body_bytes})"),
            ));
        }
        while buf.len() < cl {
            let need = (cl - buf.len()).min(temp.len());
            match stream.read(&mut temp[..need]) {
                Ok(0) => {
                    return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                        400,
                        "Bad Request",
                        "incomplete_body",
                        "unexpected EOF before Content-Length bytes received",
                    ))
                }
                Ok(n) => buf.extend_from_slice(&temp[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                        408,
                        "Request Timeout",
                        "body_read_timeout",
                        "socket read timed out while reading request body",
                    ))
                }
                Err(_) => {
                    return ReadRequestOutcome::ImmediateReject(HttpResponse::error(
                        400,
                        "Bad Request",
                        "io_error",
                        "I/O error while reading request body",
                    ))
                }
            }
        }
        buf.drain(..cl).collect()
    } else {
        Vec::new()
    };

    ReadRequestOutcome::Ok(HttpRequest {
        method,
        path: path_part,
        query: query_part,
        headers,
        body,
        close_after,
    })
}

fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpResponse> {
    let mut out = Vec::new();
    let mut temp = [0u8; 4096];
    loop {
        let crlf_pos = loop {
            if let Some(pos) = buf.windows(2).position(|w| w == b"\r\n") {
                break pos;
            }
            if buf.len() > 256 {
                return Err(HttpResponse::error(
                    400,
                    "Bad Request",
                    "malformed_chunk_header",
                    "chunk size line too long",
                ));
            }
            match stream.read(&mut temp) {
                Ok(0) | Err(_) => {
                    return Err(HttpResponse::error(
                        400,
                        "Bad Request",
                        "incomplete_chunked_body",
                        "unexpected EOF in chunked transfer encoding",
                    ))
                }
                Ok(n) => buf.extend_from_slice(&temp[..n]),
            }
        };
        let line_str = std::str::from_utf8(&buf[..crlf_pos]).map_err(|_| {
            HttpResponse::error(
                400,
                "Bad Request",
                "invalid_chunk_size",
                "chunk size is not valid ASCII",
            )
        })?;
        let hex_part = line_str.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
            HttpResponse::error(
                400,
                "Bad Request",
                "invalid_chunk_size",
                "invalid hex chunk length",
            )
        })?;
        buf.drain(..crlf_pos + 2);

        if chunk_len == 0 {
            // Drain trailing `\r\n` after terminal 0-chunk.
            while buf.len() < 2 {
                match stream.read(&mut temp[..2 - buf.len()]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&temp[..n]),
                }
            }
            if buf.starts_with(b"\r\n") {
                buf.drain(..2);
            }
            break;
        }

        if out.len().saturating_add(chunk_len) > max_body_bytes {
            return Err(HttpResponse::error(
                413,
                "Payload Too Large",
                "payload_too_large",
                &format!("chunked payload exceeds max_body_bytes ({max_body_bytes})"),
            ));
        }

        let needed_with_crlf = chunk_len + 2;
        while buf.len() < needed_with_crlf {
            let to_read = (needed_with_crlf - buf.len()).min(temp.len());
            match stream.read(&mut temp[..to_read]) {
                Ok(0) | Err(_) => {
                    return Err(HttpResponse::error(
                        400,
                        "Bad Request",
                        "incomplete_chunk",
                        "unexpected EOF inside chunk data",
                    ))
                }
                Ok(n) => buf.extend_from_slice(&temp[..n]),
            }
        }
        if &buf[chunk_len..chunk_len + 2] != b"\r\n" {
            return Err(HttpResponse::error(
                400,
                "Bad Request",
                "malformed_chunk_terminator",
                "chunk missing trailing CRLF",
            ));
        }
        out.extend_from_slice(&buf[..chunk_len]);
        buf.drain(..needed_with_crlf);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Request Routing, Rate Limiting, Auth & Handlers
// ---------------------------------------------------------------------------

fn route_http_request(
    state: &HostedState,
    req: &HttpRequest,
    peer_addr: SocketAddr,
) -> HttpResponse {
    let now_unix = state.now_unix();
    let auth_hdr = req.headers.get("authorization").map(String::as_str);

    // Rate-limiter key: authenticated principal when a valid signed Bearer token is presented,
    // otherwise client IP so unauthenticated floods are throttled per source IP.
    let pre_verified_claims = if auth_hdr.is_some() {
        SignedActorToken::verify_authorization_header(&state.config.auth_secret, auth_hdr, now_unix)
            .ok()
    } else {
        None
    };
    let rate_key = match &pre_verified_claims {
        Some(c) => format!("actor:{}", c.canonical_actor()),
        None => format!("ip:{}", peer_addr.ip()),
    };

    if let RateLimitDecision::Limited { retry_after_secs } =
        state.limiter.check_and_consume(&rate_key, 1.0)
    {
        return HttpResponse::json(
            429,
            "Too Many Requests",
            json_obj(vec![
                ("error", JsonVal::Str("rate_limit_exceeded".to_string())),
                (
                    "message",
                    JsonVal::Str("token-bucket rate limit exhausted".to_string()),
                ),
                ("retry_after_secs", JsonVal::UInt(retry_after_secs)),
            ]),
        )
        .with_header("Retry-After", retry_after_secs.to_string());
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/healthz") => handle_healthz(state),
        ("POST", "/mcp") => handle_mcp_post(state, req),
        ("GET", "/mcp") => HttpResponse::error(
            405,
            "Method Not Allowed",
            "method_not_allowed",
            "use POST /mcp for Streamable HTTP MCP requests",
        )
        .with_header("Allow", "POST"),
        ("POST", "/v1/votes") => handle_post_vote(state, req, now_unix),
        ("DELETE", "/v1/votes") => handle_delete_vote(state, req, now_unix),
        ("POST", "/v1/admin/receipts") => handle_post_admin_receipt(state, req, now_unix),
        ("GET", "/v1/audit") => handle_get_audit(state),
        ("GET", path) => {
            if let Some(raw_paper) = path
                .strip_prefix("/v1/papers/")
                .and_then(|rest| rest.strip_suffix("/trust"))
            {
                let paper_id = percent_decode(raw_paper);
                if !paper_id.trim().is_empty() {
                    return handle_get_paper_trust(state, paper_id.trim());
                }
            }
            if let Some(raw_occ) = path
                .strip_prefix("/v1/claims/")
                .and_then(|rest| rest.strip_suffix("/badge"))
            {
                let occ_id = percent_decode(raw_occ);
                if !occ_id.trim().is_empty() {
                    return handle_get_claim_badge(state, occ_id.trim());
                }
            }
            HttpResponse::error(404, "Not Found", "not_found", "unknown API endpoint")
        }
        _ => HttpResponse::error(
            404,
            "Not Found",
            "not_found",
            "unknown endpoint or unsupported HTTP method",
        ),
    }
}

fn handle_healthz(state: &HostedState) -> HttpResponse {
    let snap = state.snapshot();
    HttpResponse::json(
        200,
        "OK",
        json_obj(vec![
            ("status", JsonVal::Str("ok".to_string())),
            ("service", JsonVal::Str("babelea-genius-hosted".to_string())),
            ("epoch", JsonVal::UInt(snap.epoch)),
            ("shard_count", JsonVal::UInt(state.shards.len() as u64)),
            (
                "shard_sha256",
                JsonVal::Str(hex_encode_32(&snap.shard_sha256)),
            ),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&snap.ledger_head_sha256)),
            ),
        ]),
    )
}

fn authenticate_mutation_request(
    state: &HostedState,
    req: &HttpRequest,
    parsed_body: Option<&JsonVal>,
    now_unix: u64,
) -> Result<ActorClaims, HttpResponse> {
    let auth_hdr = req.headers.get("authorization").map(String::as_str);
    let claims =
        SignedActorToken::verify_authorization_header(&state.config.auth_secret, auth_hdr, now_unix)
            .map_err(auth_error_to_response)?;

    let query_params = parse_query_params(&req.query);
    let q_actor = query_params
        .get("actor")
        .or_else(|| query_params.get("--actor"))
        .map(String::as_str);
    let h_actor = req.headers.get("x-actor").map(String::as_str);
    let b_actor = parsed_body.and_then(|b| {
        b.get("actor")
            .or_else(|| b.get("--actor"))
            .and_then(JsonVal::as_str)
    });
    let declared_provider = query_params
        .get("provider")
        .map(String::as_str)
        .or_else(|| parsed_body.and_then(|b| b.get("provider").and_then(JsonVal::as_str)));
    let declared_principal = query_params
        .get("principal_id")
        .map(String::as_str)
        .or_else(|| parsed_body.and_then(|b| b.get("principal_id").and_then(JsonVal::as_str)));

    SignedActorToken::reject_spoofed_actor_hints(
        &claims,
        &[q_actor, h_actor, b_actor],
        declared_provider,
        declared_principal,
    )
    .map_err(auth_error_to_response)?;

    Ok(claims)
}

fn auth_error_to_response(err: AuthError) -> HttpResponse {
    let status = err.http_status();
    let reason = match status {
        401 => "Unauthorized",
        403 => "Forbidden",
        _ => "Internal Server Error",
    };
    let mut resp = HttpResponse::error(status, reason, err.code(), &err.to_string());
    if status == 401 {
        resp = resp.with_header("WWW-Authenticate", "Bearer realm=\"babelea-genius\"");
    }
    resp
}

fn parse_body_json(body: &[u8]) -> Result<JsonVal, HttpResponse> {
    let s = std::str::from_utf8(body).map_err(|_| {
        HttpResponse::error(
            400,
            "Bad Request",
            "invalid_utf8",
            "request body must be valid UTF-8",
        )
    })?;
    parse_json(s.trim()).map_err(|e| {
        HttpResponse::error(
            400,
            "Bad Request",
            "invalid_json",
            &format!("JSON parse error: {e}"),
        )
    })
}

fn handle_post_vote(state: &HostedState, req: &HttpRequest, now_unix: u64) -> HttpResponse {
    let body_json = if req.body.is_empty() {
        None
    } else {
        match parse_body_json(&req.body) {
            Ok(v) => Some(v),
            Err(resp) => return resp,
        }
    };
    let claims = match authenticate_mutation_request(state, req, body_json.as_ref(), now_unix) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let Some(body_val) = body_json else {
        return HttpResponse::error(
            400,
            "Bad Request",
            "empty_body",
            "POST /v1/votes requires a JSON request body",
        );
    };

    let target = match VoteTarget::from_json(&body_val) {
        Ok(t) => t,
        Err(e) => {
            return HttpResponse::error(400, "Bad Request", "invalid_vote_target", &e.to_string())
        }
    };
    let payload = match VotePayload::from_json(&body_val) {
        Ok(p) => p,
        Err(e) => {
            return HttpResponse::error(400, "Bad Request", "invalid_vote_payload", &e.to_string())
        }
    };
    let action = payload.kind().audit_action();

    let (outcome, entry) = {
        let mut lg = state
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let outcome = lg
            .votes
            .upsert_vote(&claims, target.clone(), payload, now_unix);
        let payload_sha = outcome.vote.record_sha256();
        let entry = lg.audit.append(
            now_unix,
            claims.canonical_actor(),
            action,
            target.canonical_key(),
            payload_sha,
        );
        state.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        (outcome, entry)
    };

    HttpResponse::json(
        200,
        "OK",
        json_obj(vec![
            ("ok", JsonVal::Bool(true)),
            ("created", JsonVal::Bool(outcome.created)),
            (
                "replaced_previous",
                match outcome.replaced_previous {
                    Some(prev_k) => JsonVal::Str(prev_k.as_str().to_string()),
                    None => JsonVal::Null,
                },
            ),
            ("vote", outcome.vote.to_json()),
            ("audit_epoch", JsonVal::UInt(entry.epoch)),
            (
                "audit_entry_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
        ]),
    )
}

fn handle_delete_vote(state: &HostedState, req: &HttpRequest, now_unix: u64) -> HttpResponse {
    let body_json = if req.body.iter().all(|b| b.is_ascii_whitespace()) {
        None
    } else {
        match parse_body_json(&req.body) {
            Ok(v) => Some(v),
            Err(resp) => return resp,
        }
    };
    let claims = match authenticate_mutation_request(state, req, body_json.as_ref(), now_unix) {
        Ok(c) => c,
        Err(resp) => return resp,
    };

    let target = if let Some(ref b) = body_json {
        match VoteTarget::from_json(b) {
            Ok(t) => t,
            Err(e) => {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    "invalid_vote_target",
                    &e.to_string(),
                )
            }
        }
    } else {
        let q = parse_query_params(&req.query);
        let Some(paper_id) = q.get("paper_id").cloned() else {
            return HttpResponse::error(
                400,
                "Bad Request",
                "missing_paper_id",
                "DELETE /v1/votes requires 'paper_id' in JSON body or query string",
            );
        };
        let occ_id = q.get("occ_id").cloned();
        match VoteTarget::new(paper_id, occ_id) {
            Ok(t) => t,
            Err(e) => {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    "invalid_vote_target",
                    &e.to_string(),
                )
            }
        }
    };

    let (removed_opt, entry) = {
        let mut lg = state
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let removed = lg.votes.revoke_vote(&claims, &target);
        let payload_sha = match &removed {
            Some(v) => v.record_sha256(),
            None => crate::serve::bproof::hash256(target.canonical_key().as_bytes()),
        };
        let entry = lg.audit.append(
            now_unix,
            claims.canonical_actor(),
            "vote.revoke",
            target.canonical_key(),
            payload_sha,
        );
        state.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        (removed, entry)
    };

    HttpResponse::json(
        200,
        "OK",
        json_obj(vec![
            ("ok", JsonVal::Bool(true)),
            ("revoked", JsonVal::Bool(removed_opt.is_some())),
            ("target", target.to_json()),
            ("audit_epoch", JsonVal::UInt(entry.epoch)),
            (
                "audit_entry_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
        ]),
    )
}

fn handle_post_admin_receipt(
    state: &HostedState,
    req: &HttpRequest,
    now_unix: u64,
) -> HttpResponse {
    let body_json = if req.body.is_empty() {
        None
    } else {
        match parse_body_json(&req.body) {
            Ok(v) => Some(v),
            Err(resp) => return resp,
        }
    };
    let claims = match authenticate_mutation_request(state, req, body_json.as_ref(), now_unix) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    if !claims.is_admin {
        return auth_error_to_response(AuthError::ForbiddenScope("admin"));
    }
    let Some(body_val) = body_json else {
        return HttpResponse::error(
            400,
            "Bad Request",
            "empty_body",
            "POST /v1/admin/receipts requires a JSON body",
        );
    };
    let submission = match AdminReceiptSubmission::from_json(&body_val) {
        Ok(s) => s,
        Err(e) => {
            return HttpResponse::error(400, "Bad Request", "invalid_receipt", &e.to_string())
        }
    };

    let action = submission.audit_action();
    let target = submission.canonical_target();
    let payload_sha = submission.payload_sha256();

    let (created, entry) = {
        let mut lg = state
            .ledger
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let created = lg.trust.apply_admin_submission(submission, now_unix);
        let entry = lg.audit.append(
            now_unix,
            claims.canonical_actor(),
            action,
            target.clone(),
            payload_sha,
        );
        state.publish_ledger_snapshot(entry.epoch, entry.entry_sha256);
        (created, entry)
    };

    HttpResponse::json(
        200,
        "OK",
        json_obj(vec![
            ("ok", JsonVal::Bool(true)),
            ("created", JsonVal::Bool(created)),
            ("target", JsonVal::Str(target)),
            ("audit_epoch", JsonVal::UInt(entry.epoch)),
            (
                "audit_entry_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
            (
                "ledger_head_sha256",
                JsonVal::Str(hex_encode_32(&entry.entry_sha256)),
            ),
        ]),
    )
}

fn handle_get_paper_trust(state: &HostedState, paper_id: &str) -> HttpResponse {
    let snap = state.snapshot();
    let lg = state
        .ledger
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let report = lg.trust.aggregate_paper_trust(
        &lg.votes,
        paper_id,
        snap.epoch,
        &snap.shard_sha256,
        &snap.ledger_head_sha256,
    );
    HttpResponse::json(200, "OK", report)
}

fn handle_get_claim_badge(state: &HostedState, occ_id: &str) -> HttpResponse {
    let lg = state
        .ledger
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let badge = lg.trust.compute_claim_badge(&lg.votes, occ_id);
    HttpResponse::json(200, "OK", badge.to_json())
}

fn handle_get_audit(state: &HostedState) -> HttpResponse {
    let lg = state
        .ledger
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match lg.audit.verify_audit_chain() {
        Ok(rep) => {
            let entries_json: Vec<JsonVal> =
                lg.audit.entries().iter().map(AuditEntry::to_json).collect();
            HttpResponse::json(
                200,
                "OK",
                json_obj(vec![
                    ("verified", JsonVal::Bool(true)),
                    ("epoch", JsonVal::UInt(rep.latest_epoch)),
                    (
                        "verified_entries",
                        JsonVal::UInt(rep.verified_entries as u64),
                    ),
                    (
                        "ledger_head_sha256",
                        JsonVal::Str(hex_encode_32(&rep.head_sha256)),
                    ),
                    ("entries", JsonVal::Arr(entries_json)),
                ]),
            )
        }
        Err(err) => HttpResponse::json(
            500,
            "Internal Server Error",
            json_obj(vec![
                ("verified", JsonVal::Bool(false)),
                ("error", JsonVal::Str(err.to_string())),
            ]),
        ),
    }
}

// ---------------------------------------------------------------------------
// Concurrent Multi-Shard Read-Only JSON-RPC 2.0 / Streamable MCP Handler
// ---------------------------------------------------------------------------

enum McpOutcome {
    Notification,
    Response(JsonVal),
    BlockedWrite(JsonVal),
}

fn handle_mcp_post(state: &HostedState, req: &HttpRequest) -> HttpResponse {
    let raw_str = match std::str::from_utf8(&req.body) {
        Ok(s) => s.trim(),
        Err(_) => {
            let err = jsonrpc_err(JsonVal::Null, -32700, "parse error: invalid UTF-8");
            return HttpResponse::json(400, "Bad Request", err);
        }
    };
    if raw_str.is_empty() {
        let err = jsonrpc_err(JsonVal::Null, -32600, "invalid request: empty body");
        return HttpResponse::json(400, "Bad Request", err);
    }

    let parsed = match parse_json(raw_str) {
        Ok(v) => v,
        Err(e) => {
            let err = jsonrpc_err(JsonVal::Null, -32700, &format!("parse error: {e}"));
            return HttpResponse::json(400, "Bad Request", err);
        }
    };

    let wants_sse = wants_sse_stream(req);

    match parsed {
        JsonVal::Arr(items) => {
            if items.is_empty() || items.len() > MAX_JSONRPC_BATCH_ITEMS {
                let err = jsonrpc_err(
                    JsonVal::Null,
                    -32600,
                    "invalid request: empty or oversized JSON-RPC batch",
                );
                return HttpResponse::json(400, "Bad Request", err);
            }
            let mut responses = Vec::with_capacity(items.len());
            let mut saw_blocked = false;
            for item in &items {
                match dispatch_one_mcp_object(state, item) {
                    McpOutcome::Notification => {}
                    McpOutcome::Response(v) => responses.push(v),
                    McpOutcome::BlockedWrite(v) => {
                        saw_blocked = true;
                        responses.push(v);
                    }
                }
            }
            if responses.is_empty() {
                return HttpResponse::empty(202, "Accepted");
            }
            let batch_json = JsonVal::Arr(responses).to_json_string();
            if saw_blocked {
                HttpResponse::raw_json_str(403, "Forbidden", batch_json)
            } else if wants_sse {
                HttpResponse::sse_json_message(&batch_json)
            } else {
                HttpResponse::raw_json_str(200, "OK", batch_json)
            }
        }
        obj @ JsonVal::Obj(_) => match dispatch_one_mcp_object(state, &obj) {
            McpOutcome::Notification => HttpResponse::empty(202, "Accepted"),
            McpOutcome::BlockedWrite(err_obj) => HttpResponse::json(403, "Forbidden", err_obj),
            McpOutcome::Response(resp_obj) => {
                if wants_sse {
                    HttpResponse::sse_json_message(&resp_obj.to_json_string())
                } else {
                    HttpResponse::json(200, "OK", resp_obj)
                }
            }
        },
        _ => HttpResponse::json(
            400,
            "Bad Request",
            jsonrpc_err(
                JsonVal::Null,
                -32600,
                "invalid request: expected JSON object or batch array",
            ),
        ),
    }
}

fn wants_sse_stream(req: &HttpRequest) -> bool {
    if req.query.contains("stream=sse") {
        return true;
    }
    if let Some(accept) = req.headers.get("accept") {
        let lower = accept.to_ascii_lowercase();
        if lower.contains("text/event-stream") && !lower.contains("application/json") {
            return true;
        }
    }
    false
}

fn is_blocked_public_write_tool(name: &str) -> bool {
    matches!(
        name,
        "babelea_upsert"
            | "babelea/upsert"
            | "babelea_tombstone"
            | "babelea/tombstone"
            | "babelea_compact"
            | "babelea/compact"
            | "babelea_memory_append"
            | "babelea/memory_append"
            | "babelea_neveremem_ingest"
            | "babelea/neveremem_ingest"
            | "babelea_mem_ingest"
            | "babelea/mem_ingest"
            | "babelea_neveremem_decay"
            | "babelea/neveremem_decay"
            | "babelea_mem_decay"
            | "babelea/mem_decay"
            | "babelea_neveremem_inject"
            | "babelea/neveremem_inject"
            | "babelea_mem_inject"
            | "babelea/mem_inject"
            | "babelea_session_turn"
            | "babelea/session_turn"
            | "babelea_preconscious"
            | "babelea/preconscious"
            | "babelea_stigmergy"
            | "babelea/stigmergy"
            | "babelea_web_search"
            | "babelea/web_search"
    )
}

fn check_args_for_blocked_mutation(tool_name: &str, args: &JsonVal) -> Option<&'static str> {
    if matches!(tool_name, "babelea_query" | "babelea/query")
        && (args
            .get("kv_delta")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false)
            || args
                .get("session_id")
                .and_then(JsonVal::as_str)
                .is_some_and(|s| !s.trim().is_empty()))
    {
        return Some(
            "stateful kv_delta/session_id mutation is forbidden on read-only hosted MCP gateway",
        );
    }
    if matches!(
        tool_name,
        "babelea_issue_proof" | "babelea/issue_proof" | "babelea/sigma_issue_proof"
    ) && (args
        .get("out_proof_path")
        .is_some_and(|v| !matches!(v, JsonVal::Null))
        || args
            .get("bsrc_path")
            .is_some_and(|v| !matches!(v, JsonVal::Null)))
    {
        return Some("filesystem sidecar paths ('out_proof_path' / 'bsrc_path') are forbidden on hosted MCP gateway");
    }
    if matches!(
        tool_name,
        "babelea_verify_proof" | "babelea/verify_proof" | "babelea/sigma_verify_proof"
    ) && (args
        .get("proof_path")
        .is_some_and(|v| !matches!(v, JsonVal::Null))
        || args
            .get("bsrc_path")
            .is_some_and(|v| !matches!(v, JsonVal::Null)))
    {
        return Some(
            "filesystem sidecar paths ('proof_path' / 'bsrc_path') are forbidden on hosted MCP gateway",
        );
    }
    None
}

fn dispatch_one_mcp_object(state: &HostedState, req: &JsonVal) -> McpOutcome {
    if !matches!(req, JsonVal::Obj(_)) {
        return McpOutcome::Response(jsonrpc_err(
            JsonVal::Null,
            -32600,
            "invalid request: expected JSON object",
        ));
    }
    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(JsonVal::as_str) else {
        return McpOutcome::Response(jsonrpc_err(
            id.unwrap_or(JsonVal::Null),
            -32600,
            "invalid request: missing string 'method'",
        ));
    };
    let params = req
        .get("params")
        .cloned()
        .unwrap_or_else(|| JsonVal::Obj(BTreeMap::new()));

    // Check write/destructive guard BEFORE notification drop so destructive notifications are also blocked!
    if is_blocked_public_write_tool(method) {
        return McpOutcome::BlockedWrite(jsonrpc_err(
            id.unwrap_or(JsonVal::Null),
            -32003,
            &format!(
                "forbidden: destructive or state-mutating method '{method}' is blocked on public read-only MCP gateway"
            ),
        ));
    }
    if method == "tools/call" {
        let tool_name = params.get("name").and_then(JsonVal::as_str).unwrap_or("");
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| JsonVal::Obj(BTreeMap::new()));
        if is_blocked_public_write_tool(tool_name) {
            return McpOutcome::BlockedWrite(jsonrpc_err(
                id.unwrap_or(JsonVal::Null),
                -32003,
                &format!(
                    "forbidden: destructive or state-mutating tool '{tool_name}' is blocked on public read-only MCP gateway"
                ),
            ));
        }
        if let Some(reason) = check_args_for_blocked_mutation(tool_name, &args) {
            return McpOutcome::BlockedWrite(jsonrpc_err(
                id.unwrap_or(JsonVal::Null),
                -32003,
                &format!("forbidden: {reason}"),
            ));
        }
    } else if let Some(reason) = check_args_for_blocked_mutation(method, &params) {
        return McpOutcome::BlockedWrite(jsonrpc_err(
            id.unwrap_or(JsonVal::Null),
            -32003,
            &format!("forbidden: {reason}"),
        ));
    }

    let Some(id_val) = id else {
        return McpOutcome::Notification;
    };

    let resp = match method {
        "initialize" => {
            let snap = state.snapshot();
            jsonrpc_ok(
                id_val,
                json_obj(vec![
                    ("protocolVersion", JsonVal::Str("2025-03-26".to_string())),
                    ("capabilities", json_obj(vec![("tools", json_obj(vec![]))])),
                    (
                        "serverInfo",
                        json_obj(vec![
                            ("name", JsonVal::Str("babelea-genius-hosted".to_string())),
                            (
                                "version",
                                JsonVal::Str(env!("CARGO_PKG_VERSION").to_string()),
                            ),
                        ]),
                    ),
                    ("snapshot", snap.to_json()),
                ]),
            )
        }
        "ping" => jsonrpc_ok(id_val, json_obj(vec![])),
        "tools/list" => jsonrpc_ok(id_val, hosted_readonly_tools_list()),
        "tools/call" => {
            let tool_name = params.get("name").and_then(JsonVal::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| JsonVal::Obj(BTreeMap::new()));
            match dispatch_readonly_hosted_tool(state, tool_name, &args) {
                Ok(payload) => {
                    let text_repr = payload.to_json_string();
                    jsonrpc_ok(
                        id_val,
                        json_obj(vec![
                            (
                                "content",
                                JsonVal::Arr(vec![json_obj(vec![
                                    ("type", JsonVal::Str("text".to_string())),
                                    ("text", JsonVal::Str(text_repr)),
                                ])]),
                            ),
                            ("structuredContent", payload),
                            ("isError", JsonVal::Bool(false)),
                        ]),
                    )
                }
                Err(err) => jsonrpc_ok(
                    id_val,
                    json_obj(vec![
                        (
                            "content",
                            JsonVal::Arr(vec![json_obj(vec![
                                ("type", JsonVal::Str("text".to_string())),
                                ("text", JsonVal::Str(err.message())),
                            ])]),
                        ),
                        ("isError", JsonVal::Bool(true)),
                    ]),
                ),
            }
        }
        other => match dispatch_readonly_hosted_tool(state, other, &params) {
            Ok(payload) => jsonrpc_ok(id_val, payload),
            Err(ReadonlyRpcError::UnknownMethod(msg)) => jsonrpc_err(id_val, -32601, &msg),
            Err(ReadonlyRpcError::InvalidParams(msg)) => jsonrpc_err(id_val, -32602, &msg),
        },
    };

    McpOutcome::Response(resp)
}

enum ReadonlyRpcError {
    UnknownMethod(String),
    InvalidParams(String),
}

impl ReadonlyRpcError {
    fn message(&self) -> String {
        match self {
            ReadonlyRpcError::UnknownMethod(m) | ReadonlyRpcError::InvalidParams(m) => m.clone(),
        }
    }
}

impl From<String> for ReadonlyRpcError {
    fn from(value: String) -> Self {
        ReadonlyRpcError::InvalidParams(value)
    }
}

fn hosted_readonly_tools_list() -> JsonVal {
    let names = [
        ("babelea_query", "Concurrent read-only multi-shard token-space retrieval & packing with deterministic Bproof provenance."),
        ("babelea_reason", "Read-only multi-hop symbolic & epistemic reasoning over hosted shards."),
        ("babelea_repack", "Read-only checkpoint context repack across hosted shards."),
        ("babelea_memory_pack", "Read-only episodic memory pack."),
        ("babelea_hybrid_pack", "Read-only hybrid knowledge + memory pack."),
        ("babelea_stats", "Aggregated read-only statistics across all hosted OverlayEngine shards."),
        ("babelea_issue_proof", "Issue a deterministic 64B-header BproofCertificate over live hosted shard facts."),
        ("babelea_verify_proof", "Verify a BproofCertificate offline in <100us against hosted shard provenance."),
        ("babelea_sigma_capabilities", "Inspect hosted Babelea Sigma capabilities."),
        ("babelea_sigma_bench", "Run deterministic Babelea Sigma benchmark suite."),
        ("babelea_paper_trust", "Aggregate 3-tier verification & OpenReview trust report for a paper."),
        ("babelea_claim_badge", "Fetch Shields.io verification badge JSON for a claim occ_id."),
    ];
    let tools: Vec<JsonVal> = names
        .into_iter()
        .map(|(name, desc)| {
            json_obj(vec![
                ("name", JsonVal::Str(name.to_string())),
                ("description", JsonVal::Str(desc.to_string())),
                (
                    "inputSchema",
                    json_obj(vec![("type", JsonVal::Str("object".to_string()))]),
                ),
            ])
        })
        .collect();
    json_obj(vec![("tools", JsonVal::Arr(tools))])
}

struct ShardSearchMatch {
    shard_idx: usize,
    hit: OverlayHit,
    tokens: Vec<u32>,
    text: String,
    bproof_cert_opt: Option<(String, String, String, u16)>,
}

fn execute_with_shard_tokenizer<R, F>(state: &HostedState, engine: &OverlayEngine, f: F) -> R
where
    F: FnOnce(&dyn TokenizerAdapter) -> R,
{
    let use_naive = engine.base().verify_tokenizer(&state.naive)
        && !engine.base().verify_tokenizer(&state.o200k);
    if use_naive {
        f(&state.naive)
    } else {
        f(&state.o200k)
    }
}

trait TokenizerAdapter {
    fn search_shard(
        &self,
        engine: &OverlayEngine,
        query: &str,
        anchors: &[String],
        facet_mask: Option<u64>,
        top_k: usize,
        multihop: bool,
    ) -> (Vec<OverlayHit>, OverlaySearchStats);
    fn hit_tokens(&self, engine: &OverlayEngine, hit: &OverlayHit) -> Vec<u32>;
    fn hit_text(&self, engine: &OverlayEngine, hit: &OverlayHit) -> String;
    fn repack_shard(
        &self,
        engine: &OverlayEngine,
        req: &RepackRequest,
        budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
    ) -> crate::overlay::OverlayPack;
    fn memory_pack_shard(
        &self,
        engine: &OverlayEngine,
        query: &str,
        query_day: Option<i64>,
        cfg: &MemoryConfig,
    ) -> (String, usize, Vec<JsonVal>);
    fn hybrid_pack_shard(
        &self,
        engine: &OverlayEngine,
        params: &HybridPackCall<'_>,
    ) -> crate::overlay::HybridPack;
}

struct HybridPackCall<'a> {
    query: &'a str,
    query_day: Option<i64>,
    anchors: &'a [String],
    facet_mask: Option<u64>,
    budget: usize,
    memory_ratio: f64,
    dedup: bool,
    dedup_threshold: f64,
}

impl<T: Tokenizer> TokenizerAdapter for T {
    fn search_shard(
        &self,
        engine: &OverlayEngine,
        query: &str,
        anchors: &[String],
        facet_mask: Option<u64>,
        top_k: usize,
        multihop: bool,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        if multihop {
            engine.search_multihop(self, query, anchors, facet_mask, top_k)
        } else {
            engine.search(self, query, anchors, facet_mask, top_k)
        }
    }

    fn hit_tokens(&self, engine: &OverlayEngine, hit: &OverlayHit) -> Vec<u32> {
        let _ = self;
        engine.hit_tokens(hit)
    }

    fn hit_text(&self, engine: &OverlayEngine, hit: &OverlayHit) -> String {
        engine.hit_text(self, hit)
    }

    fn repack_shard(
        &self,
        engine: &OverlayEngine,
        req: &RepackRequest,
        budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
    ) -> crate::overlay::OverlayPack {
        engine.repack(self, req, budget, facet_mask, top_k)
    }

    fn memory_pack_shard(
        &self,
        engine: &OverlayEngine,
        query: &str,
        query_day: Option<i64>,
        cfg: &MemoryConfig,
    ) -> (String, usize, Vec<JsonVal>) {
        let pack = engine.memory_pack(self, query, query_day, cfg);
        let hits_json = pack
            .hits
            .iter()
            .map(|h| {
                json_obj(vec![
                    ("session_id", JsonVal::Str(h.session_id.clone())),
                    ("turn_id", JsonVal::Str(h.turn_id.clone())),
                    ("score", JsonVal::Num((h.score * 1000.0).round() / 1000.0)),
                ])
            })
            .collect();
        (self.decode(&pack.tokens), pack.total_tokens, hits_json)
    }

    fn hybrid_pack_shard(
        &self,
        engine: &OverlayEngine,
        params: &HybridPackCall<'_>,
    ) -> crate::overlay::HybridPack {
        if params.dedup {
            engine.hybrid_pack_dedup(
                self,
                params.query,
                params.query_day,
                params.anchors,
                params.facet_mask,
                params.budget,
                params.memory_ratio,
                params.dedup_threshold,
            )
        } else {
            engine.hybrid_pack(
                self,
                params.query,
                params.query_day,
                params.anchors,
                params.facet_mask,
                params.budget,
                params.memory_ratio,
            )
        }
    }
}

fn dispatch_readonly_hosted_tool(
    state: &HostedState,
    tool_name: &str,
    args: &JsonVal,
) -> Result<JsonVal, ReadonlyRpcError> {
    let snap = state.snapshot();
    match tool_name {
        "babelea_query" | "babelea/query" | "babelea_reason" | "babelea/reason" => {
            let is_reason_tool = matches!(tool_name, "babelea_reason" | "babelea/reason");
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(if is_reason_tool { 24 } else { 16 })
                .clamp(1, MAX_HOSTED_TOP_K);
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .clamp(1, MAX_HOSTED_BUDGET_TOKENS);
            let anchors = parse_str_list(args.get("anchors"));
            let reason = is_reason_tool
                || args
                    .get("reason")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
            let multihop = args
                .get("multihop")
                .and_then(JsonVal::as_bool)
                .unwrap_or(reason);
            let dedup = args
                .get("dedup")
                .and_then(JsonVal::as_bool)
                .unwrap_or(is_reason_tool);
            let gate = args.get("gate").and_then(JsonVal::as_bool).unwrap_or(false);
            let include_bproof = args
                .get("include_bproof")
                .and_then(JsonVal::as_bool)
                .unwrap_or(true);
            let requested_facet = parse_optional_facet_name(args)?;

            // Concurrent read-lock scan across ALL hosted OverlayEngine shards!
            let mut merged_matches: Vec<ShardSearchMatch> = Vec::new();
            let mut total_blocks_skipped = 0usize;
            let mut total_elapsed_us = 0u128;
            let mut any_shard_matched_facet = requested_facet.is_none();
            let mut primary_uses_naive = false;

            for (shard_idx, shard) in state.shards.iter().enumerate() {
                let guard = shard
                    .engine
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if shard_idx == 0 {
                    primary_uses_naive = guard.base().verify_tokenizer(&state.naive)
                        && !guard.base().verify_tokenizer(&state.o200k);
                }
                let facet_mask = if let Some(ref fname) = requested_facet {
                    match guard.facet_mask_for_pack(fname) {
                        Some(m) => {
                            any_shard_matched_facet = true;
                            Some(m)
                        }
                        None => continue,
                    }
                } else {
                    None
                };

                let (hits, stats, items) = execute_with_shard_tokenizer(state, &guard, |tok| {
                    let (hits, stats) =
                        tok.search_shard(&guard, query, &anchors, facet_mask, top_k, multihop);
                    let mut out = Vec::with_capacity(hits.len());
                    let shard_uses_naive = guard.base().verify_tokenizer(&state.naive)
                        && !guard.base().verify_tokenizer(&state.o200k);
                    for h in &hits {
                        let toks = tok.hit_tokens(&guard, h);
                        let mut txt = tok.hit_text(&guard, h);
                        if shard_uses_naive {
                            if let (Some(src), Some((s, e))) = (
                                shard.bsrc_bytes.as_ref(),
                                lookup_engine_fact_span(&guard, h.fact_id),
                            ) {
                                if e > s && e <= src.len() {
                                    if let Ok(slice_str) = std::str::from_utf8(&src[s..e]) {
                                        txt = slice_str.to_string();
                                    }
                                }
                            }
                        }
                        let cert_meta = if include_bproof {
                            shard.merkle_tree.as_ref().and_then(|tree| {
                                let params = BproofIssueParams {
                                    manifest_gen: guard.manifest_generation(),
                                    as_of_day: (state.now_unix() / 86_400) as i32,
                                    min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                                    unsat_checked: true,
                                    ..BproofIssueParams::default()
                                };
                                BproofCertificate::issue_from_engine(
                                    &guard,
                                    tree,
                                    params,
                                    &[(h.fact_id, TRUST_TIER_L1_CORROBORATED)],
                                )
                                .ok()
                                .map(|c| {
                                    (
                                        hex_encode(&c.to_bytes()),
                                        hex_encode_32(&c.commitment_digest()),
                                        hex_encode_32(&c.header.bsrc_merkle_root),
                                        c.header.num_spans,
                                    )
                                })
                            })
                        } else {
                            None
                        };
                        out.push((toks, txt, cert_meta));
                    }
                    (hits, stats, out)
                });

                total_blocks_skipped += stats.base_stats.blocks_skipped;
                total_elapsed_us += stats.elapsed_us;
                for (hit, (tokens, text, bproof_cert_opt)) in hits.into_iter().zip(items) {
                    merged_matches.push(ShardSearchMatch {
                        shard_idx,
                        hit,
                        tokens,
                        text,
                        bproof_cert_opt,
                    });
                }
            }

            if let Some(fname) = requested_facet {
                if !any_shard_matched_facet {
                    return Err(ReadonlyRpcError::InvalidParams(format!(
                        "unknown facet '{fname}'"
                    )));
                }
            }

            // Deterministic rank ordering across shards: descending score, then ascending shard_idx, then fact_id.
            merged_matches.sort_by(|a, b| {
                b.hit
                    .score
                    .total_cmp(&a.hit.score)
                    .then_with(|| a.shard_idx.cmp(&b.shard_idx))
                    .then_with(|| a.hit.fact_id.cmp(&b.hit.fact_id))
            });

            // Pack within `budget` tokens with deterministic FactId & text dedup.
            let mut seen_fact_ids = HashSet::new();
            let mut seen_norm_texts = HashSet::new();
            let mut packed_matches: Vec<ShardSearchMatch> = Vec::new();
            let mut used_tokens = 0usize;
            let mut base_hits = 0usize;
            let mut delta_hits = 0usize;

            for m in merged_matches {
                if !seen_fact_ids.insert((m.shard_idx, m.hit.fact_id)) {
                    continue;
                }
                if dedup {
                    let norm_key = m.text.trim().to_ascii_lowercase();
                    if !seen_norm_texts.insert(norm_key) {
                        continue;
                    }
                }
                let cost = m.tokens.len().max(1);
                if !packed_matches.is_empty() && used_tokens + cost > budget {
                    continue;
                }
                if packed_matches.is_empty() && cost > budget {
                    break;
                }
                used_tokens += cost;
                match m.hit.source {
                    OverlaySource::Base { .. } | OverlaySource::Shard { .. } => base_hits += 1,
                    OverlaySource::Delta => delta_hits += 1,
                }
                packed_matches.push(m);
                if packed_matches.len() >= top_k || used_tokens >= budget {
                    break;
                }
            }

            let raw_slots: Vec<String> = packed_matches.iter().map(|m| m.text.clone()).collect();
            let joined_pack_text = raw_slots.join("\n");
            let scored_items: Vec<(f64, Vec<u32>)> = packed_matches
                .iter()
                .take(8)
                .map(|m| (m.hit.score, state.o200k.encode_text(&m.text)))
                .collect();
            let conf = assess_hit_confidence(&state.o200k, query, &scored_items);
            let _ = primary_uses_naive;

            let first_bproof_json = packed_matches
                .iter()
                .find_map(|m| {
                    m.bproof_cert_opt
                        .as_ref()
                        .map(|(cert_hex, commit_hex, root_hex, n_spans)| {
                            json_obj(vec![
                                (
                                    "shard_id",
                                    JsonVal::Str(state.shards[m.shard_idx].shard_id.clone()),
                                ),
                                ("certificate_hex", JsonVal::Str(cert_hex.clone())),
                                ("commitment_digest_hex", JsonVal::Str(commit_hex.clone())),
                                ("bsrc_merkle_root_hex", JsonVal::Str(root_hex.clone())),
                                ("num_spans", JsonVal::UInt(*n_spans as u64)),
                            ])
                        })
                })
                .unwrap_or(JsonVal::Null);

            if is_reason_tool {
                let r = reason_over_pack(query, &raw_slots);
                let premise = render_intrinsic_premise(query, &raw_slots, &conf, &r);
                let passthrough =
                    premise.mode == crate::reasoning::EpistemicMode::Silent && !gate;
                let abstain = if passthrough {
                    false
                } else {
                    r.abstain || conf.level == PackConfidence::Insufficient
                };
                let pack_text = if passthrough {
                    String::new()
                } else if abstain {
                    INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
                } else {
                    joined_pack_text
                };
                let hits_json: Vec<JsonVal> = if passthrough {
                    Vec::new()
                } else {
                    format_packed_hits_json(state, &packed_matches)
                };
                let out_tokens = if passthrough { 0 } else { used_tokens };
                return Ok(json_obj(vec![
                    ("passthrough", JsonVal::Bool(passthrough)),
                    ("pack_text", JsonVal::Str(pack_text)),
                    ("total_tokens", JsonVal::Num(out_tokens as f64)),
                    ("confidence", JsonVal::Str(conf.level.as_str().to_string())),
                    ("abstain", JsonVal::Bool(abstain)),
                    (
                        "epistemic_mode",
                        JsonVal::Str(premise.mode.as_str().to_string()),
                    ),
                    ("intrinsic_premise", JsonVal::Str(premise.premise_text)),
                    ("hits", JsonVal::Arr(hits_json)),
                    ("bproof", first_bproof_json),
                    ("snapshot", snap.to_json()),
                ]));
            }

            let reasoning_opt = if reason {
                Some(reason_over_pack(query, &raw_slots))
            } else {
                None
            };
            let reason_abstain = reasoning_opt.as_ref().is_some_and(|r| r.abstain);
            let is_gated =
                gate && (conf.level == PackConfidence::Insufficient || reason_abstain);
            let passthrough = !gate
                && (used_tokens == 0 || (anchors.is_empty() && conf.query_coverage == 0.0));
            let final_pack_text = if passthrough {
                String::new()
            } else if is_gated {
                INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
            } else if gate {
                gate_pack_text(&conf, &joined_pack_text)
            } else {
                joined_pack_text
            };

            let hits_json: Vec<JsonVal> = if passthrough {
                Vec::new()
            } else {
                format_packed_hits_json(state, &packed_matches)
            };
            let out_tokens = if passthrough { 0 } else { used_tokens };
            let out_base = if passthrough { 0 } else { base_hits };
            let out_delta = if passthrough { 0 } else { delta_hits };

            Ok(json_obj(vec![
                ("passthrough", JsonVal::Bool(passthrough)),
                ("pack_text", JsonVal::Str(final_pack_text)),
                ("total_tokens", JsonVal::Num(out_tokens as f64)),
                ("base_hits", JsonVal::Num(out_base as f64)),
                ("delta_hits", JsonVal::Num(out_delta as f64)),
                ("dedup", JsonVal::Bool(dedup)),
                ("confidence", JsonVal::Str(conf.level.as_str().to_string())),
                (
                    "query_coverage",
                    JsonVal::Num((conf.query_coverage * 1000.0).round() / 1000.0),
                ),
                ("gated", JsonVal::Bool(is_gated)),
                ("elapsed_us", JsonVal::Num(total_elapsed_us as f64)),
                ("blocks_skipped", JsonVal::Num(total_blocks_skipped as f64)),
                ("hits", JsonVal::Arr(hits_json)),
                ("bproof", first_bproof_json),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_repack" | "babelea/repack" => {
            let original_request = args
                .get("original_request")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'original_request'".to_string())?
                .to_string();
            let req = RepackRequest {
                original_request,
                state_texts: parse_str_list(args.get("state_texts")),
                spec_texts: parse_str_list(args.get("spec_texts")),
                next_task: args
                    .get("next_task")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string),
                checkpoint: match args.get("checkpoint").and_then(JsonVal::as_str) {
                    Some("OnError") => Checkpoint::OnError,
                    Some("TurnBoundary") => Checkpoint::TurnBoundary,
                    _ => Checkpoint::StageBoundary,
                },
            };
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .clamp(1, MAX_HOSTED_BUDGET_TOKENS);
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(32)
                .clamp(1, MAX_HOSTED_TOP_K);
            let Some(primary) = state.shards.first() else {
                return Err("gateway has zero mounted shards".to_string().into());
            };
            let guard = primary
                .engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let packed = execute_with_shard_tokenizer(state, &guard, |tok| {
                tok.repack_shard(&guard, &req, budget, None, top_k)
            });
            Ok(json_obj(vec![
                ("passthrough", JsonVal::Bool(packed.gated_empty)),
                ("pack_text", JsonVal::Str(packed.text)),
                ("total_tokens", JsonVal::Num(packed.total_tokens as f64)),
                ("gated_empty", JsonVal::Bool(packed.gated_empty)),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_memory_pack" | "babelea/memory_pack" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let mut cfg = MemoryConfig::default();
            if let Some(b) = args.get("budget_tokens").and_then(JsonVal::as_usize) {
                cfg.budget_tokens = b.clamp(1, MAX_HOSTED_BUDGET_TOKENS);
            }
            let Some(primary) = state.shards.first() else {
                return Err("gateway has zero mounted shards".to_string().into());
            };
            let guard = primary
                .engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (pack_text, total_tokens, hits_json) =
                execute_with_shard_tokenizer(state, &guard, |tok| {
                    tok.memory_pack_shard(&guard, query, None, &cfg)
                });
            Ok(json_obj(vec![
                ("pack_text", JsonVal::Str(pack_text)),
                ("total_tokens", JsonVal::Num(total_tokens as f64)),
                ("hits", JsonVal::Arr(hits_json)),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_hybrid_pack" | "babelea/hybrid_pack" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(500)
                .clamp(1, MAX_HOSTED_BUDGET_TOKENS);
            let memory_ratio = args
                .get("memory_ratio")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.5);
            let anchors = parse_str_list(args.get("anchors"));
            let dedup = args.get("dedup").and_then(JsonVal::as_bool).unwrap_or(false);
            let dedup_threshold = args
                .get("dedup_threshold")
                .and_then(JsonVal::as_f64)
                .unwrap_or(DEFAULT_DEDUP_THRESHOLD);
            let Some(primary) = state.shards.first() else {
                return Err("gateway has zero mounted shards".to_string().into());
            };
            let guard = primary
                .engine
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let call_params = HybridPackCall {
                query,
                query_day: None,
                anchors: &anchors,
                facet_mask: None,
                budget,
                memory_ratio,
                dedup,
                dedup_threshold,
            };
            let hp = execute_with_shard_tokenizer(state, &guard, |tok| {
                tok.hybrid_pack_shard(&guard, &call_params)
            });
            Ok(json_obj(vec![
                ("pack_text", JsonVal::Str(hp.text)),
                ("total_tokens", JsonVal::Num(hp.total_tokens as f64)),
                (
                    "knowledge_tokens",
                    JsonVal::Num(hp.knowledge_pack.total_tokens as f64),
                ),
                (
                    "memory_tokens",
                    JsonVal::Num(hp.memory_pack.total_tokens as f64),
                ),
                ("dedup", JsonVal::Bool(dedup)),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_stats" | "babelea/stats" => {
            let mut base_facts = 0usize;
            let mut base_dead = 0usize;
            let mut base_live = 0usize;
            let mut delta_facts = 0usize;
            let mut total_live = 0usize;
            let mut memory_turns = 0usize;
            let mut base_shards = 0usize;
            let mut memory_shards = 0usize;

            for shard in &state.shards {
                let guard = shard
                    .engine
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let st = guard.stats();
                base_facts += st.base_facts as usize;
                base_dead += st.base_dead;
                base_live += st.base_live;
                delta_facts += st.delta_facts;
                total_live += st.total_live;
                memory_turns += st.memory_turns;
                base_shards += guard.num_shards();
                memory_shards += guard.num_memory_shards();
            }

            Ok(json_obj(vec![
                ("hosted_engine_shards", JsonVal::UInt(state.shards.len() as u64)),
                ("base_facts", JsonVal::Num(base_facts as f64)),
                ("base_dead", JsonVal::Num(base_dead as f64)),
                ("base_live", JsonVal::Num(base_live as f64)),
                ("delta_facts", JsonVal::Num(delta_facts as f64)),
                ("total_live", JsonVal::Num(total_live as f64)),
                ("memory_turns", JsonVal::Num(memory_turns as f64)),
                ("base_shards", JsonVal::Num(base_shards as f64)),
                ("memory_shards", JsonVal::Num(memory_shards as f64)),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_issue_proof" | "babelea/issue_proof" | "babelea/sigma_issue_proof" => {
            handle_readonly_issue_proof(state, args)
        }

        "babelea_verify_proof" | "babelea/verify_proof" | "babelea/sigma_verify_proof" => {
            handle_readonly_verify_proof(state, args)
        }

        "babelea_sigma_capabilities" | "babelea/sigma_capabilities" => {
            let toggles = SigmaFeatureToggles::default();
            Ok(json_obj(vec![
                ("sigma_phase", JsonVal::UInt(9)),
                ("protocol", JsonVal::Str("babelea-sigma/1.0".to_string())),
                ("hosted_readonly_gateway", JsonVal::Bool(true)),
                ("hosted_shards", JsonVal::UInt(state.shards.len() as u64)),
                ("bproof_header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("bproof_span_bytes", JsonVal::UInt(BPROOF_SPAN_BYTES as u64)),
                ("bproof_page_bytes", JsonVal::UInt(BPROOF_PAGE_SIZE as u64)),
                ("feature_toggles", toggles.to_json()),
                ("snapshot", snap.to_json()),
            ]))
        }

        "babelea_sigma_bench" | "babelea/sigma_bench" => {
            let seed = match args.get("seed") {
                None | Some(JsonVal::Null) => DEFAULT_SIGMA_BENCH_SEED,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| "invalid 'seed': expected u64".to_string())?,
            };
            Ok(run_sigma_benchmark_suite(seed).to_json())
        }

        "babelea_paper_trust" | "babelea/paper_trust" => {
            let paper_id = args
                .get("paper_id")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing required string 'paper_id'".to_string())?;
            let lg = state
                .ledger
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Ok(lg.trust.aggregate_paper_trust(
                &lg.votes,
                paper_id,
                snap.epoch,
                &snap.shard_sha256,
                &snap.ledger_head_sha256,
            ))
        }

        "babelea_claim_badge" | "babelea/claim_badge" => {
            let occ_id = args
                .get("occ_id")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing required string 'occ_id'".to_string())?;
            let lg = state
                .ledger
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Ok(lg.trust.compute_claim_badge(&lg.votes, occ_id).to_json())
        }

        other => Err(ReadonlyRpcError::UnknownMethod(format!(
            "method not found: {other}"
        ))),
    }
}

fn format_packed_hits_json(state: &HostedState, matches: &[ShardSearchMatch]) -> Vec<JsonVal> {
    matches
        .iter()
        .map(|m| {
            let src = match m.hit.source {
                OverlaySource::Base { .. } | OverlaySource::Shard { .. } => "base",
                OverlaySource::Delta => "delta",
            };
            json_obj(vec![
                ("fact_id", JsonVal::Str(m.hit.fact_id.to_string())),
                (
                    "shard_id",
                    JsonVal::Str(state.shards[m.shard_idx].shard_id.clone()),
                ),
                ("source", JsonVal::Str(src.to_string())),
                (
                    "score",
                    JsonVal::Num((m.hit.score * 1000.0).round() / 1000.0),
                ),
                ("text", JsonVal::Str(m.text.clone())),
            ])
        })
        .collect()
}

fn resolve_target_shard<'a>(
    state: &'a HostedState,
    args: &JsonVal,
) -> Result<&'a HostedShard, ReadonlyRpcError> {
    if let Some(sid) = args.get("shard_id").and_then(JsonVal::as_str) {
        return state
            .shards
            .iter()
            .find(|s| s.shard_id == sid)
            .ok_or_else(|| ReadonlyRpcError::InvalidParams(format!("unknown shard_id '{sid}'")));
    }
    if let Some(idx) = args.get("shard_index").and_then(JsonVal::as_usize) {
        return state.shards.get(idx).ok_or_else(|| {
            ReadonlyRpcError::InvalidParams(format!("shard_index {idx} out of range"))
        });
    }
    state
        .shards
        .first()
        .ok_or_else(|| ReadonlyRpcError::InvalidParams("no hosted shards mounted".to_string()))
}

fn load_inline_or_shard_bsrc(
    shard: &HostedShard,
    args: &JsonVal,
) -> Result<(Vec<u8>, BsrcMerkleTree), ReadonlyRpcError> {
    if let Some(txt) = args
        .get("bsrc_text")
        .filter(|v| !matches!(v, JsonVal::Null))
    {
        let s = txt
            .as_str()
            .ok_or_else(|| "field 'bsrc_text' must be a string".to_string())?;
        let bytes = s.as_bytes().to_vec();
        let tree = BsrcMerkleTree::build(&bytes);
        return Ok((bytes, tree));
    }
    if let Some(hex_v) = args.get("bsrc_hex").filter(|v| !matches!(v, JsonVal::Null)) {
        let s = hex_v
            .as_str()
            .ok_or_else(|| "field 'bsrc_hex' must be a hex string".to_string())?;
        let bytes = hex_decode(s).map_err(|e| format!("invalid 'bsrc_hex': {e}"))?;
        let tree = BsrcMerkleTree::build(&bytes);
        return Ok((bytes, tree));
    }
    if let (Some(bytes), Some(tree)) = (&shard.bsrc_bytes, &shard.merkle_tree) {
        return Ok(((**bytes).clone(), (**tree).clone()));
    }
    Err(ReadonlyRpcError::InvalidParams(
        "missing .bsrc source: mount shard with .bsrc or pass inline 'bsrc_text' / 'bsrc_hex'"
            .to_string(),
    ))
}

fn handle_readonly_issue_proof(
    state: &HostedState,
    args: &JsonVal,
) -> Result<JsonVal, ReadonlyRpcError> {
    let shard = resolve_target_shard(state, args)?;
    let (bsrc_bytes, tree) = load_inline_or_shard_bsrc(shard, args)?;
    let guard = shard
        .engine
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let as_of_day = args
        .get("as_of_day")
        .and_then(JsonVal::as_u64)
        .map(|d| d as i32)
        .unwrap_or_else(|| (state.now_unix() / 86_400) as i32);
    let min_trust_tier = args
        .get("min_trust_tier")
        .and_then(JsonVal::as_u64)
        .map(|t| t as u8)
        .unwrap_or(TRUST_TIER_L1_CORROBORATED);
    if min_trust_tier > TRUST_TIER_L3_SOVEREIGN {
        return Err("min_trust_tier exceeds Biba range 0..=4".to_string().into());
    }
    let params = BproofIssueParams {
        manifest_gen: guard.manifest_generation(),
        as_of_day,
        modality: 0,
        conformal_alpha_q8: 13,
        min_trust_tier,
        unsat_checked: true,
    };

    let cert = if let Some(spans_arr) = args.get("spans").and_then(JsonVal::as_arr) {
        if spans_arr.is_empty() || spans_arr.len() > MAX_RPC_PROOF_BATCH {
            return Err("'spans' must be non-empty and <= 4096".to_string().into());
        }
        let mut inputs = Vec::with_capacity(spans_arr.len());
        for item in spans_arr {
            let fid = parse_fact_id_json(item.get("fact_id"))?;
            let byte_start = item
                .get("byte_start")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| "span requires 'byte_start'".to_string())?;
            let byte_len = item
                .get("byte_len")
                .and_then(JsonVal::as_usize)
                .filter(|&l| l > 0)
                .ok_or_else(|| "span requires positive 'byte_len'".to_string())?;
            inputs.push(BproofSpanInput {
                fact_id: fid,
                byte_start,
                byte_len,
                trust_tier: min_trust_tier,
            });
        }
        BproofCertificate::issue(&tree, params, &inputs).map_err(|e| e.to_string())?
    } else if let Some(fid_arr) = args.get("fact_ids").and_then(JsonVal::as_arr) {
        if fid_arr.is_empty() || fid_arr.len() > MAX_RPC_PROOF_BATCH {
            return Err("'fact_ids' must be non-empty and <= 4096"
                .to_string()
                .into());
        }
        let mut pairs = Vec::with_capacity(fid_arr.len());
        for fv in fid_arr {
            pairs.push((parse_fact_id_json(Some(fv))?, min_trust_tier));
        }
        BproofCertificate::issue_from_engine(&guard, &tree, params, &pairs)
            .map_err(|e| e.to_string())?
    } else if let Some(query) = args.get("query").and_then(JsonVal::as_str) {
        if query.trim().is_empty() {
            return Err("field 'query' must not be empty".to_string().into());
        }
        let anchors = parse_str_list(args.get("anchors"));
        let hits = execute_with_shard_tokenizer(state, &guard, |tok| {
            tok.search_shard(&guard, query, &anchors, None, 16, false)
                .0
        });
        let pairs: Vec<(FactId, u8)> = hits
            .into_iter()
            .filter(|h| {
                check_fact_bitemporal_window(&guard, h.fact_id, as_of_day)
                    && lookup_engine_fact_span(&guard, h.fact_id)
                        .is_some_and(|(s, e)| e > s && e <= bsrc_bytes.len())
            })
            .map(|h| (h.fact_id, min_trust_tier))
            .collect();
        if pairs.is_empty() {
            return Err("no .bsrc-backed live facts matched query"
                .to_string()
                .into());
        }
        BproofCertificate::issue_from_engine(&guard, &tree, params, &pairs)
            .map_err(|e| e.to_string())?
    } else {
        return Err("provide 'fact_ids', 'query', or 'spans'".to_string().into());
    };

    let wire = cert.to_bytes();
    Ok(json_obj(vec![
        ("shard_id", JsonVal::Str(shard.shard_id.clone())),
        ("certificate_hex", JsonVal::Str(hex_encode(&wire))),
        (
            "commitment_digest_hex",
            JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
        ),
        (
            "bsrc_merkle_root_hex",
            JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
        ),
        ("total_bytes", JsonVal::UInt(wire.len() as u64)),
        ("num_spans", JsonVal::UInt(cert.header.num_spans as u64)),
        ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
    ]))
}

fn handle_readonly_verify_proof(
    state: &HostedState,
    args: &JsonVal,
) -> Result<JsonVal, ReadonlyRpcError> {
    let shard = resolve_target_shard(state, args)?;
    let cert_hex = args
        .get("certificate_hex")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required 'certificate_hex'".to_string())?;
    let cert_bytes =
        hex_decode(cert_hex).map_err(|e| format!("invalid 'certificate_hex': {e}"))?;
    let cert = BproofCertificate::from_bytes(&cert_bytes)
        .map_err(|e| format!("malformed BproofCertificate: {e}"))?;
    let (bsrc_bytes, _) = load_inline_or_shard_bsrc(shard, args)?;
    let guard = shard
        .engine
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let check_liveness = args
        .get("check_engine_liveness")
        .and_then(JsonVal::as_bool)
        .unwrap_or(true);
    let expected_merkle_root = match args.get("expected_merkle_root_hex") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if !s.trim().is_empty() => {
            Some(hex_decode_32(s).map_err(|e| format!("invalid 'expected_merkle_root_hex': {e}"))?)
        }
        _ => None,
    };

    let ctx = BproofVerifyContext {
        expected_merkle_root,
        engine: if check_liveness { Some(&guard) } else { None },
        enforce_bitemporal_window: check_liveness,
        full_source_audit: true,
        ..BproofVerifyContext::default()
    };
    let report = verify_bproof_offline(&cert, &bsrc_bytes, &ctx);
    Ok(json_obj(vec![
        ("valid", JsonVal::Bool(report.valid)),
        (
            "failure_code",
            match &report.reject_reason {
                Some(r) => JsonVal::Str(r.code().to_string()),
                None => JsonVal::Null,
            },
        ),
        ("verified_spans", JsonVal::UInt(report.verified_spans as u64)),
        ("elapsed_ns", JsonVal::UInt(report.elapsed_ns)),
        (
            "commitment_digest_hex",
            JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
        ),
    ]))
}

// ---------------------------------------------------------------------------
// Small Pure-Rust JSON / URL Query Helpers
// ---------------------------------------------------------------------------

fn json_obj(pairs: Vec<(&str, JsonVal)>) -> JsonVal {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_string(), v);
    }
    JsonVal::Obj(map)
}

fn jsonrpc_ok(id: JsonVal, result: JsonVal) -> JsonVal {
    json_obj(vec![
        ("jsonrpc", JsonVal::Str("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_err(id: JsonVal, code: i64, msg: &str) -> JsonVal {
    json_obj(vec![
        ("jsonrpc", JsonVal::Str("2.0".to_string())),
        ("id", id),
        (
            "error",
            json_obj(vec![
                ("code", JsonVal::Num(code as f64)),
                ("message", JsonVal::Str(msg.to_string())),
            ]),
        ),
    ])
}

fn parse_str_list(v: Option<&JsonVal>) -> Vec<String> {
    let Some(arr) = v.and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(JsonVal::as_str)
        .map(str::to_string)
        .collect()
}

fn parse_optional_facet_name(args: &JsonVal) -> Result<Option<String>, ReadonlyRpcError> {
    let Some(v) = args.get("facet") else {
        return Ok(None);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(None);
    }
    let Some(s) = v.as_str() else {
        return Err(ReadonlyRpcError::InvalidParams(
            "field 'facet' must be a string".to_string(),
        ));
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ReadonlyRpcError::InvalidParams(
            "field 'facet' must not be empty".to_string(),
        ));
    }
    Ok(Some(trimmed.to_string()))
}

fn parse_fact_id_json(val: Option<&JsonVal>) -> Result<FactId, ReadonlyRpcError> {
    let Some(v) = val else {
        return Err(ReadonlyRpcError::InvalidParams(
            "missing 'fact_id'".to_string(),
        ));
    };
    if let Some(u) = v.as_u64() {
        return Ok(u);
    }
    Err(ReadonlyRpcError::InvalidParams(
        "invalid 'fact_id': expected u64 or numeric string".to_string(),
    ))
}

fn parse_query_params(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
