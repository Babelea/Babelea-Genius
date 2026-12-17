//! Issue #8: `compute_context_sha256` — transitive premise-closure SHA-256 digest
//! (`Requires`, `CaseOf`, `Defines`) backed by `crate::serve::bproof::Hasher256`.
//!
//! Guarantees:
//! 1. **Unrelated-paper invariance**: Adding or modifying independent papers, non-prerequisite
//!    `RefersTo` citations, or sibling claims outside a claim's transitive prerequisite closure
//!    leaves `context_sha256` bit-for-bit identical.
//! 2. **Transitive sensitivity**: Any change to the text, `scope`, `scope_path`, role,
//!    tombstone status, prerequisite wiring, or `uncertainty_flags` / formal taint
//!    (`TAINT_SORRY`, `TAINT_UNAUDITED_AXIOM`, `OCR_AMBIGUOUS`, etc.) of any transitive
//!    `Requires` / `CaseOf` / `Defines` prerequisite deterministically changes the digest.

use crate::genius_query::{ClaimScope, GeniusCorpus};
use crate::serve::bproof::{hash256, hex_encode_32, Hasher256};
use std::collections::HashSet;
use std::fmt;

/// Errors returned while resolving a transitive premise closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextClosureError {
    EmptyRoots,
    UnknownOccurrence { occ_id: u64 },
    MissingPrerequisite { from_occ: u64, to_occ: u64 },
    CyclicDependency { occ_id: u64 },
}

impl fmt::Display for ContextClosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRoots => write!(f, "at least one root occurrence ID is required"),
            Self::UnknownOccurrence { occ_id } => {
                write!(f, "unknown root occurrence ID: {occ_id}")
            }
            Self::MissingPrerequisite { from_occ, to_occ } => write!(
                f,
                "occurrence {from_occ} references missing prerequisite {to_occ}"
            ),
            Self::CyclicDependency { occ_id } => {
                write!(f, "cyclic mandatory premise dependency involving {occ_id}")
            }
        }
    }
}

impl std::error::Error for ContextClosureError {}

/// Compute the transitive prerequisite closure (`Requires`, `CaseOf`, `Defines`) of `root_occ_id`
/// in topological order (prerequisites precede dependents, ending with `root_occ_id`).
pub fn transitive_premise_closure(
    corpus: &GeniusCorpus,
    root_occ_id: u64,
) -> Result<Vec<u64>, ContextClosureError> {
    if corpus.get_occurrence(root_occ_id).is_none() {
        return Err(ContextClosureError::UnknownOccurrence {
            occ_id: root_occ_id,
        });
    }

    let mut stack = vec![(root_occ_id, false)];
    let mut visiting = HashSet::new();
    let mut done = HashSet::new();
    let mut ordered = Vec::new();

    while let Some((curr, exiting)) = stack.pop() {
        if done.contains(&curr) {
            continue;
        }
        if exiting {
            visiting.remove(&curr);
            done.insert(curr);
            ordered.push(curr);
            continue;
        }
        if !visiting.insert(curr) {
            return Err(ContextClosureError::CyclicDependency { occ_id: curr });
        }

        stack.push((curr, true));
        // Deterministic traversal order across sorted outgoing prerequisite arcs.
        let mut prereqs: Vec<u64> = corpus
            .outgoing_edges(curr)
            .iter()
            .filter(|e| e.kind.is_premise_closure())
            .map(|e| e.to_occ)
            .collect();
        prereqs.sort_unstable();
        prereqs.dedup();

        for to_occ in prereqs.into_iter().rev() {
            if corpus.get_occurrence(to_occ).is_none() {
                return Err(ContextClosureError::MissingPrerequisite {
                    from_occ: curr,
                    to_occ,
                });
            }
            if visiting.contains(&to_occ) {
                return Err(ContextClosureError::CyclicDependency { occ_id: to_occ });
            }
            if !done.contains(&to_occ) {
                stack.push((to_occ, false));
            }
        }
    }

    Ok(ordered)
}

#[inline]
fn put_len_prefixed(h: &mut Hasher256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

#[inline]
fn hash_scope(h: &mut Hasher256, scope: &ClaimScope) {
    let bindings = scope.bindings();
    h.update(&(bindings.len() as u64).to_le_bytes());
    for b in bindings {
        put_len_prefixed(h, b.slot.as_bytes());
        put_len_prefixed(h, b.dimension.as_bytes());
        put_len_prefixed(h, b.value.as_bytes());
    }
}

/// Compute the deterministic 32-byte SHA-256 premise-closure digest (`context_sha256`)
/// for `root_occ_ids` under `query_scope` using [`Hasher256`].
pub fn compute_context_sha256(
    corpus: &GeniusCorpus,
    root_occ_ids: &[u64],
    query_scope: &ClaimScope,
) -> Result<[u8; 32], ContextClosureError> {
    if root_occ_ids.is_empty() {
        return Err(ContextClosureError::EmptyRoots);
    }
    let mut roots = root_occ_ids.to_vec();
    roots.sort_unstable();
    roots.dedup();

    let mut h = Hasher256::new();
    h.update(b"babelea.genius.context-sha256.v1");
    hash_scope(&mut h, query_scope);
    h.update(&(roots.len() as u64).to_le_bytes());

    for root in roots {
        let mut nodes = transitive_premise_closure(corpus, root)?;
        nodes.sort_unstable();
        nodes.dedup();

        h.update(&root.to_le_bytes());
        h.update(&(nodes.len() as u64).to_le_bytes());

        for node_id in nodes {
            let occ = corpus
                .get_occurrence(node_id)
                .ok_or(ContextClosureError::UnknownOccurrence { occ_id: node_id })?;

            h.update(&node_id.to_le_bytes());
            put_len_prefixed(&mut h, occ.doc_id.as_bytes());
            h.update(&[occ.role as u8]);
            h.update(&occ.uncertainty_flags.to_le_bytes());
            h.update(&[u8::from(corpus.is_tombstoned(node_id))]);

            h.update(&(occ.scope_path.len() as u64).to_le_bytes());
            for seg in &occ.scope_path {
                put_len_prefixed(&mut h, seg.as_bytes());
            }

            hash_scope(&mut h, &occ.scope);
            h.update(&hash256(occ.text.as_bytes()));

            let mut arcs: Vec<(u8, u64)> = corpus
                .outgoing_edges(node_id)
                .iter()
                .filter(|e| e.kind.is_premise_closure())
                .map(|e| (e.kind as u8, e.to_occ))
                .collect();
            arcs.sort_unstable();
            arcs.dedup();

            h.update(&(arcs.len() as u64).to_le_bytes());
            for (kind, to_occ) in arcs {
                h.update(&[kind]);
                h.update(&to_occ.to_le_bytes());
            }
        }
    }

    Ok(h.finalize())
}

/// Convenience helper computing `context_sha256` for a single claim under its own scope.
pub fn compute_claim_context_sha256(
    corpus: &GeniusCorpus,
    occ_id: u64,
) -> Result<[u8; 32], ContextClosureError> {
    let occ = corpus
        .get_occurrence(occ_id)
        .ok_or(ContextClosureError::UnknownOccurrence { occ_id })?;
    compute_context_sha256(corpus, &[occ_id], &occ.scope)
}

/// Format a 32-byte `context_sha256` digest as lowercase 64-character hex.
#[inline]
pub fn format_context_sha256_hex(digest: &[u8; 32]) -> String {
    hex_encode_32(digest)
}
