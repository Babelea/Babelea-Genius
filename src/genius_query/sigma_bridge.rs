//! Issue #9: `sigma_bridge` — Cross-paper premise contradiction (MUC), `vacuous` premise
//! detection, diamond-DAG verification frontier analyzer, and pack-to-pack epistemic drift
//! wired directly to Babelea Sigma (`unsat_engine`, `muc_trace`, `epistemic_diff`).
//!
//! Zero duplicate solver: all arithmetic order constraints (`<`, `<=`, `>`, `>=`, `=`, `!=`,
//! interval memberships `x \in [a, b)`), cross-paper variable aliases
//! (`(binder_occ_a, "x") == (binder_occ_b, "y")`), and categorical experimental scope
//! bindings (`run.dtype=fp16` vs `run.dtype=fp32`) are compiled directly into
//! [`TypedConstraintAtom`] and [`DifferenceConstraint`] and solved/minimized via
//! [`check_neighborhood_satisfiability`] and [`extract_minimal_unsat_core`].

use crate::code::constraint_atoms::{
    ConstraintOp, TypedConstraintAtom, UnitDimension, OP_FLAG_SINGLE_VALUED, OP_FLAG_STRICT_HI,
    OP_FLAG_STRICT_LO, SAFE_HASH30_MASK, VALID_DAY_MAX, VALID_DAY_MIN,
};
use crate::code::muc_trace::{extract_minimal_unsat_core, format_unsat_trace};
use crate::code::unsat_engine::{
    check_neighborhood_satisfiability, DifferenceConstraint, SatResult, UnsatKind,
    MAX_NEIGHBORHOOD_ATOMS,
};
use crate::fact::fnv1a;
use crate::federated::epistemic_diff::{
    EpistemicDiffEngine, EpistemicDiffReport, FactEpistemicSidecar, TrustTier, TypedEpistemicRecord,
};
use crate::genius_query::context::compute_claim_context_sha256;
use crate::genius_query::math_rel::{
    extract_relations, normalize_math_identifier, normalize_scripts, parse_rel_operator, MathRelOp,
};
use crate::genius_query::{
    EvidenceOutcome, GeniusCorpus, OccurrenceRole, ScopeBinding, ALL_PROOF_DISQUALIFYING_FLAGS,
};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

/// Normal IEEE-754 exponent bit prefix (`0x1000_0000 < SAFE_HASH30_MASK`) ensuring variable
/// hashes embedded inside `ConstraintOp::DiffLe`'s `val_lo` are normal non-zero finite floats.
const SIGMA_VAR_KEY_BASE: u32 = 0x1000_0000;
/// Disjoint subject key prefix for categorical scope `(slot, dimension)` functional attributes.
const SIGMA_SCOPE_KEY_BASE: u32 = 0x2000_0000;
/// Disjoint subject key prefix for synthetic self-contradiction witness atoms (`1 < 0`, `x < x`).
const SIGMA_CONTRADICTION_KEY_BASE: u32 = 0x2800_0000;
/// Synthetic probe `dense_id` used when testing `lhs != rhs` hyperplane entailment.
const SIGMA_NE_PROBE_DENSE_ID: u32 = 0x00FF_FFFE;

/// Document-scoped variable binding `(binder_occ, normalized_symbol)`.
///
/// Variables in different papers remain strictly distinct unless explicitly linked in
/// [`PremiseCheckRequest::aliases`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopedVar {
    pub binder_occ: u64,
    pub symbol: String,
}

impl ScopedVar {
    pub fn new(binder_occ: u64, symbol: impl AsRef<str>) -> Self {
        Self {
            binder_occ,
            symbol: normalize_var_symbol(symbol.as_ref()),
        }
    }
}

/// Request payload for cross-paper premise satisfiability & MUC extraction.
#[derive(Clone, Debug, Default)]
pub struct PremiseCheckRequest {
    /// Root claim or assumption occurrences to compose together across one or more papers.
    pub root_occ_ids: Vec<u64>,
    /// Explicit cross-paper variable equivalence groups, e.g.
    /// `vec![vec![ScopedVar::new(occ_a, "x"), ScopedVar::new(occ_b, "y")]]`.
    pub aliases: Vec<Vec<ScopedVar>>,
    /// Additional experimental/formal scope bindings attached to specific occurrences.
    pub extra_scopes: Vec<(u64, ScopeBinding)>,
    /// Additional counterfactual `claim_occ -> premise_occ` dependency edges.
    pub extra_requires: Vec<(u64, u64)>,
}

impl PremiseCheckRequest {
    pub fn new(root_occ_ids: Vec<u64>) -> Self {
        Self {
            root_occ_ids,
            ..Self::default()
        }
    }

    pub fn with_alias_pair(
        mut self,
        left: (u64, impl AsRef<str>),
        right: (u64, impl AsRef<str>),
    ) -> Self {
        self.aliases.push(vec![
            ScopedVar::new(left.0, left.1),
            ScopedVar::new(right.0, right.1),
        ]);
        self
    }

    pub fn with_extra_scope(mut self, occ_id: u64, binding: ScopeBinding) -> Self {
        self.extra_scopes.push((occ_id, binding));
        self
    }
}

/// High-level satisfiability classification of composed premises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PremiseSatStatus {
    /// Extracted constraint fragment is satisfiable and all traversed nodes were supported.
    SatFragment,
    /// Certified contradiction found; [`PremiseCheckReport::muc_occ_ids`] holds the 1-minimal MUC.
    Unsat,
    /// No contradiction found in decidable fragment, or closure contains unsupported/empty guards.
    Unknown,
}

/// Cross-paper premise satisfiability and MUC report backed by Babelea Sigma.
#[derive(Clone, Debug, PartialEq)]
pub struct PremiseCheckReport {
    pub status: PremiseSatStatus,
    pub closure_occ_ids: Vec<u64>,
    /// Sorted, 1-minimal conflicting occurrence IDs certified by Sigma `muc_trace`.
    pub muc_occ_ids: Vec<u64>,
    /// Compact Sigma proof trace (`"[UNSAT #s1 vs #s2]"` over dense IDs) when `status == Unsat`.
    pub sigma_trace: Option<String>,
    /// Underlying [`UnsatKind`] from `crate::code::unsat_engine`.
    pub unsat_kind: Option<UnsatKind>,
    /// Variables in the extracted constraints that were not part of any explicit alias group.
    pub unmapped_vars: Vec<ScopedVar>,
    /// Occurrences skipped or flagged as undecidable/tainted (`(occ_id, reason)`).
    pub unsupported_occ_ids: Vec<(u64, &'static str)>,
}

/// Validation or structural errors during cross-paper premise checking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SigmaBridgeError {
    EmptyRoots,
    UnknownOccurrence(u64),
    CyclicDependency(u64),
    InvalidAliasGroup,
    ForeignOrUnknownAliasSymbol(ScopedVar),
    OverlappingAliasSymbol(ScopedVar),
    ForeignScopeOccurrence(u64),
    NeighborhoodCapacityExceeded { count: usize },
}

impl fmt::Display for SigmaBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRoots => write!(f, "at least one root occurrence is required"),
            Self::UnknownOccurrence(id) => write!(f, "unknown occurrence ID {id}"),
            Self::CyclicDependency(id) => write!(f, "cyclic premise dependency at {id}"),
            Self::InvalidAliasGroup => write!(f, "each alias group must contain >= 2 variables"),
            Self::ForeignOrUnknownAliasSymbol(v) => write!(
                f,
                "alias symbol ({}, {:?}) is outside closure or not present in constraints",
                v.binder_occ, v.symbol
            ),
            Self::OverlappingAliasSymbol(v) => write!(
                f,
                "alias symbol ({}, {:?}) appears in multiple alias groups",
                v.binder_occ, v.symbol
            ),
            Self::ForeignScopeOccurrence(id) => {
                write!(f, "scope occurrence {id} is outside premise closure")
            }
            Self::NeighborhoodCapacityExceeded { count } => write!(
                f,
                "constraint neighborhood ({count}) exceeds Sigma solver limit ({MAX_NEIGHBORHOOD_ATOMS})"
            ),
        }
    }
}

impl std::error::Error for SigmaBridgeError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ScalarOp {
    Lt,
    Le,
    Eq,
    Ne,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ScalarOperand {
    Decimal(i128),
    Var(ScopedVar),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExtractedOrderAtom {
    occ_id: u64,
    lhs: ScalarOperand,
    op: ScalarOp,
    rhs: ScalarOperand,
}

fn normalize_var_symbol(raw: &str) -> String {
    let norm = normalize_math_identifier(raw);
    norm.replace(' ', "")
}

fn is_valid_var_symbol(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.starts_with(char::is_alphabetic)
        && s.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !matches!(
            s,
            "not" | "and" | "or" | "in" | "if" | "for" | "let" | "assume" | "suppose"
        )
}

/// Parse an exact signed decimal or integer literal (with optional scientific exponent)
/// scaled by $10^{12}$ into an `i128` so order comparisons preserve 12 fractional digits.
pub fn parse_exact_decimal_scaled(raw: &str) -> Option<i128> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (sign, rest) = if let Some(r) = trimmed.strip_prefix(['-', '−']) {
        (-1i128, r.trim_start())
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (1i128, r.trim_start())
    } else {
        (1i128, trimmed)
    };
    if rest.is_empty() {
        return None;
    }

    let (mantissa, exp10) = if let Some((m, e)) = rest.split_once(['e', 'E']) {
        let parsed_exp: i32 = e.parse().ok()?;
        (m, parsed_exp)
    } else {
        (rest, 0i32)
    };

    let (whole, frac) = match mantissa.split_once('.') {
        Some((w, f)) => {
            if (w.is_empty() && f.is_empty()) || mantissa.ends_with('.') {
                return None;
            }
            (w, f)
        }
        None => (mantissa, ""),
    };

    if !whole.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit()) {
        return None;
    }

    let mut digits: Vec<u8> = Vec::with_capacity(whole.len() + frac.len() + 16);
    digits.extend_from_slice(whole.as_bytes());
    digits.extend_from_slice(frac.as_bytes());

    let target_point = (whole.len() as i64) + 12 + (exp10 as i64);
    if target_point < 0 {
        if digits.iter().all(|&b| b == b'0') {
            return Some(0);
        }
        return None;
    }
    let target_point = target_point as usize;
    if target_point > digits.len() {
        if target_point - digits.len() > 24 {
            return None;
        }
        digits.resize(target_point, b'0');
    } else if digits[target_point..].iter().any(|&b| b != b'0') {
        return None;
    } else {
        digits.truncate(target_point);
    }

    let s = core::str::from_utf8(&digits).ok()?;
    let trimmed_zeros = s.trim_start_matches('0');
    if trimmed_zeros.is_empty() {
        return Some(0);
    }
    if trimmed_zeros.len() > 30 {
        return None;
    }
    let mag: i128 = trimmed_zeros.parse().ok()?;
    mag.checked_mul(sign)
}

fn parse_scalar_operand(occ_id: u64, raw: &str) -> Option<ScalarOperand> {
    let norm = normalize_math_identifier(raw);
    if let Some(d) = parse_exact_decimal_scaled(&norm) {
        return Some(ScalarOperand::Decimal(d));
    }
    let compact = norm.replace(' ', "");
    if is_valid_var_symbol(&compact) {
        Some(ScalarOperand::Var(ScopedVar {
            binder_occ: occ_id,
            symbol: compact,
        }))
    } else {
        None
    }
}

fn strip_assumption_prefix(text: &str) -> &str {
    let mut s = text.trim();
    s = s.strip_suffix('.').unwrap_or(s).trim();
    for prefix in [
        "Assume that ",
        "assume that ",
        "Assume ",
        "assume ",
        "Suppose that ",
        "suppose that ",
        "Suppose ",
        "suppose ",
        "We assume that ",
        "we assume that ",
        "We assume ",
        "we assume ",
        "Given ",
        "given ",
        "Let ",
        "let ",
        "Where ",
        "where ",
        "For ",
        "for ",
        "Case: ",
        "case: ",
        "Case ",
        "case ",
        "Assumption: ",
        "assumption: ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    for suffix in [" holds", " hold"] {
        if let Some(head) = s.strip_suffix(suffix) {
            s = head.trim();
            break;
        }
    }
    s
}

fn try_parse_inline_scope(body: &str) -> Option<ScopeBinding> {
    let trimmed = body.trim().trim_matches('$');
    if let Some(rest) = trimmed.strip_prefix('@') {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 3 {
            return ScopeBinding::new(parts[0], parts[1], parts[2]).ok();
        }
    }
    trimmed.parse::<ScopeBinding>().ok()
}

fn try_extract_interval_atoms(occ_id: u64, clause: &str) -> Option<Vec<ExtractedOrderAtom>> {
    let scripted = normalize_scripts(clause.trim().trim_matches('$'));
    let (lhs_raw, rhs_raw) = ["\\in", "∈", " in "]
        .iter()
        .find_map(|sep| scripted.split_once(sep))?;
    let range = rhs_raw.trim();
    let lower_inc = if range.starts_with('[') {
        true
    } else if range.starts_with('(') {
        false
    } else {
        return None;
    };
    let upper_inc = if range.ends_with(']') {
        true
    } else if range.ends_with(')') {
        false
    } else {
        return None;
    };
    let inner = &range[1..range.len() - 1];
    let (lo_raw, hi_raw) = inner.split_once(',')?;
    let var = parse_scalar_operand(occ_id, lhs_raw)?;
    if !matches!(var, ScalarOperand::Var(_)) {
        return None;
    }
    let lo = parse_scalar_operand(occ_id, lo_raw)?;
    let hi = parse_scalar_operand(occ_id, hi_raw)?;
    Some(vec![
        ExtractedOrderAtom {
            occ_id,
            lhs: lo,
            op: if lower_inc {
                ScalarOp::Le
            } else {
                ScalarOp::Lt
            },
            rhs: var.clone(),
        },
        ExtractedOrderAtom {
            occ_id,
            lhs: var,
            op: if upper_inc {
                ScalarOp::Le
            } else {
                ScalarOp::Lt
            },
            rhs: hi,
        },
    ])
}

fn split_conjunct_clauses(body: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b';' if depth == 0 => {
                out.push(body[start..i].trim());
                start = i + 1;
            }
            b',' if depth == 0 => {
                out.push(body[start..i].trim());
                start = i + 1;
            }
            b' ' if depth == 0 && body[i..].starts_with(" and ") => {
                out.push(body[start..i].trim());
                i += " and ".len();
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if start < body.len() {
        out.push(body[start..].trim());
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

fn extract_clause_order_atoms(
    occ_id: u64,
    clause: &str,
) -> Result<Vec<ExtractedOrderAtom>, &'static str> {
    let cleaned = clause
        .trim()
        .trim_start_matches("\\(")
        .trim_end_matches("\\)")
        .trim_matches('$')
        .trim();
    if cleaned.is_empty() {
        return Err("empty");
    }
    let low = cleaned.to_lowercase();
    if [
        "integer", "integers", "boolean", "binary", "complex", "ℤ", "ℕ", "ℂ",
    ]
    .iter()
    .any(|kw| low.split_whitespace().any(|w| w == *kw))
    {
        return Err("discrete_or_complex_domain");
    }
    if [" or ", "\\lor", "∨"].iter().any(|d| low.contains(d)) {
        return Err("disjunction");
    }

    if let Some(interval_atoms) = try_extract_interval_atoms(occ_id, cleaned) {
        return Ok(interval_atoms);
    }

    let scripted = normalize_scripts(cleaned);
    let s = scripted.as_ref();
    let mut sides: Vec<ScalarOperand> = Vec::new();
    let mut ops: Vec<(ScalarOp, bool)> = Vec::new();
    let mut start = 0usize;

    for (idx, _) in s.char_indices() {
        if idx < start {
            continue;
        }
        let tail = &s[idx..];
        let Some(tok) = [
            "<=", ">=", "!=", "==", "≤", "≥", "≠", "\\leqslant", "\\geqslant", "\\leq", "\\geq",
            "\\neq", "\\le", "\\ge", "\\lt", "\\gt", "\\ne", "<", ">", "=",
        ]
        .into_iter()
        .find(|op| tail.starts_with(op)) else {
            continue;
        };
        let end = idx + tok.len();
        if tok.starts_with('\\') && s[end..].starts_with(|c: char| c.is_ascii_alphabetic()) {
            continue;
        }
        let Some((rel_op, reverse)) = parse_rel_operator(tok) else {
            continue;
        };
        let scalar_op = match rel_op {
            MathRelOp::Lt => ScalarOp::Lt,
            MathRelOp::Le => ScalarOp::Le,
            MathRelOp::Eq => ScalarOp::Eq,
            MathRelOp::Ne => ScalarOp::Ne,
            _ => return Err("unsupported_operator"),
        };
        if let Some(&(first_op, first_rev)) = ops.first() {
            if first_rev != reverse
                || matches!(first_op, ScalarOp::Eq | ScalarOp::Ne)
                || matches!(scalar_op, ScalarOp::Eq | ScalarOp::Ne)
            {
                return Err("mixed_chain");
            }
        }
        let lhs_part = s[start..idx].trim();
        let operand = parse_scalar_operand(occ_id, lhs_part).ok_or("unparsed_operand")?;
        sides.push(operand);
        ops.push((scalar_op, reverse));
        start = end;
    }

    if ops.is_empty() {
        if cleaned.contains('$')
            && !low
                .split_whitespace()
                .any(|w| matches!(w, "not" | "no" | "never" | "unless"))
        {
            let mut math_atoms = Vec::new();
            let mut rest = cleaned;
            while let Some(open) = rest.find('$') {
                let after = &rest[open + 1..];
                let Some(close) = after.find('$') else {
                    return Err("unclosed_math");
                };
                let span = &after[..close];
                math_atoms.extend(extract_clause_order_atoms(occ_id, span)?);
                rest = &after[close + 1..];
            }
            if !math_atoms.is_empty() {
                return Ok(math_atoms);
            }
        }
        return Err("no_relation");
    }

    let rhs_part = s[start..].trim();
    sides.push(parse_scalar_operand(occ_id, rhs_part).ok_or("unparsed_operand")?);

    let mut atoms = Vec::with_capacity(ops.len());
    for (pair, (op, reverse)) in sides.windows(2).zip(ops) {
        let (lhs, rhs) = if reverse {
            (pair[1].clone(), pair[0].clone())
        } else {
            (pair[0].clone(), pair[1].clone())
        };
        atoms.push(ExtractedOrderAtom {
            occ_id,
            lhs,
            op,
            rhs,
        });
    }
    Ok(atoms)
}

fn extract_occurrence_constraints(
    occ_id: u64,
    text: &str,
) -> Result<(Vec<ExtractedOrderAtom>, Vec<ScopeBinding>), &'static str> {
    let body = strip_assumption_prefix(text);
    if let Some(scope_binding) = try_parse_inline_scope(body) {
        return Ok((Vec::new(), vec![scope_binding]));
    }

    let clauses = split_conjunct_clauses(body);
    if clauses.is_empty() {
        return Err("empty");
    }

    let mut all_atoms = Vec::new();
    let mut all_scopes = Vec::new();
    for clause in clauses {
        let stripped = strip_assumption_prefix(clause);
        if let Some(sb) = try_parse_inline_scope(stripped) {
            all_scopes.push(sb);
        } else {
            all_atoms.extend(extract_clause_order_atoms(occ_id, stripped)?);
        }
    }
    Ok((all_atoms, all_scopes))
}

fn mandatory_closure_ordered(
    corpus: &GeniusCorpus,
    roots: &[u64],
    extra_requires: &BTreeMap<u64, Vec<u64>>,
) -> Result<Vec<u64>, SigmaBridgeError> {
    if roots.is_empty() {
        return Err(SigmaBridgeError::EmptyRoots);
    }
    let mut unique_roots = roots.to_vec();
    unique_roots.sort_unstable();
    unique_roots.dedup();

    let mut stack: Vec<(u64, bool)> = unique_roots.into_iter().rev().map(|r| (r, false)).collect();
    let mut visiting = BTreeSet::new();
    let mut done = BTreeSet::new();
    let mut ordered = Vec::new();

    while let Some((n, exiting)) = stack.pop() {
        if done.contains(&n) {
            continue;
        }
        if exiting {
            visiting.remove(&n);
            done.insert(n);
            ordered.push(n);
            continue;
        }
        if corpus.get_occurrence(n).is_none() {
            return Err(SigmaBridgeError::UnknownOccurrence(n));
        }
        if !visiting.insert(n) {
            return Err(SigmaBridgeError::CyclicDependency(n));
        }
        stack.push((n, true));

        let mut prereqs: Vec<u64> = corpus
            .outgoing_edges(n)
            .iter()
            .filter(|e| e.kind.is_premise_closure())
            .map(|e| e.to_occ)
            .chain(extra_requires.get(&n).into_iter().flatten().copied())
            .collect();
        prereqs.sort_unstable();
        prereqs.dedup();

        for to_occ in prereqs.into_iter().rev() {
            if corpus.get_occurrence(to_occ).is_none() {
                return Err(SigmaBridgeError::UnknownOccurrence(to_occ));
            }
            if visiting.contains(&to_occ) {
                return Err(SigmaBridgeError::CyclicDependency(to_occ));
            }
            if !done.contains(&to_occ) {
                stack.push((to_occ, false));
            }
        }
    }
    Ok(ordered)
}

#[derive(Clone)]
struct DeferredNeConstraint {
    ne_dense_id: u32,
    lhs_lt_rhs_probe: TypedConstraintAtom,
    rhs_lt_lhs_probe: TypedConstraintAtom,
}

/// Evaluate satisfiability and extract an exact 1-minimal MUC over `(atoms, diff_edges, deferred_ne)`
/// delegating 100% of constraint solving and core extraction to Babelea Sigma's
/// [`check_neighborhood_satisfiability`] and [`extract_minimal_unsat_core`].
fn solve_with_sigma_unsat_and_muc(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    deferred_ne: &[DeferredNeConstraint],
) -> Result<Option<(Vec<u32>, UnsatKind)>, SigmaBridgeError> {
    if atoms.len() > MAX_NEIGHBORHOOD_ATOMS || diff_edges.len() > MAX_NEIGHBORHOOD_ATOMS {
        return Err(SigmaBridgeError::NeighborhoodCapacityExceeded {
            count: atoms.len().max(diff_edges.len()),
        });
    }

    if let Some(muc) = extract_minimal_unsat_core(atoms, diff_edges) {
        return Ok(Some((muc.dense_ids, muc.kind)));
    }

    if deferred_ne.is_empty() {
        return Ok(None);
    }

    for ne in deferred_ne {
        if atoms.len() + 1 > MAX_NEIGHBORHOOD_ATOMS {
            return Err(SigmaBridgeError::NeighborhoodCapacityExceeded {
                count: atoms.len() + 1,
            });
        }
        let probe_ab = ne.lhs_lt_rhs_probe;
        let probe_ba = ne.rhs_lt_lhs_probe;

        let mut trial_ab = Vec::with_capacity(atoms.len() + 1);
        trial_ab.extend_from_slice(atoms);
        trial_ab.push(probe_ab);
        if check_neighborhood_satisfiability(&trial_ab, diff_edges).is_sat() {
            continue;
        }

        let mut trial_ba = Vec::with_capacity(atoms.len() + 1);
        trial_ba.extend_from_slice(atoms);
        trial_ba.push(probe_ba);
        if check_neighborhood_satisfiability(&trial_ba, diff_edges).is_sat() {
            continue;
        }

        let muc_ab = extract_minimal_unsat_core(&trial_ab, diff_edges);
        let muc_ba = extract_minimal_unsat_core(&trial_ba, diff_edges);
        let kind = muc_ab
            .as_ref()
            .map(|m| m.kind.clone())
            .or_else(|| muc_ba.as_ref().map(|m| m.kind.clone()))
            .unwrap_or(UnsatKind::NegativeDifferenceCycle {
                cycle_weight: 0.0,
                overlap_from_day: VALID_DAY_MIN,
                overlap_to_day: VALID_DAY_MAX,
            });

        let mut candidate_ids: BTreeSet<u32> = BTreeSet::new();
        candidate_ids.insert(ne.ne_dense_id);
        for d in muc_ab
            .into_iter()
            .flat_map(|m| m.dense_ids)
            .chain(muc_ba.into_iter().flat_map(|m| m.dense_ids))
        {
            if d != SIGMA_NE_PROBE_DENSE_ID {
                candidate_ids.insert(d);
            }
        }

        let mut active: Vec<u32> = candidate_ids.into_iter().collect();
        let is_subset_unsat = |keep: &[u32]| -> bool {
            if !keep.contains(&ne.ne_dense_id) {
                let sub_a: Vec<_> = atoms
                    .iter()
                    .copied()
                    .filter(|a| keep.contains(&a.dense_id))
                    .collect();
                let sub_d: Vec<_> = diff_edges
                    .iter()
                    .copied()
                    .filter(|d| keep.contains(&d.dense_id))
                    .collect();
                return check_neighborhood_satisfiability(&sub_a, &sub_d).is_unsat();
            }
            let mut sub_ab: Vec<_> = atoms
                .iter()
                .copied()
                .filter(|a| keep.contains(&a.dense_id))
                .collect();
            let sub_d: Vec<_> = diff_edges
                .iter()
                .copied()
                .filter(|d| keep.contains(&d.dense_id))
                .collect();
            let mut sub_ba = sub_ab.clone();
            sub_ab.push(probe_ab);
            sub_ba.push(probe_ba);
            check_neighborhood_satisfiability(&sub_ab, &sub_d).is_unsat()
                && check_neighborhood_satisfiability(&sub_ba, &sub_d).is_unsat()
        };

        let trial_order = active.clone();
        for drop_cand in trial_order {
            let without: Vec<u32> = active.iter().copied().filter(|&x| x != drop_cand).collect();
            if !without.is_empty() && is_subset_unsat(&without) {
                active = without;
            }
        }
        return Ok(Some((active, kind)));
    }

    Ok(None)
}

/// Compose premises across one or more papers/claims, resolve explicit cross-paper variable
/// `aliases`, and detect contradictions + exact 1-minimal MUC occurrence IDs via Babelea Sigma.
pub fn check_cross_paper_premises(
    corpus: &GeniusCorpus,
    request: &PremiseCheckRequest,
) -> Result<PremiseCheckReport, SigmaBridgeError> {
    check_premises_internal(corpus, request, false)
}

/// Check whether a single claim's mandatory prerequisite closure (`Requires`, `CaseOf`, `Defines`)
/// is self-contradictory (`vacuous`), returning the minimal conflicting prerequisite `occ_id`s.
pub fn detect_vacuous_premises(
    corpus: &GeniusCorpus,
    claim_occ_id: u64,
) -> Result<Vec<u64>, SigmaBridgeError> {
    let req = PremiseCheckRequest::new(vec![claim_occ_id]);
    let report = check_premises_internal(corpus, &req, true)?;
    Ok(report.muc_occ_ids)
}

/// Boolean helper returning `true` iff `claim_occ_id` has a certified vacuous premise conflict.
pub fn is_claim_vacuous(corpus: &GeniusCorpus, claim_occ_id: u64) -> bool {
    detect_vacuous_premises(corpus, claim_occ_id)
        .map(|muc| !muc.is_empty())
        .unwrap_or(false)
}

fn check_premises_internal(
    corpus: &GeniusCorpus,
    request: &PremiseCheckRequest,
    prerequisites_only: bool,
) -> Result<PremiseCheckReport, SigmaBridgeError> {
    let mut extra_req_map: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(claim, premise) in &request.extra_requires {
        extra_req_map.entry(claim).or_default().push(premise);
    }

    let ordered = mandatory_closure_ordered(corpus, &request.root_occ_ids, &extra_req_map)?;
    let closure_set: BTreeSet<u64> = ordered.iter().copied().collect();
    let root_set: BTreeSet<u64> = request.root_occ_ids.iter().copied().collect();

    let mut unsupported: Vec<(u64, &'static str)> = Vec::new();
    let mut invalid_occs: BTreeSet<u64> = BTreeSet::new();
    let mut extracted_atoms: BTreeSet<ExtractedOrderAtom> = BTreeSet::new();
    let mut extracted_scopes: BTreeSet<(u64, ScopeBinding)> = BTreeSet::new();

    // Within a single document (`doc_id`), premises in the same closure share document-scoped
    // variable bindings (`(doc_id, symbol) -> first ScopedVar`), whereas occurrences from
    // different documents (`paper_a` vs `paper_b`) NEVER merge unless explicitly aliased!
    let mut local_bindings: BTreeMap<ScopedVar, ScopedVar> = BTreeMap::new();
    let mut doc_symbol_binders: BTreeMap<(String, String), ScopedVar> = BTreeMap::new();

    for &n in &ordered {
        let occ = corpus
            .get_occurrence(n)
            .ok_or(SigmaBridgeError::UnknownOccurrence(n))?;

        if corpus.is_tombstoned(n) {
            invalid_occs.insert(n);
            unsupported.push((n, "tombstoned"));
            continue;
        }
        if occ.uncertainty_flags & ALL_PROOF_DISQUALIFYING_FLAGS != 0 || occ.is_local() {
            invalid_occs.insert(n);
            unsupported.push((n, "uncertain_or_tainted"));
            continue;
        }

        let is_guard = matches!(
            occ.role,
            OccurrenceRole::StandingAssumption | OccurrenceRole::CaseClause
        );
        let skip_as_conclusion = prerequisites_only && root_set.contains(&n) && !is_guard;

        if !skip_as_conclusion {
            for sb in occ.scope.bindings() {
                extracted_scopes.insert((n, sb.clone()));
            }

            match extract_occurrence_constraints(n, &occ.text) {
                Ok((rows, inline_scopes)) => {
                    for sb in inline_scopes {
                        extracted_scopes.insert((n, sb));
                    }
                    let mut resolved_rows = Vec::with_capacity(rows.len());
                    for mut atom in rows {
                        for side in [&mut atom.lhs, &mut atom.rhs] {
                            if let ScalarOperand::Var(sv) = side {
                                let canonical = doc_symbol_binders
                                    .entry((occ.doc_id.clone(), sv.symbol.clone()))
                                    .or_insert_with(|| sv.clone())
                                    .clone();
                                local_bindings.insert(sv.clone(), canonical.clone());
                                *sv = canonical;
                            }
                        }
                        resolved_rows.push(atom);
                    }
                    extracted_atoms.extend(resolved_rows);
                }
                Err(reason) => {
                    if is_guard || !extract_relations(&occ.text).is_empty() {
                        unsupported.push((n, reason));
                    }
                }
            }
        }

        // Allow alias specifications referencing any occurrence `n` in `occ.doc_id`
        // (such as a root theorem claim) to resolve to that document's canonical binder.
        for ((d_id, sym_name), binder) in &doc_symbol_binders {
            if d_id == &occ.doc_id {
                local_bindings.insert(
                    ScopedVar {
                        binder_occ: n,
                        symbol: sym_name.clone(),
                    },
                    binder.clone(),
                );
            }
        }
    }

    for (occ_id, sb) in &request.extra_scopes {
        if !closure_set.contains(occ_id) {
            return Err(SigmaBridgeError::ForeignScopeOccurrence(*occ_id));
        }
        if !invalid_occs.contains(occ_id) {
            extracted_scopes.insert((*occ_id, sb.clone()));
        }
    }

    extracted_atoms.retain(|a| !invalid_occs.contains(&a.occ_id));

    let active_symbols: BTreeSet<ScopedVar> = extracted_atoms
        .iter()
        .flat_map(|a| [&a.lhs, &a.rhs])
        .filter_map(|op| match op {
            ScalarOperand::Var(v) => Some(v.clone()),
            ScalarOperand::Decimal(_) => None,
        })
        .collect();

    let mut var_to_sigma_key: BTreeMap<ScopedVar, u32> = BTreeMap::new();
    let mut next_var_idx: u32 = 1;

    for group in &request.aliases {
        if group.len() < 2 {
            return Err(SigmaBridgeError::InvalidAliasGroup);
        }
        let sigma_key = (SIGMA_VAR_KEY_BASE | next_var_idx) & SAFE_HASH30_MASK;
        next_var_idx += 1;

        for raw_member in group {
            if !closure_set.contains(&raw_member.binder_occ)
                || !is_valid_var_symbol(&raw_member.symbol)
            {
                return Err(SigmaBridgeError::ForeignOrUnknownAliasSymbol(
                    raw_member.clone(),
                ));
            }
            let canonical = local_bindings
                .get(raw_member)
                .cloned()
                .unwrap_or_else(|| raw_member.clone());
            if !active_symbols.contains(&canonical) {
                return Err(SigmaBridgeError::ForeignOrUnknownAliasSymbol(
                    raw_member.clone(),
                ));
            }
            if var_to_sigma_key
                .insert(canonical.clone(), sigma_key)
                .is_some()
            {
                return Err(SigmaBridgeError::OverlappingAliasSymbol(canonical));
            }
        }
    }

    let mut unmapped_vars = Vec::new();
    for sym in &active_symbols {
        if !var_to_sigma_key.contains_key(sym) {
            let sigma_key = (SIGMA_VAR_KEY_BASE | next_var_idx) & SAFE_HASH30_MASK;
            next_var_idx += 1;
            var_to_sigma_key.insert(sym.clone(), sigma_key);
            unmapped_vars.push(sym.clone());
        }
    }

    let distinct_literals: Vec<i128> = extracted_atoms
        .iter()
        .flat_map(|a| [&a.lhs, &a.rhs])
        .filter_map(|op| match op {
            ScalarOperand::Decimal(d) => Some(*d),
            ScalarOperand::Var(_) => None,
        })
        .collect::<BTreeSet<i128>>()
        .into_iter()
        .collect();

    let literal_f32 = |d: i128| -> f32 {
        distinct_literals
            .binary_search(&d)
            .expect("all literals collected") as f32
    };

    let mut dense_to_occ: Vec<u64> = vec![0];
    let mut occ_to_dense: BTreeMap<u64, u32> = BTreeMap::new();
    for occ_id in extracted_atoms
        .iter()
        .map(|a| a.occ_id)
        .chain(extracted_scopes.iter().map(|(id, _)| *id))
    {
        occ_to_dense.entry(occ_id).or_insert_with(|| {
            let id = dense_to_occ.len() as u32;
            dense_to_occ.push(occ_id);
            id
        });
    }

    let mut sigma_atoms: Vec<TypedConstraintAtom> = Vec::new();
    let mut sigma_diffs: Vec<DifferenceConstraint> = Vec::new();
    let mut deferred_ne: Vec<DeferredNeConstraint> = Vec::new();
    let mut synth_contradiction_seq: u32 = 1;

    let mut push_self_contradiction = |dense_id: u32, atoms: &mut Vec<TypedConstraintAtom>| {
        let subj = (SIGMA_CONTRADICTION_KEY_BASE | synth_contradiction_seq) & SAFE_HASH30_MASK;
        synth_contradiction_seq += 1;
        atoms.push(TypedConstraintAtom::new(
            dense_id,
            subj,
            0,
            ConstraintOp::Between,
            UnitDimension::Dimensionless,
            1.0,
            0.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
    };

    for atom in &extracted_atoms {
        let dense_id = occ_to_dense[&atom.occ_id];
        match (&atom.lhs, atom.op, &atom.rhs) {
            (ScalarOperand::Decimal(a), op, ScalarOperand::Decimal(b)) => {
                let holds = match op {
                    ScalarOp::Lt => a < b,
                    ScalarOp::Le => a <= b,
                    ScalarOp::Eq => a == b,
                    ScalarOp::Ne => a != b,
                };
                if !holds {
                    push_self_contradiction(dense_id, &mut sigma_atoms);
                }
            }
            (ScalarOperand::Var(v), op, ScalarOperand::Decimal(c)) => {
                let v_key = var_to_sigma_key[v];
                let val = literal_f32(*c);
                match op {
                    ScalarOp::Lt => sigma_atoms.push(TypedConstraintAtom::with_flags(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                        f32::NEG_INFINITY,
                        val,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Le => sigma_atoms.push(TypedConstraintAtom::with_flags(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        OP_FLAG_SINGLE_VALUED,
                        f32::NEG_INFINITY,
                        val,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Eq => sigma_atoms.push(TypedConstraintAtom::new(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Eq,
                        UnitDimension::Dimensionless,
                        val,
                        val,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Ne => {
                        sigma_atoms.push(TypedConstraintAtom::new(
                            dense_id,
                            v_key,
                            0,
                            ConstraintOp::Ne,
                            UnitDimension::Dimensionless,
                            val,
                            val,
                            VALID_DAY_MIN,
                            VALID_DAY_MAX,
                        ));
                        deferred_ne.push(DeferredNeConstraint {
                            ne_dense_id: dense_id,
                            lhs_lt_rhs_probe: TypedConstraintAtom::with_flags(
                                SIGMA_NE_PROBE_DENSE_ID,
                                v_key,
                                0,
                                ConstraintOp::Le,
                                UnitDimension::Dimensionless,
                                OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                                f32::NEG_INFINITY,
                                val,
                                VALID_DAY_MIN,
                                VALID_DAY_MAX,
                            ),
                            rhs_lt_lhs_probe: TypedConstraintAtom::with_flags(
                                SIGMA_NE_PROBE_DENSE_ID,
                                v_key,
                                0,
                                ConstraintOp::Ge,
                                UnitDimension::Dimensionless,
                                OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_LO,
                                val,
                                f32::INFINITY,
                                VALID_DAY_MIN,
                                VALID_DAY_MAX,
                            ),
                        });
                    }
                }
            }
            (ScalarOperand::Decimal(c), op, ScalarOperand::Var(v)) => {
                let v_key = var_to_sigma_key[v];
                let val = literal_f32(*c);
                match op {
                    ScalarOp::Lt => sigma_atoms.push(TypedConstraintAtom::with_flags(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_LO,
                        val,
                        f32::INFINITY,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Le => sigma_atoms.push(TypedConstraintAtom::with_flags(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        OP_FLAG_SINGLE_VALUED,
                        val,
                        f32::INFINITY,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Eq => sigma_atoms.push(TypedConstraintAtom::new(
                        dense_id,
                        v_key,
                        0,
                        ConstraintOp::Eq,
                        UnitDimension::Dimensionless,
                        val,
                        val,
                        VALID_DAY_MIN,
                        VALID_DAY_MAX,
                    )),
                    ScalarOp::Ne => {
                        sigma_atoms.push(TypedConstraintAtom::new(
                            dense_id,
                            v_key,
                            0,
                            ConstraintOp::Ne,
                            UnitDimension::Dimensionless,
                            val,
                            val,
                            VALID_DAY_MIN,
                            VALID_DAY_MAX,
                        ));
                        deferred_ne.push(DeferredNeConstraint {
                            ne_dense_id: dense_id,
                            lhs_lt_rhs_probe: TypedConstraintAtom::with_flags(
                                SIGMA_NE_PROBE_DENSE_ID,
                                v_key,
                                0,
                                ConstraintOp::Ge,
                                UnitDimension::Dimensionless,
                                OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_LO,
                                val,
                                f32::INFINITY,
                                VALID_DAY_MIN,
                                VALID_DAY_MAX,
                            ),
                            rhs_lt_lhs_probe: TypedConstraintAtom::with_flags(
                                SIGMA_NE_PROBE_DENSE_ID,
                                v_key,
                                0,
                                ConstraintOp::Le,
                                UnitDimension::Dimensionless,
                                OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                                f32::NEG_INFINITY,
                                val,
                                VALID_DAY_MIN,
                                VALID_DAY_MAX,
                            ),
                        });
                    }
                }
            }
            (ScalarOperand::Var(u), op, ScalarOperand::Var(v)) => {
                let u_key = var_to_sigma_key[u];
                let v_key = var_to_sigma_key[v];
                if u_key == v_key {
                    if matches!(op, ScalarOp::Lt | ScalarOp::Ne) {
                        push_self_contradiction(dense_id, &mut sigma_atoms);
                    }
                } else {
                    match op {
                        ScalarOp::Le => {
                            sigma_diffs.push(DifferenceConstraint::unbounded(
                                dense_id, u_key, v_key, 0.0,
                            ));
                        }
                        ScalarOp::Lt => {
                            sigma_atoms.push(TypedConstraintAtom::with_flags(
                                dense_id,
                                u_key,
                                0,
                                ConstraintOp::DiffLe,
                                UnitDimension::Dimensionless,
                                OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                                f32::from_bits(v_key & SAFE_HASH30_MASK),
                                0.0,
                                VALID_DAY_MIN,
                                VALID_DAY_MAX,
                            ));
                        }
                        ScalarOp::Eq => {
                            sigma_diffs.push(DifferenceConstraint::unbounded(
                                dense_id, u_key, v_key, 0.0,
                            ));
                            sigma_diffs.push(DifferenceConstraint::unbounded(
                                dense_id, v_key, u_key, 0.0,
                            ));
                        }
                        ScalarOp::Ne => {
                            deferred_ne.push(DeferredNeConstraint {
                                ne_dense_id: dense_id,
                                lhs_lt_rhs_probe: TypedConstraintAtom::with_flags(
                                    SIGMA_NE_PROBE_DENSE_ID,
                                    u_key,
                                    0,
                                    ConstraintOp::DiffLe,
                                    UnitDimension::Dimensionless,
                                    OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                                    f32::from_bits(v_key & SAFE_HASH30_MASK),
                                    0.0,
                                    VALID_DAY_MIN,
                                    VALID_DAY_MAX,
                                ),
                                rhs_lt_lhs_probe: TypedConstraintAtom::with_flags(
                                    SIGMA_NE_PROBE_DENSE_ID,
                                    v_key,
                                    0,
                                    ConstraintOp::DiffLe,
                                    UnitDimension::Dimensionless,
                                    OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_HI,
                                    f32::from_bits(u_key & SAFE_HASH30_MASK),
                                    0.0,
                                    VALID_DAY_MIN,
                                    VALID_DAY_MAX,
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    let mut scope_slot_keys: BTreeMap<(&str, &str), u32> = BTreeMap::new();
    let mut scope_val_ids: BTreeMap<&str, u32> = BTreeMap::new();
    for (occ_id, sb) in &extracted_scopes {
        let dense_id = occ_to_dense[occ_id];
        let next_slot = (scope_slot_keys.len() as u32) + 1;
        let slot_key = *scope_slot_keys
            .entry((sb.slot.as_str(), sb.dimension.as_str()))
            .or_insert((SIGMA_SCOPE_KEY_BASE | next_slot) & SAFE_HASH30_MASK);
        let next_val = scope_val_ids.len() as u32;
        let val_id = *scope_val_ids
            .entry(sb.value.as_str())
            .or_insert(next_val);

        sigma_atoms.push(TypedConstraintAtom::new(
            dense_id,
            slot_key,
            1,
            ConstraintOp::Eq,
            UnitDimension::Dimensionless,
            val_id as f32,
            val_id as f32,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
    }

    let has_any_constraints =
        !sigma_atoms.is_empty() || !sigma_diffs.is_empty() || !deferred_ne.is_empty();

    if let Some((muc_dense_ids, unsat_kind)) =
        solve_with_sigma_unsat_and_muc(&sigma_atoms, &sigma_diffs, &deferred_ne)?
    {
        let trace = format_unsat_trace(&muc_dense_ids);
        let mut muc_occ_ids: Vec<u64> = muc_dense_ids
            .iter()
            .map(|&d| dense_to_occ[d as usize])
            .collect();
        muc_occ_ids.sort_unstable();
        muc_occ_ids.dedup();

        return Ok(PremiseCheckReport {
            status: PremiseSatStatus::Unsat,
            closure_occ_ids: closure_set.into_iter().collect(),
            muc_occ_ids,
            sigma_trace: Some(trace),
            unsat_kind: Some(unsat_kind),
            unmapped_vars,
            unsupported_occ_ids: unsupported,
        });
    }

    let status = if !unsupported.is_empty() || !has_any_constraints {
        PremiseSatStatus::Unknown
    } else {
        debug_assert!(matches!(
            check_neighborhood_satisfiability(&sigma_atoms, &sigma_diffs),
            SatResult::Sat
        ));
        PremiseSatStatus::SatFragment
    };

    Ok(PremiseCheckReport {
        status,
        closure_occ_ids: closure_set.into_iter().collect(),
        muc_occ_ids: Vec::new(),
        sigma_trace: None,
        unsat_kind: None,
        unmapped_vars,
        unsupported_occ_ids: unsupported,
    })
}

// ---------------------------------------------------------------------------
// Diamond-DAG Verification Frontier Analyzer (Zero Double-Counting)
// ---------------------------------------------------------------------------

/// Epistemic state of a node in the dependency DAG for verification frontier analysis.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FrontierNodeState {
    Checked,
    Open,
    Retry,
    Challenge,
    Refuted,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum BlockerLattice {
    Ready,
    One(usize),
    Many,
}

impl BlockerLattice {
    #[inline]
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Ready, x) | (x, Self::Ready) => x,
            (Self::One(i), Self::One(j)) if i == j => Self::One(i),
            _ => Self::Many,
        }
    }
}

/// Exact 1-action counterfactual impact computed for a dependency-DAG node.
#[derive(Default, Debug, Eq, PartialEq, Clone, Copy)]
pub struct FrontierNodeImpact {
    pub blocked_by_refutation: bool,
    pub under_challenge: bool,
    pub actionable: bool,
    pub restored: usize,
    pub newly_ready: usize,
}

/// Structural errors returned by [`analyze_frontier_dag`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrontierError {
    SizeMismatch { states_len: usize, deps_len: usize },
    OutOfBoundsDependency { node: usize, dep: usize },
    CyclicGraph,
    UnknownTargetOccurrence(u64),
}

impl fmt::Display for FrontierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch {
                states_len,
                deps_len,
            } => write!(
                f,
                "frontier state slice ({states_len}) != dependency slice ({deps_len})"
            ),
            Self::OutOfBoundsDependency { node, dep } => {
                write!(f, "node {node} depends on out-of-bounds index {dep}")
            }
            Self::CyclicGraph => write!(f, "dependency graph contains a directed cycle"),
            Self::UnknownTargetOccurrence(id) => {
                write!(f, "unknown target occurrence ID {id} in frontier request")
            }
        }
    }
}

impl std::error::Error for FrontierError {}

/// Compute exact 1-step verification impact (`restored`, `newly_ready`) across an arbitrary
/// dependency DAG in $O(V + E)$ topological time without double-counting diamond reconvergence.
pub fn analyze_frontier_dag(
    states: &[FrontierNodeState],
    deps: &[Vec<usize>],
) -> Result<Vec<FrontierNodeImpact>, FrontierError> {
    analyze_frontier_dag_selected(states, deps, |_| true)
}

/// Compute exact 1-step verification impact counting only nodes satisfying `include(idx)`.
pub fn analyze_frontier_dag_selected(
    states: &[FrontierNodeState],
    deps: &[Vec<usize>],
    include: impl Fn(usize) -> bool,
) -> Result<Vec<FrontierNodeImpact>, FrontierError> {
    use FrontierNodeState::*;
    let n = states.len();
    if deps.len() != n {
        return Err(FrontierError::SizeMismatch {
            states_len: n,
            deps_len: deps.len(),
        });
    }

    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut dedup_deps: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    let mut in_degree = vec![0usize; n];

    for (i, raw_prereqs) in deps.iter().enumerate() {
        let mut prereqs = raw_prereqs.clone();
        prereqs.sort_unstable();
        prereqs.dedup();
        in_degree[i] = prereqs.len();
        if prereqs.is_empty() {
            queue.push_back(i);
        }
        for &p in &prereqs {
            if p >= n {
                return Err(FrontierError::OutOfBoundsDependency { node: i, dep: p });
            }
            rev[p].push(i);
        }
        dedup_deps.push(prereqs);
    }

    let mut info = vec![FrontierNodeImpact::default(); n];
    let mut needs = vec![BlockerLattice::Ready; n];
    let mut visited = 0usize;

    while let Some(i) = queue.pop_front() {
        visited += 1;
        let mut required = BlockerLattice::Ready;
        let mut dead = false;
        let mut review = false;

        for &p in &dedup_deps[i] {
            dead |= info[p].blocked_by_refutation || states[p] == Refuted;
            review |= info[p].under_challenge || states[p] == Challenge;
            required = required.merge(needs[p]);
        }

        info[i].blocked_by_refutation = dead;
        info[i].under_challenge = review;

        if !dead && states[i] != Refuted {
            if let (BlockerLattice::One(blocker_idx), true) = (required, include(i)) {
                if states[i] == Checked {
                    info[blocker_idx].restored += 1;
                } else {
                    info[blocker_idx].newly_ready += 1;
                }
            }
            if states[i] != Checked {
                info[i].actionable = required == BlockerLattice::Ready;
                required = required.merge(BlockerLattice::One(i));
            }
        }

        needs[i] = required;
        for &dependent in &rev[i] {
            in_degree[dependent] -= 1;
            if in_degree[dependent] == 0 {
                queue.push_back(dependent);
            }
        }
    }

    if visited != n {
        return Err(FrontierError::CyclicGraph);
    }
    Ok(info)
}

/// Ranked actionable item returned by [`compute_corpus_frontier`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierActionItem {
    pub occ_id: u64,
    pub doc_id: String,
    pub role: OccurrenceRole,
    pub action_kind: &'static str,
    pub restored: usize,
    pub newly_ready: usize,
}

/// Corpus-level frontier analysis report combining diamond-DAG impact with Sigma vacuous gating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierReport {
    pub actions: Vec<FrontierActionItem>,
    pub vacuous_occ_ids: Vec<u64>,
    pub threatened_occ_ids: Vec<u64>,
    pub unsupported_occ_ids: Vec<u64>,
}

/// Analyze a [`GeniusCorpus`] dependency DAG (optionally scoped to `targets` and their ancestors)
/// to prioritize which single open/challenged/retryable lemma unlocks the most conclusions.
pub fn compute_corpus_frontier(
    corpus: &GeniusCorpus,
    targets: &[u64],
    limit: usize,
) -> Result<FrontierReport, FrontierError> {
    use FrontierNodeState::*;
    let keys: Vec<u64> = corpus.occurrence_ids();
    let id_to_idx: BTreeMap<u64, usize> = keys
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();

    let mut deps = vec![Vec::new(); keys.len()];
    let mut states = Vec::with_capacity(keys.len());
    let mut retired = vec![false; keys.len()];
    let mut unsupported = vec![false; keys.len()];

    for (i, &occ_id) in keys.iter().enumerate() {
        let occ = corpus.get_occurrence(occ_id).unwrap();
        for edge in corpus.outgoing_edges(occ_id) {
            if edge.kind.is_premise_closure() {
                let dep_idx = *id_to_idx
                    .get(&edge.to_occ)
                    .ok_or(FrontierError::OutOfBoundsDependency {
                        node: i,
                        dep: usize::MAX,
                    })?;
                deps[i].push(dep_idx);
            }
        }

        retired[i] = corpus.is_tombstoned(occ_id) || occ.is_local();
        unsupported[i] =
            retired[i] || (occ.uncertainty_flags & ALL_PROOF_DISQUALIFYING_FLAGS != 0);

        let state = if corpus.has_outcome(occ_id, EvidenceOutcome::CounterexampleFound) {
            Refuted
        } else if corpus.has_outcome(occ_id, EvidenceOutcome::Challenged) {
            Challenge
        } else if !unsupported[i]
            && (occ.is_hypothesis() || corpus.is_formally_verified_fresh(occ_id))
        {
            Checked
        } else if corpus.has_outcome(occ_id, EvidenceOutcome::EnvFailureRetryable) {
            Retry
        } else {
            Open
        };
        states.push(state);
    }

    let mut selected = vec![targets.is_empty(); keys.len()];
    let mut walk = Vec::with_capacity(targets.len());
    for &t in targets {
        let idx = *id_to_idx
            .get(&t)
            .ok_or(FrontierError::UnknownTargetOccurrence(t))?;
        walk.push(idx);
    }
    while let Some(idx) = walk.pop() {
        if !std::mem::replace(&mut selected[idx], true) {
            walk.extend_from_slice(&deps[idx]);
        }
    }

    let mut vacuous_occ_ids = Vec::new();
    for (i, &occ_id) in keys.iter().enumerate() {
        if selected[i] && !retired[i] && is_claim_vacuous(corpus, occ_id) {
            vacuous_occ_ids.push(occ_id);
            retired[i] = true;
            unsupported[i] = true;
        }
    }

    let mut rev = vec![Vec::new(); keys.len()];
    for (i, row) in deps.iter().enumerate() {
        for &p in row {
            rev[p].push(i);
        }
    }
    let mut prop_q: Vec<usize> = (0..keys.len()).filter(|&i| retired[i]).collect();
    while let Some(i) = prop_q.pop() {
        unsupported[i] = true;
        for &dep_i in &rev[i] {
            if !std::mem::replace(&mut retired[dep_i], true) {
                prop_q.push(dep_i);
            }
        }
    }

    let impacts = analyze_frontier_dag_selected(&states, &deps, |i| {
        selected[i]
            && !retired[i]
            && corpus.get_occurrence(keys[i]).unwrap().role != OccurrenceRole::TableCell
    })?;

    let mut agenda = Vec::new();
    let mut threatened_occ_ids = Vec::new();
    for (i, imp) in impacts.iter().enumerate() {
        if !selected[i] || corpus.is_tombstoned(keys[i]) {
            continue;
        }
        if imp.blocked_by_refutation || imp.under_challenge {
            threatened_occ_ids.push(keys[i]);
        }
        if imp.actionable && !retired[i] && !unsupported[i] {
            agenda.push(i);
        }
    }

    agenda.sort_by_key(|&i| {
        let imp = impacts[i];
        (
            std::cmp::Reverse((
                imp.restored + imp.newly_ready,
                imp.restored,
                states[i] == Challenge,
                states[i] == Retry,
            )),
            keys[i],
        )
    });
    if limit > 0 && agenda.len() > limit {
        agenda.truncate(limit);
    }

    let actions = agenda
        .into_iter()
        .map(|i| {
            let occ = corpus.get_occurrence(keys[i]).unwrap();
            let imp = impacts[i];
            let action_kind = match states[i] {
                Retry => "retry",
                Challenge => "resolve",
                _ => "check",
            };
            FrontierActionItem {
                occ_id: keys[i],
                doc_id: occ.doc_id.clone(),
                role: occ.role,
                action_kind,
                restored: imp.restored,
                newly_ready: imp.newly_ready,
            }
        })
        .collect();

    let unsupported_occ_ids = (0..keys.len())
        .filter(|&i| selected[i] && unsupported[i])
        .map(|i| keys[i])
        .collect();

    Ok(FrontierReport {
        actions,
        vacuous_occ_ids,
        threatened_occ_ids,
        unsupported_occ_ids,
    })
}

// ---------------------------------------------------------------------------
// Pack-to-Pack Context Drift Bridge with `crate::federated::epistemic_diff`
// ---------------------------------------------------------------------------

/// Pack-to-pack epistemic & transitive premise-closure drift report combining
/// Babelea Sigma's [`EpistemicDiffReport`] with [`compute_claim_context_sha256`].
#[derive(Clone, Debug)]
pub struct CorpusContextDriftReport {
    pub added_documents: Vec<String>,
    pub removed_documents: Vec<String>,
    pub retained_documents: Vec<String>,
    /// Retained live occurrences whose transitive `context_sha256` changed between snapshots.
    pub context_drifted_occ_ids: Vec<u64>,
    /// Retained verified occurrences whose `context_sha256` remained unchanged.
    pub preserved_verified_occ_ids: Vec<u64>,
    /// Previously verified occurrences invalidated by premise drift, removal, or tombstoning.
    pub invalidated_verified_occ_ids: Vec<u64>,
    /// Underlying $O(N)$ streaming Sigma epistemic diff report.
    pub epistemic_diff: EpistemicDiffReport,
}

fn corpus_to_epistemic_records<T: Tokenizer>(
    corpus: &GeniusCorpus,
    tokenizer: &T,
) -> Vec<TypedEpistemicRecord> {
    corpus
        .occurrence_ids()
        .into_iter()
        .enumerate()
        .map(|(dense_idx, occ_id)| {
            let occ = corpus.get_occurrence(occ_id).unwrap();
            let is_live = !corpus.is_tombstoned(occ_id);
            let trust_tier = if corpus.is_formally_verified_fresh(occ_id) {
                TrustTier::L3
            } else if corpus.has_outcome(occ_id, EvidenceOutcome::ReproducedUnderScope) {
                TrustTier::L2
            } else if occ.uncertainty_flags == 0
                && !corpus.has_outcome(occ_id, EvidenceOutcome::CounterexampleFound)
            {
                TrustTier::L1
            } else {
                TrustTier::L0
            };
            let mut rec = TypedEpistemicRecord::new_live(
                occ_id,
                dense_idx as u32,
                tokenizer.encode_text(&occ.text),
            );
            rec.is_live = is_live;
            rec.title = Some(format!("{}:{:?}", occ.doc_id, occ.role));
            rec.text = Some(occ.text.clone());
            rec.sidecar = FactEpistemicSidecar {
                trust_tier,
                origin_domain_bloom: 1,
                subject_hash: Some(fnv1a(occ.doc_id.as_bytes())),
                relation_hash: Some(occ_id),
                single_valued: true,
            };
            rec
        })
        .collect()
}

/// Compare two [`GeniusCorpus`] generations, combining `crate::federated::epistemic_diff`
/// with transitive `context_sha256` invalidation analysis.
pub fn diff_corpus_context_epistemic<T: Tokenizer>(
    old_corpus: &GeniusCorpus,
    new_corpus: &GeniusCorpus,
    tokenizer: &T,
) -> CorpusContextDriftReport {
    let old_docs: BTreeSet<String> = old_corpus.document_ids();
    let new_docs: BTreeSet<String> = new_corpus.document_ids();

    let old_records = corpus_to_epistemic_records(old_corpus, tokenizer);
    let new_records = corpus_to_epistemic_records(new_corpus, tokenizer);
    let epistemic_diff =
        EpistemicDiffEngine::new().diff_typed_records(&old_records, &new_records, Some(tokenizer));

    let old_ids: BTreeSet<u64> = old_corpus.occurrence_ids().into_iter().collect();
    let new_ids: BTreeSet<u64> = new_corpus.occurrence_ids().into_iter().collect();

    let mut context_drifted_occ_ids = Vec::new();
    let mut preserved_verified_occ_ids = Vec::new();
    let mut invalidated_verified_occ_ids = Vec::new();

    for &occ_id in &old_ids {
        let was_verified = old_corpus.is_formally_verified_fresh(occ_id)
            || old_corpus.has_outcome(occ_id, EvidenceOutcome::ReproducedUnderScope);
        let old_ctx = compute_claim_context_sha256(old_corpus, occ_id).ok();

        if !new_ids.contains(&occ_id) || new_corpus.is_tombstoned(occ_id) {
            if was_verified {
                invalidated_verified_occ_ids.push(occ_id);
            }
            continue;
        }

        let new_ctx = compute_claim_context_sha256(new_corpus, occ_id).ok();
        let drifted = old_ctx != new_ctx;
        if drifted && !old_corpus.is_tombstoned(occ_id) {
            context_drifted_occ_ids.push(occ_id);
        }
        if was_verified {
            if drifted || !new_corpus.is_verified_against_live_context(occ_id) {
                invalidated_verified_occ_ids.push(occ_id);
            } else {
                preserved_verified_occ_ids.push(occ_id);
            }
        }
    }

    CorpusContextDriftReport {
        added_documents: new_docs.difference(&old_docs).cloned().collect(),
        removed_documents: old_docs.difference(&new_docs).cloned().collect(),
        retained_documents: old_docs.intersection(&new_docs).cloned().collect(),
        context_drifted_occ_ids,
        preserved_verified_occ_ids,
        invalidated_verified_occ_ids,
        epistemic_diff,
    }
}
