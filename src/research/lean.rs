//! Lean 4 lexical & structural analyzer with transitive `Requires` taint propagation (Issue #4).
//!
//! Capabilities:
//! - Tracks `namespace` (including dotted `namespace A.B`), `section`, `mutual`, and `end` scopes.
//! - Indexes formal declarations (`theorem`, `lemma`, `def`, `abbrev`, `structure`, `inductive`,
//!   `class`, `axiom`, `constant`, `opaque`, `example`).
//! - Ignores `--` line comments, nested `/- ... -/` block comments, character literals, ordinary
//!   `"..."` string literals, and `r#"..."#` raw strings, while recursively scanning `s!"..."`,
//!   `m!"..."`, and `f!"..."` string-interpolation expressions (`{expr}`).
//! - Flags unproven proof holes (`sorry`, `admit`, `sorryAx` -> [`UNPROVED_HOLE`]) and
//!   audit-required axioms/escapes (`axiom`, `constant`, `opaque`, `extern`, `implemented_by`,
//!   `native_decide` -> [`UNTRUSTED_AXIOM`]).
//! - Transitively propagates taint (`UNPROVED_HOLE | UNTRUSTED_AXIOM | UNRESOLVED_REF`) across
//!   resolved [`DependencyKind::Requires`] edges so tainted theorems are never `proof_eligible`.

use super::ir::{
    DependencyEdge, DependencyKind, Occurrence, OccurrenceRole, ResearchDocIR, PROOF_LOCAL,
    STRUCTURE_VERSION, UNPROVED_HOLE, UNRESOLVED_REF, UNTRUSTED_AXIOM,
};
use crate::serve::bproof::hash256;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Extractor identifier recorded in [`ResearchDocIR::extractor_id`] for Lean 4 sources.
pub const LEAN_EXTRACTOR_ID: &str = "research-lean/1";

/// Maximum string-interpolation nesting depth (`s!"...{s!"..."}..."`).
const MAX_INTERP_DEPTH: usize = 64;

fn try_consume_char_literal(s: &str) -> Result<Option<&str>, &'static str> {
    if !s.starts_with('\'') {
        return Ok(None);
    }
    let mut chars = s[1..].chars();
    match chars.next() {
        Some('\\') => {
            let digits = match chars.next() {
                Some('x') => 2,
                Some('u') => 4,
                Some('n' | 'r' | 't' | '\\' | '\'' | '"' | '0') => 0,
                _ => return Ok(None),
            };
            for _ in 0..digits {
                if !chars.next().is_some_and(|v| v.is_ascii_hexdigit()) {
                    return Ok(None);
                }
            }
            if chars.next() == Some('\'') {
                Ok(Some(chars.as_str()))
            } else {
                Ok(None)
            }
        }
        Some('\n' | '\r' | '\'') | None => Ok(None),
        Some(_) => {
            if chars.next() == Some('\'') {
                Ok(Some(chars.as_str()))
            } else {
                Ok(None)
            }
        }
    }
}

fn try_consume_raw_string(s: &str) -> Result<Option<&str>, &'static str> {
    if !s.starts_with('r') {
        return Ok(None);
    }
    let after_r = &s[1..];
    let hashes = after_r.bytes().take_while(|&b| b == b'#').count();
    let rest = &after_r[hashes..];
    if !rest.starts_with('"') {
        return Ok(None);
    }
    let body = &rest[1..];
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'"'
            && pos + 1 + hashes <= bytes.len()
            && bytes[pos + 1..pos + 1 + hashes].iter().all(|&b| b == b'#')
        {
            return Ok(Some(&body[pos + 1 + hashes..]));
        }
        pos += 1;
    }
    Err("unclosed Lean raw string literal")
}

/// Lexical scanner producing non-comment tokens while redacting opaque string contents and
/// descending into `{...}` expressions inside `s!"..."` / `m!"..."` / `f!"..."` interpolations.
fn scan<'a>(mut s: &'a str, out: &mut Vec<&'a str>, depth: usize) -> Result<&'a str, &'static str> {
    if depth > MAX_INTERP_DEPTH {
        return Err("Lean string interpolation nesting limit exceeded");
    }
    let mut braces = 0usize;
    let mut comments = 0usize;
    while let Some(c) = s.chars().next() {
        if s.starts_with("/-") {
            comments += 1;
            s = &s[2..];
            continue;
        }
        if comments > 0 {
            if s.starts_with("-/") {
                comments -= 1;
                s = &s[2..];
            } else {
                if c == '\n' && depth == 0 {
                    out.push("\n");
                }
                s = &s[c.len_utf8()..];
            }
            continue;
        }
        if s.starts_with("--") {
            s = &s[s.find('\n').unwrap_or(s.len())..];
            continue;
        }

        // Lean French-quote identifier `«...»`
        if c == '«' {
            let after_open = &s[c.len_utf8()..];
            let close_off = after_open
                .find('»')
                .ok_or("unclosed «...» identifier in Lean source")?;
            let end = c.len_utf8() + close_off + '»'.len_utf8();
            out.push(&s[..end]);
            s = &s[end..];
            continue;
        }

        // Raw string literal `r#"..."#` / `r"..."`
        if c == 'r' {
            if let Some(after_raw) = try_consume_raw_string(s)? {
                out.push("\"\"");
                s = after_raw;
                continue;
            }
        }

        // Character literal `'a'` / `'\n'` (falling back to 1-char prime/tick token on `(f + g)'`).
        if c == '\'' {
            if let Some(after_char) = try_consume_char_literal(s)? {
                out.push("''");
                s = after_char;
                continue;
            }
            out.push(&s[..1]);
            s = &s[1..];
            continue;
        }

        if c == '"' {
            let interpolate = matches!(out.last(), Some(&"s!" | &"m!" | &"f!"));
            out.push("\"\"");
            s = &s[1..];
            loop {
                let ch = s.chars().next().ok_or("unclosed Lean string literal")?;
                s = &s[ch.len_utf8()..];
                match ch {
                    '"' => break,
                    '\\' => {
                        let esc = s.chars().next().ok_or("unclosed Lean string escape")?;
                        s = &s[esc.len_utf8()..];
                    }
                    '{' if interpolate && s.starts_with('{') => {
                        s = &s[1..];
                    }
                    '{' if interpolate => {
                        out.push("{");
                        s = scan(s, out, depth + 1)?;
                        out.push("}");
                    }
                    _ => {}
                }
            }
            continue;
        }

        if depth > 0 {
            if c == '{' {
                braces += 1;
            } else if c == '}' {
                if braces == 0 {
                    return Ok(&s[1..]);
                }
                braces -= 1;
            }
        }

        if c.is_whitespace() {
            if c == '\n' && depth == 0 {
                out.push("\n");
            }
            s = &s[c.len_utf8()..];
            continue;
        }

        let is_ident_char = |v: char| v.is_alphanumeric() || "_'!?".contains(v);
        let n = if s.starts_with(":=") || s.starts_with("@[") {
            2
        } else if is_ident_char(c) {
            s.find(|v: char| !is_ident_char(v) && v != '.')
                .unwrap_or(s.len())
        } else {
            c.len_utf8()
        };
        out.push(&s[..n]);
        s = &s[n..];
    }

    if comments != 0 || depth != 0 {
        return Err("unclosed block comment or string interpolation in Lean source");
    }
    Ok(s)
}

/// Extract free identifier references from a declaration's header + body tokens while binding
/// declaration-level parameters (`(x : T)`, `{x : T}`, `[inst : C]`, `⦃x : T⦄`) so shadowed
/// parameter names never create false external dependencies.
fn extract_free_references<'a>(words: &[&'a str], header_len: usize) -> Vec<&'a str> {
    let mut bound = BTreeSet::new();
    let mut refs = Vec::new();
    let mut i = 0usize;
    while i < header_len && matches!(words[i], "(" | "{" | "[" | "⦃") {
        let mut level = 1usize;
        let mut j = i + 1;
        let mut colon = None;
        while j < header_len && level > 0 {
            match words[j] {
                "(" | "{" | "[" | "⦃" => level += 1,
                ")" | "}" | "]" | "⦄" => level -= 1,
                ":" if level == 1 && colon.is_none() => colon = Some(j),
                _ => {}
            }
            j += 1;
        }
        let names_end = colon.unwrap_or(if words[i] == "[" {
            i + 1
        } else {
            j.saturating_sub(1)
        });
        refs.extend(
            words[names_end..j]
                .iter()
                .copied()
                .filter(|w| !bound.contains(w)),
        );
        bound.extend(words[i + 1..names_end].iter().copied());
        i = j;
    }
    refs.extend(words[i..].iter().copied().filter(|w| !bound.contains(w)));
    refs
}

fn classify_decl_role(keyword: &str) -> Option<OccurrenceRole> {
    match keyword {
        "theorem" => Some(OccurrenceRole::Theorem),
        "lemma" => Some(OccurrenceRole::Lemma),
        "axiom" | "constant" | "opaque" => Some(OccurrenceRole::Assumption),
        "def" | "abbrev" | "structure" | "inductive" | "class" => Some(OccurrenceRole::Definition),
        "example" => Some(OccurrenceRole::Proof),
        _ => None,
    }
}

fn is_decl_modifier(word: &str) -> bool {
    matches!(
        word,
        "private" | "protected" | "noncomputable" | "unsafe" | "partial" | "scoped" | "local"
    )
}

/// Parse a single `.lean` source file into [`ResearchDocIR`] with intra-file `Requires` resolution
/// and transitive taint propagation.
pub fn parse_lean_file(doc_id: &str, source: &str) -> Result<ResearchDocIR, String> {
    let mut docs = analyze_lean_project(&[(doc_id, source)])?;
    Ok(docs.remove(0))
}

/// Analyze a multi-file Lean 4 project (`&[(doc_id, source)]`), resolving cross-file and
/// namespace-scoped `Requires` edges and transitively propagating `UNPROVED_HOLE`,
/// `UNTRUSTED_AXIOM`, and `UNRESOLVED_REF` taint flags.
pub fn analyze_lean_project(files: &[(&str, &str)]) -> Result<Vec<ResearchDocIR>, String> {
    let mut names: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut refs: BTreeMap<u64, (Vec<String>, Vec<&str>)> = BTreeMap::new();
    let mut flags: BTreeMap<u64, u16> = BTreeMap::new();
    let mut docs = Vec::with_capacity(files.len());

    for &(path, source) in files {
        let mut doc = ResearchDocIR {
            doc_id: path.replace('\\', "/"),
            source_sha256: hash256(source.as_bytes()),
            extracted_sha256: [0u8; 32],
            extractor_id: LEAN_EXTRACTOR_ID.to_string(),
            structure_version: STRUCTURE_VERSION,
            extracted: String::new(),
            occurrences: Vec::new(),
            edges: Vec::new(),
        };

        let mut toks = Vec::new();
        scan(source, &mut toks, 0).map_err(|e| format!("{}: {e}", doc.doc_id))?;

        let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
        for line in toks.split(|s| *s == "\n").filter(|l| !l.is_empty()) {
            let first = line
                .iter()
                .copied()
                .find(|s| !is_decl_modifier(s))
                .unwrap_or("");
            let structural = matches!(first, "namespace" | "section" | "mutual" | "end");
            if structural
                || classify_decl_role(first).is_some()
                || matches!(
                    first,
                    "@[" | "import" | "open" | "variable" | "#" | "instance"
                )
            {
                blocks.push(Vec::new());
            }
            blocks.last_mut().unwrap().extend(line);
            if structural || (first == "@[" && line.last() == Some(&"]")) {
                blocks.push(Vec::new());
            }
        }

        let mut scope_stack: Vec<(&str, String)> = Vec::new();
        let mut pending_flags: u16 = 0;
        let mut decls: Vec<(String, Vec<String>, Vec<&str>)> = Vec::new();

        for block in blocks.into_iter().filter(|b| !b.is_empty()) {
            let mod_skip = block.iter().take_while(|s| is_decl_modifier(s)).count();
            let command = &block[mod_skip..];
            if command.is_empty() {
                continue;
            }
            if command[0] != "@[" && classify_decl_role(command[0]).is_none() {
                pending_flags = 0;
            }

            match command[0] {
                "namespace" => {
                    let raw_ns = command.get(1).copied().unwrap_or("_");
                    for seg in raw_ns.split('.').filter(|s| !s.is_empty()) {
                        scope_stack.push(("namespace", seg.to_string()));
                    }
                    continue;
                }
                "section" | "mutual" => {
                    let raw_sec = command.get(1).copied().unwrap_or("_");
                    scope_stack.push((command[0], raw_sec.to_string()));
                    continue;
                }
                "end" => {
                    if let Some(&raw_target) = command.get(1) {
                        for seg in raw_target.rsplit('.').filter(|s| !s.is_empty()) {
                            let (_, popped) = scope_stack
                                .pop()
                                .ok_or_else(|| format!("{}: unmatched `end {raw_target}`", doc.doc_id))?;
                            if popped != seg {
                                return Err(format!(
                                    "{}: mismatched `end {raw_target}` (expected `{popped}`)",
                                    doc.doc_id
                                ));
                            }
                        }
                    } else {
                        scope_stack
                            .pop()
                            .ok_or_else(|| format!("{}: unmatched `end`", doc.doc_id))?;
                    }
                    continue;
                }
                _ => {}
            }

            // Detect `@[extern ...]` and `@[implemented_by ...]` attributes either standalone
            // or inline ahead of modifiers/declarations.
            if block
                .iter()
                .take_while(|s| classify_decl_role(s).is_none())
                .any(|s| *s == "@[")
                && block
                    .iter()
                    .take_while(|s| classify_decl_role(s).is_none())
                    .any(|s| matches!(*s, "extern" | "implemented_by"))
            {
                pending_flags |= UNTRUSTED_AXIOM;
            }

            let Some(decl_pos) = block.iter().position(|w| classify_decl_role(w).is_some()) else {
                if block[0] == "@[" && block.last() != Some(&"]") {
                    pending_flags = 0;
                }
                continue;
            };

            let b = &block[decl_pos..];
            let role = classify_decl_role(b[0]).unwrap();
            let decl_name = if role == OccurrenceRole::Proof {
                ""
            } else {
                *b.get(1)
                    .ok_or_else(|| format!("{}: missing Lean declaration name", doc.doc_id))?
            };

            let mut f = std::mem::take(&mut pending_flags);
            if role == OccurrenceRole::Assumption {
                // `axiom`, `constant`, `opaque`
                f |= UNTRUSTED_AXIOM;
            }
            if role == OccurrenceRole::Proof {
                // `example`
                f |= PROOF_LOCAL;
            }

            let mut paren_level = 0i32;
            let mut header_cut = b.len();
            for (idx, &token) in b.iter().enumerate() {
                let tail = token.rsplit('.').next().unwrap_or(token);
                match tail {
                    "sorry" | "admit" | "sorryAx" => f |= UNPROVED_HOLE,
                    "native_decide" => f |= UNTRUSTED_AXIOM,
                    "(" | "{" | "[" | "⦃" => paren_level += 1,
                    ")" | "}" | "]" | "⦄" => paren_level -= 1,
                    ":=" | "where" | "|" if paren_level == 0 => header_cut = header_cut.min(idx),
                    _ => {}
                }
            }

            let skip = if role == OccurrenceRole::Proof { 1 } else { 2 };
            if header_cut < skip {
                return Err(format!("{}: invalid Lean declaration header", doc.doc_id));
            }

            let start = doc.extracted.len();
            doc.extracted.push_str(&b[..header_cut].join(" "));
            let end = doc.extracted.len();
            if end > u32::MAX as usize {
                return Err(format!("{}: extracted Lean buffer exceeds 4 GiB", doc.doc_id));
            }
            doc.extracted.push('\n');

            let ns_parts: Vec<String> = scope_stack
                .iter()
                .filter(|s| s.0 == "namespace")
                .map(|s| s.1.clone())
                .collect();

            decls.push((
                decl_name.to_string(),
                ns_parts,
                extract_free_references(&b[skip..], header_cut - skip),
            ));
            doc.occurrences.push(Occurrence {
                occ_id: 0,
                byte_span: (start as u32, end as u32),
                role,
                scope_path: scope_stack.iter().map(|s| s.1.clone()).collect(),
                uncertainty_flags: f,
            });
        }

        if !scope_stack.is_empty() {
            return Err(format!(
                "{}: unclosed Lean namespace or section at EOF",
                doc.doc_id
            ));
        }

        doc.extracted_sha256 = hash256(doc.extracted.as_bytes());
        for (idx, (decl_name, mut ns_parts, free_words)) in decls.into_iter().enumerate() {
            let id = doc.occurrences[idx]
                .identity(&doc)
                .ok_or_else(|| format!("{}: invalid Lean occurrence span", doc.doc_id))?;
            doc.occurrences[idx].occ_id = id;

            if !decl_name.is_empty() {
                if decl_name.contains('.') {
                    for seg in decl_name.split('.') {
                        ns_parts.push(seg.to_string());
                    }
                    // Register full qualified path and every suffix (`B.foo`, `foo`).
                    for k in 0..ns_parts.len() {
                        let suffix = ns_parts[k..].join(".");
                        names.entry(suffix).or_default().insert(id);
                    }
                    ns_parts.pop();
                } else {
                    names.entry(decl_name.clone()).or_default().insert(id);
                    for k in 0..ns_parts.len() {
                        let suffix = format!("{}.{decl_name}", ns_parts[k..].join("."));
                        names.entry(suffix).or_default().insert(id);
                    }
                }
            }

            flags.insert(id, doc.occurrences[idx].uncertainty_flags);
            refs.insert(id, (ns_parts, free_words));
        }
        docs.push(doc);
    }

    // Resolve `Requires` edges across namespaces and files (innermost namespace prefix first).
    for d in &mut docs {
        for o in &d.occurrences {
            let id = o.occ_id;
            let (ns_parts, free_words) = &refs[&id];
            let mut deps = BTreeSet::new();
            for &w in free_words {
                let mut resolved: Option<&BTreeSet<u64>> = None;
                for depth in (1..=ns_parts.len()).rev() {
                    let candidate = format!("{}.{w}", ns_parts[..depth].join("."));
                    if let Some(ids) = names.get(&candidate) {
                        resolved = Some(ids);
                        break;
                    }
                }
                if resolved.is_none() {
                    resolved = names.get(w);
                }
                if let Some(ids) = resolved {
                    if ids.len() > 1 {
                        *flags.get_mut(&id).unwrap() |= UNRESOLVED_REF;
                    } else {
                        deps.extend(ids.iter().copied());
                    }
                }
            }
            deps.remove(&id);
            for to_occ in deps {
                d.edges.push(DependencyEdge {
                    from_occ: id,
                    to_occ,
                    kind: DependencyKind::Requires,
                });
            }
        }
    }

    // Monotone fixed-point taint propagation across `Requires` edges (terminates even on cycles).
    let mut callers: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for edge in docs.iter().flat_map(|d| &d.edges) {
        if edge.kind == DependencyKind::Requires {
            callers.entry(edge.to_occ).or_default().push(edge.from_occ);
        }
    }
    let mut queue: VecDeque<u64> = flags.keys().copied().collect();
    while let Some(id) = queue.pop_front() {
        let taint = flags[&id] & (UNPROVED_HOLE | UNTRUSTED_AXIOM | UNRESOLVED_REF);
        if taint == 0 {
            continue;
        }
        if let Some(dependents) = callers.get(&id) {
            for &caller in dependents {
                let entry = flags.get_mut(&caller).unwrap();
                if (*entry | taint) != *entry {
                    *entry |= taint;
                    queue.push_back(caller);
                }
            }
        }
    }

    for o in docs.iter_mut().flat_map(|d| &mut d.occurrences) {
        o.uncertainty_flags = flags[&o.occ_id];
    }

    Ok(docs)
}
