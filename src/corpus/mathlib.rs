//! Issue `#17`: Lean 4 / Mathlib4 (`Apache-2.0`) Batch Repository Indexer & Trusted
//! `lean` Kernel `#print axioms` Verification Receipt Runner (`src/corpus/mathlib.rs`).
//!
//! ## Capabilities & Soundness Invariants
//! 1. **Repository & `import` DAG Indexer**:
//!    - Parses `lean-toolchain`, `lakefile.lean`, and `lakefile.toml`.
//!    - Maps `.lean` source paths to canonical Lean 4 module names (`Mathlib.Algebra.Group.Basic`).
//!    - Uses a nested-comment-aware (`/- ... -/` and `-- ...`) and string-literal-aware zero-dep
//!      scanner to extract `import` DAG edges, topological build order, and fully-qualified
//!      `namespace`-scoped declarations (`theorem`, `lemma`, `def`, `axiom`, etc.) into a
//!      cryptographically committed [`MathlibShardManifest`].
//! 2. **Trusted Kernel Axiom Auditor ([`KernelAxiomAuditor`])**:
//!    - Generates a temporary isolated harness (`import <Module>\n#print axioms <DeclName>\n`),
//!      executes a configurable `lean` binary with bounded stdout/stderr capture and wall-clock
//!      timeout, and parses `#print axioms` output.
//!    - Issues [`FormalKernelOutcome::FormalPass`] **only** when exit status is `0`, no compiler/kernel
//!      error occurred, the exact target declaration was confirmed printed, and every listed axiom
//!      belongs to [`STANDARD_LEAN4_AXIOMS`] (`propext`, `Quot.sound`, `Classical.choice`) plus any
//!      explicit non-`sorryAx` allowlist (`sorryAx` is unconditionally rejected).

use crate::corpus::{
    update_len_prefixed, CorpusTrustBaselineEntry, LicenseProvenance,
};
use crate::serve::bproof::{hash256, hex_encode_32, Hasher256};
use crate::serve::JsonVal;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Standard foundational Lean 4 axioms permitted in Mathlib4 formal proofs.
pub const STANDARD_LEAN4_AXIOMS: [&str; 3] = ["Classical.choice", "Quot.sound", "propext"];

/// Unconditionally forbidden incomplete-proof axiom in Lean 4 (`sorry`).
pub const FORBIDDEN_SORRY_AXIOM: &str = "sorryAx";

/// Default maximum combined stdout/stderr capture size for a `lean` kernel invocation (256 KiB).
pub const DEFAULT_LEAN_MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Default wall-clock timeout for a single `#print axioms` kernel audit (30 seconds).
pub const DEFAULT_LEAN_AUDIT_TIMEOUT: Duration = Duration::from_secs(30);

const MANIFEST_COMMIT_DOMAIN: &[u8] = b"BABELEA-MATHLIB4-SHARD-MANIFEST-V1\0";
const AXIOM_RECEIPT_DOMAIN: &[u8] = b"BABELEA-LEAN4-AXIOM-RECEIPT-V1\0";

static HARNESS_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors returned by the Lean 4 / Mathlib4 indexer and kernel auditor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MathlibError {
    /// Filesystem read/write error.
    Io(String),
    /// Invalid or missing `lean-toolchain` / `lakefile.lean` / `lakefile.toml`.
    InvalidProjectConfig(String),
    /// Invalid `.lean` file path or unsafe Lean module / declaration identifier.
    InvalidIdentifier(String),
    /// Import graph contains a cycle among internal modules.
    ImportCycleDetected { cycle_modules: Vec<String> },
    /// Spawning the `lean` kernel subprocess failed.
    KernelProcessSpawn(String),
}

impl fmt::Display for MathlibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "Lean/Mathlib I/O error: {msg}"),
            Self::InvalidProjectConfig(msg) => write!(f, "invalid Lean project config: {msg}"),
            Self::InvalidIdentifier(msg) => write!(f, "invalid Lean identifier: {msg}"),
            Self::ImportCycleDetected { cycle_modules } => write!(
                f,
                "cycle detected in Lean import DAG involving: {}",
                cycle_modules.join(" -> ")
            ),
            Self::KernelProcessSpawn(msg) => {
                write!(f, "failed to spawn Lean kernel process: {msg}")
            }
        }
    }
}

impl std::error::Error for MathlibError {}

/// A `lean_lib` library target declared in `lakefile.lean` or `lakefile.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeLibTarget {
    pub name: String,
    pub src_dir: Option<String>,
    pub roots: Vec<String>,
}

/// An upstream `require` dependency declared in `lakefile.lean` or `lakefile.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeDependency {
    pub name: String,
    pub git_url: Option<String>,
    pub rev: Option<String>,
}

/// Parsed Lake package specification (`lakefile.lean` or `lakefile.toml`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakePackageSpec {
    pub package_name: String,
    pub default_targets: Vec<String>,
    pub lean_libs: Vec<LakeLibTarget>,
    pub dependencies: Vec<LakeDependency>,
}

/// Declaration kind extracted from a `.lean` module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeanDeclKind {
    Theorem,
    Lemma,
    Def,
    Abbrev,
    Axiom,
    Opaque,
    Structure,
    Class,
    Inductive,
}

impl LeanDeclKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Theorem => "theorem",
            Self::Lemma => "lemma",
            Self::Def => "def",
            Self::Abbrev => "abbrev",
            Self::Axiom => "axiom",
            Self::Opaque => "opaque",
            Self::Structure => "structure",
            Self::Class => "class",
            Self::Inductive => "inductive",
        }
    }
}

/// One Lean 4 declaration (`theorem`, `lemma`, `def`, `axiom`, ...) indexed from source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanDeclarationRecord {
    /// Owning canonical module name (e.g. `"Mathlib.Algebra.Group.Basic"`).
    pub module_name: String,
    /// Fully-qualified Lean declaration name including active `namespace` scopes (e.g. `"Monoid.mul_one"`).
    pub decl_name: String,
    /// Unqualified local identifier (`"mul_one"`).
    pub short_name: String,
    /// Kind of Lean declaration.
    pub kind: LeanDeclKind,
    /// Compact normalized type signature header (up to `:=` or `where`).
    pub signature: String,
    /// 1-based starting line number in the `.lean` file.
    pub line: usize,
    /// Syntactic pre-flag indicating whether the raw `sorry` token appeared in the declaration's body/file scope.
    pub contains_syntactic_sorry: bool,
}

/// Indexed metadata for a single `.lean` source module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanModuleRecord {
    /// Canonical dot-separated Lean module name (e.g. `"Mathlib.Algebra.Group.Basic"`).
    pub module_name: String,
    /// Normalized forward-slash relative file path (e.g. `"Mathlib/Algebra/Group/Basic.lean"`).
    pub rel_path: String,
    /// SHA-256 digest of the raw `.lean` source bytes.
    pub source_sha256: [u8; 32],
    /// Direct `import` module names declared at the top of this module.
    pub imports: Vec<String>,
    /// Number of declarations extracted from this module.
    pub declaration_count: usize,
    /// Whether any non-comment `sorry` token was observed anywhere in this file.
    pub file_contains_syntactic_sorry: bool,
}

/// Deterministic `import` dependency graph across a Lean 4 / Mathlib4 repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanImportDag {
    /// Every indexed module mapped to all of its declared `import` targets (including external/Std/Init imports).
    pub all_imports_by_module: BTreeMap<String, Vec<String>>,
    /// Every indexed module mapped strictly to internal dependencies present in the indexed shard.
    pub internal_dependencies: BTreeMap<String, Vec<String>>,
    /// Reverse adjacency map: `dependency_module -> [dependent_modules_that_import_it]`.
    pub reverse_dependents: BTreeMap<String, Vec<String>>,
}

impl LeanImportDag {
    /// Build an `import` DAG from indexed [`LeanModuleRecord`] entries.
    pub fn from_modules(modules: &[LeanModuleRecord]) -> Self {
        let known: BTreeSet<&str> = modules.iter().map(|m| m.module_name.as_str()).collect();
        let mut all_imports_by_module = BTreeMap::new();
        let mut internal_dependencies: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut reverse_dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for m in modules {
            reverse_dependents
                .entry(m.module_name.clone())
                .or_default();
            let mut all_sorted = m.imports.clone();
            all_sorted.sort();
            all_sorted.dedup();

            let mut internal = Vec::new();
            for imp in &all_sorted {
                if known.contains(imp.as_str()) {
                    internal.push(imp.clone());
                    reverse_dependents
                        .entry(imp.clone())
                        .or_default()
                        .push(m.module_name.clone());
                }
            }
            all_imports_by_module.insert(m.module_name.clone(), all_sorted);
            internal_dependencies.insert(m.module_name.clone(), internal);
        }

        for deps in reverse_dependents.values_mut() {
            deps.sort();
            deps.dedup();
        }

        Self {
            all_imports_by_module,
            internal_dependencies,
            reverse_dependents,
        }
    }

    /// Compute a deterministic topological build order (dependencies before dependents),
    /// returning `Err(cycle_modules)` if the internal `import` graph is cyclic.
    pub fn topological_order(&self) -> Result<Vec<String>, Vec<String>> {
        let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
        for (module, deps) in &self.internal_dependencies {
            in_degree.insert(module.as_str(), deps.len());
        }

        // Min-heap / ordered queue via BTreeSet for deterministic lexicographical tie-breaking.
        let mut ready: BTreeSet<&str> = in_degree
            .iter()
            .filter_map(|(&m, &deg)| if deg == 0 { Some(m) } else { None })
            .collect();

        let mut order = Vec::with_capacity(in_degree.len());
        while let Some(&next_mod) = ready.iter().next() {
            ready.remove(next_mod);
            order.push(next_mod.to_string());
            if let Some(dependents) = self.reverse_dependents.get(next_mod) {
                for dep_mod in dependents {
                    if let Some(deg) = in_degree.get_mut(dep_mod.as_str()) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(dep_mod.as_str());
                        }
                    }
                }
            }
        }

        if order.len() != in_degree.len() {
            let cycle_participants: Vec<String> = in_degree
                .into_iter()
                .filter_map(|(m, deg)| if deg > 0 { Some(m.to_string()) } else { None })
                .collect();
            return Err(cycle_participants);
        }

        Ok(order)
    }

    /// Compute all transitive internal dependencies of `module_name`.
    pub fn transitive_internal_dependencies(&self, module_name: &str) -> BTreeSet<String> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        if let Some(direct) = self.internal_dependencies.get(module_name) {
            for d in direct {
                if visited.insert(d.clone()) {
                    queue.push_back(d.clone());
                }
            }
        }
        while let Some(cur) = queue.pop_front() {
            if let Some(next) = self.internal_dependencies.get(&cur) {
                for d in next {
                    if visited.insert(d.clone()) {
                        queue.push_back(d.clone());
                    }
                }
            }
        }
        visited
    }
}

/// Complete batch shard manifest for an indexed Lean 4 / Mathlib4 (`Apache-2.0`) repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MathlibShardManifest {
    pub package_name: String,
    pub lean_toolchain: String,
    pub provenance: LicenseProvenance,
    pub lake_spec: LakePackageSpec,
    pub modules: Vec<LeanModuleRecord>,
    pub declarations: Vec<LeanDeclarationRecord>,
    pub import_dag: LeanImportDag,
    pub topological_module_order: Vec<String>,
    pub manifest_sha256: [u8; 32],
}

impl MathlibShardManifest {
    /// Lowercase 64-hex-character SHA-256 commitment digest of this manifest.
    pub fn manifest_sha256_hex(&self) -> String {
        hex_encode_32(&self.manifest_sha256)
    }

    /// Serialize summary metadata and module/declaration inventory to [`JsonVal`].
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "package_name".to_string(),
            JsonVal::Str(self.package_name.clone()),
        );
        map.insert(
            "lean_toolchain".to_string(),
            JsonVal::Str(self.lean_toolchain.clone()),
        );
        map.insert("provenance".to_string(), self.provenance.to_json());
        map.insert(
            "module_count".to_string(),
            JsonVal::UInt(self.modules.len() as u64),
        );
        map.insert(
            "declaration_count".to_string(),
            JsonVal::UInt(self.declarations.len() as u64),
        );
        map.insert(
            "topological_module_order".to_string(),
            JsonVal::Arr(
                self.topological_module_order
                    .iter()
                    .cloned()
                    .map(JsonVal::Str)
                    .collect(),
            ),
        );
        map.insert(
            "manifest_sha256".to_string(),
            JsonVal::Str(self.manifest_sha256_hex()),
        );
        JsonVal::Obj(map)
    }
}

// ---------------------------------------------------------------------------
// Project Configuration & Module Path Parsers
// ---------------------------------------------------------------------------

/// Parse a `lean-toolchain` file (e.g. `"leanprover/lean4:v4.14.0\n"`).
pub fn parse_lean_toolchain(raw: &str) -> Result<String, MathlibError> {
    let line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| {
            MathlibError::InvalidProjectConfig("lean-toolchain file is empty".to_string())
        })?;
    if line.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(MathlibError::InvalidProjectConfig(format!(
            "invalid whitespace or control characters in lean-toolchain: '{line}'"
        )));
    }
    Ok(line.to_string())
}

/// Parse a Lean 4 `lakefile.lean` specification.
pub fn parse_lakefile_lean(raw: &str) -> Result<LakePackageSpec, MathlibError> {
    let clean = strip_lean_comments_preserve_strings(raw);
    let mut package_name: Option<String> = None;
    let mut default_targets = Vec::new();
    let mut lean_libs = Vec::new();
    let mut dependencies = Vec::new();

    let mut pending_default_attr = false;
    let mut current_lib_idx: Option<usize> = None;

    for raw_line in clean.lines() {
        let t = raw_line.trim();
        if t.is_empty() {
            continue;
        }
        if t.contains("@[default_target]") {
            pending_default_attr = true;
            if t == "@[default_target]" {
                continue;
            }
        }
        let after_attr = t
            .strip_prefix("@[default_target]")
            .map(str::trim)
            .unwrap_or(t);

        if let Some(rest) = after_attr.strip_prefix("package ") {
            if let Some(name) = extract_first_lean_ident_or_quoted(rest) {
                package_name = Some(name);
            }
            pending_default_attr = false;
            current_lib_idx = None;
            continue;
        }

        if let Some(rest) = after_attr.strip_prefix("lean_lib ") {
            if let Some(name) = extract_first_lean_ident_or_quoted(rest) {
                if pending_default_attr {
                    default_targets.push(name.clone());
                }
                let mut src_dir = None;
                if let Some(sd) = extract_inline_string_assignment(rest, "srcDir") {
                    src_dir = Some(sd);
                }
                lean_libs.push(LakeLibTarget {
                    name,
                    src_dir,
                    roots: Vec::new(),
                });
                current_lib_idx = Some(lean_libs.len() - 1);
            }
            pending_default_attr = false;
            continue;
        }

        if let Some(rest) = after_attr.strip_prefix("require ") {
            pending_default_attr = false;
            current_lib_idx = None;
            if let Some(dep) = parse_lake_lean_require_line(rest) {
                dependencies.push(dep);
            }
            continue;
        }

        // Indented `srcDir := "..."` inside a `lean_lib` block.
        if let Some(idx) = current_lib_idx {
            if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
                if let Some(sd) = extract_inline_string_assignment(t, "srcDir") {
                    lean_libs[idx].src_dir = Some(sd);
                }
            } else {
                current_lib_idx = None;
            }
        }
    }

    let pkg = package_name.ok_or_else(|| {
        MathlibError::InvalidProjectConfig("missing `package <name>` in lakefile.lean".to_string())
    })?;

    Ok(LakePackageSpec {
        package_name: pkg,
        default_targets,
        lean_libs,
        dependencies,
    })
}

fn parse_lake_lean_require_line(rest: &str) -> Option<LakeDependency> {
    // Handles both:
    // 1. `require batteries from git "https://..." @ "v4.14.0"`
    // 2. `require "leanprover-community" / "batteries" @ git "v4.14.0"`
    let trimmed = rest.trim();
    let (before_from_or_at, _) = trimmed
        .split_once(" from ")
        .or_else(|| trimmed.split_once(" @ "))
        .unwrap_or((trimmed, ""));

    let dep_name = if before_from_or_at.contains('/') {
        let rhs = before_from_or_at.rsplit('/').next().unwrap_or("");
        extract_first_lean_ident_or_quoted(rhs.trim())?
    } else {
        extract_first_lean_ident_or_quoted(before_from_or_at)?
    };

    let mut git_url = None;
    let mut rev = None;
    if let Some((_, after_git)) = trimmed.split_once("git ") {
        let quoted = collect_double_quoted_literals(after_git);
        if trimmed.contains(" from git ") {
            git_url = quoted.first().cloned();
            rev = quoted.get(1).cloned();
        } else {
            rev = quoted.first().cloned();
        }
    }

    Some(LakeDependency {
        name: dep_name,
        git_url,
        rev,
    })
}

/// Parse a Lean 4 `lakefile.toml` specification.
pub fn parse_lakefile_toml(raw: &str) -> Result<LakePackageSpec, MathlibError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Top,
        LeanLib,
        Require,
        Other,
    }

    let mut section = Section::Top;
    let mut package_name: Option<String> = None;
    let mut default_targets = Vec::new();
    let mut lean_libs: Vec<LakeLibTarget> = Vec::new();
    let mut dependencies: Vec<LakeDependency> = Vec::new();

    for raw_line in raw.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[lean_lib]]" {
            section = Section::LeanLib;
            lean_libs.push(LakeLibTarget {
                name: String::new(),
                src_dir: None,
                roots: Vec::new(),
            });
            continue;
        }
        if line == "[[require]]" {
            section = Section::Require;
            dependencies.push(LakeDependency {
                name: String::new(),
                git_url: None,
                rev: None,
            });
            continue;
        }
        if line.starts_with('[') {
            section = Section::Other;
            continue;
        }

        let Some((k_raw, v_raw)) = line.split_once('=') else {
            continue;
        };
        let key = k_raw.trim();
        let val = v_raw.trim();

        match section {
            Section::Top => match key {
                "name" => package_name = unquote_toml_str(val),
                "defaultTargets" => default_targets = parse_toml_string_array(val),
                _ => {}
            },
            Section::LeanLib => {
                if let Some(lib) = lean_libs.last_mut() {
                    match key {
                        "name" => {
                            if let Some(n) = unquote_toml_str(val) {
                                lib.name = n;
                            }
                        }
                        "srcDir" => lib.src_dir = unquote_toml_str(val),
                        "roots" => lib.roots = parse_toml_string_array(val),
                        _ => {}
                    }
                }
            }
            Section::Require => {
                if let Some(dep) = dependencies.last_mut() {
                    match key {
                        "name" => {
                            if let Some(n) = unquote_toml_str(val) {
                                dep.name = n;
                            }
                        }
                        "git" => dep.git_url = unquote_toml_str(val),
                        "rev" => dep.rev = unquote_toml_str(val),
                        _ => {}
                    }
                }
            }
            Section::Other => {}
        }
    }

    lean_libs.retain(|l| !l.name.is_empty());
    dependencies.retain(|d| !d.name.is_empty());

    let pkg = package_name.ok_or_else(|| {
        MathlibError::InvalidProjectConfig("missing top-level `name = ...` in lakefile.toml".to_string())
    })?;

    Ok(LakePackageSpec {
        package_name: pkg,
        default_targets,
        lean_libs,
        dependencies,
    })
}

/// Convert a relative `.lean` file path (e.g. `Mathlib/Algebra/Group/Basic.lean`)
/// into its canonical dot-separated Lean 4 module name (`Mathlib.Algebra.Group.Basic`).
pub fn path_to_lean_module_name(
    rel_path: &Path,
    src_dir: Option<&Path>,
) -> Result<String, MathlibError> {
    let effective = if let Some(sd) = src_dir {
        rel_path.strip_prefix(sd).unwrap_or(rel_path)
    } else {
        rel_path
    };

    if effective.extension().and_then(|e| e.to_str()) != Some("lean") {
        return Err(MathlibError::InvalidIdentifier(format!(
            "path '{}' does not end with .lean",
            rel_path.display()
        )));
    }

    let without_ext = effective.with_extension("");
    let mut segments = Vec::new();
    for comp in without_ext.components() {
        match comp {
            Component::Normal(os) => {
                let Some(s) = os.to_str() else {
                    return Err(MathlibError::InvalidIdentifier(
                        "non-UTF-8 Lean module path".to_string(),
                    ));
                };
                if s.is_empty() || !is_safe_lean_ident_segment(s) {
                    return Err(MathlibError::InvalidIdentifier(format!(
                        "invalid Lean module path segment '{s}'"
                    )));
                }
                segments.push(s.to_string());
            }
            Component::CurDir => {}
            _ => {
                return Err(MathlibError::InvalidIdentifier(format!(
                    "disallowed relative traversal in Lean module path '{}'",
                    rel_path.display()
                )));
            }
        }
    }

    if segments.is_empty() {
        return Err(MathlibError::InvalidIdentifier(
            "empty Lean module name".to_string(),
        ));
    }

    Ok(segments.join("."))
}

// ---------------------------------------------------------------------------
// Repository & Virtual-File Batch Indexer
// ---------------------------------------------------------------------------

/// Index an on-disk Lean 4 / Mathlib4 repository directory (`lean-toolchain` +
/// `lakefile.lean` or `lakefile.toml` + `.lean` modules) into a [`MathlibShardManifest`].
pub fn index_lean_repository(
    repo_root: &Path,
    attribution_url: Option<&str>,
) -> Result<MathlibShardManifest, MathlibError> {
    let toolchain_path = repo_root.join("lean-toolchain");
    let toolchain_raw = fs::read_to_string(&toolchain_path).map_err(|e| {
        MathlibError::Io(format!(
            "failed to read {}: {e}",
            toolchain_path.display()
        ))
    })?;

    let lakefile_toml_path = repo_root.join("lakefile.toml");
    let lakefile_lean_path = repo_root.join("lakefile.lean");
    let (lakefile_name, lakefile_raw) = if lakefile_toml_path.is_file() {
        (
            "lakefile.toml",
            fs::read_to_string(&lakefile_toml_path)
                .map_err(|e| MathlibError::Io(e.to_string()))?,
        )
    } else if lakefile_lean_path.is_file() {
        (
            "lakefile.lean",
            fs::read_to_string(&lakefile_lean_path)
                .map_err(|e| MathlibError::Io(e.to_string()))?,
        )
    } else {
        return Err(MathlibError::InvalidProjectConfig(format!(
            "neither lakefile.toml nor lakefile.lean found in {}",
            repo_root.display()
        )));
    };

    let mut lean_files: BTreeMap<String, String> = BTreeMap::new();
    collect_lean_files_recursive(repo_root, repo_root, &mut lean_files)?;

    index_lean_virtual_files(
        &toolchain_raw,
        lakefile_name,
        &lakefile_raw,
        &lean_files,
        attribution_url,
    )
}

fn collect_lean_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, String>,
) -> Result<(), MathlibError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| MathlibError::Io(format!("failed to list {}: {e}", dir.display())))?;

    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| MathlibError::Io(e.to_string()))?;
        paths.push(entry.path());
    }
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // Skip hidden/build directories (`.git`, `.lake`, `build`) and `lakefile.lean`.
        if name.starts_with('.') || name == "build" {
            continue;
        }
        if path.is_dir() {
            collect_lean_files_recursive(root, &path, out)?;
        } else if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("lean") {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| MathlibError::Io(e.to_string()))?;
            if rel == Path::new("lakefile.lean") {
                continue;
            }
            let norm_rel = normalize_forward_slashes(rel)?;
            let contents = fs::read_to_string(&path).map_err(|e| {
                MathlibError::Io(format!("failed to read {}: {e}", path.display()))
            })?;
            out.insert(norm_rel, contents);
        }
    }
    Ok(())
}

fn normalize_forward_slashes(rel: &Path) -> Result<String, MathlibError> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => {
                let s = s.to_str().ok_or_else(|| {
                    MathlibError::InvalidIdentifier("non-UTF-8 file path".to_string())
                })?;
                parts.push(s);
            }
            _ => {
                return Err(MathlibError::InvalidIdentifier(format!(
                    "unexpected path component in '{}'",
                    rel.display()
                )));
            }
        }
    }
    Ok(parts.join("/"))
}

/// Index an in-memory virtual map of `.lean` files alongside `lean-toolchain` and
/// `lakefile.lean` / `lakefile.toml` contents into a deterministic [`MathlibShardManifest`].
pub fn index_lean_virtual_files(
    lean_toolchain_raw: &str,
    lakefile_filename: &str,
    lakefile_raw: &str,
    lean_files: &BTreeMap<String, String>,
    attribution_url: Option<&str>,
) -> Result<MathlibShardManifest, MathlibError> {
    let lean_toolchain = parse_lean_toolchain(lean_toolchain_raw)?;
    let lake_spec = if lakefile_filename.ends_with(".toml") {
        parse_lakefile_toml(lakefile_raw)?
    } else {
        parse_lakefile_lean(lakefile_raw)?
    };

    let primary_src_dir: Option<PathBuf> = lake_spec
        .lean_libs
        .iter()
        .find_map(|l| l.src_dir.as_ref().map(PathBuf::from));

    let mut modules = Vec::with_capacity(lean_files.len());
    let mut declarations = Vec::new();

    for (rel_path_str, source) in lean_files {
        if rel_path_str == "lakefile.lean" {
            continue;
        }
        let rel_path = Path::new(rel_path_str);
        let module_name = path_to_lean_module_name(rel_path, primary_src_dir.as_deref())?;
        let source_sha256 = hash256(source.as_bytes());
        let (imports, mut mod_decls, file_has_sorry) = scan_lean_module(&module_name, source);

        let declaration_count = mod_decls.len();
        declarations.append(&mut mod_decls);
        modules.push(LeanModuleRecord {
            module_name,
            rel_path: rel_path_str.clone(),
            source_sha256,
            imports,
            declaration_count,
            file_contains_syntactic_sorry: file_has_sorry,
        });
    }

    modules.sort_by(|a, b| a.module_name.cmp(&b.module_name));
    declarations.sort_by(|a, b| {
        (&a.module_name, a.line, &a.decl_name).cmp(&(&b.module_name, b.line, &b.decl_name))
    });

    let import_dag = LeanImportDag::from_modules(&modules);
    let topological_module_order = import_dag
        .topological_order()
        .map_err(|cycle_modules| MathlibError::ImportCycleDetected { cycle_modules })?;

    let repo_url = attribution_url
        .unwrap_or("https://github.com/leanprover-community/mathlib4")
        .to_string();
    let provenance = LicenseProvenance::apache_2_0(
        repo_url,
        Some(format!("{} ({})", lake_spec.package_name, lean_toolchain)),
    );

    let manifest_sha256 = compute_manifest_sha256(
        &lake_spec.package_name,
        &lean_toolchain,
        &modules,
        &declarations,
        &topological_module_order,
    );

    Ok(MathlibShardManifest {
        package_name: lake_spec.package_name.clone(),
        lean_toolchain,
        provenance,
        lake_spec,
        modules,
        declarations,
        import_dag,
        topological_module_order,
        manifest_sha256,
    })
}

fn compute_manifest_sha256(
    package_name: &str,
    lean_toolchain: &str,
    modules: &[LeanModuleRecord],
    declarations: &[LeanDeclarationRecord],
    topo_order: &[String],
) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(MANIFEST_COMMIT_DOMAIN);
    update_len_prefixed(&mut h, package_name.as_bytes());
    update_len_prefixed(&mut h, lean_toolchain.as_bytes());

    h.update(&(modules.len() as u64).to_le_bytes());
    for m in modules {
        update_len_prefixed(&mut h, m.module_name.as_bytes());
        update_len_prefixed(&mut h, m.rel_path.as_bytes());
        h.update(&m.source_sha256);
        h.update(&(m.imports.len() as u64).to_le_bytes());
        for imp in &m.imports {
            update_len_prefixed(&mut h, imp.as_bytes());
        }
    }

    h.update(&(declarations.len() as u64).to_le_bytes());
    for d in declarations {
        update_len_prefixed(&mut h, d.module_name.as_bytes());
        update_len_prefixed(&mut h, d.decl_name.as_bytes());
        update_len_prefixed(&mut h, d.kind.as_str().as_bytes());
        update_len_prefixed(&mut h, d.signature.as_bytes());
    }

    h.update(&(topo_order.len() as u64).to_le_bytes());
    for mod_name in topo_order {
        update_len_prefixed(&mut h, mod_name.as_bytes());
    }

    h.finalize()
}

// ---------------------------------------------------------------------------
// Nested-Comment-Safe Lean 4 Module Scanner
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeEntryKind {
    Namespace(usize), // number of dot-separated segments pushed
    Section,
}

fn scan_lean_module(
    module_name: &str,
    raw_source: &str,
) -> (Vec<String>, Vec<LeanDeclarationRecord>, bool) {
    let clean = strip_lean_comments_preserve_strings(raw_source);
    let file_has_sorry = contains_standalone_word(&clean, "sorry");

    let mut imports = Vec::new();
    let mut seen_imports = BTreeSet::new();
    let mut declarations: Vec<LeanDeclarationRecord> = Vec::new();
    let mut ns_segments: Vec<String> = Vec::new();
    let mut scope_stack: Vec<(Option<String>, ScopeEntryKind)> = Vec::new();

    let lines: Vec<&str> = clean.lines().collect();
    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let t = raw_line.trim();
        if t.is_empty() {
            continue;
        }

        // 1. Parse `import ...` or `public import ...`
        let import_rest = t
            .strip_prefix("import ")
            .or_else(|| t.strip_prefix("public import "));
        if let Some(rest) = import_rest {
            for tok in rest.split_whitespace() {
                if tok == "all" {
                    continue;
                }
                let cleaned_mod = strip_lean_guillemets(tok);
                if is_valid_lean_dotted_ident(&cleaned_mod)
                    && seen_imports.insert(cleaned_mod.clone())
                {
                    imports.push(cleaned_mod);
                }
            }
            continue;
        }

        // 2. Track `namespace Foo.Bar`, `section Foo`, and `end [Foo.Bar]`
        if let Some(ns_raw) = t.strip_prefix("namespace ") {
            let ns_tok = ns_raw.split_whitespace().next().unwrap_or("");
            let cleaned = strip_lean_guillemets(ns_tok);
            if !cleaned.is_empty() {
                let segs: Vec<String> = cleaned.split('.').map(str::to_string).collect();
                let count = segs.len();
                ns_segments.extend(segs);
                scope_stack.push((Some(cleaned), ScopeEntryKind::Namespace(count)));
            }
            continue;
        }

        if t == "section" || t.starts_with("section ") {
            let sec_name = t
                .strip_prefix("section")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| strip_lean_guillemets(s.split_whitespace().next().unwrap_or("")));
            scope_stack.push((sec_name, ScopeEntryKind::Section));
            continue;
        }

        if t == "end" || t.starts_with("end ") {
            let end_target = t
                .strip_prefix("end")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| strip_lean_guillemets(s.split_whitespace().next().unwrap_or("")));
            pop_lean_scope(&mut ns_segments, &mut scope_stack, end_target.as_deref());
            continue;
        }

        // 3. Strip leading Lean 4 modifiers (`@[...]`, `private`, `protected`, `noncomputable`, `partial`, `unsafe`, `scoped`)
        let stripped_mods = strip_lean_decl_modifiers(t);
        if let Some((kind, after_kw)) = match_lean_decl_keyword(stripped_mods) {
            if let Some((raw_decl_ident, rest_sig)) = split_decl_ident_and_rest(after_kw) {
                let clean_ident = strip_lean_guillemets(raw_decl_ident);
                if is_valid_lean_dotted_ident(&clean_ident) {
                    let full_name = if ns_segments.is_empty() {
                        clean_ident.clone()
                    } else {
                        format!("{}.{}", ns_segments.join("."), clean_ident)
                    };
                    let short_name = clean_ident
                        .rsplit('.')
                        .next()
                        .unwrap_or(&clean_ident)
                        .to_string();

                    // Gather signature across up to 6 continuation lines until `:=` or `where`.
                    let mut sig_buf = rest_sig.trim().to_string();
                    let mut body_window = raw_line.to_string();
                    for &next_line in lines.iter().skip(idx + 1).take(12) {
                        let nt = next_line.trim();
                        if !nt.is_empty() && matches_top_level_boundary(nt) {
                            break;
                        }
                        body_window.push('\n');
                        body_window.push_str(next_line);
                        if !sig_buf.contains(":=") && !contains_standalone_word(&sig_buf, "where") {
                            sig_buf.push(' ');
                            sig_buf.push_str(nt);
                        }
                    }

                    let signature = extract_signature_header(&sig_buf);
                    let contains_syntactic_sorry = contains_standalone_word(&body_window, "sorry");

                    declarations.push(LeanDeclarationRecord {
                        module_name: module_name.to_string(),
                        decl_name: full_name,
                        short_name,
                        kind,
                        signature,
                        line: line_no,
                        contains_syntactic_sorry,
                    });
                }
            }
        }
    }

    (imports, declarations, file_has_sorry)
}

fn pop_lean_scope(
    ns_segments: &mut Vec<String>,
    scope_stack: &mut Vec<(Option<String>, ScopeEntryKind)>,
    end_target: Option<&str>,
) {
    let Some((_, kind)) = scope_stack.pop() else {
        if let Some(target) = end_target {
            let n = target.split('.').count();
            let keep = ns_segments.len().saturating_sub(n);
            ns_segments.truncate(keep);
        }
        return;
    };
    if let ScopeEntryKind::Namespace(seg_count) = kind {
        let keep = ns_segments.len().saturating_sub(seg_count);
        ns_segments.truncate(keep);
    }
}

fn strip_lean_decl_modifiers(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(after_at) = s.strip_prefix("@[") {
            if let Some(end_br) = after_at.find(']') {
                s = &after_at[end_br + 1..];
                continue;
            }
        }
        let mut matched = false;
        for kw in [
            "private ",
            "protected ",
            "noncomputable ",
            "partial ",
            "unsafe ",
            "scoped ",
            "local ",
        ] {
            if let Some(rest) = s.strip_prefix(kw) {
                s = rest;
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    s
}

fn match_lean_decl_keyword(s: &str) -> Option<(LeanDeclKind, &str)> {
    const KEYWORDS: &[(&str, LeanDeclKind)] = &[
        ("theorem ", LeanDeclKind::Theorem),
        ("lemma ", LeanDeclKind::Lemma),
        ("def ", LeanDeclKind::Def),
        ("abbrev ", LeanDeclKind::Abbrev),
        ("axiom ", LeanDeclKind::Axiom),
        ("opaque ", LeanDeclKind::Opaque),
        ("structure ", LeanDeclKind::Structure),
        ("class ", LeanDeclKind::Class),
        ("inductive ", LeanDeclKind::Inductive),
    ];
    for &(kw, kind) in KEYWORDS {
        if let Some(rest) = s.strip_prefix(kw) {
            return Some((kind, rest.trim_start()));
        }
    }
    None
}

fn matches_top_level_boundary(t: &str) -> bool {
    let s = strip_lean_decl_modifiers(t);
    match_lean_decl_keyword(s).is_some()
        || s.starts_with("namespace ")
        || s == "end"
        || s.starts_with("end ")
        || s == "section"
        || s.starts_with("section ")
}

fn split_decl_ident_and_rest(s: &str) -> Option<(&str, &str)> {
    if s.is_empty() {
        return None;
    }
    if s.starts_with("«") {
        let close = s.find("»")?;
        let end_idx = close + "»".len();
        return Some((&s[..end_idx], &s[end_idx..]));
    }
    let end_idx = s
        .find(|c: char| {
            c.is_whitespace() || matches!(c, '(' | '{' | '[' | ':')
        })
        .unwrap_or(s.len());
    if end_idx == 0 {
        return None;
    }
    Some((&s[..end_idx], &s[end_idx..]))
}

fn extract_signature_header(sig_buf: &str) -> String {
    let cutoff = sig_buf
        .find(":=")
        .or_else(|| find_standalone_word_pos(sig_buf, "where"))
        .unwrap_or(sig_buf.len());
    sig_buf[..cutoff]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Strip `--` line comments and nested `/- ... -/` block comments while preserving
/// newlines and `"..."` string literals.
fn strip_lean_comments_preserve_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut in_string = false;

    while i < bytes.len() {
        if block_depth > 0 {
            if bytes[i..].starts_with(b"/-") {
                block_depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"-/") {
                block_depth -= 1;
                out.push(' ');
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                let ch = src[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if i < bytes.len() {
                    let ch2 = src[i..].chars().next().unwrap();
                    out.push(ch2);
                    i += ch2.len_utf8();
                }
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }

        if bytes[i..].starts_with(b"/-") {
            block_depth = 1;
            i += 2;
            continue;
        }

        if bytes[i..].starts_with(b"--") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn contains_standalone_word(haystack: &str, word: &str) -> bool {
    find_standalone_word_pos(haystack, word).is_some()
}

fn find_standalone_word_pos(haystack: &str, word: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(word) {
        let pos = start + rel;
        let before_ok = pos == 0 || !is_ident_continue_byte(bytes[pos - 1]);
        let after_ok = pos + wlen >= bytes.len() || !is_ident_continue_byte(bytes[pos + wlen]);
        if before_ok && after_ok {
            return Some(pos);
        }
        start = pos + 1;
    }
    None
}

fn is_ident_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'\''
}

fn strip_lean_guillemets(s: &str) -> String {
    s.replace(['«', '»'], "")
}

/// Validate a dotted Lean 4 module or declaration identifier for safe code generation
/// in `import <Module>` / `#print axioms <DeclName>`.
pub fn is_valid_lean_dotted_ident(ident: &str) -> bool {
    if ident.is_empty() || ident.len() > 256 {
        return false;
    }
    if ident.contains("--") || ident.contains("/-") || ident.contains("-/") {
        return false;
    }
    ident.split('.').all(is_safe_lean_ident_segment)
}

fn is_safe_lean_ident_segment(seg: &str) -> bool {
    let core = seg
        .strip_prefix('«')
        .and_then(|s| s.strip_suffix('»'))
        .unwrap_or(seg);
    if core.is_empty() {
        return false;
    }
    // Disallow whitespace, control characters, quotes, comments, command prefixes (`#`), and delimiters.
    for ch in core.chars() {
        if ch.is_control()
            || ch.is_whitespace()
            || matches!(
                ch,
                '#' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '`' | ',' | '/' | '\\'
            )
        {
            return false;
        }
    }
    let first = core.chars().next().unwrap();
    first.is_alphabetic() || first == '_'
}

fn extract_first_lean_ident_or_quoted(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if let Some(after_q) = trimmed.strip_prefix('"') {
        let end_q = after_q.find('"')?;
        return Some(after_q[..end_q].trim().to_string());
    }
    if let Some(after_g) = trimmed.strip_prefix('«') {
        let end_g = after_g.find('»')?;
        return Some(after_g[..end_g].trim().to_string());
    }
    let tok = trimmed
        .split(|c: char| c.is_whitespace() || c == '{' || c == '(')
        .next()?;
    let clean = strip_lean_guillemets(tok);
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn extract_inline_string_assignment(s: &str, field: &str) -> Option<String> {
    let pos = s.find(field)?;
    let after = s[pos + field.len()..].trim_start();
    let after_op = after
        .strip_prefix(":=")
        .or_else(|| after.strip_prefix('='))?
        .trim_start();
    let after_q = after_op.strip_prefix('"')?;
    let end_q = after_q.find('"')?;
    Some(after_q[..end_q].to_string())
}

fn collect_double_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(open) = rest.find('"') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find('"') {
            out.push(after[..close].to_string());
            rest = &after[close + 1..];
        } else {
            break;
        }
    }
    out
}

fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quote = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quote = !in_quote;
        } else if b == b'#' && !in_quote {
            return &line[..i];
        }
    }
    line
}

fn unquote_toml_str(val: &str) -> Option<String> {
    let t = val.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Some(inner.to_string())
    } else {
        t.strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .map(str::to_string)
    }
}

fn parse_toml_string_array(val: &str) -> Vec<String> {
    let t = val.trim();
    let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Vec::new();
    };
    inner
        .split(',')
        .filter_map(unquote_toml_str)
        .filter(|s| !s.is_empty())
        .collect()
}

// ---------------------------------------------------------------------------
// Trusted Lean 4 Kernel `#print axioms` Verification Receipt Runner
// ---------------------------------------------------------------------------

/// Deterministic formal verification verdict produced by [`KernelAxiomAuditor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormalKernelOutcome {
    /// Target declaration type-checked cleanly (exit code `0`) and depends exclusively
    /// on approved standard Lean 4 axioms (`propext`, `Quot.sound`, `Classical.choice`,
    /// plus any explicit non-`sorryAx` allowlist).
    FormalPass,
    /// Kernel audit failed due to `sorryAx`, unapproved custom axioms, unknown declaration,
    /// compiler/kernel error, output truncation, or timeout.
    Rejected {
        unapproved_axioms: Vec<String>,
        reason: String,
    },
}

impl FormalKernelOutcome {
    pub fn is_formal_pass(&self) -> bool {
        matches!(self, Self::FormalPass)
    }
}

/// Cryptographically committed `#print axioms` kernel verification receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxiomAuditReceipt {
    pub module_name: String,
    pub decl_name: String,
    pub lean_toolchain: Option<String>,
    pub exit_code: Option<i32>,
    /// Sorted, deduplicated axioms reported by `#print axioms <DeclName>`.
    pub observed_axioms: Vec<String>,
    pub outcome: FormalKernelOutcome,
    /// SHA-256 digest of the temporary `.lean` verification harness executed by `lean`.
    pub harness_sha256: [u8; 32],
    /// SHA-256 digest of the captured `stdout || "\0" || stderr` output stream.
    pub output_sha256: [u8; 32],
    /// Domain-separated SHA-256 commitment binding module, declaration, toolchain,
    /// exit status, harness hash, output hash, observed axioms, and formal verdict.
    pub receipt_commitment_sha256: [u8; 32],
}

impl AxiomAuditReceipt {
    /// Lowercase 64-hex-character SHA-256 commitment digest of this receipt.
    pub fn commitment_hex(&self) -> String {
        hex_encode_32(&self.receipt_commitment_sha256)
    }

    /// Recompute and verify [`Self::receipt_commitment_sha256`] offline.
    pub fn verify_commitment(&self) -> bool {
        let expected = compute_axiom_receipt_commitment(
            &self.module_name,
            &self.decl_name,
            self.lean_toolchain.as_deref(),
            self.exit_code,
            &self.observed_axioms,
            &self.outcome,
            &self.harness_sha256,
            &self.output_sha256,
        );
        self.receipt_commitment_sha256 == expected
    }

    /// Convert this formal kernel receipt into a `TrustLedger` [`CorpusTrustBaselineEntry`].
    ///
    /// - [`FormalKernelOutcome::FormalPass`] -> Tier-3 (`trust_tier = 3`, `10_000` bp).
    /// - [`FormalKernelOutcome::Rejected`] -> Tier-0 (`trust_tier = 0`, `0` bp).
    pub fn to_trust_baseline_entry(&self, attribution_url: &str) -> CorpusTrustBaselineEntry {
        let provenance = LicenseProvenance::apache_2_0(
            attribution_url,
            self.lean_toolchain.clone(),
        );
        match &self.outcome {
            FormalKernelOutcome::FormalPass => CorpusTrustBaselineEntry::new(
                format!("lean4-pass-{}-{}", self.module_name, self.decl_name),
                format!("lean4:{}", self.module_name),
                Some(self.decl_name.clone()),
                3,
                "lean4_kernel_formal_pass",
                10_000,
                format!(
                    "Lean 4 kernel formal_pass for {} (axioms: [{}])",
                    self.decl_name,
                    self.observed_axioms.join(", ")
                ),
                provenance,
            ),
            FormalKernelOutcome::Rejected {
                unapproved_axioms,
                reason,
            } => CorpusTrustBaselineEntry::new(
                format!("lean4-reject-{}-{}", self.module_name, self.decl_name),
                format!("lean4:{}", self.module_name),
                Some(self.decl_name.clone()),
                0,
                "lean4_kernel_check_failed",
                0,
                format!(
                    "Lean 4 kernel rejected {} (unapproved: [{}], reason: {})",
                    self.decl_name,
                    unapproved_axioms.join(", "),
                    reason
                ),
                provenance,
            ),
        }
    }

    /// Serialize this receipt into a deterministic [`JsonVal`].
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "module_name".to_string(),
            JsonVal::Str(self.module_name.clone()),
        );
        map.insert(
            "decl_name".to_string(),
            JsonVal::Str(self.decl_name.clone()),
        );
        map.insert(
            "lean_toolchain".to_string(),
            match &self.lean_toolchain {
                Some(tc) => JsonVal::Str(tc.clone()),
                None => JsonVal::Null,
            },
        );
        map.insert(
            "exit_code".to_string(),
            match self.exit_code {
                Some(code) => JsonVal::Num(f64::from(code)),
                None => JsonVal::Null,
            },
        );
        map.insert(
            "observed_axioms".to_string(),
            JsonVal::Arr(
                self.observed_axioms
                    .iter()
                    .cloned()
                    .map(JsonVal::Str)
                    .collect(),
            ),
        );
        match &self.outcome {
            FormalKernelOutcome::FormalPass => {
                map.insert(
                    "outcome".to_string(),
                    JsonVal::Str("formal_pass".to_string()),
                );
            }
            FormalKernelOutcome::Rejected {
                unapproved_axioms,
                reason,
            } => {
                map.insert(
                    "outcome".to_string(),
                    JsonVal::Str("check_failed".to_string()),
                );
                map.insert(
                    "unapproved_axioms".to_string(),
                    JsonVal::Arr(
                        unapproved_axioms
                            .iter()
                            .cloned()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                );
                map.insert("reason".to_string(), JsonVal::Str(reason.clone()));
            }
        }
        map.insert(
            "harness_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.harness_sha256)),
        );
        map.insert(
            "output_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.output_sha256)),
        );
        map.insert(
            "receipt_commitment_sha256".to_string(),
            JsonVal::Str(self.commitment_hex()),
        );
        JsonVal::Obj(map)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_axiom_receipt_commitment(
    module_name: &str,
    decl_name: &str,
    lean_toolchain: Option<&str>,
    exit_code: Option<i32>,
    observed_axioms: &[String],
    outcome: &FormalKernelOutcome,
    harness_sha256: &[u8; 32],
    output_sha256: &[u8; 32],
) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(AXIOM_RECEIPT_DOMAIN);
    update_len_prefixed(&mut h, module_name.as_bytes());
    update_len_prefixed(&mut h, decl_name.as_bytes());
    match lean_toolchain {
        Some(tc) => {
            h.update(&[1u8]);
            update_len_prefixed(&mut h, tc.as_bytes());
        }
        None => h.update(&[0u8]),
    }
    match exit_code {
        Some(code) => {
            h.update(&[1u8]);
            h.update(&code.to_le_bytes());
        }
        None => h.update(&[0u8]),
    }
    h.update(harness_sha256);
    h.update(output_sha256);
    h.update(&(observed_axioms.len() as u64).to_le_bytes());
    for ax in observed_axioms {
        update_len_prefixed(&mut h, ax.as_bytes());
    }
    match outcome {
        FormalKernelOutcome::FormalPass => {
            h.update(&[1u8]);
        }
        FormalKernelOutcome::Rejected {
            unapproved_axioms,
            reason,
        } => {
            h.update(&[0u8]);
            h.update(&(unapproved_axioms.len() as u64).to_le_bytes());
            for uax in unapproved_axioms {
                update_len_prefixed(&mut h, uax.as_bytes());
            }
            update_len_prefixed(&mut h, reason.as_bytes());
        }
    }
    h.finalize()
}

/// Configuration for [`KernelAxiomAuditor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelAuditorConfig {
    /// Executable path or name of the `lean` binary (or mock command in tests).
    pub lean_bin: PathBuf,
    /// Optional prefix arguments passed before the generated temporary `.lean` file path
    /// (for example `["env", "lean"]` when `lean_bin` is `"lake"`, or script flags in tests).
    pub extra_args: Vec<String>,
    /// Optional working directory for the subprocess.
    pub work_dir: Option<PathBuf>,
    /// Optional `LEAN_PATH` search path colon-separated string.
    pub lean_path_env: Option<String>,
    /// Optional toolchain tag recorded in receipts.
    pub lean_toolchain: Option<String>,
    /// Explicit additional approved axioms beyond [`STANDARD_LEAN4_AXIOMS`].
    /// Note: `sorryAx` is unconditionally ignored/rejected even if listed here.
    pub extra_allowed_axioms: BTreeSet<String>,
    /// Hard cap on captured stdout and stderr bytes.
    pub max_output_bytes: usize,
    /// Hard wall-clock timeout per declaration audit.
    pub timeout: Duration,
    /// Optional directory under which temporary verification harnesses are created.
    pub temp_root: Option<PathBuf>,
}

impl Default for KernelAuditorConfig {
    fn default() -> Self {
        Self {
            lean_bin: PathBuf::from("lean"),
            extra_args: Vec::new(),
            work_dir: None,
            lean_path_env: None,
            lean_toolchain: None,
            extra_allowed_axioms: BTreeSet::new(),
            max_output_bytes: DEFAULT_LEAN_MAX_OUTPUT_BYTES,
            timeout: DEFAULT_LEAN_AUDIT_TIMEOUT,
            temp_root: None,
        }
    }
}

/// Trusted Lean 4 kernel `#print axioms` runner and cryptographic receipt issuer.
#[derive(Clone, Debug)]
pub struct KernelAxiomAuditor {
    config: KernelAuditorConfig,
}

struct TempHarnessGuard {
    dir: PathBuf,
}

impl Drop for TempHarnessGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl KernelAxiomAuditor {
    /// Construct an auditor using default configuration and the given `lean` binary.
    pub fn new(lean_bin: impl Into<PathBuf>) -> Self {
        Self {
            config: KernelAuditorConfig {
                lean_bin: lean_bin.into(),
                ..KernelAuditorConfig::default()
            },
        }
    }

    /// Construct an auditor with explicit [`KernelAuditorConfig`].
    pub fn with_config(config: KernelAuditorConfig) -> Self {
        Self { config }
    }

    /// Return the active configuration.
    pub fn config(&self) -> &KernelAuditorConfig {
        &self.config
    }

    /// Build the exact verification harness source for `(module_name, decl_name)` after
    /// validating both identifiers against Lean code-injection rules.
    pub fn build_verification_harness(
        module_name: &str,
        decl_name: &str,
    ) -> Result<String, MathlibError> {
        let m = module_name.trim();
        let d = decl_name.trim();
        if !is_valid_lean_dotted_ident(m) {
            return Err(MathlibError::InvalidIdentifier(format!(
                "unsafe or invalid Lean module identifier '{module_name}'"
            )));
        }
        if !is_valid_lean_dotted_ident(d) {
            return Err(MathlibError::InvalidIdentifier(format!(
                "unsafe or invalid Lean declaration identifier '{decl_name}'"
            )));
        }
        Ok(format!("import {m}\n#print axioms {d}\n"))
    }

    /// Generate an isolated temporary `.lean` verification harness, invoke the configured
    /// `lean` binary with bounded output capture and timeout, parse `#print axioms`, and
    /// return a SHA-256 committed [`AxiomAuditReceipt`].
    pub fn audit_declaration(
        &self,
        module_name: &str,
        decl_name: &str,
    ) -> Result<AxiomAuditReceipt, MathlibError> {
        let clean_mod = module_name.trim();
        let clean_decl = decl_name.trim();
        let harness_src = Self::build_verification_harness(clean_mod, clean_decl)?;
        let harness_sha256 = hash256(harness_src.as_bytes());

        let base_tmp = self
            .config
            .temp_root
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let harness_dir = base_tmp.join(format!(
            "babelea_lean_audit_{pid}_{seq}_{}",
            &hex_encode_32(&harness_sha256)[..12]
        ));
        fs::create_dir_all(&harness_dir).map_err(|e| {
            MathlibError::Io(format!(
                "failed to create temp harness dir {}: {e}",
                harness_dir.display()
            ))
        })?;
        let _cleanup_guard = TempHarnessGuard {
            dir: harness_dir.clone(),
        };

        let harness_file = harness_dir.join("AuditHarness.lean");
        fs::write(&harness_file, harness_src.as_bytes()).map_err(|e| {
            MathlibError::Io(format!(
                "failed to write temp harness {}: {e}",
                harness_file.display()
            ))
        })?;

        let mut cmd = Command::new(&self.config.lean_bin);
        for arg in &self.config.extra_args {
            cmd.arg(arg);
        }
        cmd.arg(&harness_file);
        if let Some(ref wd) = self.config.work_dir {
            cmd.current_dir(wd);
        }
        if let Some(ref lp) = self.config.lean_path_env {
            cmd.env("LEAN_PATH", lp);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            MathlibError::KernelProcessSpawn(format!(
                "unable to execute '{}': {e}",
                self.config.lean_bin.display()
            ))
        })?;

        let max_cap = self.config.max_output_bytes.max(1024);
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let out_handle = thread::spawn(move || read_pipe_bounded(stdout_pipe, max_cap));
        let err_handle = thread::spawn(move || read_pipe_bounded(stderr_pipe, max_cap));

        let start = Instant::now();
        let mut timed_out = false;
        let exit_code = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.code(),
                Ok(None) => {
                    if start.elapsed() >= self.config.timeout {
                        timed_out = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break None;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(MathlibError::Io(format!(
                        "error waiting on Lean kernel process: {e}"
                    )));
                }
            }
        };

        let (stdout_bytes, stdout_truncated) = out_handle.join().unwrap_or_default();
        let (stderr_bytes, stderr_truncated) = err_handle.join().unwrap_or_default();

        let mut out_hasher = Hasher256::new();
        out_hasher.update(b"BABELEA-LEAN-KERNEL-OUTPUT-V1\0");
        crate::corpus::update_len_prefixed(&mut out_hasher, &stdout_bytes);
        crate::corpus::update_len_prefixed(&mut out_hasher, &stderr_bytes);
        let output_sha256 = out_hasher.finalize();

        let stdout_str = String::from_utf8_lossy(&stdout_bytes);
        let stderr_str = String::from_utf8_lossy(&stderr_bytes);

        let (observed_axioms, outcome) = if timed_out {
            (
                Vec::new(),
                FormalKernelOutcome::Rejected {
                    unapproved_axioms: Vec::new(),
                    reason: format!(
                        "Lean kernel invocation timed out after {:?}",
                        self.config.timeout
                    ),
                },
            )
        } else if stdout_truncated || stderr_truncated {
            (
                Vec::new(),
                FormalKernelOutcome::Rejected {
                    unapproved_axioms: Vec::new(),
                    reason: format!(
                        "Lean kernel output exceeded max_output_bytes ({max_cap} bytes)"
                    ),
                },
            )
        } else {
            parse_print_axioms_output(
                &stdout_str,
                &stderr_str,
                exit_code,
                clean_decl,
                &self.config.extra_allowed_axioms,
            )
        };

        let receipt_commitment_sha256 = compute_axiom_receipt_commitment(
            clean_mod,
            clean_decl,
            self.config.lean_toolchain.as_deref(),
            exit_code,
            &observed_axioms,
            &outcome,
            &harness_sha256,
            &output_sha256,
        );

        Ok(AxiomAuditReceipt {
            module_name: clean_mod.to_string(),
            decl_name: clean_decl.to_string(),
            lean_toolchain: self.config.lean_toolchain.clone(),
            exit_code,
            observed_axioms,
            outcome,
            harness_sha256,
            output_sha256,
            receipt_commitment_sha256,
        })
    }
}

fn read_pipe_bounded<R: Read>(pipe: Option<R>, max_bytes: usize) -> (Vec<u8>, bool) {
    let Some(mut reader) = pipe else {
        return (Vec::new(), false);
    };
    let mut out = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if !truncated {
                    let rem = max_bytes.saturating_sub(out.len());
                    if n <= rem {
                        out.extend_from_slice(&buf[..n]);
                    } else {
                        out.extend_from_slice(&buf[..rem]);
                        truncated = true;
                    }
                }
            }
            Err(_) => break,
        }
    }
    (out, truncated)
}

/// Deterministically parse and verify Lean 4 `#print axioms <target_decl>` output.
///
/// Supports all Lean 4 `#print axioms` output formats:
/// - `'Foo.bar' depends on axioms: [propext, Classical.choice, Quot.sound]` (single-line or multi-line `[...]`)
/// - `'Foo.bar' depends on axioms:\npropext\nClassical.choice` (newline-separated)
/// - `'Foo.bar' does not depend on any axioms` (pure definitional / zero-axiom theorem)
pub fn parse_print_axioms_output(
    stdout: &str,
    stderr: &str,
    exit_code: Option<i32>,
    target_decl: &str,
    extra_allowed_axioms: &BTreeSet<String>,
) -> (Vec<String>, FormalKernelOutcome) {
    let combined = if stderr.is_empty() {
        stdout.to_string()
    } else if stdout.is_empty() {
        stderr.to_string()
    } else {
        format!("{stdout}\n{stderr}")
    };

    if exit_code != Some(0) {
        let preview = summarize_kernel_diagnostic(&combined);
        return (
            Vec::new(),
            FormalKernelOutcome::Rejected {
                unapproved_axioms: Vec::new(),
                reason: format!(
                    "Lean kernel exited with non-zero status {:?}: {preview}",
                    exit_code
                ),
            },
        );
    }

    // Reject if any Lean compiler/kernel `error:` diagnostic appeared even with exit code 0.
    for line in combined.lines() {
        let t = line.trim();
        if t.starts_with("error:") || t.contains(": error:") {
            return (
                Vec::new(),
                FormalKernelOutcome::Rejected {
                    unapproved_axioms: Vec::new(),
                    reason: format!("Lean kernel reported error diagnostic: {t}"),
                },
            );
        }
    }

    let no_axioms_marker = format!("'{target_decl}' does not depend on any axioms");
    let depends_marker = format!("'{target_decl}' depends on axioms:");

    let mut confirmed_decl = false;
    let mut parsed_axioms = BTreeSet::new();

    if combined.contains(&no_axioms_marker) {
        confirmed_decl = true;
    }

    if let Some(pos) = combined.find(&depends_marker) {
        confirmed_decl = true;
        let after = combined[pos + depends_marker.len()..].trim_start();
        if let Some(after_bracket) = after.strip_prefix('[') {
            let Some(close_bracket) = after_bracket.find(']') else {
                return (
                    Vec::new(),
                    FormalKernelOutcome::Rejected {
                        unapproved_axioms: Vec::new(),
                        reason: "malformed `#print axioms` output: unclosed '[' list".to_string(),
                    },
                );
            };
            let list_body = &after_bracket[..close_bracket];
            for item in list_body.split(',') {
                let ax = item.trim();
                if !ax.is_empty() {
                    parsed_axioms.insert(ax.to_string());
                }
            }
        } else {
            // Newline-delimited `#print axioms` format in newer Lean 4 releases.
            for line in after.lines() {
                let t = line.trim();
                if t.is_empty() {
                    if !parsed_axioms.is_empty() {
                        break;
                    }
                    continue;
                }
                if t.starts_with('\'') || t.contains(": ") {
                    break;
                }
                for item in t.split(',') {
                    let ax = item.trim();
                    if !ax.is_empty() {
                        parsed_axioms.insert(ax.to_string());
                    }
                }
            }
            if parsed_axioms.is_empty() {
                return (
                    Vec::new(),
                    FormalKernelOutcome::Rejected {
                        unapproved_axioms: Vec::new(),
                        reason: "malformed `#print axioms` output: empty axiom list after 'depends on axioms:'"
                            .to_string(),
                    },
                );
            }
        }
    }

    if !confirmed_decl {
        return (
            Vec::new(),
            FormalKernelOutcome::Rejected {
                unapproved_axioms: Vec::new(),
                reason: format!(
                    "target declaration '{target_decl}' was not confirmed in `#print axioms` output"
                ),
            },
        );
    }

    let observed_axioms: Vec<String> = parsed_axioms.into_iter().collect();

    // Build effective allowlist: STANDARD_LEAN4_AXIOMS + extra_allowed_axioms,
    // strictly excluding `sorryAx` / `sorry` under all circumstances!
    let mut approved: BTreeSet<&str> = STANDARD_LEAN4_AXIOMS.iter().copied().collect();
    for extra in extra_allowed_axioms {
        let e = extra.trim();
        if !is_forbidden_sorry_axiom(e) && !e.is_empty() {
            approved.insert(e);
        }
    }

    let mut unapproved_axioms = Vec::new();
    let mut saw_sorry = false;
    for ax in &observed_axioms {
        if is_forbidden_sorry_axiom(ax) {
            saw_sorry = true;
            unapproved_axioms.push(ax.clone());
        } else if !approved.contains(ax.as_str()) {
            unapproved_axioms.push(ax.clone());
        }
    }

    if !unapproved_axioms.is_empty() {
        let reason = if saw_sorry {
            format!(
                "incomplete proof rejected: '{target_decl}' depends on `{FORBIDDEN_SORRY_AXIOM}`"
            )
        } else {
            format!(
                "unapproved axioms detected in '{target_decl}': [{}]",
                unapproved_axioms.join(", ")
            )
        };
        return (
            observed_axioms,
            FormalKernelOutcome::Rejected {
                unapproved_axioms,
                reason,
            },
        );
    }

    (observed_axioms, FormalKernelOutcome::FormalPass)
}

fn is_forbidden_sorry_axiom(ax: &str) -> bool {
    ax == FORBIDDEN_SORRY_AXIOM || ax == "sorry" || ax.ends_with(".sorryAx")
}

fn summarize_kernel_diagnostic(s: &str) -> String {
    let first_line = s
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no diagnostic output");
    if first_line.chars().count() <= 160 {
        first_line.to_string()
    } else {
        let mut out: String = first_line.chars().take(160).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_print_axioms_parser_accepts_standard_and_rejects_sorry_and_custom() {
        let extra = BTreeSet::new();

        let (obs, out) = parse_print_axioms_output(
            "'Nat.add_comm' does not depend on any axioms\n",
            "",
            Some(0),
            "Nat.add_comm",
            &extra,
        );
        assert!(obs.is_empty());
        assert_eq!(out, FormalKernelOutcome::FormalPass);

        let (obs2, out2) = parse_print_axioms_output(
            "'Monoid.inv_mul_cancel' depends on axioms: [propext, Classical.choice, Quot.sound]\n",
            "",
            Some(0),
            "Monoid.inv_mul_cancel",
            &extra,
        );
        assert_eq!(obs2, vec!["Classical.choice", "Quot.sound", "propext"]);
        assert_eq!(out2, FormalKernelOutcome::FormalPass);

        let (_, sorry_out) = parse_print_axioms_output(
            "'Conj.fake_proof' depends on axioms: [propext, sorryAx]\n",
            "",
            Some(0),
            "Conj.fake_proof",
            &extra,
        );
        assert_eq!(
            sorry_out,
            FormalKernelOutcome::Rejected {
                unapproved_axioms: vec!["sorryAx".to_string()],
                reason: "incomplete proof rejected: 'Conj.fake_proof' depends on `sorryAx`"
                    .to_string(),
            }
        );

        let (_, custom_out) = parse_print_axioms_output(
            "'NumberTheory.rh_consequence' depends on axioms: [propext, MyAxioms.RiemannHypothesis]\n",
            "",
            Some(0),
            "NumberTheory.rh_consequence",
            &extra,
        );
        match custom_out {
            FormalKernelOutcome::Rejected {
                unapproved_axioms, ..
            } => assert_eq!(unapproved_axioms, vec!["MyAxioms.RiemannHypothesis"]),
            FormalKernelOutcome::FormalPass => panic!("must reject unapproved custom axiom"),
        }
    }
}
