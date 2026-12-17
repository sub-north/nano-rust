// Native port of nanolize.check_scope.inspect_check_scope for Python tests.
use crate::syntax;
use rustpython_ast::{self as ast, Alias, Constant, Expr, Ranged, Stmt};
use rustpython_parser::Parse;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::os::windows::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

const LIMITATIONS: [&str; 3] = [
    "Static imports are review evidence, not proof of executed coverage; dynamic imports and transitive helpers may be missing.",
    "Shared modules do not establish use of every capability owning that file.",
    "No target module, pytest collector, conftest or repository command was executed.",
];
const MAX_NODES: usize = 1000;
const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;

type ScopeResult<T> = Result<T, String>;

fn err<T>(message: impl Into<String>) -> ScopeResult<T> {
    Err(message.into())
}

fn base_name(arg: &str) -> &str {
    arg.rsplit(['/', '\\']).next().unwrap_or(arg)
}

fn windows_absolute(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && matches!(bytes[2], b'/' | b'\\') {
        return true;
    }
    if value.starts_with("\\\\") || value.starts_with("//") {
        // UNC paths are absolute when they have a server/share; Python's Path treats \\x as non-absolute.
        return value.trim_start_matches(['\\', '/']).contains(['\\', '/']);
    }
    false
}

fn split_path_parts(value: &str) -> Vec<&str> {
    value.split(['/', '\\']).collect()
}

fn has_parent_part(value: &str) -> bool {
    split_path_parts(value).iter().any(|part| *part == "..")
}

fn suffix_of(value: &str) -> &str {
    let name = base_name(value);
    match name.rfind('.') {
        Some(index) if index > 0 && index + 1 < name.len() => &name[index..],
        _ => "",
    }
}

fn node_source_suffixes() -> (/*source*/ &'static [&'static str], /*decl*/ &'static [&'static str]) {
    (
        &[".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"],
        &[".d.ts", ".d.mts", ".d.cts"],
    )
}

fn is_node_source(source: &str) -> bool {
    let name = base_name(source);
    let (sources, declarations) = node_source_suffixes();
    if declarations.iter().any(|s| name.ends_with(s) && name.len() > s.len()) {
        return false;
    }
    sources.iter().any(|s| name.ends_with(s) && name.len() > s.len())
}

fn is_node_of_path(path: &str) -> bool {
    let name = base_name(path).to_ascii_lowercase();
    let (sources, declarations) = node_source_suffixes();
    (sources.iter().chain(declarations.iter()))
        .any(|s| name.ends_with(s) && name.len() > s.len())
}

fn is_node_test_name(path: &str) -> bool {
    if !is_node_of_path(path) {
        return false;
    }
    let name = base_name(path);
    name.contains(".test.") || name.contains(".spec.")
}

fn posix_clean(value: &str) -> String {
    let leading = value.starts_with('/');
    let mut parts = vec![];
    for part in value.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        parts.push(part);
    }
    let joined = parts.join("/");
    if leading {
        format!("/{joined}")
    } else if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    }
}

fn directory_posix(directory: &str) -> String {
    let mut parts = vec![];
    for part in directory.split(['/', '\\']) {
        if part.is_empty() || part == "." {
            continue;
        }
        parts.push(part);
    }
    if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

pub fn node_source(node: &Value) -> ScopeResult<String> {
    let Some(node) = node.as_str() else {
        return err("test_nodes must contain repository-local Python node IDs");
    };
    if node.is_empty() || node.contains('\0') || node.contains('\\') {
        return err("test_nodes must contain repository-local Python node IDs");
    }
    let source = node.split("::").next().unwrap_or("");
    if windows_absolute(source)
        || has_parent_part(source)
        || source.contains(':')
        || !(suffix_of(source) == ".py" || is_node_source(source))
    {
        return err("test_nodes must remain inside the repository and name Python files, or TypeScript or JavaScript files");
    }
    if node.split("::").any(|part| part.is_empty()) {
        return err("test_nodes cannot have empty node selectors");
    }
    Ok(posix_clean(source))
}

fn line_of(offsets: &[usize], offset: usize) -> u64 {
    offsets.partition_point(|&start| start <= offset) as u64
}

fn lexical_absolute(base: &Path, value: &str) -> PathBuf {
    let raw = if windows_absolute(value) {
        PathBuf::from(value)
    } else {
        base.join(value)
    };
    let mut parts: Vec<Component> = vec![];
    for component in raw.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(parts.last(), Some(Component::Normal(_))) {
                    parts.pop();
                } else if !matches!(parts.last(), Some(Component::RootDir | Component::Prefix(_))) {
                    parts.push(component);
                }
            }
            other => parts.push(other),
        }
    }
    parts.iter().collect()
}

fn input_path(root: &Path, value: &str) -> ScopeResult<String> {
    let joined = if windows_absolute(value) {
        PathBuf::from(value)
    } else {
        root.join(value)
    };
    let absolute = lexical_absolute(root, value);
    let relative = absolute
        .strip_prefix(root)
        .map_err(|_| "Verification inputs must remain inside the repository".to_owned())?;
    if relative
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return err("Verification inputs cannot traverse parent directories");
    }
    let mut current = root.to_path_buf();
    for part in relative.components() {
        current.push(part);
        if let Ok(meta) = fs::symlink_metadata(&current)
            && (meta.file_type().is_symlink() || meta.file_attributes() & 0x400 != 0)
        {
            let rel = relative.to_string_lossy().replace('\\', "/");
            return err(format!("Verification inputs cannot follow symlinks: {rel}"));
        }
    }
    let exists = fs::metadata(&joined)
        .map(|meta| meta.is_file() || meta.is_dir())
        .unwrap_or(false);
    if !exists {
        return err(format!(
            "Verification input must be an existing file or directory: {}",
            relative.to_string_lossy().replace('\\', "/")
        ));
    }
    Ok(relative.to_string_lossy().replace('\\', "/"))
}

fn read_source(root: &Path, source: &str) -> ScopeResult<String> {
    let source = input_path(root, source)?;
    let path = root.join(&source);
    let metadata = fs::metadata(&path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_SOURCE_BYTES as u64 {
        return err(format!(
            "Test scope source must be a bounded regular file: {source}"
        ));
    }
    let bytes = fs::read(&path).map_err(|e| e.to_string())?;
    String::from_utf8(bytes).map_err(|_| "UnicodeDecodeError".to_owned())
}

#[derive(Clone, Debug)]
enum Lit {
    Str(String),
    Dict(Vec<(Lit, Lit)>),
    List(Vec<Lit>),
    Tuple(Vec<Lit>),
    Num(f64),
    Bool(bool),
    None,
    Other,
}

impl Lit {
    fn as_str(&self) -> Option<&str> {
        if let Lit::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
}

fn literal_eval(expr: &Expr) -> Option<Lit> {
    match expr {
        Expr::Constant(c) => Some(match &c.value {
            Constant::Str(s) => Lit::Str(s.clone()),
            Constant::Int(i) => Lit::Num(i.to_string().parse::<f64>().unwrap_or(0.0)),
            Constant::Float(f) => Lit::Num(*f),
            Constant::Bool(b) => Lit::Bool(*b),
            Constant::None => Lit::None,
            _ => Lit::Other,
        }),
        Expr::List(list) => Some(Lit::List(
            list.elts.iter().map(literal_eval).collect::<Option<Vec<_>>>()?,
        )),
        Expr::Tuple(tuple) => Some(Lit::Tuple(
            tuple.elts.iter().map(literal_eval).collect::<Option<Vec<_>>>()?,
        )),
        Expr::Set(set) => Some(Lit::List(
            set.elts.iter().map(literal_eval).collect::<Option<Vec<_>>>()?,
        )),
        Expr::Dict(dict) => {
            let mut pairs = vec![];
            for (key, value) in dict.keys.iter().zip(&dict.values) {
                // Dict unpacking and non-literal keys are not literal_eval-able.
                let key = literal_eval(key.as_ref()?)?;
                let value = literal_eval(value)?;
                pairs.push((key, value));
            }
            Some(Lit::Dict(pairs))
        }
        Expr::UnaryOp(u) => {
            let value = literal_eval(&u.operand)?;
            let Lit::Num(n) = value else {
                return Some(Lit::Other);
            };
            Some(match u.op {
                ast::UnaryOp::USub => Lit::Num(-n),
                ast::UnaryOp::UAdd => Lit::Num(n),
                _ => Lit::Other,
            })
        }
        _ => None,
    }
}

struct PyModule {
    suite: ast::Suite,
    offsets: Vec<usize>,
}

enum ParsedSource {
    Py(PyModule),
}

fn parse_source(text: &str, source: &str) -> ScopeResult<ParsedSource> {
    if !source.ends_with(".py") {
        return err(format!("Unsupported non-Python test source: {source}"));
    }
    let suite = ast::Suite::parse(text, source).map_err(|_| "SyntaxError".to_owned())?;
    let offsets = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(pos, _)| pos + 1))
        .collect();
    Ok(ParsedSource::Py(PyModule { suite, offsets }))
}

fn collect_calls<'a>(stmts: &'a [Stmt], found: &mut Vec<&'a ast::ExprCall>) {
    fn expr_calls<'a>(expr: &'a Expr, found: &mut Vec<&'a ast::ExprCall>) {
        if let Expr::Call(call) = expr {
            found.push(call);
        }
        match expr {
            Expr::BoolOp(x) => x.values.iter().for_each(|e| expr_calls(e, found)),
            Expr::NamedExpr(x) => {
                expr_calls(&x.target, found);
                expr_calls(&x.value, found);
            }
            Expr::BinOp(x) => {
                expr_calls(&x.left, found);
                expr_calls(&x.right, found);
            }
            Expr::UnaryOp(x) => expr_calls(&x.operand, found),
            Expr::Lambda(x) => expr_calls(&x.body, found),
            Expr::IfExp(x) => {
                expr_calls(&x.test, found);
                expr_calls(&x.body, found);
                expr_calls(&x.orelse, found);
            }
            Expr::Dict(x) => {
                for key in x.keys.iter().flatten() {
                    expr_calls(key, found);
                }
                for value in &x.values {
                    expr_calls(value, found);
                }
            }
            Expr::Set(x) => x.elts.iter().for_each(|e| expr_calls(e, found)),
            Expr::ListComp(x) => {
                expr_calls(&x.elt, found);
                for g in &x.generators {
                    expr_calls(&g.target, found);
                    expr_calls(&g.iter, found);
                    for cond in &g.ifs {
                        expr_calls(cond, found);
                    }
                }
            }
            Expr::SetComp(x) => {
                expr_calls(&x.elt, found);
                for g in &x.generators {
                    expr_calls(&g.target, found);
                    expr_calls(&g.iter, found);
                    for cond in &g.ifs {
                        expr_calls(cond, found);
                    }
                }
            }
            Expr::DictComp(x) => {
                expr_calls(&x.key, found);
                expr_calls(&x.value, found);
                for g in &x.generators {
                    expr_calls(&g.target, found);
                    expr_calls(&g.iter, found);
                    for cond in &g.ifs {
                        expr_calls(cond, found);
                    }
                }
            }
            Expr::GeneratorExp(x) => {
                expr_calls(&x.elt, found);
                for g in &x.generators {
                    expr_calls(&g.target, found);
                    expr_calls(&g.iter, found);
                    for cond in &g.ifs {
                        expr_calls(cond, found);
                    }
                }
            }
            Expr::Await(x) => expr_calls(&x.value, found),
            Expr::Yield(x) => {
                if let Some(v) = &x.value {
                    expr_calls(v, found);
                }
            }
            Expr::YieldFrom(x) => expr_calls(&x.value, found),
            Expr::Compare(x) => {
                expr_calls(&x.left, found);
                for c in &x.comparators {
                    expr_calls(c, found);
                }
            }
            Expr::Call(x) => {
                expr_calls(&x.func, found);
                for arg in &x.args {
                    expr_calls(arg, found);
                }
                for kw in &x.keywords {
                    expr_calls(&kw.value, found);
                }
            }
            Expr::FormattedValue(x) => {
                expr_calls(&x.value, found);
                if let Some(spec) = &x.format_spec {
                    expr_calls(spec, found);
                }
            }
            Expr::JoinedStr(x) => x.values.iter().for_each(|e| expr_calls(e, found)),
            Expr::Constant(_) | Expr::Name(_) => {}
            Expr::Attribute(x) => expr_calls(&x.value, found),
            Expr::Subscript(x) => {
                expr_calls(&x.value, found);
                expr_calls(&x.slice, found);
            }
            Expr::Starred(x) => expr_calls(&x.value, found),
            Expr::List(x) => x.elts.iter().for_each(|e| expr_calls(e, found)),
            Expr::Tuple(x) => x.elts.iter().for_each(|e| expr_calls(e, found)),
            Expr::Slice(x) => {
                if let Some(v) = &x.lower {
                    expr_calls(v, found);
                }
                if let Some(v) = &x.upper {
                    expr_calls(v, found);
                }
                if let Some(v) = &x.step {
                    expr_calls(v, found);
                }
            }
        }
    }
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(x) => {
                for d in &x.decorator_list {
                    expr_calls(d, found);
                }
                for arg in x.args.posonlyargs.iter().chain(&x.args.args) {
                    if let Some(d) = &arg.default {
                        expr_calls(d, found);
                    }
                }
                collect_calls(&x.body, found);
            }
            Stmt::AsyncFunctionDef(x) => {
                for d in &x.decorator_list {
                    expr_calls(d, found);
                }
                collect_calls(&x.body, found);
            }
            Stmt::ClassDef(x) => {
                for d in &x.decorator_list {
                    expr_calls(d, found);
                }
                for base in &x.bases {
                    expr_calls(base, found);
                }
                collect_calls(&x.body, found);
            }
            Stmt::Return(x) => {
                if let Some(v) = &x.value {
                    expr_calls(v, found);
                }
            }
            Stmt::Delete(x) => x.targets.iter().for_each(|e| expr_calls(e, found)),
            Stmt::Assign(x) => {
                for t in &x.targets {
                    expr_calls(t, found);
                }
                expr_calls(&x.value, found);
            }
            Stmt::AugAssign(x) => {
                expr_calls(&x.target, found);
                expr_calls(&x.value, found);
            }
            Stmt::AnnAssign(x) => {
                expr_calls(&x.target, found);
                expr_calls(&x.annotation, found);
                if let Some(v) = &x.value {
                    expr_calls(v, found);
                }
            }
            Stmt::For(x) => {
                expr_calls(&x.iter, found);
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
            }
            Stmt::AsyncFor(x) => {
                expr_calls(&x.iter, found);
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
            }
            Stmt::While(x) => {
                expr_calls(&x.test, found);
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
            }
            Stmt::If(x) => {
                expr_calls(&x.test, found);
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
            }
            Stmt::With(x) => {
                for item in &x.items {
                    expr_calls(&item.context_expr, found);
                }
                collect_calls(&x.body, found);
            }
            Stmt::AsyncWith(x) => {
                for item in &x.items {
                    expr_calls(&item.context_expr, found);
                }
                collect_calls(&x.body, found);
            }
            Stmt::Match(x) => {
                expr_calls(&x.subject, found);
                for case in &x.cases {
                    if let Some(guard) = &case.guard {
                        expr_calls(guard, found);
                    }
                    collect_calls(&case.body, found);
                }
            }
            Stmt::Raise(x) => {
                if let Some(exc) = &x.exc {
                    expr_calls(exc, found);
                }
                if let Some(cause) = &x.cause {
                    expr_calls(cause, found);
                }
            }
            Stmt::Try(x) => {
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
                collect_calls(&x.finalbody, found);
                for handler in &x.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    if let Some(t) = &h.type_ {
                        expr_calls(t, found);
                    }
                    collect_calls(&h.body, found);
                }
            }
            Stmt::TryStar(x) => {
                collect_calls(&x.body, found);
                collect_calls(&x.orelse, found);
                collect_calls(&x.finalbody, found);
                for handler in &x.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    if let Some(t) = &h.type_ {
                        expr_calls(t, found);
                    }
                    collect_calls(&h.body, found);
                }
            }
            Stmt::Assert(x) => {
                expr_calls(&x.test, found);
                if let Some(msg) = &x.msg {
                    expr_calls(msg, found);
                }
            }
            Stmt::Expr(x) => expr_calls(&x.value, found),
            _ => {}
        }
    }
}

fn aliases(root: &Path) -> BTreeMap<String, String> {
    let mut found: BTreeMap<String, Option<String>> = BTreeMap::new();
    let setup = root.join("setup.py");
    if setup.is_file() {
        let parsed = read_source(root, "setup.py")
            .ok()
            .and_then(|text| ast::Suite::parse(&text, "setup.py").ok());
        if let Some(suite) = parsed {
            let mut constants = HashMap::<String, Lit>::new();
            for stmt in &suite {
                if let Stmt::Assign(assign) = stmt
                    && let Some(value) = literal_eval(&assign.value)
                {
                    for target in &assign.targets {
                        if let Expr::Name(name) = target {
                            constants.insert(name.id.to_string(), value.clone());
                        }
                    }
                }
            }
            let mut calls = vec![];
            collect_calls(&suite, &mut calls);
            for call in calls {
                let setup_name = match &*call.func {
                    Expr::Name(name) => Some(name.id.as_str()),
                    Expr::Attribute(attr) => Some(attr.attr.as_str()),
                    _ => None,
                };
                if setup_name != Some("setup") {
                    continue;
                }
                for keyword in &call.keywords {
                    if keyword.arg.as_deref() != Some("package_dir") {
                        continue;
                    }
                    let value = if let Expr::Name(name) = &keyword.value {
                        constants.get(name.id.as_str()).cloned()
                    } else {
                        literal_eval(&keyword.value)
                    };
                    if let Some(Lit::Dict(pairs)) = value {
                        for (key, value) in pairs {
                            if let Some(key) = key.as_str() {
                                found.insert(key.to_owned(), value.as_str().map(str::to_owned));
                            }
                        }
                    }
                }
            }
        }
    }
    let pyproject = root.join("pyproject.toml");
    if pyproject.is_file()
        && let Ok(text) = read_source(root, "pyproject.toml")
        && let Ok(parsed) = toml::from_str::<toml::Table>(&text)
        && let Some(tool) = parsed.get("tool").and_then(toml::Value::as_table)
        && let Some(setuptools) = tool.get("setuptools").and_then(toml::Value::as_table)
        && let Some(table) = setuptools.get("package-dir").and_then(toml::Value::as_table)
    {
        for (key, value) in table {
            found.insert(key.clone(), value.as_str().map(str::to_owned));
        }
    }
    found
        .into_iter()
        .filter(|(key, value)| {
            let key_ok = key.is_empty()
                || (key
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && key.split('.').all(|part| {
                        !part.is_empty()
                            && part
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                            && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    }));
            let Some(value) = value else {
                return false;
            };
            key_ok
                && !windows_absolute(value)
                && !has_parent_part(value)
                && !value.contains('\\')
        })
        .map(|(key, value)| (key, value.unwrap()))
        .collect()
}

fn modules(root: &Path, plan: &Value) -> BTreeMap<String, BTreeSet<String>> {
    let mut result: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut alias_list: BTreeMap<String, String> = BTreeMap::new();
    alias_list.insert(String::new(), "src".to_owned());
    for (key, value) in aliases(root) {
        alias_list.insert(key, value);
    }
    let inventory: Vec<String> = match plan.get("inventory") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        Some(Value::Object(table)) => table.keys().cloned().collect(),
        _ => vec![],
    };
    for source in inventory {
        if !source.ends_with(".py") {
            continue;
        }
        let mut mappings: Vec<(String, String)> = vec![(String::new(), source.clone())];
        for (name, directory) in &alias_list {
            let prefix = format!("{}/", directory_posix(directory).trim_end_matches('/'));
            if source.starts_with(&prefix) {
                mappings.push((name.clone(), source[prefix.len()..].to_owned()));
            }
        }
        for (prefix, filename) in mappings {
            let parts_raw: Vec<&str> = filename.split('/').collect();
            let mut parts: Vec<String> = vec![];
            for (i, part) in parts_raw.iter().enumerate() {
                if i + 1 == parts_raw.len() {
                    let stem = match part.rfind('.') {
                        Some(index) if index > 0 => &part[..index],
                        _ => part,
                    };
                    if !stem.is_empty() {
                        parts.push(stem.to_owned());
                    }
                } else if !part.is_empty() {
                    parts.push((*part).to_owned());
                }
            }
            if parts.last().is_some_and(|p| p == "__init__") {
                parts.pop();
            }
            let mut pieces = vec![];
            if !prefix.is_empty() {
                pieces.push(prefix);
            }
            pieces.extend(parts);
            let module = pieces.join(".");
            if !module.is_empty() {
                result.entry(module).or_default().insert(source.clone());
            }
        }
    }
    result
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ClassEntry {
    Local(usize),
    External(String),
}

#[derive(Clone, Copy)]
enum StmtKindRef<'a> {
    Function(&'a ast::StmtFunctionDef),
    Async(&'a ast::StmtAsyncFunctionDef),
    Class(&'a ast::StmtClassDef),
}

enum Definition<'a> {
    NoBinding,
    BoundNone,
    Bound(StmtKindRef<'a>),
}

#[derive(Clone)]
struct ImportRow {
    module: String,
    lineno: u64,
    conditional: bool,
}

struct ImportScope<'a> {
    offsets: &'a [usize],
    selector: Vec<String>,
    found: bool,
    local_names: HashMap<String, Option<usize>>,
    class_defs: Vec<&'a ast::StmtClassDef>,
    linearizations: HashMap<usize, Vec<ClassEntry>>,
    imports: Vec<ImportRow>,
    suite: &'a ast::Suite,
}

fn bound_statement_names(stmt: &Stmt) -> Vec<String> {
    match stmt {
        Stmt::Assign(assign) => assign
            .targets
            .iter()
            .filter_map(|target| match target {
                Expr::Name(name) => Some(name.id.to_string()),
                _ => None,
            })
            .collect(),
        Stmt::AnnAssign(ann) => match &*ann.target {
            Expr::Name(name) => vec![name.id.to_string()],
            _ => vec![],
        },
        Stmt::Import(import) => import
            .names
            .iter()
            .map(|alias: &Alias| {
                alias
                    .asname
                    .as_ref()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| alias.name.as_str().split('.').next().unwrap_or("").to_owned())
            })
            .collect(),
        Stmt::ImportFrom(import) => import
            .names
            .iter()
            .map(|alias: &Alias| {
                alias
                    .asname
                    .as_ref()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| alias.name.as_str().split('.').next().unwrap_or("").to_owned())
            })
            .collect(),
        _ => vec![],
    }
}

impl<'a> ImportScope<'a> {
    fn new(suite: &'a ast::Suite, offsets: &'a [usize], node_id: &str) -> Self {
        let selector: Vec<String> = node_id
            .split("::")
            .skip(1)
            .map(|part| part.split('[').next().unwrap_or(part).to_owned())
            .collect();
        let mut local_names = HashMap::new();
        let mut class_defs: Vec<&'a ast::StmtClassDef> = vec![];
        for stmt in suite {
            match stmt {
                Stmt::ClassDef(cls) => {
                    let id = class_defs.len();
                    class_defs.push(cls);
                    if local_names.contains_key(cls.name.as_str()) {
                        local_names.insert(cls.name.to_string(), None);
                    } else {
                        local_names.insert(cls.name.to_string(), Some(id));
                    }
                }
                Stmt::Assign(_) | Stmt::AnnAssign(_) | Stmt::Import(_) | Stmt::ImportFrom(_) => {
                    for name in bound_statement_names(stmt) {
                        if local_names.contains_key(&name) {
                            local_names.insert(name, None);
                        }
                    }
                }
                _ => {}
            }
        }
        let found = selector.is_empty();
        Self {
            offsets,
            selector,
            found,
            local_names,
            class_defs,
            linearizations: HashMap::new(),
            imports: vec![],
            suite,
        }
    }

    fn class_id(&mut self, cls: &'a ast::StmtClassDef) -> usize {
        if let Some(index) = self.class_defs.iter().position(|item| std::ptr::eq(*item, cls)) {
            return index;
        }
        let id = self.class_defs.len();
        self.class_defs.push(cls);
        id
    }

    fn class_bases(&self, cls: &'a ast::StmtClassDef) -> Vec<ClassEntry> {
        let mut bases = vec![];
        for base in &cls.bases {
            let local = match base {
                Expr::Name(name) => self.local_names.get(name.id.as_str()).copied().flatten(),
                _ => None,
            };
            match local {
                Some(id) => bases.push(ClassEntry::Local(id)),
                None => bases.push(ClassEntry::External(format!(
                    "external:{}",
                    syntax::unparse_expr(base)
                ))),
            }
        }
        bases
    }

    fn lineage(&mut self, cls: usize, active: &[usize]) -> ScopeResult<Vec<ClassEntry>> {
        if active.contains(&cls) || active.len() >= 128 {
            return err("Cyclic or excessively deep local test-class inheritance");
        }
        if let Some(found) = self.linearizations.get(&cls) {
            return Ok(found.clone());
        }
        let cls_ref = self.class_defs[cls];
        let bases = self.class_bases(cls_ref);
        let mut sequences: Vec<Vec<ClassEntry>> = vec![];
        for base in &bases {
            match base {
                ClassEntry::Local(id) => {
                    let mut next = active.to_vec();
                    next.push(cls);
                    sequences.push(self.lineage(*id, &next)?);
                }
                external => sequences.push(vec![external.clone()]),
            }
        }
        sequences.push(bases);
        let mut result = vec![ClassEntry::Local(cls)];
        while sequences.iter().any(|sequence| !sequence.is_empty()) {
            sequences.retain(|sequence| !sequence.is_empty());
            let first = sequences
                .iter()
                .find(|sequence| {
                    let candidate = &sequence[0];
                    !sequences
                        .iter()
                        .any(|other| other.len() > 1 && other[1..].contains(candidate))
                })
                .map(|sequence| sequence[0].clone());
            let Some(first) = first else {
                return err("Inconsistent local test-class inheritance");
            };
            result.push(first.clone());
            for sequence in &mut sequences {
                if !sequence.is_empty() && sequence[0] == first {
                    sequence.remove(0);
                }
            }
        }
        self.linearizations.insert(cls, result.clone());
        Ok(result)
    }

    fn definition(&self, classes: &[ClassEntry], name: &str) -> Definition<'a> {
        for entry in classes {
            let ClassEntry::Local(id) = entry else {
                return Definition::NoBinding;
            };
            let cls = self.class_defs[*id];
            let mut member: Option<StmtKindRef<'a>> = None;
            let mut bound = false;
            for statement in &cls.body {
                match statement {
                    Stmt::FunctionDef(f) => {
                        if f.name.as_str() == name {
                            member = Some(StmtKindRef::Function(f));
                            bound = true;
                        }
                    }
                    Stmt::AsyncFunctionDef(f) => {
                        if f.name.as_str() == name {
                            member = Some(StmtKindRef::Async(f));
                            bound = true;
                        }
                    }
                    Stmt::ClassDef(c) => {
                        if c.name.as_str() == name {
                            member = Some(StmtKindRef::Class(c));
                            bound = true;
                        }
                    }
                    Stmt::Assign(assign) => {
                        if assign.targets.iter().any(|target| {
                            matches!(target, Expr::Name(n) if n.id.as_str() == name)
                        }) {
                            member = None;
                            bound = true;
                        }
                    }
                    Stmt::AnnAssign(ann) => {
                        if matches!(&*ann.target, Expr::Name(n) if n.id.as_str() == name) {
                            member = None;
                            bound = true;
                        }
                    }
                    _ => {}
                }
            }
            if bound {
                return match member {
                    Some(found) => Definition::Bound(found),
                    None => Definition::BoundNone,
                };
            }
        }
        Definition::NoBinding
    }

    fn visit_nodes(
        &mut self,
        nodes: &'a [Stmt],
        remaining: &[String],
        conditional: bool,
        active: bool,
    ) -> ScopeResult<()> {
        for node in nodes {
            match node {
                Stmt::Import(import) => {
                    let lineno = line_of(self.offsets, node.start().into());
                    for alias in &import.names {
                        self.imports.push(ImportRow {
                            module: alias.name.to_string(),
                            lineno,
                            conditional,
                        });
                    }
                }
                Stmt::ImportFrom(import) => {
                    let lineno = line_of(self.offsets, node.start().into());
                    let level = import.level.map_or(0, |v| v.to_usize());
                    let module_name = import.module.as_ref().map(|m| m.as_str()).unwrap_or("");
                    let modules: Vec<String> = if level > 0 {
                        vec![format!("{}{}", ".".repeat(level), module_name)]
                    } else {
                        let mut found = vec![module_name.to_owned()];
                        for alias in &import.names {
                            if alias.name.as_str() != "*" {
                                let prefix = if module_name.is_empty() {
                                    String::new()
                                } else {
                                    format!("{module_name}.")
                                };
                                found.push(format!("{prefix}{}", alias.name.as_str()));
                            }
                        }
                        found
                    };
                    for module in modules {
                        self.imports.push(ImportRow {
                            module,
                            lineno,
                            conditional,
                        });
                    }
                }
                Stmt::ClassDef(cls) => {
                    if !remaining.is_empty() {
                        if cls.name.as_str() == remaining[0] {
                            if remaining.len() == 2 {
                                let id = self.class_id(cls);
                                self.visit_method(id, &remaining[1], conditional)?;
                                continue;
                            }
                            if remaining.len() == 1 {
                                self.found = true;
                                let id = self.class_id(cls);
                                self.visit_class(id, conditional)?;
                                continue;
                            }
                            self.visit_nodes(&cls.body, &remaining[1..], conditional, false)?;
                        }
                    } else if self.selector.is_empty() || active {
                        self.visit_nodes(&cls.body, &[], conditional, active)?;
                    }
                }
                Stmt::FunctionDef(func) => {
                    if !remaining.is_empty() {
                        if func.name.as_str() == remaining[0] {
                            if remaining.len() == 1 {
                                self.found = true;
                            }
                            self.visit_nodes(
                                &func.body,
                                &remaining[1..],
                                conditional,
                                remaining.len() == 1,
                            )?;
                        }
                    } else if self.selector.is_empty() || active {
                        self.visit_nodes(&func.body, &[], conditional, active)?;
                    }
                }
                Stmt::AsyncFunctionDef(func) => {
                    if !remaining.is_empty() {
                        if func.name.as_str() == remaining[0] {
                            if remaining.len() == 1 {
                                self.found = true;
                            }
                            self.visit_nodes(
                                &func.body,
                                &remaining[1..],
                                conditional,
                                remaining.len() == 1,
                            )?;
                        }
                    } else if self.selector.is_empty() || active {
                        self.visit_nodes(&func.body, &[], conditional, active)?;
                    }
                }
                Stmt::If(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                }
                Stmt::For(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                }
                Stmt::AsyncFor(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                }
                Stmt::While(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                }
                Stmt::With(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                }
                Stmt::AsyncWith(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                }
                Stmt::Try(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    for handler in &node.handlers {
                        let ast::ExceptHandler::ExceptHandler(h) = handler;
                        self.visit_nodes(&h.body, remaining, true, active)?;
                    }
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                    self.visit_nodes(&node.finalbody, remaining, true, active)?;
                }
                Stmt::TryStar(node) => {
                    self.visit_nodes(&node.body, remaining, true, active)?;
                    for handler in &node.handlers {
                        let ast::ExceptHandler::ExceptHandler(h) = handler;
                        self.visit_nodes(&h.body, remaining, true, active)?;
                    }
                    self.visit_nodes(&node.orelse, remaining, true, active)?;
                    self.visit_nodes(&node.finalbody, remaining, true, active)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn visit_method(
        &mut self,
        cls: usize,
        method_name: &str,
        conditional: bool,
    ) -> ScopeResult<()> {
        let classes = self.lineage(cls, &[])?;
        let method = self.definition(&classes, method_name);
        let body: Option<&'a [Stmt]> = match method {
            Definition::Bound(StmtKindRef::Function(f)) => Some(&f.body),
            Definition::Bound(StmtKindRef::Async(f)) => Some(&f.body),
            _ => None,
        };
        if body.is_none() {
            return Ok(());
        }
        self.found = true;
        for entry in &classes {
            if let ClassEntry::Local(id) = entry {
                let ancestor = self.class_defs[*id];
                let ancestor_body = &ancestor.body;
                self.visit_nodes(ancestor_body, &[], conditional, false)?;
            }
        }
        for name in ["__new__", "__init__", method_name] {
            let selected = self.definition(&classes, name);
            let selected_body: Option<&'a [Stmt]> = match selected {
                Definition::Bound(StmtKindRef::Function(f)) => Some(&f.body),
                Definition::Bound(StmtKindRef::Async(f)) => Some(&f.body),
                _ => None,
            };
            if let Some(selected_body) = selected_body {
                self.visit_nodes(selected_body, &[], conditional, true)?;
            }
        }
        Ok(())
    }

    fn visit_class(&mut self, cls: usize, conditional: bool) -> ScopeResult<()> {
        let classes = self.lineage(cls, &[])?;
        let mut names: BTreeSet<String> = BTreeSet::new();
        for entry in &classes {
            if let ClassEntry::Local(id) = entry {
                let ancestor = self.class_defs[*id];
                let ancestor_body = &ancestor.body;
                self.visit_nodes(ancestor_body, &[], conditional, false)?;
                for node in ancestor_body {
                    match node {
                        Stmt::FunctionDef(f) => {
                            names.insert(f.name.to_string());
                        }
                        Stmt::AsyncFunctionDef(f) => {
                            names.insert(f.name.to_string());
                        }
                        _ => {}
                    }
                }
            }
        }
        for name in names {
            let selected = self.definition(&classes, &name);
            let body: Option<&'a [Stmt]> = match selected {
                Definition::Bound(StmtKindRef::Function(f)) => Some(&f.body),
                Definition::Bound(StmtKindRef::Async(f)) => Some(&f.body),
                _ => None,
            };
            if let Some(body) = body {
                self.visit_nodes(body, &[], conditional, true)?;
            }
        }
        Ok(())
    }

    fn run(mut self) -> ScopeResult<Vec<ImportRow>> {
        let suite = self.suite;
        let selector = self.selector.clone();
        self.visit_nodes(suite, &selector, false, false)?;
        if !self.found {
            return err("Declared test node is not statically defined in its source");
        }
        Ok(self.imports)
    }
}

fn extract_imports(parsed: &ParsedSource, node_id: &str) -> ScopeResult<Vec<ImportRow>> {
    match parsed {
        ParsedSource::Py(module) => {
            let scope = ImportScope::new(&module.suite, &module.offsets, node_id);
            scope.run().map_err(|message| {
                if message == "Declared test node is not statically defined in its source" {
                    format!("{message}: {node_id}")
                } else {
                    message
                }
            })
        }
    }
}

fn pytest_program(argv: &[String]) -> Option<usize> {
    let first = argv.first()?;
    let runner = matches!(base_name(first), "uv" | "poetry" | "pdm" | "hatch")
        && argv.get(1).map(String::as_str) == Some("run");
    for (index, arg) in argv.iter().enumerate() {
        if matches!(base_name(arg), "pytest" | "py.test") {
            let previous = index.checked_sub(1).map(|i| argv[i].as_str());
            let prev_flag = previous.is_some_and(|prev| prev == "-m" || prev == "--");
            let runner_flag = runner && previous.is_some_and(|prev| prev != "--with");
            let python_flag = base_name(first).starts_with("python")
                && argv[1..index].iter().all(|item| item.starts_with('-'));
            if index == 0 || prev_flag || runner_flag || python_flag {
                return Some(index);
            }
        }
    }
    None
}

fn collect_py_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_py_files(root, &path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn nodes_for_check(check: &Value, root: &Path) -> ScopeResult<Vec<String>> {
    let mut nodes: Vec<String> = vec![];
    if let Some(value) = check.get("test_nodes") {
        let Some(items) = value.as_array() else {
            return err("test_nodes must be a list of node IDs");
        };
        for item in items {
            let Some(node) = item.as_str() else {
                return err("test_nodes must be a list of node IDs");
            };
            nodes.push(node.to_owned());
        }
    } else {
        let argv: Vec<String> = check
            .get("argv")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|item| item.as_str().unwrap_or("").to_owned())
                    .collect()
            })
            .unwrap_or_default();
        if argv.is_empty() {
            return err("check argv is missing");
        }
        let program = pytest_program(&argv);
        if program.is_none() {
            for arg in &argv {
                if is_node_test_name(arg)
                    && !windows_absolute(arg)
                    && !has_parent_part(arg)
                    && root.join(arg).is_file()
                {
                    nodes.push(arg.clone());
                }
            }
        }
        if argv[0] == "nanolize-compiled" {
            nodes.clear();
        }
        if let Some(program) = program {
            for arg in &argv[program + 1..] {
                if arg.starts_with('-') {
                    continue;
                }
                let source = arg.split("::").next().unwrap_or("");
                if source.ends_with(".py") {
                    nodes.push(arg.clone());
                } else if root.join(source).is_dir()
                    && !windows_absolute(source)
                    && !has_parent_part(source)
                {
                    input_path(root, source)?;
                    let mut found = vec![];
                    collect_py_files(root, &root.join(source), &mut found);
                    for path in found {
                        nodes.push(path);
                        if nodes.len() > MAX_NODES {
                            return err("Test scope inspection exceeds the 1000-node limit");
                        }
                    }
                }
            }
        }
    }
    if nodes.len() > MAX_NODES {
        return err("Test scope inspection exceeds the 1000-node limit");
    }
    for node in &nodes {
        node_source(&Value::String(node.clone()))?;
    }
    nodes.sort();
    nodes.dedup();
    Ok(nodes)
}

fn manifest_checks(plan: &Value) -> Vec<(String, Value)> {
    let mut order: Vec<String> = vec![];
    let mut latest: HashMap<String, Value> = HashMap::new();
    if let Some(checks) = plan
        .get("manifest")
        .and_then(|m| m.get("checks"))
        .and_then(Value::as_array)
    {
        for check in checks {
            let name = check
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if !latest.contains_key(&name) {
                order.push(name.clone());
            }
            latest.insert(name, check.clone());
        }
    }
    order
        .into_iter()
        .filter_map(|name| latest.remove(&name).map(|value| (name, value)))
        .collect()
}

pub fn inspect_check_scope(path: &str, plan: &Value) -> ScopeResult<Value> {
    let raw_root = fs::canonicalize(path).map_err(|e| format!("Path not found: {e}"))?;
    let raw_text = raw_root.to_string_lossy().into_owned();
    let root = PathBuf::from(raw_text.strip_prefix(r"\\?\").unwrap_or(&raw_text));

    let mut kept: BTreeSet<String> = BTreeSet::new();
    if let Some(items) = plan
        .get("selection")
        .and_then(|s| s.get("kept"))
        .and_then(Value::as_array)
    {
        for item in items {
            if let Some(text) = item.as_str() {
                kept.insert(text.to_owned());
            }
        }
    }
    let mut owners: HashMap<String, BTreeSet<String>> = HashMap::new();
    if let Some(caps) = plan.get("capabilities").and_then(Value::as_array) {
        for cap in caps {
            let id = cap.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
            if let Some(files) = cap.get("files").and_then(Value::as_array) {
                for file in files {
                    if let Some(file) = file.as_str() {
                        owners.entry(file.to_owned()).or_default().insert(id.clone());
                    }
                }
            }
        }
    }
    let module_map = modules(&root, plan);
    let by_name = manifest_checks(plan);
    let by_name_map: HashMap<String, Value> = by_name.iter().cloned().collect();

    let mut results: Vec<Value> = vec![];
    let mut issues: Vec<Value> = vec![];
    let mut sources: HashMap<String, ParsedSource> = HashMap::new();
    let mut source_bytes: usize = 0;

    for (_manifest_name, check) in &by_name {
        let mut evidence = json!({
            "name": check.get("name").cloned().unwrap_or(Value::Null),
            "test_nodes": [],
            "imports": [],
            "adapts": check.get("adapts").cloned().unwrap_or(Value::Null),
        });

        let outcome: ScopeResult<()> = (|| {
            let nodes = nodes_for_check(check, &root)?;
            evidence["test_nodes"] = json!(nodes);
            let adapts = check.get("adapts");
            let original = adapts
                .and_then(Value::as_str)
                .and_then(|name| by_name_map.get(name));
            if check.get("role").and_then(Value::as_str) == Some("adapted")
                && (nodes.is_empty()
                    || original.is_none()
                    || original.unwrap().get("name") == check.get("name")
                    || match original.unwrap().get("role") {
                        None => false,
                        Some(role) => role.as_str() != Some("original"),
                    })
            {
                return err("Adapted checks need test_nodes and an adapts link to an original check frozen before edits");
            }
            let adapts_truthy = match adapts {
                None | Some(Value::Null) => false,
                Some(Value::String(text)) => !text.is_empty(),
                Some(Value::Bool(flag)) => *flag,
                Some(Value::Number(number)) => number.as_f64().unwrap_or(0.0) != 0.0,
                Some(Value::Array(items)) => !items.is_empty(),
                Some(Value::Object(table)) => !table.is_empty(),
            };
            if adapts_truthy && check.get("role").and_then(Value::as_str) != Some("adapted") {
                return err("Only adapted checks can declare adapts");
            }
            let check_capabilities: BTreeSet<String> = check
                .get("capabilities")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let mut missing: BTreeSet<String> = BTreeSet::new();
            for node in &nodes {
                let node_value = Value::String(node.clone());
                let source = node_source(&node_value)?;
                if !sources.contains_key(&source) {
                    let text = read_source(&root, &source)?;
                    source_bytes += text.len();
                    if source_bytes > 128 * 1024 * 1024 {
                        return err("Test scope inspection exceeds the 128 MiB source limit");
                    }
                    let parsed = parse_source(&text, &source)?;
                    sources.insert(source.clone(), parsed);
                }
                let parsed = sources.get(&source).unwrap();
                let items = extract_imports(parsed, node)?;
                let mut import_values: Vec<Value> = vec![];
                for item in items {
                    let paths: Vec<String> = module_map
                        .get(&item.module)
                        .map(|set| set.iter().cloned().collect())
                        .unwrap_or_default();
                    let mut related: BTreeSet<String> = BTreeSet::new();
                    for path in &paths {
                        if let Some(found) = owners.get(path) {
                            related.extend(found.iter().cloned());
                        }
                    }
                    let retired: BTreeSet<String> = if !related.is_empty()
                        && related.is_disjoint(&kept)
                    {
                        related.difference(&kept).cloned().collect()
                    } else {
                        BTreeSet::new()
                    };
                    let retired_vec: Vec<String> = retired.iter().cloned().collect();
                    let related_vec: Vec<String> = related.iter().cloned().collect();
                    import_values.push(json!({
                        "module": item.module,
                        "lineno": item.lineno,
                        "conditional": item.conditional,
                        "test_node": node,
                        "source": source,
                        "paths": paths,
                        "capabilities": related_vec,
                        "retired_capabilities": retired_vec,
                    }));
                    if !item.conditional {
                        for capability in retired.difference(&check_capabilities) {
                            missing.insert(capability.clone());
                        }
                    }
                }
                if let Some(imports) = evidence["imports"].as_array_mut() {
                    imports.extend(import_values);
                }
            }
            if !missing.is_empty() {
                let node_sources: BTreeSet<String> = nodes
                    .iter()
                    .filter_map(|node| node_source(&Value::String(node.clone())).ok())
                    .collect();
                issues.push(json!({
                    "code": "check_scope_mapping_incomplete",
                    "check": check.get("name").cloned().unwrap_or(Value::Null),
                    "detail": "Test imports exclusively retired source omitted from this check's capability mapping.",
                    "capabilities": missing.into_iter().collect::<Vec<_>>(),
                    "paths": node_sources.into_iter().collect::<Vec<_>>(),
                }));
            }
            evidence["status"] = json!(if nodes.is_empty() { "not_inspected" } else { "inspected" });
            Ok(())
        })();

        if let Err(message) = outcome {
            evidence["status"] = json!("invalid");
            issues.push(json!({
                "code": "check_scope_invalid",
                "check": check.get("name").cloned().unwrap_or(Value::Null),
                "detail": message,
            }));
        }
        results.push(evidence);
    }

    let _ = &by_name_map;
    let mut result = Map::new();
    result.insert("schema_version".into(), json!(1));
    result.insert("operation".into(), json!("check_scope_inspection"));
    result.insert(
        "status".into(),
        json!(if issues.is_empty() { "ready" } else { "needs_review" }),
    );
    result.insert("checks".into(), Value::Array(results));
    result.insert("issues".into(), Value::Array(issues));
    result.insert("limitations".into(), json!(LIMITATIONS));
    Ok(Value::Object(result))
}
