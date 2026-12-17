// RustPython supplies syntax only. No interpreter, imports or project execution.
use rustpython_ast::{self as ast, Constant, Expr, Fold, Ranged, Stmt, fold, text_size::TextRange};
use rustpython_parser::Parse;
use serde_json::{Value, json};
use std::convert::Infallible;

#[derive(Default)]
struct Complexity {
    branches: usize,
    depth: usize,
    max: usize,
    skip: usize,
    nodes: usize,
}
impl Fold<TextRange> for Complexity {
    type TargetU = ();
    type Error = Infallible;
    type UserContext = ();
    fn will_map_user(&mut self, _: &TextRange) {
        self.nodes += 1;
    }
    fn map_user(&mut self, _: TextRange, _: ()) -> Result<(), Infallible> {
        Ok(())
    }
    fn fold_stmt(&mut self, node: Stmt) -> Result<Stmt<()>, Infallible> {
        let hidden = matches!(
            node,
            Stmt::FunctionDef(_) | Stmt::AsyncFunctionDef(_) | Stmt::ClassDef(_)
        );
        let nested = matches!(
            node,
            Stmt::If(_)
                | Stmt::For(_)
                | Stmt::AsyncFor(_)
                | Stmt::While(_)
                | Stmt::Try(_)
                | Stmt::With(_)
                | Stmt::AsyncWith(_)
                | Stmt::Match(_)
        );
        if self.skip == 0 {
            self.branches += match &node {
                Stmt::If(_) | Stmt::For(_) | Stmt::AsyncFor(_) | Stmt::While(_) => 1,
                Stmt::Match(m) => m.cases.len(),
                _ => 0,
            };
            self.max = self.max.max(self.depth + usize::from(nested));
        }
        self.depth += usize::from(nested);
        self.skip += usize::from(hidden);
        let result = fold::fold_stmt(self, node);
        self.depth -= usize::from(nested);
        self.skip -= usize::from(hidden);
        result
    }
    fn fold_expr(&mut self, node: Expr) -> Result<Expr<()>, Infallible> {
        if self.skip == 0 {
            self.branches += match &node {
                Expr::BoolOp(b) => b.values.len() - 1,
                Expr::IfExp(_) => 1,
                _ => 0,
            };
        }
        self.nodes += match &node {
            Expr::Compare(c) => c.ops.len(),
            Expr::Name(_)
            | Expr::Attribute(_)
            | Expr::Subscript(_)
            | Expr::List(_)
            | Expr::Tuple(_)
            | Expr::Starred(_)
            | Expr::BinOp(_)
            | Expr::UnaryOp(_)
            | Expr::BoolOp(_) => 1,
            _ => 0,
        };
        let hidden = usize::from(matches!(node, Expr::Lambda(_)));
        self.skip += hidden;
        let result = fold::fold_expr(self, node);
        self.skip -= hidden;
        result
    }
    fn fold_comprehension(
        &mut self,
        n: ast::Comprehension,
    ) -> Result<ast::Comprehension<()>, Infallible> {
        if self.skip == 0 {
            self.branches += 1 + n.ifs.len()
        }
        self.nodes += 1;
        fold::fold_comprehension(self, n)
    }
    fn fold_excepthandler(
        &mut self,
        n: ast::ExceptHandler,
    ) -> Result<ast::ExceptHandler<()>, Infallible> {
        if self.skip == 0 {
            self.branches += 1
        }
        fold::fold_excepthandler(self, n)
    }
}
#[derive(Default)]
pub struct Facts {
    pub functions: Vec<Value>,
    pub symbols: Vec<Value>,
    pub imports: Vec<Value>,
    pub registrations: Vec<Value>,
    pub main: bool,
}
struct Parser<'a> {
    source: &'a str,
    offsets: Vec<usize>,
    prefix: String,
    depth: usize,
    imports: Vec<(usize, Value)>,
    facts: Facts,
}
fn doc(body: &[Stmt]) -> Option<&str> {
    if let Some(Stmt::Expr(e)) = body.first()
        && let Expr::Constant(c) = &*e.value
        && let Constant::Str(s) = &c.value
    {
        return Some(s);
    }
    None
}
fn clean(s: &str) -> String {
    let text = s.replace('\t', "        ");
    let mut lines: Vec<_> = text.split('\n').collect();
    let n = lines
        .iter()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .min()
        .unwrap_or(0);
    lines[0] = lines[0].trim_start();
    for l in &mut lines[1..] {
        *l = l.get(n..).unwrap_or("")
    }
    let start = lines.iter().position(|l| !l.is_empty()).unwrap_or(0);
    lines[start..]
        .join("\n")
        .trim_end_matches('\n')
        .chars()
        .take(2000)
        .collect()
}
impl Parser<'_> {
    fn line(&self, offset: usize) -> usize {
        self.offsets.partition_point(|&start| start <= offset)
    }
    fn definition(&mut self, name: &str, body: &[Stmt], range: TextRange, is_class: bool) {
        let full = format!("{}{name}", self.prefix);
        let line = self.line(range.start().into());
        let end = self.line(usize::from(range.end()).saturating_sub(1));
        let text = doc(body);
        self.facts.symbols.push(json!({"name":full,"line":line,"end_line":end,"kind":if is_class{"class"}else{"function"},"description":clean(text.unwrap_or(""))}));
        if !is_class {
            let mut counts = Complexity::default();
            let normalized = counts
                .fold(body[usize::from(text.is_some())..].to_vec())
                .unwrap();
            let hash = if counts.nodes >= 12 {
                crate::snapshot::sha(format!("{normalized:?}").as_bytes())
            } else {
                String::new()
            };
            self.facts.functions.push(json!({"name":full,"line":line,"end_line":end,"lines":end-line+1,"branches":counts.branches,"nesting":counts.max,"body_nodes":counts.nodes,"body_hash":hash}));
        }
        self.prefix = full + if is_class { "." } else { ".<locals>." };
    }
}
impl Fold<TextRange> for Parser<'_> {
    type TargetU = ();
    type Error = Infallible;
    type UserContext = ();
    fn will_map_user(&mut self, _: &TextRange) {}
    fn map_user(&mut self, _: TextRange, _: ()) -> Result<(), Infallible> {
        Ok(())
    }
    fn fold_stmt(&mut self, node: Stmt) -> Result<Stmt<()>, Infallible> {
        let plen = self.prefix.len();
        let line = self.line(node.start().into());
        match &node {
            Stmt::FunctionDef(f)=>self.definition(&f.name,&f.body,f.range,false),
            Stmt::AsyncFunctionDef(f)=>self.definition(&f.name,&f.body,f.range,false),
            Stmt::ClassDef(f)=>self.definition(&f.name,&f.body,f.range,true),
            Stmt::Import(n)=>for a in &n.names{self.imports.push((self.depth,json!({"module":a.name.as_str(),"level":0,"line":line})))},
            Stmt::ImportFrom(n)=>self.imports.push((self.depth,json!({"module":n.module.as_ref().map_or("",|v|v.as_str()),"level":n.level.map_or(0,|v|v.to_usize()),"line":line,"names":n.names.iter().map(|a|a.name.as_str()).collect::<Vec<_>>()}))),
            Stmt::If(n) if self.depth==0=>{
                if let Expr::Compare(c)=&*n.test && matches!(&*c.left,Expr::Name(x) if x.id.as_str()=="__name__") && c.ops.contains(&ast::CmpOp::Eq) && c.comparators.iter().any(|v|matches!(v,Expr::Constant(x) if matches!(&x.value,Constant::Str(s) if s=="__main__"))){self.facts.main=true}
            }
            _=>{}
        }
        self.depth += 1;
        let result = fold::fold_stmt(self, node);
        self.depth -= 1;
        self.prefix.truncate(plen);
        result
    }
    fn fold_excepthandler(
        &mut self,
        n: ast::ExceptHandler,
    ) -> Result<ast::ExceptHandler<()>, Infallible> {
        self.depth += 1;
        let r = fold::fold_excepthandler(self, n);
        self.depth -= 1;
        r
    }
    fn fold_expr(&mut self, node: Expr) -> Result<Expr<()>, Infallible> {
        if let Expr::Call(c) = &node
            && let Expr::Attribute(a) = &*c.func
            && matches!(a.attr.as_str(), "register" | "register_module")
        {
            self.facts.registrations.push(json!({"line":self.line(c.range.start().into()),"registry":&self.source[a.value.range()],"expression":self.source[c.range].chars().take(1000).collect::<String>()}));
        }
        fold::fold_expr(self, node)
    }
}
pub fn parse(text: &str, path: &str) -> Result<Facts, String> {
    let tree = ast::Suite::parse(text, path).map_err(|_| "SyntaxError".to_owned())?;
    let offsets = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(pos, _)| pos + 1))
        .collect();
    let mut parser = Parser {
        source: text,
        offsets,
        prefix: String::new(),
        depth: 0,
        imports: vec![],
        facts: Facts::default(),
    };
    for stmt in tree {
        parser.fold_stmt(stmt).unwrap();
    }
    parser.imports.sort_by_key(|r| r.0);
    parser.facts.imports = parser.imports.into_iter().map(|r| r.1).collect();
    Ok(parser.facts)
}
