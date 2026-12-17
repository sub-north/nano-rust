use crate::{engine, syntax};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let dir =
            std::env::temp_dir().join(format!("nanolize-native-{:032x}", rand::random::<u128>()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn put(&self, name: &str, content: &str) {
        fs::write(self.0.join(name), content).unwrap()
    }
    fn request(&self, action: &str, mut data: Value) -> anyhow::Result<Value> {
        data["path"] = json!(self.0);
        engine::operate(action, data)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn definitions_are_static_and_independent() {
    let x=syntax::parse("def outer():\n    def inner(x):\n        return [y for y in x if y and x]\n    return inner\n","x.py").unwrap();
    assert_eq!(x.functions[0]["branches"], 0);
    assert_eq!(x.functions[1]["branches"], 3);
    assert_eq!(x.symbols[1]["name"], "outer.<locals>.inner");
}
#[test]
fn scans_without_a_project_runtime() {
    let f = Fixture::new();
    f.put(
        "mod.py",
        "raise RuntimeError('never import me')\ndef a(x):\n    return x\n",
    );
    f.put("test_mod.py", "def test_x(): pass\n");
    let scan = f.request("scan", json!({})).unwrap();
    assert_eq!(scan["inspection"]["metrics"]["function_count"], 1);
    assert_eq!(scan["discovery"]["test_files"], json!(["test_mod.py"]));
    let plan = f.request("plan", json!({})).unwrap();
    assert!(plan["html"].as_str().unwrap().contains("nanolize-data"));
    assert_eq!(
        plan["manifest"]["capabilities"][1]["paths"],
        json!(["mod.py"])
    );
    assert!(f.request("inspect", json!({"scope":".."})).is_err());
    assert!(f.request("inspect", json!({"limit":101})).is_err());
}
#[test]
fn node_imports_and_static_type_imports() {
    let f = Fixture::new();
    f.put("package.json", "{}");
    f.put("lib.ts", "export type A = string;");
    f.put(
        "app.ts",
        "import type {A} from './lib.js';\nfunction load(){return import('./missing')}",
    );
    let s = f.request("scan", json!({})).unwrap();
    let imports = &s["discovery"]["static_evidence"]["imports"];
    assert_eq!(imports[0]["type_only"], true);
    assert_eq!(imports[0]["local_targets"], json!(["lib.ts"]));
    assert_eq!(imports[1]["inside"], true);
    assert_eq!(s["discovery"]["import_risks"][0]["module"], "./missing");
}
#[test]
fn reject_unknown_parent_and_cycle() {
    let f = Fixture::new();
    f.put("example.py", "pass\n");
    for parent in ["missing", "child"] {
        let spec = json!({"schema_version":1,"name":"Map","goal":"Review","capabilities":[
            {"id":"core","label":"Core","required":true,"parent":parent,"paths":["."]},
            {"id":"child","label":"Child","parent":"core"}]});
        assert!(f.request("plan", json!({"manifest":spec})).is_err());
    }
}
#[test]
fn embedded_projects_scan_and_plan_without_disk_paths() {
    for (action, file) in [("self", "engine.rs"), ("example", "core.py")] {
        let project = engine::operate(action, json!({})).unwrap();
        let scan = engine::operate("scan", project.clone()).unwrap();
        assert!(scan["discovery"]["inventory"].get(file).is_some());
        let plan = engine::operate("plan", project).unwrap();
        assert!(plan["html"].as_str().unwrap().contains("nanolize-data"));
    }
    assert!(engine::operate("scan", json!({"path":"builtin://other"})).is_err());
}

#[test]
fn uncommitted_git_project_uses_git_order_without_a_head() {
    let f = Fixture::new();
    let init = std::process::Command::new("git").args(["init", "-q"]).arg(&f.0).status();
    if matches!(&init, Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
        return; // Git is optional on desktop machines.
    }
    assert!(init.unwrap().success());
    fs::create_dir(f.0.join("a")).unwrap();
    f.put("a/module.py", "value = 1");
    f.put("z.py", "value = 2");
    let repo = crate::snapshot::read(&f.0, ".").unwrap();
    assert_eq!(repo.head, None);
    assert_eq!(repo.rows[0].path, "a/module.py");
}
