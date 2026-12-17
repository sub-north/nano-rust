use serde_json::Value;
use sha2::{Digest,Sha256};
use std::sync::LazyLock;

pub(crate) static WORDS: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("messages.json")).expect("static text resources")
});
pub fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
