// Port of the strict untrusted-record boundary in NVIDIA Nanolize records.py.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, ensure};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use std::{fmt, io::Read};

pub const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;
const MAX_DEPTH: usize = 96;

pub fn read(reader: impl Read, limit: usize) -> Result<Value> {
    let mut bytes = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    parse(&bytes, limit)
}

pub fn parse(bytes: &[u8], limit: usize) -> Result<Value> {
    ensure!(bytes.len() <= limit, "JSON input exceeds its size bound ({limit} bytes)");
    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let value = Layer(0).deserialize(&mut parser)?;
    parser.end()?;
    Ok(value)
}

#[derive(Clone, Copy)]
struct Layer(usize);

impl<'de> DeserializeSeed<'de> for Layer {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error> {
        if self.0 > MAX_DEPTH {
            return Err(de::Error::custom("JSON nesting exceeds its depth bound"));
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Layer {
    type Value = Value;

    fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("finite bounded JSON")
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
    fn visit_none<E: de::Error>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
    fn visit_bool<E: de::Error>(self, value: bool) -> std::result::Result<Value, E> {
        Ok(Value::Bool(value))
    }
    fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Value, E> {
        Ok(Value::Number(value.into()))
    }
    fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Value, E> {
        Ok(Value::Number(value.into()))
    }
    fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Value, E> {
        Number::from_f64(value).map(Value::Number)
            .ok_or_else(|| E::custom("Non-finite JSON number in untrusted input"))
    }
    fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }
    fn visit_string<E: de::Error>(self, value: String) -> std::result::Result<Value, E> {
        Ok(Value::String(value))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut array: A) -> std::result::Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = array.next_element_seed(Layer(self.0 + 1))? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut input: A) -> std::result::Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = input.next_key::<String>()? {
            if object.contains_key(&key) {
                // Do not echo arbitrary keys that could hold sensitive text.
                return Err(de::Error::custom("Duplicate JSON object key in untrusted input"));
            }
            let value = input.next_value_seed(Layer(self.0 + 1))?;
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_duplicates_after_json_escape_decoding() {
        assert!(parse(br#"{"what":{"item":1,"\u0069tem":2}}"#, 128).unwrap_err()
            .to_string().contains("Duplicate JSON object key"));
    }

    #[test]
    fn enforces_byte_and_depth_limits() {
        assert!(read(&b"      "[..], 5).unwrap_err().to_string().contains("size bound"));
        let deep = "[".repeat(MAX_DEPTH + 2) + "0" + &"]".repeat(MAX_DEPTH + 2);
        assert!(parse(deep.as_bytes(), 1024).unwrap_err().to_string().contains("depth bound"));
    }

    #[test]
    fn preserves_normal_nested_values() {
        let input = br#"{"text":"\ud83d\udc09","values":[false,3,null,-1.5]}"#;
        assert_eq!(parse(input, 1024).unwrap(), serde_json::from_slice::<Value>(input).unwrap());
    }
}
