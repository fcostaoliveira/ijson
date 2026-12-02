#![no_main]

//! Differential target: `ijson::to_vec` and `append_compact` (and `write_json` with a pretty
//! formatter) must produce exactly the bytes serde_json produces for the same
//! `IValue`, on structured random documents and on arbitrary bytes that parse.

use arbitrary::{Arbitrary, Unstructured};
use arbitrary_json::ArbitraryValue;
use ijson::{FPHAConfig, FloatType, IValue, IValueDeserSeed};
use libfuzzer_sys::fuzz_target;
use serde::de::DeserializeSeed;
use serde::Serialize;

fn check(v: &IValue) {
    let expected = serde_json::to_vec(v).unwrap();
    assert_eq!(ijson::to_vec(v), expected, "compact output differs");

    // The Vec fast path leaves the generic writer's bytes and capacity.
    for cap in [0usize, 7, 128, expected.len(), expected.len() + 2] {
        let mut generic = Vec::with_capacity(cap);
        ijson::to_writer(&mut generic, v).unwrap();
        let mut fused = Vec::with_capacity(cap);
        ijson::append_compact(&mut fused, v);
        assert_eq!(fused, generic, "append_compact bytes differ");
        assert_eq!(
            fused.capacity(),
            generic.capacity(),
            "append_compact capacity differs"
        );
    }

    let mut got = Vec::new();
    ijson::write_json(
        &mut got,
        &mut serde_json::ser::PrettyFormatter::with_indent(b"\t"),
        v,
    )
    .unwrap();
    let mut want = Vec::new();
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut want,
        serde_json::ser::PrettyFormatter::with_indent(b"\t"),
    ))
    .unwrap();
    assert_eq!(got, want, "pretty output differs");
}

fn parse_all_ways(text: &str) {
    let mut de = serde_json::Deserializer::from_str(text);
    if let Ok(v) = IValueDeserSeed::new(None).deserialize_compact_objects(&mut de) {
        check(&v);
    }
    for t in [
        FloatType::F16,
        FloatType::BF16,
        FloatType::F32,
        FloatType::F64,
    ] {
        let mut de = serde_json::Deserializer::from_str(text);
        if let Ok(v) = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(t))).deserialize(&mut de)
        {
            check(&v);
        }
    }
}

fuzz_target!(|data: &[u8]| {
    // Raw input: whatever parses (control characters, escapes, unicode, numbers).
    if let Ok(text) = std::str::from_utf8(data) {
        parse_all_ways(text);
    }
    // Structured input: a random document.
    let mut u = Unstructured::new(data);
    if let Ok(value) = ArbitraryValue::arbitrary(&mut u) {
        parse_all_ways(&value.to_string());
    }
});
