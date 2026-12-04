//! EXP-064-L3 gate: whole-document compact serialisation (`JSON.GET k $` on RedisJSON's native
//! root path, `ijson::to_writer(&mut Vec<u8>, ..)`) over a set of documents that is not
//! cache-resident.
//!
//! The documents are parsed the way `JSON.SET` parses them with the escape-bit call sites
//! (`IValueDeserSeed::deserialize_json_compact_objects`), with the locked string cache, N copies
//! in key order (as a preload does), and are read in a fixed pseudo-random order (as memtier's
//! random key pattern does). Each call allocates its output at the previous reply's length and
//! writes `[` + document + `]`, as RedisJSON's root `$` path does.
//!
//! Rows: `cold/<doc>` (N = 20,000 documents, next document in permuted order per call) and
//! `hot/<doc>` (one document, cache-resident; the control).

use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};
use ijson::{IValue, IValueDeserSeed};

const N: usize = 20_000;

fn parse(text: &str) -> IValue {
    let mut de = serde_json::Deserializer::from_str(text);
    let v = IValueDeserSeed::new(None)
        .deserialize_json_compact_objects(&mut de)
        .unwrap();
    de.end().unwrap();
    v
}

fn permutation(n: usize) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        p.swap(i, (x % (i as u64 + 1)) as usize);
    }
    p
}

#[inline(always)]
fn get_root(doc: &IValue, hint: &mut usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(*hint);
    out.push(b'[');
    ijson::to_writer(&mut out, doc).unwrap();
    out.push(b']');
    *hint = out.len();
    out
}

fn gate(c: &mut Criterion) {
    ijson::init_shared_string_cache(true).ok();
    let n: usize = std::env::var("L3_N").ok().and_then(|s| s.parse().ok()).unwrap_or(N);
    let docs = [
        ("yahoo2", include_str!("fixtures/pass-jsonsl-yahoo2.json")),
        ("yelp", include_str!("fixtures/pass-jsonsl-yelp.json")),
    ];
    let mut g = c.benchmark_group("l3");
    g.sample_size(60)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(8));
    for (name, text) in docs {
        let reference = serde_json::to_vec(&parse(text)).unwrap();
        let set: Vec<IValue> = (0..n).map(|_| parse(text)).collect();
        let order = permutation(n);
        let mut hint = 0usize;
        // Byte identity with serde_json on every call path the rows time.
        assert_eq!(&get_root(&set[0], &mut hint)[1..reference.len() + 1], &reference[..]);
        let mut i = 0usize;
        g.bench_function(format!("cold/{name}"), |b| {
            b.iter(|| {
                let doc = &set[order[i]];
                i += 1;
                if i == n {
                    i = 0;
                }
                black_box(get_root(doc, &mut hint))
            })
        });
        let one = &set[0];
        g.bench_function(format!("hot/{name}"), |b| {
            b.iter(|| black_box(get_root(black_box(one), &mut hint)))
        });
        drop(set);
    }
    g.finish();
}

criterion_group!(benches, gate);
criterion_main!(benches);
