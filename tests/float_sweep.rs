//! Float byte-identity sweep for the compact writer (`write_compact_into`, `to_vec`): every float
//! token must be the bytes the linked serde_json writes for the same value. Ignored by default
//! (it runs millions of values); run it with
//! `FLOAT_SWEEP_N=<values per class> cargo test --release --test float_sweep -- --ignored`.
//!
//! Classes: random f64 bit patterns, random decimal-looking f64 (`m * 10^e`), f64 edge values
//! (zeros, subnormals, extremes, powers of ten, integers around 2^53), random f32 bit patterns,
//! every f16 and every bf16 bit pattern. Each class is written as typed arrays (the typed slice
//! path) and, for f64, as heterogeneous arrays and single values (the `INumber` path).

use half::{bf16, f16};
use ijson::{IArray, IValue};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const CHUNK: usize = 4096;

fn n_per_class() -> usize {
    std::env::var("FLOAT_SWEEP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000_000)
}

fn compact(v: &IValue) -> Vec<u8> {
    let mut out = Vec::new();
    ijson::write_compact_into(&mut out, v);
    assert_eq!(out, ijson::to_vec(v).unwrap());
    out
}

fn same(got: &[u8], want: &[u8], what: &str) {
    if got != want {
        let g = String::from_utf8_lossy(got);
        let w = String::from_utf8_lossy(want);
        let (gt, wt): (Vec<&str>, Vec<&str>) = (g.split(',').collect(), w.split(',').collect());
        let i = gt.iter().zip(&wt).position(|(a, b)| a != b).unwrap_or(0);
        panic!(
            "{what}: token {i} differs: got {:?} want {:?}",
            gt.get(i),
            wt.get(i)
        );
    }
}

fn check_f64(vals: &[f64], counts: &mut [u64; 3]) {
    let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    // Typed F64 array against serde_json writing the same `Vec<f64>`.
    let typed = IValue::from(IArray::try_from(finite.clone()).unwrap());
    same(
        &compact(&typed),
        &serde_json::to_vec(&finite).unwrap(),
        "typed f64",
    );
    // Heterogeneous array of numbers (the `INumber` path), with a string so it stays heterogeneous.
    let mut het = IArray::new();
    het.push(IValue::from("x")).unwrap();
    for &v in &finite {
        het.push(IValue::from(v)).unwrap();
    }
    let het = IValue::from(het);
    same(
        &compact(&het),
        &serde_json::to_vec(&het).unwrap(),
        "heterogeneous f64",
    );
    // A few single values.
    for &v in finite.iter().step_by(257) {
        let one = IValue::from(v);
        same(&compact(&one), &serde_json::to_vec(&one).unwrap(), "single f64");
    }
    counts[0] += finite.len() as u64;
}

#[test]
#[ignore]
fn float_tokens_match_serde_json() {
    let n = n_per_class();
    let mut rng = StdRng::seed_from_u64(0x6c32_6266);
    let mut counts = [0u64; 3];

    // f64 edge values.
    let mut edges = vec![
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::EPSILON,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        0.1,
        0.2,
        0.3,
        1.0 / 3.0,
        123456.789,
        9007199254740991.0,
        9007199254740992.0,
        9007199254740993.0,
        1e15,
        1e16,
        1e17,
        1e21,
        1e22,
        1e23,
        5e-324,
        1.7976931348623157e308,
    ];
    for e in -325..=308 {
        let p: f64 = format!("1e{e}").parse().unwrap();
        edges.push(p);
        edges.push(-p);
        edges.push(p * 1.5);
    }
    for i in 0..2000u64 {
        edges.push(i as f64);
        edges.push(-(i as f64) - 0.5);
        edges.push((1u64 << 53) as f64 + (i as f64) * 2.0);
    }
    check_f64(&edges, &mut counts);

    // Random f64 bit patterns.
    let mut done = 0;
    while done < n {
        let vals: Vec<f64> = (0..CHUNK).map(|_| f64::from_bits(rng.gen())).collect();
        check_f64(&vals, &mut counts);
        done += CHUNK;
    }
    // Random decimal-looking f64: m * 10^e with a short mantissa.
    done = 0;
    while done < n {
        let vals: Vec<f64> = (0..CHUNK)
            .map(|_| {
                let digits = rng.gen_range(1..=17u32);
                let m = rng.gen_range(0..10u64.pow(digits.min(18)));
                let e = rng.gen_range(-30..30i32);
                let s = if rng.gen() { "-" } else { "" };
                format!("{s}{m}e{e}").parse().unwrap()
            })
            .collect();
        check_f64(&vals, &mut counts);
        done += CHUNK;
    }

    // Random f32 bit patterns: typed F32 array against serde_json writing `Vec<f32>`.
    done = 0;
    while done < n {
        let vals: Vec<f32> = (0..CHUNK)
            .map(|_| f32::from_bits(rng.gen()))
            .filter(|v| v.is_finite())
            .collect();
        let typed = IValue::from(IArray::try_from(vals.clone()).unwrap());
        same(
            &compact(&typed),
            &serde_json::to_vec(&vals).unwrap(),
            "typed f32",
        );
        counts[1] += vals.len() as u64;
        done += CHUNK;
    }

    // Every f16 and bf16 bit pattern: typed arrays against ijson's own serde path (the shortest
    // round-tripping f64, then serde_json's `serialize_f64`).
    let halves: Vec<f16> = (0..=u16::MAX)
        .map(f16::from_bits)
        .filter(|v| v.is_finite())
        .collect();
    for c in halves.chunks(CHUNK) {
        let typed = IValue::from(IArray::try_from(c.to_vec()).unwrap());
        same(
            &compact(&typed),
            &serde_json::to_vec(&typed).unwrap(),
            "typed f16",
        );
        counts[2] += c.len() as u64;
    }
    let bhalves: Vec<bf16> = (0..=u16::MAX)
        .map(bf16::from_bits)
        .filter(|v| v.is_finite())
        .collect();
    for c in bhalves.chunks(CHUNK) {
        let typed = IValue::from(IArray::try_from(c.to_vec()).unwrap());
        same(
            &compact(&typed),
            &serde_json::to_vec(&typed).unwrap(),
            "typed bf16",
        );
        counts[2] += c.len() as u64;
    }
    println!(
        "float sweep: {} f64, {} f32, {} f16+bf16 values, 0 differences",
        counts[0], counts[1], counts[2]
    );
}

/// The same sweep for integer tokens: every typed integer width and the `INumber` path, against
/// serde_json writing the same `Vec` of integers.
#[test]
#[ignore]
fn integer_tokens_match_serde_json() {
    let n = n_per_class();
    let mut rng = StdRng::seed_from_u64(0x6c32_6269);
    let mut edges: Vec<i64> = vec![0, 1, -1, i64::MAX, i64::MIN, i64::MAX - 1, i64::MIN + 1];
    let mut p: i64 = 1;
    for _ in 0..19 {
        for d in [-1, 0, 1] {
            edges.push(p + d);
            edges.push(-(p + d));
        }
        p = p.saturating_mul(10);
    }
    let mut done = 0;
    let mut count = 0u64;
    let mut chunks = vec![edges];
    while done < n {
        // Random magnitudes: a random bit width, so every digit count is common.
        chunks.push(
            (0..CHUNK)
                .map(|_| {
                    let bits = rng.gen_range(1..=64u32);
                    let v: u64 = rng.gen::<u64>() >> (64 - bits);
                    if rng.gen() { v as i64 } else { (v as i64).wrapping_neg() }
                })
                .collect(),
        );
        done += CHUNK;
    }
    for vals in chunks {
        let typed = IValue::from(IArray::try_from(vals.clone()).unwrap());
        same(&compact(&typed), &serde_json::to_vec(&vals).unwrap(), "typed i64");
        let u: Vec<u64> = vals.iter().map(|&v| v as u64).collect();
        let typed = IValue::from(IArray::try_from(u.clone()).unwrap());
        same(&compact(&typed), &serde_json::to_vec(&u).unwrap(), "typed u64");
        let i32s: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
        let typed = IValue::from(IArray::try_from(i32s.clone()).unwrap());
        same(&compact(&typed), &serde_json::to_vec(&i32s).unwrap(), "typed i32");
        let mut het = IArray::new();
        het.push(IValue::from("x")).unwrap();
        for &v in &vals {
            het.push(IValue::from(v)).unwrap();
        }
        for &v in u.iter().step_by(3) {
            het.push(IValue::from(v)).unwrap();
        }
        let het = IValue::from(het);
        same(&compact(&het), &serde_json::to_vec(&het).unwrap(), "heterogeneous ints");
        count += vals.len() as u64 * 3;
    }
    println!("integer sweep: {count} typed integers, 0 differences");
}
