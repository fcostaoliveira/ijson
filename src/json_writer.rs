//! A JSON text writer that walks an [`IValue`] directly.
//!
//! The output is byte-identical to `serde_json::to_writer(writer, &value)` (or
//! `serde_json::Serializer::with_formatter(writer, formatter)`) on the same
//! value: every token goes through the same [`Formatter`] method serde_json
//! would call, in the same order, with the same arguments. Numbers are
//! therefore formatted by whatever `serde_json` (and so `ryu` / `itoa`) is
//! linked, and a custom formatter (indentation, newlines, spaces) sees exactly
//! the calls it sees from serde_json.
//!
//! What differs is how the work is done:
//!
//! - strings are scanned for bytes that need escaping (`"`, `\` and bytes
//!   below 0x20) eight bytes per step instead of one table lookup per byte,
//!   and every clean run is written with one `write_string_fragment` call;
//! - typed (homogeneous numeric) arrays are written from their slices without
//!   building an owned [`IValue`] per element;
//! - there is no `Serialize` / `Serializer` indirection per value.

use std::any::TypeId;
use std::io;
use std::marker::PhantomData;
use std::mem;

use half::{bf16, f16};
use serde_json::ser::{CharEscape, CompactFormatter, Formatter};

use crate::array::ArraySliceRef;
use crate::ser::find_shortest_roundtrip_f64;
use crate::{DestructuredRef, IArray, INumber, IObject, IString, IValue};

/// Writes `value` as JSON text to `writer`, with the tokens laid out by
/// `formatter`.
///
/// Produces exactly the bytes `value.serialize(&mut
/// serde_json::Serializer::with_formatter(writer, formatter))` produces.
///
/// # Errors
///
/// Returns any error the writer returns.
pub fn write_json<W, F>(writer: &mut W, formatter: &mut F, value: &IValue) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    write_value(writer, formatter, value)
}

/// Writes `value` as compact JSON text to `writer`.
///
/// Produces exactly the bytes `serde_json::to_writer(writer, value)` produces.
///
/// # Errors
///
/// Returns any error the writer returns.
pub fn to_writer<W>(mut writer: W, value: &IValue) -> io::Result<()>
where
    W: io::Write,
{
    write_value(&mut writer, &mut CompactFormatter, value)
}

/// Serialises `value` as compact JSON text into a new byte vector.
///
/// Produces exactly the bytes `serde_json::to_vec(value)` produces.
///
/// # Errors
///
/// Propagates errors from the writer.
pub fn to_vec(value: &IValue) -> io::Result<Vec<u8>> {
    to_vec_with_formatter(value, &mut CompactFormatter)
}

/// Serialises `value` as compact JSON text into a new string.
///
/// Produces exactly the string `serde_json::to_string(value)` produces.
///
/// # Errors
///
/// Propagates errors from the writer.
pub fn to_string(value: &IValue) -> io::Result<String> {
    let out = to_vec(value)?;
    // Safety: the compact formatter emits ASCII tokens and escapes, and
    // copies valid UTF-8 fragments split at ASCII byte boundaries.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Serialises `value` into a new byte vector, with the tokens laid out by
/// `formatter`.
///
/// # Errors
///
/// Returns the first error from the formatter.
pub fn to_vec_with_formatter<F>(value: &IValue, formatter: &mut F) -> io::Result<Vec<u8>>
where
    F: ?Sized + Formatter,
{
    let mut out = Vec::with_capacity(INITIAL_CAPACITY);
    write_value(&mut out, formatter, value)?;
    Ok(out)
}

/// First allocation of the output of [`to_vec`]. serde_json starts at 128
/// bytes; a whole document rarely fits in that.
const INITIAL_CAPACITY: usize = 128;

#[inline]
fn write_value<W, F>(w: &mut W, f: &mut F, value: &IValue) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    match value.destructure_ref() {
        DestructuredRef::Null => f.write_null(w),
        DestructuredRef::Bool(b) => f.write_bool(w, b),
        DestructuredRef::Number(n) => write_number(w, f, n),
        DestructuredRef::String(s) => write_istr(w, f, s),
        DestructuredRef::Array(a) => write_array(w, f, a),
        DestructuredRef::Object(o) => write_object(w, f, o),
    }
}

/// Same choice as `impl Serialize for INumber`, then serde_json's
/// `serialize_f64` / `serialize_i64` / `serialize_u64`.
#[inline]
fn write_number<W, F>(w: &mut W, f: &mut F, n: &INumber) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    if n.has_decimal_point() {
        write_f64(w, f, n.to_f64().unwrap())
    } else if let Some(v) = n.to_i64() {
        f.write_i64(w, v)
    } else {
        f.write_u64(w, n.to_u64().unwrap())
    }
}

/// serde_json's `serialize_f64`: NaN and infinities are written as `null`.
#[inline]
fn write_f64<W, F>(w: &mut W, f: &mut F, v: f64) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    if v.is_finite() {
        f.write_f64(w, v)
    } else {
        f.write_null(w)
    }
}

/// serde_json's `serialize_f32`.
#[inline]
fn write_f32<W, F>(w: &mut W, f: &mut F, v: f32) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    if v.is_finite() {
        f.write_f32(w, v)
    } else {
        f.write_null(w)
    }
}

/// Writes a sequence the way serde_json's `serialize_seq` + `SerializeSeq`
/// does: `begin_array`, then per element `begin_array_value(first)`, the
/// element, `end_array_value`, then `end_array`.
#[inline]
fn write_seq<W, F, T>(
    w: &mut W,
    f: &mut F,
    items: &[T],
    mut item: impl FnMut(&mut W, &mut F, &T) -> io::Result<()>,
) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_array(w)?;
    let mut first = true;
    for v in items {
        f.begin_array_value(w, first)?;
        item(w, f, v)?;
        f.end_array_value(w)?;
        first = false;
    }
    f.end_array(w)
}

fn write_array<W, F>(w: &mut W, f: &mut F, a: &IArray) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    // Each arm reproduces what `impl Serialize for IArray` emits for that
    // storage type (see `ser.rs`): integers go through `INumber`, so through
    // `serialize_i64` (or `serialize_u64` above `i64::MAX`); F64 elements are
    // numbers with a decimal point, so `serialize_f64`; F32 elements go
    // through `serialize_f32`; F16/BF16 elements through the shortest f64
    // that round-trips the half value.
    match a.as_slice() {
        ArraySliceRef::Heterogeneous(s) => write_seq(w, f, s, |w, f, v| write_value(w, f, v)),
        ArraySliceRef::I8(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U8(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I16(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U16(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I32(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U32(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I64(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v)),
        ArraySliceRef::U64(s) => write_seq(w, f, s, |w, f, &v| match i64::try_from(v) {
            Ok(v) => f.write_i64(w, v),
            Err(_) => f.write_u64(w, v),
        }),
        ArraySliceRef::F64(s) => write_seq(w, f, s, |w, f, &v| {
            // A non-finite f64 converts to `IValue::NULL` on the serde path.
            if v.is_finite() {
                f.write_f64(w, v)
            } else {
                f.write_null(w)
            }
        }),
        ArraySliceRef::F32(s) => write_seq(w, f, s, |w, f, &v| write_f32(w, f, v)),
        ArraySliceRef::F16(s) => write_seq(w, f, s, |w, f, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| f16::from_f64(p) == v);
            write_f64(w, f, shortest)
        }),
        ArraySliceRef::BF16(s) => write_seq(w, f, s, |w, f, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| bf16::from_f64(p) == v);
            write_f64(w, f, shortest)
        }),
    }
}

fn write_object<W, F>(w: &mut W, f: &mut F, o: &IObject) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_object(w)?;
    let mut first = true;
    for (k, v) in o {
        f.begin_object_key(w, first)?;
        write_istr(w, f, k)?;
        f.end_object_key(w)?;
        f.begin_object_value(w)?;
        write_value(w, f, v)?;
        f.end_object_value(w)?;
        first = false;
    }
    f.end_object(w)
}

/// [`write_str`] for an [`IString`]: a heap string interned as escape-free (see
/// `unsafe_string::ESCAPE_FREE`), or an inline string whose word tests clean, is written as one
/// fragment without scanning its bytes; the same single `write_string_fragment` call the scan
/// makes for a clean string. Every other string is scanned.
#[inline]
fn write_istr<W, F>(w: &mut W, f: &mut F, s: &IString) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    let word = s.inline_word();
    let (s, escape_free) = s.as_str_escape_free();
    if escape_free {
        if s.len() <= SMALL_STRING && is_compact::<F>() {
            if let Some(out) = as_vec(w) {
                // The bytes `CompactFormatter`'s `begin_string`, `write_string_fragment` and
                // `end_string` append, without a libc `memcpy` call for the text.
                match word {
                    Some(word) => push_inline_quoted(out, word, s.len()),
                    None => push_small_quoted(out, s.as_bytes()),
                }
                return Ok(());
            }
        }
        // Only non-empty strings are reported escape-free, so the fragment is never empty.
        f.begin_string(w)?;
        f.write_string_fragment(w, s)?;
        f.end_string(w)
    } else {
        write_str(w, f, s)
    }
}

/// Longest escape-free string [`write_istr`] copies inline into a `Vec<u8>` output.
const SMALL_STRING: usize = 16;

/// `TypeId` of `T` with its lifetimes erased (the `typeid` crate's construction): `T` need not be
/// `'static`, and two types that differ only in lifetimes get the same id. Compile-time constant
/// after inlining, so the checks below cost nothing at run time.
#[inline(always)]
fn type_id_of<T: ?Sized>() -> TypeId {
    trait NonStaticAny {
        fn get_type_id(&self) -> TypeId
        where
            Self: 'static;
    }
    impl<T: ?Sized> NonStaticAny for PhantomData<T> {
        fn get_type_id(&self) -> TypeId
        where
            Self: 'static,
        {
            TypeId::of::<T>()
        }
    }
    let phantom = PhantomData::<T>;
    let erased: &dyn NonStaticAny = &phantom;
    // Safety: `get_type_id` reads no data and lifetimes do not change a type's id or layout.
    let erased: &(dyn NonStaticAny + 'static) = unsafe { mem::transmute(erased) };
    erased.get_type_id()
}

/// `true` if `F` is serde_json's `CompactFormatter`, whose string tokens are a quote, the
/// fragment's bytes and a quote.
#[inline(always)]
fn is_compact<F: ?Sized>() -> bool {
    type_id_of::<F>() == TypeId::of::<CompactFormatter>()
}

/// The output as a `Vec<u8>` if the writer is one (`to_vec`) or a `&mut Vec<u8>` (`to_writer`
/// as RedisJSON calls it).
#[inline(always)]
fn as_vec<W: ?Sized>(w: &mut W) -> Option<&mut Vec<u8>> {
    if type_id_of::<W>() == type_id_of::<Vec<u8>>() {
        // Safety: `W` is `Vec<u8>`.
        Some(unsafe { &mut *(w as *mut W).cast::<Vec<u8>>() })
    } else if type_id_of::<W>() == type_id_of::<&mut Vec<u8>>() {
        // Safety: `W` is `&mut Vec<u8>` (up to lifetimes), borrowed mutably through `w`.
        Some(unsafe { &mut **(w as *mut W).cast::<&mut Vec<u8>>() })
    } else {
        None
    }
}

/// Appends `"` + `s` + `"` for `1 <= s.len() <= SMALL_STRING`: one reserve, the text copied with
/// two overlapping loads and stores of the widest size that fits (8, 4, 2 or 1 bytes).
#[inline(always)]
fn push_small_quoted(out: &mut Vec<u8>, s: &[u8]) {
    let n = s.len();
    debug_assert!(n >= 1 && n <= SMALL_STRING);
    out.reserve(n + 2);
    // Safety: `n + 2` bytes are reserved past `out.len()`; every load reads inside `s` and every
    // store writes inside `out[len .. len + n + 2]`.
    unsafe {
        let len = out.len();
        let dst = out.as_mut_ptr().add(len);
        let src = s.as_ptr();
        dst.write(b'"');
        let d = dst.add(1);
        if n >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(n - 8).cast::<u64>().read_unaligned();
            d.cast::<u64>().write_unaligned(a);
            d.add(n - 8).cast::<u64>().write_unaligned(b);
        } else if n >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(n - 4).cast::<u32>().read_unaligned();
            d.cast::<u32>().write_unaligned(a);
            d.add(n - 4).cast::<u32>().write_unaligned(b);
        } else if n >= 2 {
            let a = src.cast::<u16>().read_unaligned();
            let b = src.add(n - 2).cast::<u16>().read_unaligned();
            d.cast::<u16>().write_unaligned(a);
            d.add(n - 2).cast::<u16>().write_unaligned(b);
        } else {
            d.write(src.read());
        }
        d.add(n).write(b'"');
        out.set_len(len + n + 2);
    }
}

/// Appends `"` + text + `"` for an escape-free inline string of `n` (1..=7) bytes, built from its
/// tagged `word` (byte 0 tag, bytes `1..=n` text, the rest zero; memory order) without reading the
/// text from memory and without a branch on `n`: one 8-byte store of the word with byte 0 replaced
/// by the opening quote and, for `n <= 6`, the closing quote put in byte `n + 1`; then one byte
/// store at offset 8, which is the closing quote for `n == 7` and spare capacity otherwise. The two
/// stores do not overlap.
#[inline(always)]
fn push_inline_quoted(out: &mut Vec<u8>, word: u64, n: usize) {
    debug_assert!((1..=7).contains(&n));
    const QUOTE: u64 = b'"' as u64;
    // For `n == 7` the shift is 0 and the quote lands on byte 0, which is already a quote.
    let quoted = (word & !0xFF) | QUOTE | (QUOTE << ((8 * (n + 1)) & 63));
    out.reserve(9);
    // Safety: 9 bytes are reserved past `out.len()` and both stores write inside them; the first
    // `n + 2` are the bytes the compact formatter writes, the rest is spare capacity.
    unsafe {
        let len = out.len();
        let dst = out.as_mut_ptr().add(len);
        dst.cast::<[u8; 8]>().write_unaligned(quoted.to_le_bytes());
        dst.add(8).write(b'"');
        out.set_len(len + n + 2);
    }
}

/// serde_json's `format_escaped_str`.
#[inline]
fn write_str<W, F>(w: &mut W, f: &mut F, s: &str) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_string(w)?;
    write_str_contents(w, f, s)?;
    f.end_string(w)
}

/// serde_json's `format_escaped_str_contents`, with the same formatter calls:
/// each maximal clean run as one `write_string_fragment` (never empty), each
/// byte that needs escaping as one `write_char_escape`.
///
/// The word scan only looks for the first byte that needs escaping. Most
/// strings have none and are written in one call; a string that has one goes
/// to [`write_escaped_tail`], serde_json's byte loop, out of line.
#[inline]
fn write_str_contents<W, F>(w: &mut W, f: &mut F, s: &str) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    match find_escape(s.as_bytes(), 0) {
        None if s.is_empty() => Ok(()),
        None => f.write_string_fragment(w, s),
        Some(i) => write_escaped_tail(w, f, s, i),
    }
}

/// The rest of [`write_str_contents`] from the first byte that needs
/// escaping, at `first`: one byte at a time through a table, as serde_json
/// does, so an escape-dense string costs what it costs there.
#[cold]
#[inline(never)]
fn write_escaped_tail<W, F>(w: &mut W, f: &mut F, s: &str, first: usize) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = first;
    while i < bytes.len() {
        let b = bytes[i];
        let escape = ESCAPE[b as usize];
        if escape != 0 {
            if start < i {
                // Safety: `start` and `i` are 0, the length, or the index of
                // an ASCII byte (or one past it), so both are char boundaries.
                f.write_string_fragment(w, unsafe { s.get_unchecked(start..i) })?;
            }
            f.write_char_escape(w, char_escape(escape, b))?;
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        // Safety: as above.
        f.write_string_fragment(w, unsafe { s.get_unchecked(start..) })?;
    }
    Ok(())
}

/// serde_json's `ESCAPE` table: for each byte, 0 if it is written as it is,
/// else the letter of its escape (`u` for `\u00XX`). Keeping the letter in the
/// table (rather than mapping the byte to a `CharEscape` with a match) lets the
/// compiler fold the mapping and the formatter's own match into a lookup, as
/// it does in serde_json; a compare chain there mispredicts on mixed escapes.
static ESCAPE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0;
    while b < 0x20 {
        t[b] = b'u';
        b += 1;
    }
    t[0x08] = b'b';
    t[0x09] = b't';
    t[0x0A] = b'n';
    t[0x0C] = b'f';
    t[0x0D] = b'r';
    t[b'"' as usize] = b'"';
    t[b'\\' as usize] = b'\\';
    t
};

/// The `CharEscape` for an [`ESCAPE`] table entry, as in serde_json.
#[inline]
fn char_escape(escape: u8, byte: u8) -> CharEscape {
    match escape {
        b'b' => CharEscape::Backspace,
        b't' => CharEscape::Tab,
        b'n' => CharEscape::LineFeed,
        b'f' => CharEscape::FormFeed,
        b'r' => CharEscape::CarriageReturn,
        b'"' => CharEscape::Quote,
        b'\\' => CharEscape::ReverseSolidus,
        b'u' => CharEscape::AsciiControl(byte),
        _ => unreachable!(),
    }
}

/// Whether a byte needs escaping inside a JSON string: exactly the non-zero
/// entries of serde_json's `ESCAPE` table.
#[inline(always)]
const fn needs_escape(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;

/// For each byte of `x` (little-endian lanes), the high bit is set in the
/// result if the byte needs escaping. Bits above the lowest set lane can be
/// false positives (borrows propagate upwards), so only the lowest set lane is
/// meaningful; it is exact. Same test as serde_json's reader
/// (`read.rs`, `skip_to_escape`), with one `& !x` shared by the three terms:
/// `"` and `\\` are below 0x80, so XOR with them leaves each lane's high bit as
/// it is in `x`.
#[inline(always)]
pub(crate) fn escape_mask(x: u64) -> u64 {
    let control = x.wrapping_sub(ONES * 0x20);
    let quote = (x ^ (ONES * u64::from(b'"'))).wrapping_sub(ONES);
    let backslash = (x ^ (ONES * u64::from(b'\\'))).wrapping_sub(ONES);
    (control | quote | backslash) & !x & HIGHS
}

#[inline(always)]
fn load_le(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// `true` if no byte of `bytes` needs escaping in JSON text: the escape-free bit of a string whose
/// bytes no parser has vouched for (escape-decoded text, CBOR, an appended tail). The decision
/// needs no position, so where [`find_escape`] tests every 8-byte word, this tests a flag ORed
/// over 32 bytes (NEON on aarch64), so a dirty string still stops at its first dirty block.
#[inline]
pub(crate) fn is_escape_free(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is part of the aarch64 baseline; every load reads 16 bytes inside
            // `bytes` (the last one ends at `bytes.len()`, overlapping bytes already tested).
            return unsafe { neon::escape_free_16_or_more(bytes) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if bytes.len() >= 16 {
            let mut acc = 0u8;
            for &b in bytes {
                acc |= u8::from(needs_escape(b));
            }
            return acc == 0;
        }
    }
    find_escape(bytes, 0).is_none()
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn flags(v: uint8x16_t) -> uint8x16_t {
        let quote = vceqq_u8(v, vdupq_n_u8(b'"'));
        let backslash = vceqq_u8(v, vdupq_n_u8(b'\\'));
        let control = vcltq_u8(v, vdupq_n_u8(0x20));
        vorrq_u8(vorrq_u8(quote, backslash), control)
    }

    /// `bytes.len() >= 16`.
    #[inline]
    pub(super) unsafe fn escape_free_16_or_more(bytes: &[u8]) -> bool {
        let n = bytes.len();
        let p = bytes.as_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let a = flags(vld1q_u8(p.add(i)));
            let b = flags(vld1q_u8(p.add(i + 16)));
            if vmaxvq_u8(vorrq_u8(a, b)) != 0 {
                return false;
            }
            i += 32;
        }
        let mut m = vdupq_n_u8(0);
        if i + 16 <= n {
            m = flags(vld1q_u8(p.add(i)));
        }
        if i < n {
            m = vorrq_u8(m, flags(vld1q_u8(p.add(n - 16))));
        }
        vmaxvq_u8(m) == 0
    }
}

/// Index of the first byte at or after `from` that needs escaping.
#[inline]
pub(crate) fn find_escape(bytes: &[u8], from: usize) -> Option<usize> {
    let len = bytes.len();
    let mut i = from;
    if len - i < 8 {
        while i < len {
            if needs_escape(bytes[i]) {
                return Some(i);
            }
            i += 1;
        }
        return None;
    }
    while i + 8 <= len {
        let m = escape_mask(load_le(bytes, i));
        if m != 0 {
            return Some(i + (m.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    if i < len {
        // The last 8 bytes, overlapping bytes already found clean, so the
        // lowest flagged lane is at or after `i`.
        let at = len - 8;
        let m = escape_mask(load_le(bytes, at));
        if m != 0 {
            return Some(at + (m.trailing_zeros() / 8) as usize);
        }
    }
    None
}

#[cfg(test)]
mod escape_bit_sources {
    //! EXP-043d: where the escape-free bit of a heap string comes from. Each test uses strings
    //! no other test interns, so the first constructor of each string is the one under test.
    use super::*;
    use crate::IValueDeserSeed;
    use serde::Deserialize;

    fn bit(v: &IValue) -> bool {
        v.as_string().unwrap().as_str_escape_free().1
    }

    fn parse_json_text(text: &str) -> IValue {
        let mut de = serde_json::Deserializer::from_str(text);
        let v = IValueDeserSeed::new(None)
            .deserialize_json_compact_objects(&mut de)
            .unwrap();
        de.end().unwrap();
        v
    }

    fn assert_writes_like_serde(v: &IValue) {
        assert_eq!(to_string(v).unwrap(), serde_json::to_string(v).unwrap());
    }

    #[test]
    fn the_json_text_parser_marks_borrowed_strings_without_a_scan() {
        // (JSON source of the string, marked?)
        let cases: &[(&str, bool)] = &[
            (r#""043d parser: a plain borrowed string""#, true),
            (r#""043d parser: unicode é escape decodes clean""#, true),
            (r#""043d parser: solidus \/ escape decodes clean""#, true),
            (
                "\"043d parser: raw unicode \u{e9}\u{4e2d}\u{1f600} \u{2028}\u{2029} \u{7f}\"",
                true,
            ),
            (r#""043d parser: escaped \"quote\" stays unmarked""#, false),
            (
                r#""043d parser: escaped \\ backslash stays unmarked""#,
                false,
            ),
            (r#""043d parser: escaped \n newline stays unmarked""#, false),
            (
                r#""043d parser: escaped \u001f control stays unmarked""#,
                false,
            ),
            (r#""043d parser: escaped \u0000 nul stays unmarked""#, false),
        ];
        for &(src, marked) in cases {
            let v = parse_json_text(src);
            assert_eq!(bit(&v), marked, "{src}");
            assert_writes_like_serde(&v);
            // As an object key and a nested value too.
            let doc = format!(r#"{{{src}: [{src}, {{"k": {src}}}]}}"#);
            let v2 = parse_json_text(&doc);
            let (k, _) = v2.as_object().unwrap().iter().next().unwrap();
            assert_eq!(k.as_str_escape_free().1, marked, "{src} as a key");
            assert_writes_like_serde(&v2);
        }
    }

    #[test]
    fn serde_json_rejects_raw_control_characters_in_strings() {
        // The parser's "borrowed means clean" rests on this: a raw byte below 0x20 inside a
        // string is an error, so it can never reach `visit_borrowed_str`.
        for b in 0u8..0x20 {
            let text = format!("\"043d raw control {}x\"", b as char);
            let mut de = serde_json::Deserializer::from_str(&text);
            assert!(
                IValueDeserSeed::new(None)
                    .deserialize_json_compact_objects(&mut de)
                    .is_err(),
                "byte {b:#x}"
            );
            let mut de = serde_json::Deserializer::from_slice(text.as_bytes());
            assert!(IValueDeserSeed::new(None)
                .deserialize_json_compact_objects(&mut de)
                .is_err());
        }
    }

    #[test]
    fn other_deserializers_never_mark_borrowed_strings() {
        // ijson's own `&IValue` deserializer hands every string over borrowed, clean or not.
        for text in [
            "043d generic: a clean string of some length",
            "043d generic: \"quoted\" string of some length",
            "043d generic: control \u{1} string of some length",
        ] {
            let src = IValue::from(text);
            let copy = IValue::deserialize(&src).unwrap();
            assert!(!bit(&copy), "{text:?}");
            assert_writes_like_serde(&copy);
            // serde_json reached through the generic entry points: also unmarked.
            drop((src, copy));
            let json = serde_json::to_string(text).unwrap();
            let v: IValue = serde_json::from_str(&json).unwrap();
            assert!(!bit(&v), "{text:?}");
            drop(v);
            let mut de = serde_json::Deserializer::from_str(&json);
            let v = IValueDeserSeed::new(None)
                .deserialize_compact_objects(&mut de)
                .unwrap();
            assert!(!bit(&v), "{text:?}");
        }
    }

    #[test]
    fn concat_scans_only_the_appended_part() {
        let head = parse_json_text(r#""043d concat: a marked head string""#);
        let head = head.as_string().unwrap();
        assert!(head.as_str_escape_free().1);
        let clean = head.concat(" and a clean tail");
        assert_eq!(
            clean.as_str(),
            "043d concat: a marked head string and a clean tail"
        );
        assert!(clean.as_str_escape_free().1);
        for dirty in ["\"", "\\", "\n", "\u{1f}", "tail with a \" quote"] {
            let r = head.concat(dirty);
            assert!(!r.as_str_escape_free().1, "{dirty:?}");
            assert_writes_like_serde(&IValue::from(r));
        }
        // An unmarked head ("not known") gives an unmarked result.
        let unknown = IString::intern("043d concat: an unmarked head string");
        assert!(!unknown.concat(" clean tail").as_str_escape_free().1);
        // A clean inline head (tested in its word; the default build only, `thread_safe` has no
        // inline strings and `intern` leaves its heap string unmarked) and an empty head.
        let short = IString::intern("short");
        assert_eq!(
            short
                .concat(" grows past the inline limit 043d")
                .as_str_escape_free()
                .1,
            cfg!(not(feature = "thread_safe"))
        );
        assert!(
            IString::new()
                .concat("043d concat: from the empty string")
                .as_str_escape_free()
                .1
        );
        // Short results stay short; empty stays empty.
        assert_eq!(IString::intern("ab").concat("cd").as_str(), "abcd");
        assert!(IString::new().concat("").is_empty());
    }

    #[test]
    fn cbor_decoding_scans_new_strings() {
        let doc = r#"{"043d cbor clean key": "043d cbor: a clean value string",
                      "043d cbor \"dirty\" key": "043d cbor: a value with a \t tab"}"#;
        // Build with unmarked strings, encode, drop them, decode: the decoder makes them anew.
        let v: IValue = serde_json::from_str(doc).unwrap();
        let bytes = crate::encode(&v);
        drop(v);
        let d = crate::decode(&bytes).unwrap();
        for (k, val) in d.as_object().unwrap() {
            let clean = !k.as_str().bytes().any(needs_escape);
            assert_eq!(k.as_str_escape_free().1, clean, "{k:?}");
            let s = val.as_string().unwrap();
            let clean = !s.as_str().bytes().any(needs_escape);
            assert_eq!(s.as_str_escape_free().1, clean, "{s:?}");
        }
        assert_writes_like_serde(&d);
    }

    #[test]
    fn json_text_parse_writes_like_serde_on_every_byte() {
        // Every byte below 0x80, raw where JSON allows it and escaped otherwise, at every offset
        // of strings around the 8-byte word, parsed from JSON text into marked/unmarked strings.
        for len in 8..26usize {
            for at in 1..len {
                for b in 0u8..0x80 {
                    let mut s = vec![b'y'; len];
                    s[0] = b'4'; // keeps these strings apart from other tests'
                    s[at] = b;
                    let s = String::from_utf8(s).unwrap();
                    let src = serde_json::to_string(&s).unwrap();
                    let v = parse_json_text(&src);
                    assert_eq!(v.as_string().unwrap().as_str(), s);
                    assert_eq!(bit(&v), !s.bytes().any(needs_escape) && !src.contains('\\'));
                    assert_writes_like_serde(&v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_escape_free_matches_bytewise_test() {
        // Every length up to three 32-byte blocks plus a tail, a dirty byte at every position
        // (each of the three classes and the boundaries 0x1f/0x20), and the clean case.
        for len in 0..=100usize {
            let clean = vec![b'a'; len];
            assert!(is_escape_free(&clean), "len {len}");
            let high = vec![0xC3u8; len];
            assert!(is_escape_free(&high), "len {len} high bytes");
            for pos in 0..len {
                for b in [0u8, 0x1f, b'"', b'\\', 0x20, 0x7f, 0x80, 0xff] {
                    let mut v = clean.clone();
                    v[pos] = b;
                    assert_eq!(
                        is_escape_free(&v),
                        !needs_escape(b),
                        "len {len} pos {pos} byte {b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn escape_mask_matches_bytewise_test() {
        // Every byte value in every lane, with clean and dirty neighbours.
        for b in 0..=255u8 {
            for lane in 0..8 {
                for fill in [b'a', 0xFFu8, 0x80, b' '] {
                    let mut word = [fill; 8];
                    word[lane] = b;
                    let m = escape_mask(u64::from_le_bytes(word));
                    let expected = word.iter().position(|&x| needs_escape(x));
                    let got = if m == 0 {
                        None
                    } else {
                        Some((m.trailing_zeros() / 8) as usize)
                    };
                    assert_eq!(got, expected, "byte {b:#x} lane {lane} fill {fill:#x}");
                }
            }
        }
    }

    #[test]
    fn escape_free_strings_are_written_unscanned_and_unchanged() {
        // Both string implementations (default and `thread_safe`): the bit follows the bytes,
        // and the output is serde_json's either way.
        for text in [
            "a clean string longer than seven bytes",
            "needs \"escaping\" here",
            "tab\there and more",
            "unicode \u{e9}\u{4e2d}\u{1f600} clean",
            "\u{1f}control first",
        ] {
            let s = IString::intern_scanned(text);
            let clean = !text.bytes().any(needs_escape);
            assert_eq!(s.as_str_escape_free(), (text, clean), "{text:?}");
            let v: IValue = s.into();
            assert_eq!(to_string(&v).unwrap(), serde_json::to_string(text).unwrap());
        }
    }

    #[test]
    fn escape_table_matches_needs_escape() {
        for b in 0..=255u8 {
            assert_eq!(ESCAPE[b as usize] != 0, needs_escape(b), "byte {b:#x}");
        }
    }

    #[test]
    fn find_escape_every_position_and_length() {
        for len in 0..40usize {
            for pos in 0..=len {
                for &b in &[b'"', b'\\', 0u8, 0x1F, b'\n'] {
                    let mut v = vec![b'x'; len];
                    if pos < len {
                        v[pos] = b;
                    }
                    for from in 0..=len {
                        let expected = (from..len).find(|&i| needs_escape(v[i]));
                        assert_eq!(
                            find_escape(&v, from),
                            expected,
                            "len {len} pos {pos} from {from}"
                        );
                    }
                }
            }
        }
    }

    fn check(v: &IValue) {
        let expected = serde_json::to_vec(v).unwrap();
        assert_eq!(
            String::from_utf8_lossy(&to_vec(v).unwrap()),
            String::from_utf8_lossy(&expected)
        );
        let mut pretty = Vec::new();
        write_json(&mut pretty, &mut serde_json::ser::PrettyFormatter::new(), v).unwrap();
        let mut expected_pretty = Vec::new();
        serde::Serialize::serialize(
            v,
            &mut serde_json::Serializer::with_formatter(
                &mut expected_pretty,
                serde_json::ser::PrettyFormatter::new(),
            ),
        )
        .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&pretty),
            String::from_utf8_lossy(&expected_pretty)
        );
    }

    #[test]
    fn matches_serde_json_on_scalars_and_containers() {
        let text = r#"{"a":[1,2.5,-3,1e300,18446744073709551615,-9223372036854775808,0.1,1.0],
            "b":{"":"","x\"y":"tab\there\u0001\u001f\\ \"q\" é 日本 😀","nested":[[],{},[{}],null,true,false]},
            "long":"0123456789abcdefghijklmnopqrstuvwxyz\n0123456789abcdefghijklmnopqrstuvwxyz\u007f"}"#;
        let v: IValue = serde_json::from_str(text).unwrap();
        check(&v);
        check(&IValue::NULL);
        check(&IValue::from("plain"));
        check(&IValue::from(""));
    }

    #[test]
    fn matches_serde_json_on_typed_arrays() {
        use crate::{FPHAConfig, FloatType, IValueDeserSeed};
        let ints = "[0,1,-1,127,-128,255,32767,-32768,65535,2147483647,-2147483648,4294967295,9223372036854775807,-9223372036854775808,18446744073709551615]";
        let floats = "[0.3,0.1,-0.7,1.0,2.5,100.0,1e-7,3.4e38,65504.0,-0.0,6.1e-5,123456.789]";
        for text in [
            ints,
            floats,
            "[1,2,3]",
            "[300,-2]",
            "[70000]",
            "[-70000]",
            "[5000000000]",
            "[18446744073709551615,1]",
        ] {
            let v: IValue = serde_json::from_str(text).unwrap();
            check(&v);
            for t in [
                FloatType::F16,
                FloatType::BF16,
                FloatType::F32,
                FloatType::F64,
            ] {
                let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(t)));
                let mut de = serde_json::Deserializer::from_str(text);
                // Values out of range for the forced type are rejected; skip them.
                if let Ok(v) = serde::de::DeserializeSeed::deserialize(seed, &mut de) {
                    check(&v);
                }
            }
        }
    }
}

#[cfg(test)]
mod small_string_copy {
    //! EXP-064-L3: escape-free strings of at most `SMALL_STRING` bytes are copied inline into a
    //! `Vec<u8>` output; the bytes must equal serde_json's for every length and every writer.
    use super::*;
    use crate::IValueDeserSeed;

    fn parse_json_text(text: &str) -> IValue {
        let mut de = serde_json::Deserializer::from_str(text);
        let v = IValueDeserSeed::new(None)
            .deserialize_json_compact_objects(&mut de)
            .unwrap();
        de.end().unwrap();
        v
    }

    #[test]
    fn every_length_around_the_inline_copy_writes_like_serde() {
        let alphabet = "l3abcdefghijklmnopqrstuvwxyz0123\u{e9}\u{4e2d}";
        for n in 0..=40 {
            let text: String = alphabet.chars().cycle().take(n).collect();
            for doc in [
                format!(r#""{text}""#),
                format!(r#"{{"{text}": ["{text}", {{"k{n}": "{text}"}}]}}"#),
                format!(r#"["{text}\"q", "{text}"]"#),
            ] {
                let v = parse_json_text(&doc);
                let want = serde_json::to_vec(&v).unwrap();
                assert_eq!(to_vec(&v).unwrap(), want, "{doc}");
                let mut out = b"prefix".to_vec();
                to_writer(&mut out, &v).unwrap();
                assert_eq!(&out[6..], &want[..], "{doc}");
                let mut cursor = io::Cursor::new(Vec::new());
                to_writer(&mut cursor, &v).unwrap();
                assert_eq!(cursor.into_inner(), want, "{doc}");
            }
        }
    }

    #[test]
    fn writer_type_checks() {
        assert!(is_compact::<CompactFormatter>());
        assert!(!is_compact::<serde_json::ser::PrettyFormatter<'static>>());
        let mut v: Vec<u8> = Vec::new();
        assert!(as_vec(&mut v).is_some());
        let mut r = &mut v;
        assert!(as_vec(&mut r).is_some());
        let mut c = io::Cursor::new(Vec::<u8>::new());
        assert!(as_vec(&mut c).is_none());
        let mut s: Vec<u16> = Vec::new();
        assert!(as_vec(&mut s).is_none());
    }
}
