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
//! - there is no `Serialize` / `Serializer` indirection per value;
//! - for a `Vec<u8>` destination ([`append_compact`], [`to_vec`],
//!   [`to_string`]), a string token is written with one capacity test and its
//!   body copied and checked in the same pass.

use std::io;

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
#[must_use]
pub fn to_vec(value: &IValue) -> Vec<u8> {
    let mut out = Vec::with_capacity(INITIAL_CAPACITY);
    append_compact(&mut out, value);
    out
}

/// Appends `value` as compact JSON text to `out`.
///
/// Appends exactly the bytes `to_writer(&mut *out, value)` appends, and leaves
/// `out` with exactly the capacity that call leaves it with, whatever the
/// starting capacity.
///
/// This is the fast path for a `Vec<u8>` destination. Each string token
/// (comma, quotes, body, colon) is written with one capacity test, and its
/// body is copied and checked for bytes that need escaping in one pass, with
/// no `memcpy` call. A token that would make the buffer grow, or whose body
/// needs escaping, is written by the generic writer instead, so growth and
/// escapes behave exactly as they do there. Numbers, `null`, booleans and
/// typed arrays always go through [`CompactFormatter`].
pub fn append_compact(out: &mut Vec<u8>, value: &IValue) {
    match value.destructure_ref() {
        DestructuredRef::String(s) => put_istring(out, false, s, false),
        DestructuredRef::Object(o) => compact_object(out, o),
        DestructuredRef::Array(a) => compact_array(out, a),
        other => compact_scalar(out, other),
    }
}

fn compact_object(out: &mut Vec<u8>, o: &IObject) {
    out.push(b'{');
    let mut first = true;
    for (k, v) in o {
        put_istring(out, !first, k, true);
        first = false;
        // Leaf strings are written here rather than through a call.
        match v.destructure_ref() {
            DestructuredRef::String(s) => put_istring(out, false, s, false),
            DestructuredRef::Object(o) => compact_object(out, o),
            DestructuredRef::Array(a) => compact_array(out, a),
            other => compact_scalar(out, other),
        }
    }
    out.push(b'}');
}

fn compact_array(out: &mut Vec<u8>, a: &IArray) {
    let ArraySliceRef::Heterogeneous(items) = a.as_slice() else {
        // Typed arrays hold numbers only: the generic writer formats them.
        return compact_other_array(out, a);
    };
    out.push(b'[');
    let mut first = true;
    for v in items {
        match v.destructure_ref() {
            DestructuredRef::String(s) => put_istring(out, !first, s, false),
            other => {
                if !first {
                    out.push(b',');
                }
                match other {
                    DestructuredRef::Object(o) => compact_object(out, o),
                    DestructuredRef::Array(a) => compact_array(out, a),
                    other => compact_scalar(out, other),
                }
            }
        }
        first = false;
    }
    out.push(b']');
}

/// `null`, booleans and numbers, through the formatter's own methods:
/// `null` and booleans in line, numbers out of line.
#[inline(always)]
fn compact_scalar(out: &mut Vec<u8>, value: DestructuredRef<'_>) {
    match value {
        DestructuredRef::Null => CompactFormatter.write_null(out),
        DestructuredRef::Bool(b) => CompactFormatter.write_bool(out, b),
        DestructuredRef::Number(n) => {
            compact_number(out, n);
            Ok(())
        }
        // Strings and containers are written by the callers.
        DestructuredRef::String(s) => write_str(out, &mut CompactFormatter, s.as_str()),
        DestructuredRef::Array(a) => write_array(out, &mut CompactFormatter, a),
        DestructuredRef::Object(o) => write_object(out, &mut CompactFormatter, o),
    }
    .expect("writing to a Vec cannot fail");
}

#[inline(never)]
fn compact_number(out: &mut Vec<u8>, n: &INumber) {
    write_number(out, &mut CompactFormatter, n).expect("writing to a Vec cannot fail");
}

#[inline(never)]
fn compact_other_array(out: &mut Vec<u8>, a: &IArray) {
    write_array(out, &mut CompactFormatter, a).expect("writing to a Vec cannot fail");
}

/// Appends `[,]"s"[:]`: the comma when `comma`, the colon when `colon`.
/// [`put_string`] for an [`IString`]: a string marked escape-free (EXP-043d) is copied without
/// the check.
#[inline(always)]
fn put_istring(out: &mut Vec<u8>, comma: bool, s: &IString, colon: bool) {
    let (text, clean) = s.as_str_escape_free();
    if clean {
        if !fused::try_put_string::<false>(out, comma, text, colon) {
            put_string_generic(out, comma, text, colon);
        }
    } else {
        put_string(out, comma, text, colon);
    }
}

#[inline(always)]
fn put_string(out: &mut Vec<u8>, comma: bool, s: &str, colon: bool) {
    if !fused::try_put_string::<true>(out, comma, s, colon) {
        put_string_generic(out, comma, s, colon);
    }
}

/// [`put_string`] through the generic writer: what `to_writer` does for the
/// same token, with the same growth.
#[cold]
#[inline(never)]
fn put_string_generic(out: &mut Vec<u8>, comma: bool, s: &str, colon: bool) {
    if comma {
        out.push(b',');
    }
    write_str(out, &mut CompactFormatter, s).expect("writing to a Vec cannot fail");
    if colon {
        out.push(b':');
    }
}

/// The only `unsafe` code of the fast path: raw writes into the spare
/// capacity of a `Vec<u8>` and the copy-and-check loops.
mod fused {
    use super::escape_mask;

    /// Writes `[,]"s"[:]` into the spare capacity of `out` and returns true
    /// when the spare capacity holds the whole token and `s` needs no
    /// escaping. Otherwise returns false and leaves `out` as it was (bytes
    /// may have been written past its length, which is not observable).
    #[inline(always)]
    pub(super) fn try_put_string<const CHECK: bool>(
        out: &mut Vec<u8>,
        comma: bool,
        s: &str,
        colon: bool,
    ) -> bool {
        let n = s.len();
        let len = out.len();
        // `n + 4` cannot overflow: `s` is an allocation of `n` bytes.
        if out.capacity() - len < n + 4 {
            return false;
        }
        let comma = usize::from(comma);
        let colon = usize::from(colon);
        // Safety: the spare capacity holds `n + 4` bytes, and at most
        // `comma + 1 + n + 1 + colon <= n + 4` are written, all inside it.
        // `copy_check` reads exactly `n` bytes of `s` and writes exactly `n`
        // bytes at `body`, which does not overlap `s` (`out` is borrowed
        // mutably, so `s` is not inside it). Every written byte is
        // initialised before `set_len` covers it.
        unsafe {
            let start = out.as_mut_ptr().add(len);
            start.write(b',');
            let quote = start.add(comma);
            quote.write(b'"');
            let body = quote.add(1);
            if CHECK {
                if !copy_check(s.as_ptr(), n, body) {
                    return false;
                }
            } else {
                copy_only(s.as_ptr(), n, body);
            }
            let close = body.add(n);
            close.write(b'"');
            close.add(1).write(b':');
            out.set_len(len + comma + n + 2 + colon);
        }
        true
    }

    /// [`copy_check`] without the check, for strings known to need no escaping.
    ///
    /// # Safety
    ///
    /// As [`copy_check`].
    #[inline(always)]
    unsafe fn copy_only(src: *const u8, n: usize, dst: *mut u8) {
        if n >= 16 {
            let mut i = 0;
            while i + 16 <= n {
                let v = src.add(i).cast::<u128>().read_unaligned();
                dst.add(i).cast::<u128>().write_unaligned(v);
                i += 16;
            }
            if i != n {
                let v = src.add(n - 16).cast::<u128>().read_unaligned();
                dst.add(n - 16).cast::<u128>().write_unaligned(v);
            }
        } else if n >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(n - 8).cast::<u64>().write_unaligned(b);
        } else if n >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(n - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(n - 4).cast::<u32>().write_unaligned(b);
        } else if n > 0 {
            let (a, b, c) = (src.read(), src.add(n / 2).read(), src.add(n - 1).read());
            dst.write(a);
            dst.add(n / 2).write(b);
            dst.add(n - 1).write(c);
        }
    }

    /// A word whose lanes need no escaping, used to fill unused lanes.
    const CLEAN: u64 = 0x6161_6161_6161_6161;

    /// Copies `n` bytes from `src` to `dst` and returns whether none of them
    /// needs escaping. It reads and writes only `src[..n]` and `dst[..n]`
    /// (shorter strings are covered by overlapping loads and stores, never by
    /// reading past the end). When it returns false, some bytes may not have
    /// been copied.
    ///
    /// # Safety
    ///
    /// `src` is readable and `dst` writable for `n` bytes, and they do not
    /// overlap.
    #[inline(always)]
    unsafe fn copy_check(src: *const u8, n: usize, dst: *mut u8) -> bool {
        if n >= 16 {
            let mut i = 0;
            while i + 16 <= n {
                if !copy_check_16(src.add(i), dst.add(i)) {
                    return false;
                }
                i += 16;
            }
            // The last 16 bytes, overlapping bytes already copied and checked.
            i == n || copy_check_16(src.add(n - 16), dst.add(n - 16))
        } else if n >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(n - 8).cast::<u64>().write_unaligned(b);
            (escape_mask(u64::from_le(a)) | escape_mask(u64::from_le(b))) == 0
        } else if n >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(n - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(n - 4).cast::<u32>().write_unaligned(b);
            escape_mask(u64::from(u32::from_le(a)) | (u64::from(u32::from_le(b)) << 32)) == 0
        } else if n > 0 {
            // 1 to 3 bytes: the first, middle and last cover them all.
            let (a, b, c) = (src.read(), src.add(n / 2).read(), src.add(n - 1).read());
            dst.write(a);
            dst.add(n / 2).write(b);
            dst.add(n - 1).write(c);
            let w = u64::from(a) | (u64::from(b) << 8) | (u64::from(c) << 16) | (CLEAN << 24);
            escape_mask(w) == 0
        } else {
            true
        }
    }

    /// Copies 16 bytes and returns whether none needs escaping.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn copy_check_16(src: *const u8, dst: *mut u8) -> bool {
        use core::arch::aarch64::{
            vceqq_u8, vcltq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8, vorrq_u8, vst1q_u8,
        };
        let v = vld1q_u8(src);
        vst1q_u8(dst, v);
        let bad = vorrq_u8(
            vcltq_u8(v, vdupq_n_u8(0x20)),
            vorrq_u8(
                vceqq_u8(v, vdupq_n_u8(b'"')),
                vceqq_u8(v, vdupq_n_u8(b'\\')),
            ),
        );
        vmaxvq_u8(bad) == 0
    }

    /// Copies 16 bytes and returns whether none needs escaping.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[inline(always)]
    unsafe fn copy_check_16(src: *const u8, dst: *mut u8) -> bool {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_min_epu8, _mm_movemask_epi8,
            _mm_or_si128, _mm_set1_epi8, _mm_storeu_si128,
        };
        let v = _mm_loadu_si128(src.cast::<__m128i>());
        _mm_storeu_si128(dst.cast::<__m128i>(), v);
        // `v < 0x20` (unsigned) is `min(v, 0x1F) == v`.
        let control = _mm_cmpeq_epi8(_mm_min_epu8(v, _mm_set1_epi8(0x1F)), v);
        let quote = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8));
        let backslash = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8));
        _mm_movemask_epi8(_mm_or_si128(control, _mm_or_si128(quote, backslash))) == 0
    }

    /// Copies 16 bytes and returns whether none needs escaping.
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    #[inline(always)]
    unsafe fn copy_check_16(src: *const u8, dst: *mut u8) -> bool {
        let a = src.cast::<u64>().read_unaligned();
        let b = src.add(8).cast::<u64>().read_unaligned();
        dst.cast::<u64>().write_unaligned(a);
        dst.add(8).cast::<u64>().write_unaligned(b);
        (escape_mask(u64::from_le(a)) | escape_mask(u64::from_le(b))) == 0
    }
}

/// Serialises `value` as compact JSON text into a new string.
///
/// Produces exactly the string `serde_json::to_string(value)` produces.
#[must_use]
pub fn to_string(value: &IValue) -> String {
    let out = to_vec(value);
    // Safety: the writer only emits ASCII punctuation, ASCII number text,
    // ASCII escapes and runs of the input strings split at ASCII bytes, so
    // the output is valid UTF-8 (serde_json's `to_string` relies on the same).
    unsafe { String::from_utf8_unchecked(out) }
}

/// Serialises `value` into a new byte vector, with the tokens laid out by
/// `formatter`.
#[must_use]
pub fn to_vec_with_formatter<F>(value: &IValue, formatter: &mut F) -> Vec<u8>
where
    F: ?Sized + Formatter,
{
    let mut out = Vec::with_capacity(INITIAL_CAPACITY);
    write_value(&mut out, formatter, value).expect("writing to a Vec cannot fail");
    out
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
    let (s, escape_free) = s.as_str_escape_free();
    if escape_free {
        // Only non-empty strings are reported escape-free, so the fragment is never empty.
        f.begin_string(w)?;
        f.write_string_fragment(w, s)?;
        f.end_string(w)
    } else {
        write_str(w, f, s)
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
        assert_eq!(to_string(v), serde_json::to_string(v).unwrap());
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

    /// `append_compact` against `to_writer`: bytes and final capacity, from
    /// several starting capacities, for every length 0..=70 with each kind
    /// of byte (clean, each escape, DEL, a 2-byte UTF-8 sequence) at every
    /// position, as an object key, an object value and an array element.
    #[test]
    fn append_compact_matches_to_writer_bytes_and_capacity() {
        // Under Miri: every length up to 35 (all paths, both overlap cases of
        // the 16-byte block) and fewer capacities, to keep the run short.
        let max_len = if cfg!(miri) { 35 } else { 70 };
        let caps: &[usize] = if cfg!(miri) {
            &[0, 7, 4096]
        } else {
            &[0, 1, 3, 7, 16, 21, 64, 128, 4096]
        };
        for len in 0..=max_len {
            for pos in 0..=len {
                for kind in ["x", "\"", "\\", "\u{0}", "\u{1f}", "\n", "\u{7f}", "é"] {
                    let mut text = "a".repeat(len);
                    if pos < len {
                        text.replace_range(pos..=pos, kind);
                    }
                    let mut obj = IObject::new();
                    obj.insert(text.as_str(), IValue::from(text.as_str()))
                        .unwrap();
                    let arr: Vec<IValue> = vec![
                        IValue::from(text.as_str()),
                        IValue::NULL,
                        IValue::from(text.as_str()),
                    ];
                    obj.insert("k", IValue::from(arr)).unwrap();
                    obj.insert("n", IValue::from(1.5)).unwrap();
                    let v: IValue = obj.into();
                    for &cap in caps {
                        let mut want = Vec::with_capacity(cap);
                        to_writer(&mut want, &v).unwrap();
                        let mut got = Vec::with_capacity(cap);
                        append_compact(&mut got, &v);
                        assert_eq!(got, want, "len {len} pos {pos} kind {kind:?} cap {cap}");
                        assert_eq!(
                            got.capacity(),
                            want.capacity(),
                            "len {len} pos {pos} cap {cap}"
                        );
                    }
                    // Appending after existing content.
                    let mut want = b"prefix".to_vec();
                    to_writer(&mut want, &v).unwrap();
                    let mut got = b"prefix".to_vec();
                    append_compact(&mut got, &v);
                    assert_eq!(got, want);
                    assert_eq!(got.capacity(), want.capacity());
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
            assert_eq!(to_string(&v), serde_json::to_string(text).unwrap());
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
            String::from_utf8_lossy(&to_vec(v)),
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
