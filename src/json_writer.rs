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

/// Appends `value` as compact JSON text to `out`.
///
/// Produces exactly the bytes `serde_json::to_writer(&mut *out, value)` appends. Unlike
/// [`to_writer`], it writes through a raw cursor into `out`'s spare capacity: the cursor lives in
/// registers, each token is checked against the end of the reserved space, `out` is grown only
/// when a token does not fit, and its length is set once at the end. Reserve the expected size
/// in `out` beforehand to avoid growing it at all.
///
/// Numbers are formatted in place rather than through `CompactFormatter`: integers as their
/// decimal digits (the only spelling serde_json's `itoa` can produce), floats with
/// `ryu::raw::format64` / `format32`, which is what serde_json 1.0.146's `CompactFormatter`
/// calls. A serde_json that formats floats differently (1.0.154 and later use another
/// formatter) breaks the byte identity of float tokens; the tests compare against the linked
/// serde_json and catch it.
pub fn write_compact_into(out: &mut Vec<u8>, value: &IValue) {
    let c = Cur::of(out);
    let c = cur_value(out, c, value);
    // SAFETY: `c.p` is inside `out`'s allocation (at most its end), and every byte from the old
    // length up to it was written by the cursor.
    unsafe { c.commit(out) };
}

/// Serialises `value` as compact JSON text into a new byte vector.
///
/// Produces exactly the bytes `serde_json::to_vec(value)` produces.
///
/// # Errors
///
/// Never fails; the `Result` is kept for the signature's sake.
pub fn to_vec(value: &IValue) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(INITIAL_CAPACITY);
    write_compact_into(&mut out, value);
    Ok(out)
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

/// The compact writer's output cursor: the next byte to write and the end of the reserved space
/// of the output `Vec`. It is passed and returned by value (two registers), so the walk never
/// reloads the `Vec`'s pointer, length or capacity from memory between tokens; the `Vec` itself
/// is only touched when a token does not fit ([`Cur::grow`]) and once at the end
/// ([`Cur::commit`]).
#[derive(Clone, Copy)]
struct Cur {
    p: *mut u8,
    end: *mut u8,
}

impl Cur {
    #[inline(always)]
    fn of(out: &mut Vec<u8>) -> Cur {
        let len = out.len();
        let cap = out.capacity();
        let base = out.as_mut_ptr();
        // SAFETY: `len <= cap`, both offsets are inside (or one past) the allocation.
        unsafe {
            Cur {
                p: base.add(len),
                end: base.add(cap),
            }
        }
    }

    /// Sets `out`'s length to the cursor.
    ///
    /// # Safety
    ///
    /// `self` must come from [`Cur::of`] / [`Cur::grow`] on `out` (with no reallocation since)
    /// and every byte below `self.p` must be initialised.
    #[inline(always)]
    unsafe fn commit(self, out: &mut Vec<u8>) {
        let len = self.p.offset_from(out.as_ptr()) as usize;
        out.set_len(len);
    }

    /// A cursor with at least `n` bytes of room.
    #[inline(always)]
    fn room(self, out: &mut Vec<u8>, n: usize) -> Cur {
        if (self.end as usize) - (self.p as usize) >= n {
            self
        } else {
            self.grow(out, n)
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(self, out: &mut Vec<u8>, n: usize) -> Cur {
        // SAFETY: the cursor's invariant (see `commit`).
        unsafe { self.commit(out) };
        out.reserve(n);
        Cur::of(out)
    }

    /// Writes one byte. Needs 1 byte of room.
    #[inline(always)]
    unsafe fn byte(self, b: u8) -> Cur {
        self.p.write(b);
        Cur {
            p: self.p.add(1),
            end: self.end,
        }
    }

    /// Moves the cursor past `n` bytes written at `self.p`. Needs `n` bytes of room, all written.
    #[inline(always)]
    unsafe fn advance(self, n: usize) -> Cur {
        Cur {
            p: self.p.add(n),
            end: self.end,
        }
    }

    /// Copies `bytes`. Needs `bytes.len()` bytes of room.
    #[inline(always)]
    unsafe fn bytes(self, bytes: &[u8]) -> Cur {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.p, bytes.len());
        Cur {
            p: self.p.add(bytes.len()),
            end: self.end,
        }
    }
}

/// Room an integer token needs: at most 20 bytes (`-9223372036854775808`,
/// `18446744073709551615`).
const INT_ROOM: usize = 20;

/// Two ASCII digits for every value below 100 (the table `itoa` uses).
static DEC_DIGITS_LUT: [u8; 200] = *b"\
      0001020304050607080910111213141516171819\
      2021222324252627282930313233343536373839\
      4041424344454647484950515253545556575859\
      6061626364656667686970717273747576777879\
      8081828384858687888990919293949596979899";

/// Number of decimal digits of `v`.
#[inline(always)]
fn decimal_len(v: u64) -> usize {
    const POW10: [u64; 20] = {
        let mut t = [1u64; 20];
        let mut i = 1;
        while i < 20 {
            t[i] = t[i - 1] * 10;
            i += 1;
        }
        t
    };
    let bits = 64 - (v | 1).leading_zeros() as usize;
    // floor(log10(2^bits)) is the digit count of 2^bits - 1 or one less.
    let t = (bits * 1233) >> 12;
    // `v | 1` makes 0 one digit long and changes no comparison with a power of ten.
    t + 1 - ((v | 1) < POW10[t]) as usize
}

/// Writes the decimal digits of `v` at the cursor, the way `itoa` produces them (four digits per
/// step from the right through [`DEC_DIGITS_LUT`]), but straight into the output.
///
/// # Safety
///
/// [`INT_ROOM`] bytes of room.
#[inline(always)]
unsafe fn cur_digits(c: Cur, mut v: u64) -> Cur {
    let n = decimal_len(v);
    let lut = DEC_DIGITS_LUT.as_ptr();
    let mut end = c.p.add(n);
    while v >= 10_000 {
        let rem = (v % 10_000) as usize;
        v /= 10_000;
        end = end.sub(4);
        core::ptr::copy_nonoverlapping(lut.add((rem / 100) * 2), end, 2);
        core::ptr::copy_nonoverlapping(lut.add((rem % 100) * 2), end.add(2), 2);
    }
    let mut v = v as usize;
    if v >= 100 {
        end = end.sub(2);
        core::ptr::copy_nonoverlapping(lut.add((v % 100) * 2), end, 2);
        v /= 100;
    }
    if v < 10 {
        end = end.sub(1);
        *end = b'0' + v as u8;
    } else {
        end = end.sub(2);
        core::ptr::copy_nonoverlapping(lut.add(v * 2), end, 2);
    }
    debug_assert_eq!(end, c.p);
    c.advance(n)
}

/// An integer token, as `CompactFormatter::write_i64` writes it: the decimal digits, after a
/// `-` for negative values (a decimal integer has one spelling, so this is `itoa`'s output).
#[inline(always)]
fn cur_i64(out: &mut Vec<u8>, c: Cur, v: i64) -> Cur {
    let mut c = c.room(out, INT_ROOM);
    // SAFETY: `INT_ROOM` bytes of room: the sign and at most 19 digits.
    unsafe {
        if v < 0 {
            c = c.byte(b'-');
        }
        cur_digits(c, v.unsigned_abs())
    }
}

/// An integer token, as `CompactFormatter::write_u64` writes it.
#[inline(always)]
fn cur_u64(out: &mut Vec<u8>, c: Cur, v: u64) -> Cur {
    let c = c.room(out, INT_ROOM);
    // SAFETY: `INT_ROOM` bytes of room.
    unsafe { cur_digits(c, v) }
}

/// Room a float token needs: `ryu` writes at most 24 bytes for an f64 and 16 for an f32.
const F64_ROOM: usize = 24;
const F32_ROOM: usize = 16;

/// serde_json's `serialize_f64`: NaN and infinities are written as `null`. A finite value is
/// what `CompactFormatter::write_f64` writes (`ryu::Buffer::format_finite`, which is
/// `ryu::raw::format64` into the buffer), formatted once, straight into the cursor.
///
/// Byte identity holds while the linked serde_json formats floats with `ryu` (1.0.146 does);
/// the writer's unit tests and `tests/json_writer_diff.rs` compare against serde_json's output.
#[inline(always)]
fn cur_f64(out: &mut Vec<u8>, c: Cur, v: f64) -> Cur {
    if v.is_finite() {
        let c = c.room(out, F64_ROOM);
        // SAFETY: `v` is finite and there are `F64_ROOM` bytes of room.
        unsafe {
            let n = ryu::raw::format64(v, c.p);
            c.advance(n)
        }
    } else {
        cur_lit(out, c, b"null")
    }
}

/// serde_json's `serialize_f32`, formatted like [`cur_f64`] with `ryu::raw::format32`.
#[inline(always)]
fn cur_f32(out: &mut Vec<u8>, c: Cur, v: f32) -> Cur {
    if v.is_finite() {
        let c = c.room(out, F32_ROOM);
        // SAFETY: `v` is finite and there are `F32_ROOM` bytes of room.
        unsafe {
            let n = ryu::raw::format32(v, c.p);
            c.advance(n)
        }
    } else {
        cur_lit(out, c, b"null")
    }
}

#[inline(always)]
fn cur_lit(out: &mut Vec<u8>, c: Cur, lit: &[u8]) -> Cur {
    let c = c.room(out, lit.len());
    // SAFETY: room for `lit`.
    unsafe { c.bytes(lit) }
}

/// [`write_value`] with `CompactFormatter`, through the cursor.
#[inline]
fn cur_value(out: &mut Vec<u8>, c: Cur, value: &IValue) -> Cur {
    match value.destructure_ref() {
        DestructuredRef::Null => cur_lit(out, c, b"null"),
        DestructuredRef::Bool(true) => cur_lit(out, c, b"true"),
        DestructuredRef::Bool(false) => cur_lit(out, c, b"false"),
        DestructuredRef::Number(n) => cur_number(out, c, n),
        DestructuredRef::String(s) => cur_istr(out, c, s),
        DestructuredRef::Array(a) => cur_array(out, c, a),
        DestructuredRef::Object(o) => cur_object(out, c, o),
    }
}

/// [`write_number`] through the cursor.
///
/// Kept out of line: the integer digit loop and the float call inlined here at every number site
/// of [`cur_value`] made that recursive function about 2 KiB larger, and the deep-nesting rows
/// paid for it. One call per number keeps the hot walk compact; typed arrays still format their
/// elements inline in their own loops.
#[inline(never)]
fn cur_number(out: &mut Vec<u8>, c: Cur, n: &INumber) -> Cur {
    if n.has_decimal_point() {
        cur_f64(out, c, n.to_f64().unwrap())
    } else if let Some(v) = n.to_i64() {
        cur_i64(out, c, v)
    } else {
        cur_u64(out, c, n.to_u64().unwrap())
    }
}

/// [`write_seq`] through the cursor: `[`, the items separated by `,`, `]`.
#[inline(always)]
fn cur_seq<T>(
    out: &mut Vec<u8>,
    c: Cur,
    items: &[T],
    mut item: impl FnMut(&mut Vec<u8>, Cur, &T) -> Cur,
) -> Cur {
    let mut c = c.room(out, 2);
    // SAFETY: 2 bytes of room: `[` and either `]` or the first item's room check.
    c = unsafe { c.byte(b'[') };
    let mut it = items.iter();
    if let Some(v) = it.next() {
        c = item(out, c, v);
        for v in it {
            c = c.room(out, 1);
            // SAFETY: 1 byte of room.
            c = unsafe { c.byte(b',') };
            c = item(out, c, v);
        }
        c = c.room(out, 1);
    }
    // SAFETY: 1 byte of room (checked above, or the second byte of the first check).
    unsafe { c.byte(b']') }
}

/// [`write_array`] through the cursor.
///
/// Kept out of line too, so the typed-array element loops it selects do not grow [`cur_value`].
#[inline(never)]
fn cur_array(out: &mut Vec<u8>, c: Cur, a: &IArray) -> Cur {
    match a.as_slice() {
        ArraySliceRef::Heterogeneous(s) => cur_seq(out, c, s, cur_value),
        ArraySliceRef::I8(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::U8(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::I16(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::U16(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::I32(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::U32(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v.into())),
        ArraySliceRef::I64(s) => cur_seq(out, c, s, |o, c, &v| cur_i64(o, c, v)),
        ArraySliceRef::U64(s) => cur_seq(out, c, s, |o, c, &v| match i64::try_from(v) {
            Ok(v) => cur_i64(o, c, v),
            Err(_) => cur_u64(o, c, v),
        }),
        ArraySliceRef::F64(s) => cur_seq(out, c, s, |o, c, &v| cur_f64(o, c, v)),
        ArraySliceRef::F32(s) => cur_seq(out, c, s, |o, c, &v| cur_f32(o, c, v)),
        ArraySliceRef::F16(s) => cur_seq(out, c, s, |o, c, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| f16::from_f64(p) == v);
            cur_f64(o, c, shortest)
        }),
        ArraySliceRef::BF16(s) => cur_seq(out, c, s, |o, c, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| bf16::from_f64(p) == v);
            cur_f64(o, c, shortest)
        }),
    }
}

/// [`write_object`] through the cursor: `{`, `key:value` pairs separated by `,`, `}`.
fn cur_object(out: &mut Vec<u8>, c: Cur, o: &IObject) -> Cur {
    let mut c = c.room(out, 1);
    // SAFETY: 1 byte of room.
    c = unsafe { c.byte(b'{') };
    let mut first = true;
    for (k, v) in o {
        let (key, escape_free) = k.as_str_escape_free();
        if escape_free {
            // `,"key":` in one room check.
            c = c.room(out, key.len() + 4);
            // SAFETY: room for the separator, both quotes, the key and the colon.
            unsafe {
                if !first {
                    c = c.byte(b',');
                }
                c = c.byte(b'"').bytes(key.as_bytes()).byte(b'"').byte(b':');
            }
        } else {
            if !first {
                c = c.room(out, 1);
                // SAFETY: 1 byte of room.
                c = unsafe { c.byte(b',') };
            }
            c = cur_str(out, c, key);
            c = c.room(out, 1);
            // SAFETY: 1 byte of room.
            c = unsafe { c.byte(b':') };
        }
        c = cur_value(out, c, v);
        first = false;
    }
    c = c.room(out, 1);
    // SAFETY: 1 byte of room.
    unsafe { c.byte(b'}') }
}

/// [`write_istr`] through the cursor.
#[inline]
fn cur_istr(out: &mut Vec<u8>, c: Cur, s: &IString) -> Cur {
    let (s, escape_free) = s.as_str_escape_free();
    if escape_free {
        let c = c.room(out, s.len() + 2);
        // SAFETY: room for the quotes and the bytes.
        unsafe { c.byte(b'"').bytes(s.as_bytes()).byte(b'"') }
    } else {
        cur_str(out, c, s)
    }
}

/// [`write_str`] through the cursor: scan, then one copy for a clean string.
#[inline]
fn cur_str(out: &mut Vec<u8>, c: Cur, s: &str) -> Cur {
    match find_escape(s.as_bytes(), 0) {
        None => {
            let c = c.room(out, s.len() + 2);
            // SAFETY: room for the quotes and the bytes.
            unsafe { c.byte(b'"').bytes(s.as_bytes()).byte(b'"') }
        }
        Some(i) => cur_escaped(out, c, s, i),
    }
}

/// [`write_escaped_tail`] through the cursor, quotes included: `s[..first]` is clean.
#[cold]
#[inline(never)]
fn cur_escaped(out: &mut Vec<u8>, c: Cur, s: &str, first: usize) -> Cur {
    let bytes = s.as_bytes();
    let mut c = c.room(out, first + 1);
    // SAFETY: room for the quote and the clean head.
    c = unsafe { c.byte(b'"').bytes(&bytes[..first]) };
    let mut start = first;
    let mut i = first;
    while i < bytes.len() {
        let b = bytes[i];
        let escape = ESCAPE[b as usize];
        if escape != 0 {
            c = c.room(out, i - start + 6);
            // SAFETY: room for the clean run and the longest escape (`\u00XX`).
            unsafe {
                c = c.bytes(&bytes[start..i]).byte(b'\\').byte(escape);
                if escape == b'u' {
                    static HEX_DIGITS: [u8; 16] = *b"0123456789abcdef";
                    c = c
                        .byte(b'0')
                        .byte(b'0')
                        .byte(HEX_DIGITS[(b >> 4) as usize])
                        .byte(HEX_DIGITS[(b & 0xF) as usize]);
                }
            }
            start = i + 1;
        }
        i += 1;
    }
    c = c.room(out, bytes.len() - start + 1);
    // SAFETY: room for the clean tail and the closing quote.
    unsafe { c.bytes(&bytes[start..]).byte(b'"') }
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
        // The generic writer (any `io::Write`) and the cursor agree.
        let mut generic = Vec::new();
        to_writer(&mut generic, v).unwrap();
        assert_eq!(generic, expected);
        // The cursor appends after existing bytes and grows from any starting capacity
        // (every capacity up to the output length, in at most ~64 steps).
        let step = (expected.len() / 64).max(1);
        for cap in (0..=expected.len() + 2).step_by(step) {
            let mut out = Vec::with_capacity(cap);
            out.push(b'[');
            write_compact_into(&mut out, v);
            assert_eq!(&out[1..], &expected[..], "capacity {cap}");
        }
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
    fn decimal_len_counts_digits() {
        let mut p = 1u64;
        for d in 1..=20 {
            assert_eq!(decimal_len(p), d, "{p}");
            if d > 1 {
                assert_eq!(decimal_len(p - 1), d - 1, "{}", p - 1);
            }
            p = p.wrapping_mul(10);
        }
        assert_eq!(decimal_len(0), 1);
        assert_eq!(decimal_len(u64::MAX), 20);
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
