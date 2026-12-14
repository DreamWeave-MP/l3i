//! Checkpoints: a named set of f32 matrices as one run of bytes, with a SHA-256 over them that a
//! record of where a model came from can cite.
//!
//! The format is this crate's own, and binary: structured text belongs to the layer above. Every
//! integer is little-endian.
//!
//! | Bytes | What |
//! |---|---|
//! | 8 | `L3ICKPT1`: the format and its version |
//! | 4 | how many entries, u32 |
//! | each entry | the length of its name, u16, from 1; the name, UTF-8; its rows, u32; its columns, u32; its elements, f32, row by row |
//! | 32 | the SHA-256 of every byte before these |
//!
//! Entries are in ascending order of their names' bytes, and no name is there twice. With no offsets,
//! no padding and one order, a set of names, shapes and elements has exactly one encoding, so its hash
//! is a hash of the content and not of how it happened to be written. An entry's elements follow its
//! header at once: there are no ranges to overlap or to point outside the bytes.
//!
//! The hash finds bytes that were damaged. It is not a signature: whoever can write a checkpoint can
//! write its hash, so [`load`] reads everything else as if it were hostile, and reads nothing but the
//! bytes it was given.

use sha2::{Digest as _, Sha256};

use crate::Result;
use crate::compute::{Shape, View, error, may_allocate};

/// The first bytes of a checkpoint.
pub const MAGIC: [u8; 8] = *b"L3ICKPT1";
/// The bytes of a checkpoint's hash.
pub const HASH_BYTES: usize = 32;
/// The bytes before the first entry.
const HEADER: usize = MAGIC.len() + 4;
/// The fewest bytes an entry can be: its name's length, one byte of name, its rows and its columns.
const LEAST_ENTRY: usize = 2 + 1 + 4 + 4;

/// One named matrix: its elements are little-endian f32, row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry<'a> {
    pub name: &'a str,
    pub rows: usize,
    pub cols: usize,
    pub bytes: &'a [u8],
}

impl<'a> Entry<'a> {
    /// The matrix's shape.
    #[must_use]
    pub fn shape(&self) -> Shape {
        Shape::Matrix(self.rows, self.cols)
    }
    /// The matrix where it lies, to run a program on or to make a tensor of.
    pub fn view(&self) -> Result<View<'a>> {
        View::contiguous(self.bytes, self.shape())
    }
}

/// A matrix to save: an [`Entry`] whose elements `elements` writes into the `size` bytes it is given.
pub(crate) struct Unsaved<'a, W> {
    pub(crate) name: &'a str,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) size: usize,
    pub(crate) elements: W,
}

/// How many bytes `rows` by `cols` f32 elements are, if that is a number.
fn sized(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols)?.checked_mul(4)
}

/// The SHA-256 of `bytes`.
fn hash_of(bytes: &[u8]) -> [u8; HASH_BYTES] {
    Sha256::digest(bytes).into()
}

/// The checkpoint of `entries`, in whatever order they are given: its last [`HASH_BYTES`] bytes are
/// its hash.
///
/// Refused: a name that is empty, longer than 65,535 bytes or given twice; a matrix of more rows or
/// columns than 32 bits count, or whose bytes are not its rows times its columns of f32; more
/// entries than 32 bits count; and a checkpoint that memory cannot be had for.
pub fn save(entries: &[Entry<'_>]) -> Result<Vec<u8>> {
    let mut ordered = Vec::with_capacity(entries.len());
    for Entry { name, rows, cols, bytes } in entries {
        let elements = move |out: &mut [u8]| out.copy_from_slice(bytes);
        ordered.push(Unsaved { name, rows: *rows, cols: *cols, size: bytes.len(), elements });
    }
    let size = measure(&mut ordered)?;
    let mut out = Vec::new();
    if !may_allocate(size) || out.try_reserve_exact(size).is_err() {
        return Err(error("checkpoint allocation failed"));
    }
    out.resize(size, 0);
    write(&ordered, &mut out);
    Ok(out)
}

/// Puts the matrices in a checkpoint's order, and says how many bytes it is. Refused: what [`save`]
/// refuses of them.
pub(crate) fn measure<W>(ordered: &mut [Unsaved<'_, W>]) -> Result<usize> {
    ordered.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if ordered.windows(2).any(|pair| pair[0].name == pair[1].name) {
        return Err(error("a checkpoint names each tensor once"));
    }
    if u32::try_from(ordered.len()).is_err() {
        return Err(error("a checkpoint holds too many tensors"));
    }
    let mut size = Some(HEADER + HASH_BYTES);
    for entry in &*ordered {
        if entry.name.is_empty() || u16::try_from(entry.name.len()).is_err() {
            return Err(error("a checkpoint's names are from 1 to 65,535 bytes"));
        }
        if u32::try_from(entry.rows).is_err() || u32::try_from(entry.cols).is_err() {
            return Err(error("a checkpoint's tensor has too many rows or columns"));
        }
        if sized(entry.rows, entry.cols) != Some(entry.size) {
            return Err(error("a checkpoint's tensor is its rows times its columns of f32"));
        }
        size = size.and_then(|size| size.checked_add(2 + entry.name.len() + 8)?.checked_add(entry.size));
    }
    size.ok_or_else(|| error("a checkpoint is too large"))
}

/// Writes the checkpoint of the matrices [`measure`] put in order into `out`, the bytes it said, and
/// gives its hash. Nothing else holds a copy of an element, so what this takes is `out`.
#[allow(clippy::cast_possible_truncation)] // `measure` refused every number that does not fit.
pub(crate) fn write<W: Fn(&mut [u8])>(ordered: &[Unsaved<'_, W>], out: &mut [u8]) -> [u8; HASH_BYTES] {
    let (body, end) = out.split_at_mut(out.len() - HASH_BYTES);
    let mut rest = Rest(body);
    rest.put(&MAGIC);
    rest.put(&(ordered.len() as u32).to_le_bytes());
    for entry in ordered {
        let (name, rows, cols) = (entry.name.len() as u16, entry.rows as u32, entry.cols as u32);
        rest.put(&name.to_le_bytes());
        rest.put(entry.name.as_bytes());
        rest.put(&rows.to_le_bytes());
        rest.put(&cols.to_le_bytes());
        (entry.elements)(rest.room(entry.size));
    }
    debug_assert_eq!(rest.0.len(), 0);
    let hash = hash_of(body);
    end.copy_from_slice(&hash);
    hash
}
/// The bytes of a checkpoint not written yet.
struct Rest<'a>(&'a mut [u8]);
impl Rest<'_> {
    /// The next `count` of them, which are then no longer among them.
    fn room(&mut self, count: usize) -> &mut [u8] {
        self.0.split_off_mut(..count).expect("as many bytes as were measured")
    }
    fn put(&mut self, bytes: &[u8]) {
        self.room(bytes.len()).copy_from_slice(bytes);
    }
}

/// A checkpoint that was read: its entries lie in the bytes it was read from.
#[derive(Clone, Debug)]
pub struct Checkpoint<'a> {
    entries: Vec<Entry<'a>>,
    hash: [u8; HASH_BYTES],
}

impl<'a> Checkpoint<'a> {
    /// The entries, in ascending order of their names' bytes.
    #[must_use]
    pub fn entries(&self) -> &[Entry<'a>] {
        &self.entries
    }
    /// The entry of this name, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Entry<'a>> {
        let at = self.entries.binary_search_by_key(&name.as_bytes(), |entry| entry.name.as_bytes()).ok()?;
        Some(&self.entries[at])
    }
    /// The checkpoint's hash: the SHA-256 of everything in it but the hash.
    #[must_use]
    pub fn hash(&self) -> [u8; HASH_BYTES] {
        self.hash
    }
}

/// A hash as the 64 lowercase hexadecimal digits a record cites.
#[must_use]
pub fn hex(hash: &[u8; HASH_BYTES]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    hash.iter()
        .flat_map(|byte| [DIGITS[usize::from(byte >> 4)], DIGITS[usize::from(byte & 15)]])
        .map(char::from)
        .collect()
}

/// The next `count` bytes of `rest`, which then begins after them.
fn take<'a>(rest: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (head, tail) = rest.split_at_checked(count).ok_or_else(|| error("a checkpoint is cut short"))?;
    *rest = tail;
    Ok(head)
}
fn take_u16(rest: &mut &[u8]) -> Result<usize> {
    let bytes = take(rest, 2)?;
    Ok(usize::from(u16::from_le_bytes([bytes[0], bytes[1]])))
}
fn take_u32(rest: &mut &[u8]) -> Result<u32> {
    let bytes = take(rest, 4)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Reads a checkpoint, copying nothing: every entry lies in `bytes`.
///
/// Refused, having read nothing outside `bytes`: fewer bytes than a checkpoint of nothing has; other
/// first bytes than [`MAGIC`]; a hash that is not of the bytes before it; a count of entries, a name
/// or a matrix that the bytes do not hold; a name that is empty or not UTF-8; names out of order or
/// given twice; a matrix whose size is not a number; and bytes left over after the last entry.
pub fn load(bytes: &[u8]) -> Result<Checkpoint<'_>> {
    let body_len = bytes.len().checked_sub(HASH_BYTES).filter(|len| *len >= HEADER);
    let (body, given) = bytes.split_at(body_len.ok_or_else(|| error("a checkpoint is cut short"))?);
    if body[..MAGIC.len()] != MAGIC {
        return Err(error("not a checkpoint this version reads"));
    }
    let hash = hash_of(body);
    if hash != given {
        return Err(error("a checkpoint's hash is not of its bytes"));
    }
    let mut rest = &body[MAGIC.len()..];
    let count = usize::try_from(take_u32(&mut rest)?).map_err(|_| error("a checkpoint is cut short"))?;
    // No count is believed past what the bytes could hold, so a count alone asks for no memory.
    if count > rest.len() / LEAST_ENTRY {
        return Err(error("a checkpoint is cut short"));
    }
    let mut entries: Vec<Entry<'_>> = Vec::new();
    if !may_allocate(count.saturating_mul(size_of::<Entry<'_>>())) || entries.try_reserve_exact(count).is_err() {
        return Err(error("checkpoint allocation failed"));
    }
    for _ in 0..count {
        let name = take_u16(&mut rest)?;
        if name == 0 {
            return Err(error("a checkpoint's names are from 1 to 65,535 bytes"));
        }
        let name =
            std::str::from_utf8(take(&mut rest, name)?).map_err(|_| error("a checkpoint's name is not UTF-8"))?;
        if entries.last().is_some_and(|last| last.name.as_bytes() >= name.as_bytes()) {
            return Err(error("a checkpoint's names are in order and each there once"));
        }
        let (rows, cols) = (take_u32(&mut rest)?, take_u32(&mut rest)?);
        let shape = usize::try_from(rows).ok().zip(usize::try_from(cols).ok());
        let (rows, cols) = shape.ok_or_else(|| error("a checkpoint's tensor is too large"))?;
        let size = sized(rows, cols).ok_or_else(|| error("a checkpoint's tensor is too large"))?;
        entries.push(Entry { name, rows, cols, bytes: take(&mut rest, size)? });
    }
    if !rest.is_empty() {
        return Err(error("a checkpoint has bytes after its last tensor"));
    }
    Ok(Checkpoint { entries, hash })
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::float_cmp)]
mod tests {
    use super::*;

    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn refusal<T: std::fmt::Debug>(result: Result<T>) -> String {
        result.expect_err("refused").to_string()
    }
    /// A checkpoint of these bytes for a body, with the hash that is of them: what a hostile writer
    /// who knows the format can make.
    fn sealed(body: &[u8]) -> Vec<u8> {
        [body, &hash_of(body)].concat()
    }
    fn body_of(count: u32, entries: &[u8]) -> Vec<u8> {
        [&MAGIC[..], &count.to_le_bytes(), entries].concat()
    }
    fn entry(name: &[u8], rows: u32, cols: u32, data: &[u8]) -> Vec<u8> {
        [&(name.len() as u16).to_le_bytes()[..], name, &rows.to_le_bytes(), &cols.to_le_bytes(), data].concat()
    }

    #[test]
    fn a_checkpoint_is_its_layout_and_comes_back_as_it_went() {
        let (weights, bias, none) =
            (floats(&[1.5, -2.0, f32::NAN, 0.0, -0.0, f32::INFINITY]), floats(&[0.25]), floats(&[]));
        // Signaling NaNs of either sign, and quiet ones with every bit of payload and with none.
        let nans = [0x7f80_0001u32, 0xffbf_ffff, 0xffff_ffff, 0xffc0_0000].map(u32::to_le_bytes).concat();
        let given = [
            Entry { name: "weights", rows: 2, cols: 3, bytes: &weights },
            Entry { name: "bias", rows: 1, cols: 1, bytes: &bias },
            Entry { name: "empty", rows: 3, cols: 0, bytes: &none },
            Entry { name: "poids \u{e9}t\u{e9}", rows: 1, cols: 1, bytes: &bias },
            Entry { name: "nans", rows: 4, cols: 1, bytes: &nans },
        ];
        let saved = save(&given).unwrap();
        // The layout, byte for byte: the entries in order of their names, each after the one before.
        let body = body_of(
            5,
            &[
                entry(b"bias", 1, 1, &bias),
                entry(b"empty", 3, 0, &none),
                entry(b"nans", 4, 1, &nans),
                entry("poids \u{e9}t\u{e9}".as_bytes(), 1, 1, &bias),
                entry(b"weights", 2, 3, &weights),
            ]
            .concat(),
        );
        assert_eq!(saved, sealed(&body));
        assert_eq!(&saved[..12], b"L3ICKPT1\x05\0\0\0");
        let read = load(&saved).unwrap();
        assert_eq!(read.hash(), hash_of(&body));
        assert_eq!(read.hash()[..], saved[saved.len() - HASH_BYTES..]);
        let names: Vec<&str> = read.entries().iter().map(|entry| entry.name).collect();
        assert_eq!(names, ["bias", "empty", "nans", "poids \u{e9}t\u{e9}", "weights"]);
        for entry in &given {
            // Every bit as it went, a NaN's and a negative zero's among them.
            assert_eq!(read.get(entry.name), Some(entry));
        }
        assert_eq!(read.get("weight"), None);
        assert_eq!(read.get("weightss"), None);
        assert_eq!(read.get(""), None);
        // An entry is a view where it lies: no copy was made.
        let lying = read.get("weights").unwrap();
        assert!(std::ptr::eq(lying.bytes.as_ptr(), saved[saved.len() - HASH_BYTES - 24..].as_ptr()));
        assert_eq!(lying.view().unwrap().shape(), Shape::Matrix(2, 3));
        assert_eq!(lying.shape(), Shape::Matrix(2, 3));
        // The order the entries are given in changes no byte, so the hash is of the content.
        let turned: Vec<Entry<'_>> = given.iter().rev().copied().collect();
        assert_eq!(save(&turned).unwrap(), saved);
        // One element, one name or one shape changed is another hash.
        let other = floats(&[0.5]);
        let mut changed = given;
        changed[1].bytes = &other;
        assert_ne!(load(&save(&changed).unwrap()).unwrap().hash(), read.hash());
        changed[1] = Entry { name: "bia", ..given[1] };
        assert_ne!(load(&save(&changed).unwrap()).unwrap().hash(), read.hash());
        changed[1] = given[1];
        changed[0] = Entry { rows: 3, cols: 2, ..given[0] };
        assert_ne!(load(&save(&changed).unwrap()).unwrap().hash(), read.hash());
        // A checkpoint of nothing is its header and its hash.
        let nothing = save(&[]).unwrap();
        assert_eq!(nothing, sealed(&body_of(0, &[])));
        assert_eq!(load(&nothing).unwrap().entries(), []);
    }

    #[test]
    fn the_hash_is_sha_256_and_its_hex_is_what_a_record_cites() {
        // FIPS 180-4's own examples: the empty message and "abc".
        assert_eq!(hex(&hash_of(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&hash_of(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let mut counted = [0u8; HASH_BYTES];
        counted[..8].copy_from_slice(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
        assert_eq!(hex(&counted), format!("0123456789abcdef{}", "0".repeat(48)));
        // A checkpoint of nothing, pinned: the format's first bytes and a count of none.
        assert_eq!(hex(&load(&save(&[]).unwrap()).unwrap().hash()), hex(&hash_of(b"L3ICKPT1\0\0\0\0")));
    }

    #[test]
    fn what_cannot_be_saved_is_refused() {
        let four = floats(&[1.0, 2.0, 3.0, 4.0]);
        fn named<'a>(name: &'a str, bytes: &'a [u8]) -> Entry<'a> {
            Entry { name, rows: 2, cols: 2, bytes }
        }
        assert!(refusal(save(&[named("", &four)])).contains("from 1 to 65,535 bytes"));
        let long = "n".repeat(65_536);
        assert!(refusal(save(&[named(&long, &four)])).contains("from 1 to 65,535 bytes"));
        assert!(save(&[named(&long[1..], &four)]).is_ok());
        let twice = [named("a", &four), named("b", &four), named("a", &four)];
        assert!(refusal(save(&twice)).contains("each tensor once"));
        // Bytes that are not the shape's, a shape of none among them, and one whose size is no number.
        for (rows, cols) in [(2, 3), (1, 3), (0, 0), (4, 4), (1 << 31, 1 << 31)] {
            let entry = [Entry { name: "a", rows, cols, bytes: &four }];
            assert!(refusal(save(&entry)).contains("rows times its columns"), "{rows} by {cols}");
        }
        #[cfg(target_pointer_width = "64")]
        for (rows, cols) in [(1 << 32, 0), (0, 1 << 32), (usize::MAX, 2)] {
            // More rows or columns than 32 bits count, even of nothing, which is sized rightly.
            let entry = [Entry { name: "a", rows, cols, bytes: &[] }];
            assert!(refusal(save(&entry)).contains("too many rows or columns"), "{rows} by {cols}");
        }
        let most = [Entry { name: "a", rows: u32::MAX as usize, cols: 0, bytes: &[] }];
        assert!(save(&most).is_ok());
    }

    #[test]
    fn a_checkpoint_cut_short_anywhere_is_refused() {
        let (weights, bias) = (floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), floats(&[0.5]));
        let saved = save(&[
            Entry { name: "w", rows: 2, cols: 3, bytes: &weights },
            Entry { name: "b", rows: 1, cols: 1, bytes: &bias },
        ])
        .unwrap();
        for length in 0..saved.len() {
            // As it was cut, where the hash no longer fits what is before it.
            let message = refusal(load(&saved[..length]));
            assert!(
                message.contains("cut short") || message.contains("hash is not of its bytes"),
                "{length}: {message}"
            );
            // And cut by a writer who then seals what is left: the layout itself is short, or, cut
            // within the hash, has some of the hash left over as content.
            let whole = saved.len() - HASH_BYTES;
            if length >= HEADER && length != whole {
                let message = refusal(load(&sealed(&saved[..length])));
                let want = if length < whole { "cut short" } else { "bytes after its last tensor" };
                assert!(message.contains(want), "{length}: {message}");
            }
        }
        // Too few bytes to hold a header and a hash never reach the hash.
        assert!(refusal(load(&[])).contains("cut short"));
        assert!(refusal(load(&saved[..HEADER + HASH_BYTES - 1])).contains("cut short"));
    }

    #[test]
    fn every_damaged_byte_is_found() {
        let weights = floats(&[1.0, 2.0, 3.0, 4.0]);
        let saved = save(&[Entry { name: "w", rows: 2, cols: 2, bytes: &weights }]).unwrap();
        for at in 0..saved.len() {
            for bit in [1u8, 0x80] {
                let mut damaged = saved.clone();
                damaged[at] ^= bit;
                let message = refusal(load(&damaged));
                let want =
                    if at < MAGIC.len() { "not a checkpoint this version reads" } else { "hash is not of its bytes" };
                assert!(message.contains(want), "byte {at}: {message}");
            }
        }
        // Bytes added after the hash move it: what was the hash is read as content.
        let longer = [&saved[..], &[0u8][..]].concat();
        assert!(refusal(load(&longer)).contains("hash is not of its bytes"));
    }

    #[test]
    fn a_sealed_checkpoint_that_lies_is_refused_without_reading_past_it() {
        let data = floats(&[1.0, 2.0]);
        let good = entry(b"a", 1, 2, &data);
        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            ("another format", [&b"L3ICKPT2"[..], &0u32.to_le_bytes()].concat(), "not a checkpoint this version reads"),
            // Counts the bytes cannot hold, up to the greatest: refused before any memory is asked for.
            ("a count with no entries", body_of(1, &[]), "cut short"),
            ("a count of two with one entry", body_of(2, &good), "cut short"),
            ("the greatest count", body_of(u32::MAX, &good), "cut short"),
            ("a count one past what the bytes could hold", body_of(2, &[0u8; 21]), "cut short"),
            ("a count of none with an entry", body_of(0, &good), "bytes after its last tensor"),
            (
                "bytes after the last entry",
                body_of(1, &[&good[..], &[0u8][..]].concat()),
                "bytes after its last tensor",
            ),
            // Names.
            ("a name of no bytes", body_of(1, &entry(b"", 1, 2, &data)), "from 1 to 65,535 bytes"),
            ("a name longer than what is left", body_of(1, &[&u16::MAX.to_le_bytes()[..], b"a"].concat()), "cut short"),
            ("a name that is not UTF-8", body_of(1, &entry(&[0xff, 0xfe], 1, 2, &data)), "not UTF-8"),
            ("a name cut within a character", body_of(1, &entry(&"\u{e9}".as_bytes()[..1], 1, 2, &data)), "not UTF-8"),
            (
                "names out of order",
                body_of(2, &[entry(b"b", 1, 2, &data), entry(b"a", 1, 2, &data)].concat()),
                "in order",
            ),
            ("a name twice", body_of(2, &[good.clone(), good.clone()].concat()), "in order"),
            (
                "a name before its own beginning",
                body_of(2, &[entry(b"ab", 1, 2, &data), entry(b"a", 1, 2, &data)].concat()),
                "in order",
            ),
            // Shapes: more elements than there are bytes, and more than a size can count.
            ("a row too many", body_of(1, &entry(b"a", 2, 2, &data)), "cut short"),
            ("a row too few", body_of(1, &entry(b"a", 1, 1, &data)), "bytes after its last tensor"),
            ("the greatest shape", body_of(1, &entry(b"a", u32::MAX, u32::MAX, &data)), "too large"),
            (
                "a shape whose bytes wrap to two elements",
                body_of(1, &entry(b"a", 1 << 31, 1 << 31, &data)),
                "too large",
            ),
            (
                "a shape whose elements wrap to none",
                body_of(1, &entry(b"a", 1 << 16, 1 << 16, &[])),
                if usize::BITS > 32 { "cut short" } else { "too large" },
            ),
            (
                "rows with no columns and bytes",
                body_of(1, &entry(b"a", u32::MAX, 0, &data)),
                "bytes after its last tensor",
            ),
        ];
        for (name, body, want) in cases {
            // In a buffer of exactly its length, so that a read past its end would be past the allocation.
            let bytes = sealed(&body).into_boxed_slice();
            let message = refusal(load(&bytes));
            assert!(message.contains(want), "{name}: {message}");
        }
        // A good body with no hash is too short to be anything, and with the hash of something else
        // is refused for it.
        assert!(refusal(load(&body_of(1, &good))).contains("cut short"));
        let other = [&body_of(1, &good)[..], &hash_of(b"")[..]].concat();
        assert!(refusal(load(&other)).contains("hash is not of its bytes"));
        assert!(load(&sealed(&body_of(1, &good))).is_ok());
        // What a liar may truthfully write is read: rows of no columns, as many as 32 bits count.
        let empty = load(&sealed(&body_of(1, &entry(b"a", u32::MAX, 0, &[])))).map(|read| read.entries()[0].rows);
        assert_eq!(empty.ok(), usize::try_from(u32::MAX).ok());
        // And entries of the least size there is, a name of one byte and no elements, as many as fit.
        let least = [entry(b"a", 0, 0, &[]), entry(b"b", 0, 7, &[]), entry(b"c", 9, 0, &[])].concat();
        assert_eq!(least.len(), 3 * LEAST_ENTRY);
        let read = sealed(&body_of(3, &least));
        let names: Vec<&str> = load(&read).unwrap().entries().iter().map(|entry| entry.name).collect();
        assert_eq!(names, ["a", "b", "c"]);
    }

    #[cfg(feature = "compute-testing")]
    #[test]
    fn a_count_asks_for_no_more_memory_than_its_bytes_could_fill() {
        use crate::compute::with_allocation_hook;
        let data = floats(&[1.0, 2.0]);
        let good = entry(b"a", 1, 2, &data);
        let least = [entry(b"a", 0, 0, &[]), entry(b"b", 0, 0, &[])].concat();
        for (name, body) in [
            ("the greatest count", body_of(u32::MAX, &good)),
            ("a count one past what the bytes could hold", body_of(2, &[0u8; 21])),
            ("a count of a million", body_of(1_000_000, &[good.clone(), good.clone()].concat())),
            ("two of the least", body_of(2, &least)),
            ("one that is good", body_of(1, &good)),
            ("none", body_of(0, &[])),
        ] {
            let bytes = sealed(&body);
            let mut most = 0;
            let watch = |asked: usize| {
                most = most.max(asked);
                true
            };
            let read = with_allocation_hook(watch, || load(&bytes).map(|read| read.entries().len()));
            let could_fill = (body.len() - HEADER) / LEAST_ENTRY;
            assert!(most <= could_fill * size_of::<Entry<'_>>(), "{name}: {most} bytes asked for");
            assert!(read.is_err() || read.is_ok_and(|count| count <= could_fill), "{name}");
        }
        // Memory that cannot be had is a refusal, for what is read and for what is written, and what is
        // written asks once for exactly its size.
        let bytes = sealed(&body_of(1, &good));
        assert!(refusal(with_allocation_hook(|_| false, || load(&bytes))).contains("allocation failed"));
        let given = [Entry { name: "a", rows: 1, cols: 2, bytes: &data }];
        assert!(refusal(with_allocation_hook(|_| false, || save(&given))).contains("allocation failed"));
        let mut asked = Vec::new();
        let watch = |bytes: usize| {
            asked.push(bytes);
            true
        };
        let saved = with_allocation_hook(watch, || save(&given)).unwrap();
        assert_eq!(asked, [saved.len()]);
        assert_eq!(saved, bytes);
    }
}
