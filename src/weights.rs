//! Nova's weights file, `.nvw`: one file holding a model's tensors, its configuration (config.json) and its
//! tokenizer (tokenizer.json), opened by mapping it into memory.
//!
//! It is NovaDB's index container, grown to hold hundreds of named sections: a one-page header, then each section at
//! a multiple of 4096 bytes (a page) with an FNV-1a checksum, and a table naming them. Each tensor is stored in the
//! layout inference reads it (a linear layer's [out, in] rows, which a matrix-vector product reads one by one), so
//! mapped, a tensor is an aligned array where it lies: opening a model costs a few checks whatever its size, and its
//! memory is the pages inference touches, shared between processes through the page cache.
//!
//! Layout, every number little-endian:
//! ```text
//! page 0, the header
//!      0  magic "NOVALMW\0"                                     8 bytes
//!      8  format version (1)                                    u32
//!     16  sections                                              u64
//!     24  the table's offset (a multiple of 4096)               u64
//!     32  the table's length in bytes                           u64
//!     40  FNV-1a checksum of the table                          u64
//!   4088  FNV-1a checksum of bytes 0 to 4087                    u64
//! the sections, each at a multiple of 4096: "config.json" and "tokenizer.json" (U8), then the tensors
//! the table, after them: for each section
//!         name length u32, name (UTF-8), dtype u32 (1 BF16, 2 F16, 3 F32, 4 U8), rank u32, each dimension u64,
//!         offset u64, length in bytes u64, FNV-1a checksum u64
//! ```
//!
//! Checked on open: the header and table checksums, and every section's name, place, alignment and size against its
//! dtype and shape. Checked by `verify` (and on `read`): every section's checksum. A conversion writes a new file and
//! renames it over the old one, so a crash leaves one or the other.

use crate::Error;
use crate::map::Bytes;
use crate::safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 8] = *b"NOVALMW\0";
const VERSION: u32 = 1;
const PAGE: usize = 4096;

/// A section's element type
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    BF16,
    F16,
    F32,
    U8,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            Dtype::U8 => 1,
        }
    }

    fn code(self) -> u32 {
        match self {
            Dtype::BF16 => 1,
            Dtype::F16 => 2,
            Dtype::F32 => 3,
            Dtype::U8 => 4,
        }
    }

    fn from_code(c: u32) -> Option<Dtype> {
        Some(match c {
            1 => Dtype::BF16,
            2 => Dtype::F16,
            3 => Dtype::F32,
            4 => Dtype::U8,
            _ => return None,
        })
    }
}

/// An f32 rounded to the nearest bf16 (ties to even), as PyTorch rounds: its upper 16 bits after rounding (a NaN
/// stays a NaN)
pub fn f32_to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7FC0;
    }
    let bits = x.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// bfloat16 to f32: the top 16 bits of an f32, exactly
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE half to f32, exactly (subnormals, infinities and NaN included)
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, f) => {
            // subnormal: normalize it
            let shift = f.leading_zeros() - 21; // f has 10 bits: shift its top bit to bit 10
            sign | ((127 - 15 + 1 - shift) << 23) | (((f << shift) & 0x3ff) << 13)
        }
        (31, f) => sign | 0x7f80_0000 | (f << 13),
        (e, f) => sign | ((e + 127 - 15) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

// FNV-1a, 64 bits: to find damage, not to resist tampering
fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn little_endian() -> Result<(), Error> {
    if cfg!(target_endian = "big") {
        return Err(Error::Format(
            "weights files are little-endian, and this system is not".into(),
        ));
    }
    Ok(())
}

/// One section of a weights file
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    offset: usize,
    len: usize,
    checksum: u64,
}

/// A tensor of a weights file, where it lies
#[derive(Clone, Copy, Debug)]
pub struct TensorRef<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

impl<'a> TensorRef<'a> {
    pub fn len(&self) -> usize {
        self.bytes.len() / self.dtype.size()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Element i, as f32
    pub fn get(&self, i: usize) -> f32 {
        let b = self.bytes;
        match self.dtype {
            Dtype::F32 => f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()),
            Dtype::BF16 => bf16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])),
            Dtype::F16 => f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])),
            Dtype::U8 => b[i] as f32,
        }
    }

    /// The tensor where it lies, as f32: when it is f32 and aligned (a mapped section is page-aligned)
    pub fn f32s(&self) -> Option<&'a [f32]> {
        self.view::<f32>(Dtype::F32)
    }

    /// The tensor where it lies, as the bits of its bf16 values: when it is bf16 and aligned
    pub fn u16s(&self) -> Option<&'a [u16]> {
        self.view::<u16>(Dtype::BF16)
    }

    fn view<T>(&self, dtype: Dtype) -> Option<&'a [T]> {
        let aligned = (self.bytes.as_ptr() as usize).is_multiple_of(align_of::<T>());
        if self.dtype != dtype || !aligned || cfg!(target_endian = "big") {
            return None;
        }
        // SAFETY: the bytes are aligned for T, a whole number of T (the section's length is its shape times T's
        // size), live as long as 'a, and any bit pattern is a valid f32 or u16
        Some(unsafe { std::slice::from_raw_parts(self.bytes.as_ptr().cast::<T>(), self.bytes.len() / size_of::<T>()) })
    }

    /// The whole tensor as f32
    pub fn to_f32(&self) -> Vec<f32> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }
}

/// A weights file, opened: mapped ([`WeightsFile::open`]) or read into memory and verified ([`WeightsFile::read`])
pub struct WeightsFile {
    bytes: Bytes,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
}

impl WeightsFile {
    /// Maps the file at path: a few checks, whatever its size; tensors are read from disk as they are touched
    pub fn open(path: impl AsRef<Path>) -> Result<WeightsFile, Error> {
        let path = path.as_ref();
        WeightsFile::new(Bytes::map(path)?).map_err(|e| in_file(path, e))
    }

    /// Reads the file at path into memory, and verifies every checksum
    pub fn read(path: impl AsRef<Path>) -> Result<WeightsFile, Error> {
        let path = path.as_ref();
        let file = WeightsFile::new(Bytes::read(path)?).map_err(|e| in_file(path, e))?;
        file.verify().map_err(|e| in_file(path, e))?;
        Ok(file)
    }

    fn new(bytes: Bytes) -> Result<WeightsFile, Error> {
        little_endian()?;
        let entries = parse(bytes.as_slice()).map_err(Error::Format)?;
        let mut index = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            if index.insert(e.name.clone(), i).is_some() {
                return Err(Error::Format(format!("two sections are named '{}'", e.name)));
            }
        }
        Ok(WeightsFile { bytes, entries, index })
    }

    pub fn is_mapped(&self) -> bool {
        self.bytes.is_mapped()
    }

    /// Every section, in the file's order
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let e = &self.entries[*self.index.get(name)?];
        Some(TensorRef {
            name: &e.name,
            dtype: e.dtype,
            shape: &e.shape,
            bytes: &self.bytes.as_slice()[e.offset..e.offset + e.len],
        })
    }

    fn text(&self, name: &str) -> Result<&str, Error> {
        let t = self
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("no section '{name}'")))?;
        std::str::from_utf8(t.bytes).map_err(|_| Error::Format(format!("'{name}' is not UTF-8")))
    }

    /// The model's config.json, as it was published
    pub fn config(&self) -> Result<&str, Error> {
        self.text("config.json")
    }

    /// The model's tokenizer.json, as it was published
    pub fn tokenizer(&self) -> Result<&str, Error> {
        self.text("tokenizer.json")
    }

    /// The bytes of the tensors (the configuration and tokenizer left out)
    pub fn tensor_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.dtype != Dtype::U8)
            .map(|e| e.len)
            .sum()
    }

    /// Checks every section against its checksum: reads the whole file
    pub fn verify(&self) -> Result<(), Error> {
        for e in &self.entries {
            if fnv(&self.bytes.as_slice()[e.offset..e.offset + e.len]) != e.checksum {
                return Err(Error::Format(format!(
                    "section '{}' does not match its checksum: the file is damaged",
                    e.name
                )));
            }
        }
        Ok(())
    }
}

fn in_file(path: &Path, e: Error) -> Error {
    match e {
        Error::Format(why) => Error::Format(format!("{}: not a usable weights file: {why}", path.display())),
        other => other,
    }
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().unwrap()))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().unwrap()))
}

fn size(v: Option<u64>) -> Option<usize> {
    v.and_then(|v| usize::try_from(v).ok())
}

fn parse(b: &[u8]) -> Result<Vec<Entry>, String> {
    if b.len() < PAGE || b[..8] != MAGIC {
        return Err("it does not start with a NovaLM weights header".into());
    }
    let version = u32_at(b, 8).unwrap();
    if version != VERSION {
        return Err(format!("format version {version}; this NovaLM reads version {VERSION}"));
    }
    if fnv(&b[..PAGE - 8]) != u64_at(b, PAGE - 8).unwrap() {
        return Err("the header's checksum does not match: the file is damaged".into());
    }
    let count = size(u64_at(b, 16)).ok_or("too many sections")?;
    let (offset, len) = (
        size(u64_at(b, 24)).unwrap_or(usize::MAX),
        size(u64_at(b, 32)).unwrap_or(usize::MAX),
    );
    let table = offset
        .checked_add(len)
        .filter(|&end| offset >= PAGE && end <= b.len())
        .map(|end| &b[offset..end])
        .ok_or("the section table is past the end of the file")?;
    if fnv(table) != u64_at(b, 40).unwrap() {
        return Err("the section table's checksum does not match: the file is damaged".into());
    }

    let short = || "the section table is cut short".to_string();
    let mut entries = Vec::with_capacity(count.min(1 << 16));
    let mut at = 0;
    for _ in 0..count {
        let n = u32_at(table, at).ok_or_else(short)? as usize;
        let name = table.get(at + 4..at + 4 + n).ok_or_else(short)?;
        let name = String::from_utf8(name.to_vec()).map_err(|_| "a section name is not UTF-8")?;
        at += 4 + n;
        let dtype = Dtype::from_code(u32_at(table, at).ok_or_else(short)?)
            .ok_or_else(|| format!("section '{name}' has an unknown dtype"))?;
        let rank = u32_at(table, at + 4).ok_or_else(short)? as usize;
        at += 8;
        if rank > 8 {
            return Err(format!("section '{name}' has {rank} dimensions"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(size(u64_at(table, at)).ok_or_else(short)?);
            at += 8;
        }
        let offset = size(u64_at(table, at)).ok_or_else(short)?;
        let len = size(u64_at(table, at + 8)).ok_or_else(short)?;
        let checksum = u64_at(table, at + 16).ok_or_else(short)?;
        at += 24;
        let want = shape
            .iter()
            .try_fold(dtype.size(), |n, &d| n.checked_mul(d))
            .ok_or_else(|| format!("section '{name}' is too large"))?;
        let inside = offset.checked_add(len).is_some_and(|end| end <= b.len());
        if !offset.is_multiple_of(PAGE) || offset < PAGE || !inside || len != want {
            return Err(format!(
                "section '{name}' is out of place, or not the size its shape says"
            ));
        }
        entries.push(Entry {
            name,
            dtype,
            shape,
            offset,
            len,
            checksum,
        });
    }
    if at != table.len() {
        return Err("the section table has bytes after its last section".into());
    }
    Ok(entries)
}

/// One section to write: name, dtype, shape, and its bytes (little-endian)
pub struct Section<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: std::borrow::Cow<'a, [u8]>,
}

/// Writes sections to a weights file at path: a new file, renamed over path once it is complete
pub fn write<'a>(path: &Path, sections: impl IntoIterator<Item = Section<'a>>) -> Result<(), Error> {
    little_endian()?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let written = (|| -> Result<(), Error> {
        let io = |e| Error::io(&tmp, e);
        let mut out = BufWriter::new(File::create(&tmp).map_err(io)?);
        out.write_all(&[0u8; PAGE]).map_err(io)?; // the header's place, written last
        let mut at = PAGE;
        let (mut table, mut count) = (Vec::new(), 0u64);
        let pad = |out: &mut BufWriter<File>, at: &mut usize| -> std::io::Result<()> {
            let n = at.next_multiple_of(PAGE) - *at;
            out.write_all(&[0u8; PAGE][..n])?;
            *at += n;
            Ok(())
        };
        for s in sections {
            pad(&mut out, &mut at).map_err(io)?;
            out.write_all(&s.bytes).map_err(io)?;
            table.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
            table.extend_from_slice(s.name.as_bytes());
            table.extend_from_slice(&s.dtype.code().to_le_bytes());
            table.extend_from_slice(&(s.shape.len() as u32).to_le_bytes());
            for d in &s.shape {
                table.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            table.extend_from_slice(&(at as u64).to_le_bytes());
            table.extend_from_slice(&(s.bytes.len() as u64).to_le_bytes());
            table.extend_from_slice(&fnv(&s.bytes).to_le_bytes());
            at += s.bytes.len();
            count += 1;
        }
        pad(&mut out, &mut at).map_err(io)?;
        let table_at = at;
        out.write_all(&table).map_err(io)?;

        let mut header = vec![0u8; PAGE];
        header[..8].copy_from_slice(&MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[16..24].copy_from_slice(&count.to_le_bytes());
        header[24..32].copy_from_slice(&(table_at as u64).to_le_bytes());
        header[32..40].copy_from_slice(&(table.len() as u64).to_le_bytes());
        header[40..48].copy_from_slice(&fnv(&table).to_le_bytes());
        let sum = fnv(&header[..PAGE - 8]);
        header[PAGE - 8..].copy_from_slice(&sum.to_le_bytes());
        let mut file = out.into_inner().map_err(|e| io(e.into_error()))?;
        file.seek(SeekFrom::Start(0)).map_err(io)?;
        file.write_all(&header).map_err(io)?;
        file.sync_all().map_err(io)
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Error::io(path, e)
    })
}

/// Converts a model published as safetensors (with its config.json and tokenizer.json) to one weights file. Tensors
/// keep their dtype, or become f32 with to_f32 (twice the bytes of bf16, nothing to convert while computing).
pub fn convert<'a>(
    model: &'a SafeTensors,
    config: &'a [u8],
    tokenizer: &'a [u8],
    out: &Path,
    to_f32: bool,
) -> Result<(), Error> {
    let text = |name: &'static str, bytes: &'a [u8]| Section {
        name,
        dtype: Dtype::U8,
        shape: vec![bytes.len()],
        bytes: bytes.into(),
    };
    let texts = [text("config.json", config), text("tokenizer.json", tokenizer)];
    let tensors = model.tensors.iter().map(|t| {
        let data = model.data(t);
        if to_f32 && t.dtype != Dtype::F32 {
            let view = TensorRef {
                name: &t.name,
                dtype: t.dtype,
                shape: &t.shape,
                bytes: data,
            };
            let floats: Vec<u8> = view.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect();
            Section {
                name: &t.name,
                dtype: Dtype::F32,
                shape: t.shape.clone(),
                bytes: floats.into(),
            }
        } else {
            Section {
                name: &t.name,
                dtype: t.dtype,
                shape: t.shape.clone(),
                bytes: data.into(),
            }
        }
    });
    write(out, texts.into_iter().chain(tensors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode;

    #[test]
    fn f32_to_bf16_rounds_to_nearest_even_and_keeps_bf16_values() {
        // every bf16 value comes back exactly (the GPU's bf16 matrices of a bf16 model are the CPU's)
        for bits in [0x0000u16, 0x8000, 0x3F80, 0xBF80, 0x7F7F, 0x0001, 0x4049, 0x7F80] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits);
        }
        // halfway cases go to the even neighbour; others to the nearest
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            Temp(std::env::temp_dir().join(format!("novalm-{name}-{}", std::process::id())))
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn half_floats_convert_exactly() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc040), -3.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24), "the smallest subnormal");
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24), "the largest subnormal");
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000, "-0");
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
        // every f16 that is a normal number, against its formula
        for h in 0x0400u16..0x7c00 {
            let e = ((h >> 10) & 0x1f) as i32 - 15;
            let want = (1.0 + (h & 0x3ff) as f64 / 1024.0) * 2f64.powi(e);
            assert_eq!(f16_to_f32(h) as f64, want);
        }
    }

    fn model() -> (Vec<u8>, Vec<f32>) {
        let floats: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let f32_bytes: Vec<u8> = floats.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = floats
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let st = encode(&[
            ("model.embed", Dtype::BF16, &[3, 4], &bf16_bytes),
            ("model.norm", Dtype::F32, &[12], &f32_bytes),
        ]);
        (st, floats)
    }

    // Converted and opened, every tensor holds its bytes, and the texts come back as they were
    #[test]
    fn converts_and_opens() {
        let (st_bytes, floats) = model();
        let (st_path, out) = (Temp::new("conv.safetensors"), Temp::new("conv.nvw"));
        fs::write(&st_path.0, &st_bytes).unwrap();
        let st = SafeTensors::open(&st_path.0).unwrap();
        for to_f32 in [false, true] {
            convert(&st, b"{\"hidden_size\": 4}", b"{}", &out.0, to_f32).unwrap();
            for file in [WeightsFile::open(&out.0).unwrap(), WeightsFile::read(&out.0).unwrap()] {
                assert_eq!(file.config().unwrap(), "{\"hidden_size\": 4}");
                assert_eq!(file.tokenizer().unwrap(), "{}");
                let e = file.tensor("model.embed").unwrap();
                assert_eq!(
                    (e.dtype, e.shape),
                    (if to_f32 { Dtype::F32 } else { Dtype::BF16 }, &[3usize, 4][..])
                );
                assert_eq!(e.to_f32(), floats, "these values are exact in bf16");
                if !to_f32 {
                    assert_eq!(e.bytes, st.data(st.get("model.embed").unwrap()));
                }
                assert_eq!(
                    file.tensor("model.norm").unwrap().bytes,
                    st.data(st.get("model.norm").unwrap())
                );
                assert_eq!(file.tensor_bytes(), if to_f32 { 96 } else { 72 });
                assert!(file.tensor("missing").is_none());
                file.verify().unwrap();
                // each tensor starts on a page
                assert!((e.bytes.as_ptr() as usize).is_multiple_of(PAGE) || !file.is_mapped());
            }
        }
    }

    #[test]
    fn damage_is_found() {
        let (st_bytes, _) = model();
        let (st_path, out) = (Temp::new("dmg.safetensors"), Temp::new("dmg.nvw"));
        fs::write(&st_path.0, &st_bytes).unwrap();
        convert(&SafeTensors::open(&st_path.0).unwrap(), b"{}", b"{}", &out.0, false).unwrap();
        let good = fs::read(&out.0).unwrap();
        let entries = parse(&good).unwrap();
        let with = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut b = good.clone();
            change(&mut b);
            fs::write(&out.0, &b).unwrap();
        };
        let message = |r: Result<WeightsFile, Error>| match r {
            Err(Error::Format(why)) => why,
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("damage not found"),
        };
        // a tensor's byte: open succeeds (its structure is whole), verify and read find it
        let embed = entries.iter().find(|e| e.name == "model.embed").unwrap().offset;
        with(&|b| b[embed + 3] ^= 1);
        let opened = WeightsFile::open(&out.0).unwrap();
        assert!(opened.verify().unwrap_err().to_string().contains("'model.embed'"));
        drop(opened);
        assert!(message(WeightsFile::read(&out.0)).contains("'model.embed'"));
        // the header, the table, the end of the file, a later version
        with(&|b| b[16] ^= 1);
        assert!(message(WeightsFile::open(&out.0)).contains("header's checksum"));
        with(&|b| {
            let last = b.len() - 1;
            b[last] ^= 1
        });
        assert!(message(WeightsFile::open(&out.0)).contains("table's checksum"));
        with(&|b| b.truncate(b.len() - 1));
        assert!(message(WeightsFile::open(&out.0)).contains("past the end"));
        with(&|b| {
            b[8] = 2;
            let sum = fnv(&b[..PAGE - 8]);
            b[PAGE - 8..PAGE].copy_from_slice(&sum.to_le_bytes());
        });
        assert!(message(WeightsFile::open(&out.0)).contains("version 2"));
    }
}
