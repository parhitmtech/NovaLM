//! Reading safetensors, the format models are published in on the Hugging Face Hub: an 8-byte little-endian length,
//! a JSON header of that length naming each tensor's dtype, shape and byte range, then the tensors' bytes. The file is
//! mapped, so reading a tensor copies nothing.

use crate::Error;
use crate::json::Json;
use crate::map::Bytes;
use crate::weights::Dtype;
use std::path::Path;

/// One tensor's entry in the header
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    start: usize, // in the file
    end: usize,
}

pub struct SafeTensors {
    bytes: Bytes,
    pub tensors: Vec<TensorInfo>, // in the order of their bytes in the file
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<SafeTensors, Error> {
        let path = path.as_ref();
        let bytes = Bytes::map(path)?;
        let tensors = parse(bytes.as_slice()).map_err(|why| Error::Format(format!("{}: {why}", path.display())))?;
        Ok(SafeTensors { bytes, tensors })
    }

    /// A tensor's bytes, as the file holds them (little-endian)
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.bytes.as_slice()[t.start..t.end]
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn parse(b: &[u8]) -> Result<Vec<TensorInfo>, String> {
    let len = u64::from_le_bytes(b.get(..8).ok_or("shorter than a header")?.try_into().unwrap());
    let header_end = usize::try_from(len)
        .ok()
        .and_then(|l| l.checked_add(8))
        .filter(|&e| e <= b.len())
        .ok_or("the header's length is past the end of the file")?;
    let text = std::str::from_utf8(&b[8..header_end]).map_err(|_| "the header is not UTF-8")?;
    let header = Json::parse(text).map_err(|e| e.to_string())?;
    let members = header.as_object().ok_or("the header is not a JSON object")?;
    let data_len = b.len() - header_end;
    let mut tensors = Vec::new();
    for (name, entry) in members {
        if name == "__metadata__" {
            continue;
        }
        let bad = |what: &str| format!("tensor '{name}': {what}");
        let dtype = match entry.get("dtype").and_then(Json::as_str) {
            Some("BF16") => Dtype::BF16,
            Some("F16") => Dtype::F16,
            Some("F32") => Dtype::F32,
            Some(other) => return Err(bad(&format!("dtype {other} is not supported (BF16, F16 and F32 are)"))),
            None => return Err(bad("no dtype")),
        };
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("no shape"))?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("a dimension that is not a size"))?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("no data_offsets"))?;
        let (begin, end) = match offsets {
            [a, b] => (
                a.as_u64().ok_or_else(|| bad("bad offsets"))? as usize,
                b.as_u64().ok_or_else(|| bad("bad offsets"))? as usize,
            ),
            _ => return Err(bad("data_offsets is not [begin, end]")),
        };
        let elements = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| bad("too large"))?;
        let want = elements.checked_mul(dtype.size()).ok_or_else(|| bad("too large"))?;
        if begin > end || end > data_len || end - begin != want {
            return Err(bad(
                "its byte range does not match its shape, or is past the end of the file",
            ));
        }
        tensors.push(TensorInfo {
            name: name.clone(),
            dtype,
            shape,
            start: header_end + begin,
            end: header_end + end,
        });
    }
    tensors.sort_by_key(|t| t.start);
    Ok(tensors)
}

/// A safetensors file's bytes for tensors (name, dtype, shape, little-endian bytes): for tests and tools
pub fn encode(tensors: &[(&str, Dtype, &[usize], &[u8])]) -> Vec<u8> {
    let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0;
    for (name, dtype, shape, bytes) in tensors {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let dtype = match dtype {
            Dtype::BF16 => "BF16",
            Dtype::F16 => "F16",
            Dtype::F32 => "F32",
            Dtype::U8 => "U8",
        };
        header += &format!(
            ",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            dims.join(","),
            at + bytes.len()
        );
        at += bytes.len();
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_encode_writes() {
        let a: Vec<u8> = (0..24).collect();
        let b: Vec<u8> = (0..8).map(|i| i * 3).collect();
        let bytes = encode(&[("w", Dtype::F32, &[2, 3], &a), ("n.b", Dtype::BF16, &[4], &b)]);
        let path = std::env::temp_dir().join(format!("novalm-st-{}.safetensors", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.tensors.len(), 2);
        let w = st.get("w").unwrap();
        assert_eq!((w.dtype, w.shape.clone()), (Dtype::F32, vec![2, 3]));
        assert_eq!(st.data(w), &a[..]);
        assert_eq!(st.data(st.get("n.b").unwrap()), &b[..]);
        drop(st);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_bad_headers() {
        let good = encode(&[("w", Dtype::F32, &[2], &[0; 8])]);
        assert!(parse(&good).is_ok());
        assert!(parse(&good[..good.len() - 1]).is_err(), "cut short");
        assert!(parse(&[1, 0, 0, 0, 0, 0, 0, 0]).is_err(), "header past the end");
        let wrong = encode(&[("w", Dtype::F32, &[3], &[0; 8])]);
        assert!(parse(&wrong).unwrap_err().contains("does not match its shape"));
        let int = String::from_utf8(good.clone()).unwrap().replace("F32", "I64");
        assert!(parse(int.as_bytes()).unwrap_err().contains("I64 is not supported"));
    }
}
