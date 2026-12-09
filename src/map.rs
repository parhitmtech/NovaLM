//! A file's bytes, read-only: mapped into memory where the system can (mmap on Linux and macOS, MapViewOfFile on
//! Windows), or read into an aligned buffer. Mapping costs nothing up front: the system reads a page from disk when
//! inference first touches it, keeps it in its page cache, and shares it between processes that map the same file, so
//! opening a model of many gigabytes is instant. (The same code as NovaDB's src/map.rs.)
//!
//! No crate: the two system calls each side needs are declared here.
//!
//! A mapping must not change while it is mapped: Rust assumes the bytes behind a & reference do not. NovaLM never
//! writes to a file in place (a conversion writes a new file and renames it over the old one); another program
//! writing to the file while it is open is not supported.

use crate::Error;
use std::fs::File;
use std::path::Path;

pub(crate) struct Bytes {
    inner: Inner,
}

enum Inner {
    Mapped { ptr: *const u8, len: usize },
    // u64s, so the bytes are 8-aligned as a mapping's are (page-aligned): f32 and u32 sections can be viewed in place
    Owned { buffer: Vec<u64>, len: usize },
}

// The memory is never written through, so sharing it between threads is safe
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

impl Bytes {
    /// The file at path, mapped
    pub fn map(path: &Path) -> Result<Bytes, Error> {
        let file = File::open(path).map_err(|e| Error::io(path, e))?;
        let len = file.metadata().map_err(|e| Error::io(path, e))?.len();
        let len =
            usize::try_from(len).map_err(|_| Error::Format("the file is larger than the address space".into()))?;
        if len == 0 {
            return Err(Error::Format("the file is empty".into()));
        }
        match sys::map(&file, len) {
            Ok(ptr) => Ok(Bytes {
                inner: Inner::Mapped { ptr, len },
            }),
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => Bytes::read(path),
            Err(e) => Err(Error::io(path, e)),
        }
    }

    /// The file at path, read into memory
    pub fn read(path: &Path) -> Result<Bytes, Error> {
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        let mut buffer = vec![0u64; bytes.len().div_ceil(8)];
        for (word, chunk) in buffer.iter_mut().zip(bytes.chunks(8)) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            *word = u64::from_ne_bytes(b);
        }
        Ok(Bytes {
            inner: Inner::Owned {
                buffer,
                len: bytes.len(),
            },
        })
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self.inner, Inner::Mapped { .. })
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.inner {
            // SAFETY: the mapping is len bytes, readable, and lives as long as self
            Inner::Mapped { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            // SAFETY: the buffer holds at least len bytes, and any byte is a valid u8
            Inner::Owned { buffer, len } => unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), *len) },
        }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        if let Inner::Mapped { ptr, len } = self.inner {
            sys::unmap(ptr, len);
        }
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2; // the same value on Linux and macOS
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    pub fn map(file: &File, len: usize) -> std::io::Result<*const u8> {
        // SAFETY: a new read-only private mapping of an open file; the descriptor may be closed afterwards
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p == MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(p as *const u8)
    }

    pub fn unmap(ptr: *const u8, len: usize) {
        // SAFETY: ptr and len are a mapping map made, unmapped once
        unsafe { munmap(ptr as *mut c_void, len) };
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attributes: *mut c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            len: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(addr: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub fn map(file: &File, len: usize) -> std::io::Result<*const u8> {
        // SAFETY: a read-only mapping object of the whole file, and a view of all of it. The view keeps the mapping
        // object alive, so its handle is closed at once.
        unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            let error = std::io::Error::last_os_error();
            CloseHandle(mapping);
            if view.is_null() {
                return Err(error);
            }
            Ok(view as *const u8)
        }
    }

    pub fn unmap(ptr: *const u8, _len: usize) {
        // SAFETY: ptr is a view map made, unmapped once
        unsafe { UnmapViewOfFile(ptr as *const c_void) };
    }
}

// Elsewhere: no mapping; Bytes::map reads the file instead
#[cfg(not(any(unix, windows)))]
mod sys {
    pub fn map(_: &std::fs::File, _: usize) -> std::io::Result<*const u8> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no memory mapping on this system",
        ))
    }

    pub fn unmap(_: *const u8, _: usize) {}
}
