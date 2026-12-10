//! The forward pass on an NVIDIA GPU (L7): NovaLM's decode step run by GPU kernels written in Nova.
//!
//! The kernels are NovaComp's `examples/kernels/llama.nova` (embed, rmsnorm, matvec, rope, kv_store, attend, swiglu,
//! residual), compiled by Nova to Triton IR and by Triton to cubins (`compile_ttir.py --out DIR` writes each as
//! `NAME.cubin` with `NAME.json`, its launch facts: warps and shared memory). This module loads them through the CUDA
//! driver API and launches them in the order `model.rs` computes a token. The CPU's forward pass, checked against
//! Hugging Face's `transformers`, is the reference: `novalm gpu-check` compares the two token by token. (On the CPU,
//! NovaComp's `llama_check.py` runs the same kernels through their Triton IR and matches NovaLM to 2.6e-6.)
//!
//! - **No CUDA at build time.** NovaLM has no dependencies: the driver (`libcuda.so.1`) is opened when a GPU is
//!   asked for, with `dlopen`, and its functions looked up by name. A machine without one gets an error, not a
//!   missing library at start.
//! - **Weights on the device once.** Every tensor the forward pass reads is copied as f32 (bf16 widened, as the CPU
//!   reads it) when the model is loaded.
//! - **The KV cache on the device,** in NovaLM's paged layout (`kv.rs`): blocks of 16 positions, a block table. One
//!   sequence here, its blocks in order; the kernels take a table and lengths, so batching is a grid axis away.
//! - **One launch per kernel per step**, about 12 a layer, the way the CPU's loop is written. Fusing them is the
//!   obvious next step once this is measured.
//!
//! Linux only, as SOL's GPUs are.

#![cfg(target_os = "linux")]

use crate::Error;
use crate::json::Json;
use crate::model::{Config, Model};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;

type CuResult = c_int;
type DevicePtr = u64;

unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

fn gpu_error(why: impl Into<String>) -> Error {
    Error::Io(format!("GPU: {}", why.into()))
}

/// The driver's functions NovaLM uses, looked up at run time
struct Driver {
    init: unsafe extern "C" fn(c_uint) -> CuResult,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> CuResult,
    primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> CuResult,
    ctx_set_current: unsafe extern "C" fn(*mut c_void) -> CuResult,
    module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult,
    func_set_attribute: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut DevicePtr, usize) -> CuResult,
    mem_free: unsafe extern "C" fn(DevicePtr) -> CuResult,
    memcpy_htod: unsafe extern "C" fn(DevicePtr, *const c_void, usize) -> CuResult,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, DevicePtr, usize) -> CuResult,
    memset_d8: unsafe extern "C" fn(DevicePtr, u8, usize) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    synchronize: unsafe extern "C" fn() -> CuResult,
    error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

impl Driver {
    fn open() -> Result<Driver, Error> {
        let lib = CString::new("libcuda.so.1").unwrap();
        // SAFETY: dlopen with a valid C string; a null result is handled
        let handle = unsafe { dlopen(lib.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            // SAFETY: dlerror returns a C string or null after a failed dlopen
            let why = unsafe { dlerror() };
            let why = if why.is_null() {
                "unknown".into()
            } else {
                unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned()
            };
            return Err(gpu_error(format!("cannot open the CUDA driver (libcuda.so.1): {why}")));
        }
        // Each driver function, looked up by name and typed as the field it fills
        fn sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, Error> {
            assert_eq!(
                std::mem::size_of::<T>(),
                std::mem::size_of::<*mut c_void>(),
                "a function pointer"
            );
            let n = CString::new(name).unwrap();
            // SAFETY: a valid handle and C string
            let p = unsafe { dlsym(handle, n.as_ptr()) };
            if p.is_null() {
                return Err(gpu_error(format!("the CUDA driver has no {name}")));
            }
            // SAFETY: the symbol is the driver API function of that name, whose signature T is (declared on the
            // Driver's field it is read into), and a function pointer has a data pointer's size (checked above)
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }
        Ok(Driver {
            init: sym(handle, "cuInit")?,
            device_get: sym(handle, "cuDeviceGet")?,
            primary_ctx_retain: sym(handle, "cuDevicePrimaryCtxRetain")?,
            ctx_set_current: sym(handle, "cuCtxSetCurrent")?,
            module_load_data: sym(handle, "cuModuleLoadData")?,
            module_get_function: sym(handle, "cuModuleGetFunction")?,
            func_set_attribute: sym(handle, "cuFuncSetAttribute")?,
            mem_alloc: sym(handle, "cuMemAlloc_v2")?,
            mem_free: sym(handle, "cuMemFree_v2")?,
            memcpy_htod: sym(handle, "cuMemcpyHtoD_v2")?,
            memcpy_dtoh: sym(handle, "cuMemcpyDtoH_v2")?,
            memset_d8: sym(handle, "cuMemsetD8_v2")?,
            launch: sym(handle, "cuLaunchKernel")?,
            synchronize: sym(handle, "cuCtxSynchronize")?,
            error_string: sym(handle, "cuGetErrorString")?,
        })
    }

    fn check(&self, r: CuResult, what: &str) -> Result<(), Error> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorString writes a static string's address
        unsafe { (self.error_string)(r, &mut s) };
        let why = if s.is_null() {
            format!("error {r}")
        } else {
            unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
        };
        Err(gpu_error(format!("{what}: {why}")))
    }
}

/// A buffer in GPU memory
pub struct Buffer {
    ptr: DevicePtr,
    bytes: usize,
}

/// A kernel's argument
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(DevicePtr),
    I32(i32),
    F32(f32),
}

/// A compiled kernel and how to launch it
struct Kernel {
    function: *mut c_void,
    threads: u32,
    shared: u32,
}

/// The GPU: a context on device 0, the kernels, and what has been allocated
pub struct Gpu {
    driver: Driver,
    kernels: std::collections::HashMap<String, Kernel>,
    pub launches: usize,
}

impl Gpu {
    /// Device 0, with each kernel NAME of `names` loaded from DIR/NAME.cubin and DIR/NAME.json
    pub fn open(dir: &Path, names: &[&str]) -> Result<Gpu, Error> {
        let driver = Driver::open()?;
        // SAFETY: driver calls with valid out-pointers
        unsafe {
            driver.check((driver.init)(0), "cuInit")?;
            let mut device = 0;
            driver.check((driver.device_get)(&mut device, 0), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            driver.check(
                (driver.primary_ctx_retain)(&mut ctx, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            driver.check((driver.ctx_set_current)(ctx), "cuCtxSetCurrent")?;
        }
        let mut gpu = Gpu {
            driver,
            kernels: Default::default(),
            launches: 0,
        };
        for name in names {
            gpu.load(dir, name)?;
        }
        Ok(gpu)
    }

    fn load(&mut self, dir: &Path, name: &str) -> Result<(), Error> {
        let cubin = std::fs::read(dir.join(format!("{name}.cubin"))).map_err(|e| Error::io(&dir.join(name), e))?;
        let meta_path = dir.join(format!("{name}.json"));
        let meta = std::fs::read_to_string(&meta_path).map_err(|e| Error::io(&meta_path, e))?;
        let meta = Json::parse(&meta).map_err(|e| Error::Format(format!("{}: {e:?}", meta_path.display())))?;
        let warps = meta.get("num_warps").and_then(Json::as_u64).unwrap_or(4) as u32;
        let shared = meta.get("shared").and_then(Json::as_u64).unwrap_or(0) as u32;
        let d = &self.driver;
        let mut module = std::ptr::null_mut();
        let mut function = std::ptr::null_mut();
        let cname = CString::new(name).unwrap();
        // SAFETY: the cubin's bytes outlive the call (the driver copies them); valid out-pointers
        unsafe {
            d.check(
                (d.module_load_data)(&mut module, cubin.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            d.check((d.module_get_function)(&mut function, module, cname.as_ptr()), name)?;
            if shared > 48 * 1024 {
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: past 48 KiB a kernel must ask
                d.check(
                    (d.func_set_attribute)(function, 8, shared as c_int),
                    "cuFuncSetAttribute",
                )?;
            }
        }
        self.kernels.insert(
            name.to_string(),
            Kernel {
                function,
                threads: 32 * warps,
                shared,
            },
        );
        Ok(())
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer, Error> {
        let mut ptr = 0;
        // SAFETY: a valid out-pointer
        unsafe {
            self.driver
                .check((self.driver.mem_alloc)(&mut ptr, bytes.max(4)), "cuMemAlloc")?
        };
        // SAFETY: the buffer was just allocated with this size
        unsafe {
            self.driver
                .check((self.driver.memset_d8)(ptr, 0, bytes.max(4)), "cuMemsetD8")?
        };
        Ok(Buffer { ptr, bytes })
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buffer, Error> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.write(&b, data)?;
        Ok(b)
    }

    pub fn write<T: Copy>(&self, b: &Buffer, data: &[T]) -> Result<(), Error> {
        let bytes = std::mem::size_of_val(data);
        assert!(bytes <= b.bytes, "a write past a buffer's end");
        // SAFETY: data is bytes long, and the buffer at least that
        unsafe {
            self.driver.check(
                (self.driver.memcpy_htod)(b.ptr, data.as_ptr() as *const c_void, bytes),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn read(&self, b: &Buffer, out: &mut [f32]) -> Result<(), Error> {
        let bytes = std::mem::size_of_val(out).min(b.bytes);
        // SAFETY: out holds at least bytes
        unsafe {
            self.driver.check(
                (self.driver.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, b.ptr, bytes),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn free(&self, b: Buffer) {
        // SAFETY: a buffer this GPU allocated, freed once (it is moved in)
        unsafe { (self.driver.mem_free)(b.ptr) };
    }

    /// Kernel NAME on a grid, with its arguments in order
    pub fn launch(&mut self, name: &str, grid: (u32, u32, u32), args: &[Arg]) -> Result<(), Error> {
        let k = self
            .kernels
            .get(name)
            .ok_or_else(|| gpu_error(format!("no kernel '{name}' loaded")))?;
        // Each argument's value in a slot of its own, and the driver given their addresses
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::Ptr(p) => p,
                Arg::I32(i) => i as u32 as u64,
                Arg::F32(f) => f.to_bits() as u64,
            })
            .collect();
        let mut params: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        // SAFETY: params point into slots, alive across the call; a 4-byte argument is read from its slot's low
        // bytes, which on a little-endian machine are the value
        unsafe {
            self.driver.check(
                (self.driver.launch)(
                    k.function,
                    grid.0,
                    grid.1,
                    grid.2,
                    k.threads,
                    1,
                    1,
                    k.shared,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                name,
            )?;
        }
        self.launches += 1;
        Ok(())
    }

    pub fn synchronize(&self) -> Result<(), Error> {
        // SAFETY: no arguments
        unsafe { self.driver.check((self.driver.synchronize)(), "cuCtxSynchronize") }
    }
}

/// The kernels the forward pass launches, as compiled from NovaComp's examples/kernels/llama.nova
pub const KERNELS: [&str; 8] = [
    "embed", "rmsnorm", "matvec", "rope", "kv_store", "attend", "swiglu", "residual",
];

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// A model on the GPU: its weights, its KV cache for one sequence, and the scratch of a step
pub struct GpuModel {
    pub gpu: Gpu,
    config: Config,
    weights: std::collections::HashMap<String, Buffer>,
    keys: Buffer,
    values: Buffer,
    table: Buffer,
    lens: Buffer,
    capacity: usize, // positions the cache holds
    max_blocks: usize,
    scratch: std::collections::HashMap<&'static str, Buffer>,
    pos: usize,
}

impl GpuModel {
    /// The model's weights copied to the GPU as f32, and a cache of `capacity` positions
    pub fn new(model: &Model, kernels: &Path, capacity: usize) -> Result<GpuModel, Error> {
        let gpu = Gpu::open(kernels, &KERNELS)?;
        let c = model.config.clone();
        let mut weights = std::collections::HashMap::new();
        for e in model.weights().entries() {
            if !e.name.starts_with("model.") && e.name != "lm_head.weight" {
                continue;
            }
            let t = model.weights().tensor(&e.name).unwrap();
            let values: Vec<f32> = (0..t.len()).map(|i| t.get(i)).collect();
            weights.insert(e.name.clone(), gpu.upload(&values)?);
        }
        let kv_dim = c.kv_heads * c.head_dim;
        let max_blocks = capacity.div_ceil(16);
        let pool = max_blocks * c.layers * 16 * kv_dim * 4;
        let table: Vec<i32> = (0..max_blocks as i32).collect();
        let mut scratch = std::collections::HashMap::new();
        for (name, n) in [
            ("x", c.hidden),
            ("h", c.hidden),
            ("q", c.heads * c.head_dim),
            ("k", kv_dim),
            ("v", kv_dim),
            ("att", c.heads * c.head_dim),
            ("o", c.hidden),
            ("g", c.intermediate),
            ("u", c.intermediate),
            ("a", c.intermediate),
            ("logits", c.vocab),
            ("cos", c.head_dim / 2),
            ("sin", c.head_dim / 2),
        ] {
            scratch.insert(name, gpu.alloc(n * 4)?);
        }
        Ok(GpuModel {
            keys: gpu.alloc(pool)?,
            values: gpu.alloc(pool)?,
            table: gpu.upload(&table)?,
            lens: gpu.alloc(4)?,
            gpu,
            config: c,
            weights,
            capacity,
            max_blocks,
            scratch,
            pos: 0,
        })
    }

    fn w(&self, name: &str) -> Result<Arg, Error> {
        self.weights
            .get(name)
            .map(|b| Arg::Ptr(b.ptr))
            .ok_or_else(|| Error::Format(format!("no tensor '{name}' on the GPU")))
    }

    fn s(&self, name: &str) -> Arg {
        Arg::Ptr(self.scratch[name].ptr)
    }

    fn matvec(&mut self, w: &str, x: &str, y: &str, rows: usize, cols: usize) -> Result<(), Error> {
        let args = [
            self.w(w)?,
            self.s(x),
            self.s(y),
            Arg::I32(rows as i32),
            Arg::I32(cols as i32),
        ];
        self.gpu.launch("matvec", (cdiv(rows, 64), 1, 1), &args)
    }

    fn norm(&mut self, x: &str, w: &str, out: &str) -> Result<(), Error> {
        let c = &self.config;
        let args = [
            self.s(x),
            self.w(w)?,
            self.s(out),
            Arg::I32(c.hidden as i32),
            Arg::F32(c.eps),
        ];
        self.gpu.launch("rmsnorm", (1, 1, 1), &args)
    }

    /// The logits after `token`, its key and value added to the cache: model.rs's forward pass, on the GPU
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        let c = self.config.clone();
        if self.pos == self.capacity {
            return Err(Error::CacheFull(format!(
                "the GPU cache holds {} positions",
                self.capacity
            )));
        }
        let (pos, hd, kv_dim) = (self.pos, c.head_dim, c.kv_heads * c.head_dim);
        let (cos, sin) = crate::model::rope_angles(pos, hd, c.rope_theta);
        self.gpu.write(&self.scratch["cos"], &cos)?;
        self.gpu.write(&self.scratch["sin"], &sin)?;
        self.gpu.write(&self.lens, &[pos as i32 + 1])?;
        let args = [
            self.w("model.embed_tokens.weight")?,
            self.s("x"),
            Arg::I32(token as i32),
            Arg::I32(c.hidden as i32),
        ];
        self.gpu.launch("embed", (cdiv(c.hidden, 64), 1, 1), &args)?;
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            self.norm("x", &p("input_layernorm.weight"), "h")?;
            self.matvec(&p("self_attn.q_proj.weight"), "h", "q", c.heads * hd, c.hidden)?;
            self.matvec(&p("self_attn.k_proj.weight"), "h", "k", kv_dim, c.hidden)?;
            self.matvec(&p("self_attn.v_proj.weight"), "h", "v", kv_dim, c.hidden)?;
            let (cs, sn) = (self.s("cos"), self.s("sin"));
            let (q, k) = (self.s("q"), self.s("k"));
            self.gpu
                .launch("rope", (c.heads as u32, 1, 1), &[q, cs, sn, Arg::I32(hd as i32)])?;
            self.gpu
                .launch("rope", (c.kv_heads as u32, 1, 1), &[k, cs, sn, Arg::I32(hd as i32)])?;
            let args = [
                self.s("k"),
                self.s("v"),
                Arg::Ptr(self.keys.ptr),
                Arg::Ptr(self.values.ptr),
                Arg::I32((pos / 16) as i32),
                Arg::I32((pos % 16) as i32),
                Arg::I32(l as i32),
                Arg::I32(c.layers as i32),
                Arg::I32(kv_dim as i32),
            ];
            self.gpu.launch("kv_store", (cdiv(kv_dim, 64), 1, 1), &args)?;
            let args = [
                self.s("q"),
                Arg::Ptr(self.keys.ptr),
                Arg::Ptr(self.values.ptr),
                Arg::Ptr(self.table.ptr),
                Arg::Ptr(self.lens.ptr),
                self.s("att"),
                Arg::I32(pos as i32 + 1),
                Arg::I32(self.max_blocks as i32),
                Arg::I32(l as i32),
                Arg::I32(c.layers as i32),
                Arg::I32(c.heads as i32),
                Arg::I32(c.kv_heads as i32),
                Arg::I32(hd as i32),
                Arg::F32(1.0 / (hd as f32).sqrt()),
            ];
            self.gpu.launch("attend", (1, c.heads as u32, 1), &args)?;
            self.matvec(&p("self_attn.o_proj.weight"), "att", "o", c.hidden, c.heads * hd)?;
            let args = [self.s("x"), self.s("o"), Arg::I32(c.hidden as i32)];
            self.gpu.launch("residual", (cdiv(c.hidden, 64), 1, 1), &args)?;
            self.norm("x", &p("post_attention_layernorm.weight"), "h")?;
            self.matvec(&p("mlp.gate_proj.weight"), "h", "g", c.intermediate, c.hidden)?;
            self.matvec(&p("mlp.up_proj.weight"), "h", "u", c.intermediate, c.hidden)?;
            let args = [self.s("g"), self.s("u"), self.s("a"), Arg::I32(c.intermediate as i32)];
            self.gpu.launch("swiglu", (cdiv(c.intermediate, 64), 1, 1), &args)?;
            self.matvec(&p("mlp.down_proj.weight"), "a", "o", c.hidden, c.intermediate)?;
            let args = [self.s("x"), self.s("o"), Arg::I32(c.hidden as i32)];
            self.gpu.launch("residual", (cdiv(c.hidden, 64), 1, 1), &args)?;
        }
        self.norm("x", "model.norm.weight", "h")?;
        let head = if c.tied {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        self.matvec(head, "h", "logits", c.vocab, c.hidden)?;
        let mut logits = vec![0.0f32; c.vocab];
        self.gpu.read(&self.scratch["logits"], &mut logits)?;
        self.pos += 1;
        Ok(logits)
    }
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        let none = || Buffer { ptr: 0, bytes: 0 };
        let mut all: Vec<Buffer> = self.weights.drain().map(|(_, b)| b).collect();
        all.extend(self.scratch.drain().map(|(_, b)| b));
        for b in [&mut self.keys, &mut self.values, &mut self.table, &mut self.lens] {
            all.push(std::mem::replace(b, none()));
        }
        for b in all {
            self.gpu.free(b);
        }
    }
}
