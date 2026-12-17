//! The forward pass on an NVIDIA GPU (L7): NovaLM's decode step run by GPU kernels written in Nova.
//!
//! The kernels are NovaComp's `examples/kernels/llama.nova` (embed, the projections with
//! RMSNorm, SwiGLU or the residual folded in, rope_store, attend_split, attend_combine, the argmax), compiled by Nova to Triton IR and by Triton to cubins (`compile_ttir.py --out DIR` writes each as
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
//! - **Fused launches**, 7 a layer: a projection takes its RMSNorm with it, adds into the residual, or takes
//!   SwiGLU's product as its input. The first version took 16 a layer and was launch-bound (72.8 tokens/s on an A100
//!   with SmolLM2-135M, against 57.6 on one CPU thread).
//! - **The token on the device.** argmax runs there, so a generated token costs the host four bytes, not the logits.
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
    stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> CuResult,
    stream_synchronize: unsafe extern "C" fn(*mut c_void) -> CuResult,
    begin_capture: unsafe extern "C" fn(*mut c_void, c_int) -> CuResult,
    end_capture: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> CuResult,
    graph_instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> CuResult,
    graph_launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> CuResult,
    // Several GPUs (gpu_tp.rs): how many there are, each one's memory reachable from another (NVLink), copies between
    // them, and events that order one GPU's stream after another's
    device_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    ctx_enable_peer_access: unsafe extern "C" fn(*mut c_void, c_uint) -> CuResult,
    memcpy_peer_async:
        unsafe extern "C" fn(DevicePtr, *mut c_void, DevicePtr, *mut c_void, usize, *mut c_void) -> CuResult,
    memset_d32_async: unsafe extern "C" fn(DevicePtr, c_uint, usize, *mut c_void) -> CuResult,
    event_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> CuResult,
    event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> CuResult,
    stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> CuResult,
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
            stream_create: sym(handle, "cuStreamCreate")?,
            stream_synchronize: sym(handle, "cuStreamSynchronize")?,
            begin_capture: sym(handle, "cuStreamBeginCapture_v2")?,
            end_capture: sym(handle, "cuStreamEndCapture")?,
            graph_instantiate: sym(handle, "cuGraphInstantiateWithFlags")?,
            graph_launch: sym(handle, "cuGraphLaunch")?,
            device_count: sym(handle, "cuDeviceGetCount")?,
            ctx_enable_peer_access: sym(handle, "cuCtxEnablePeerAccess")?,
            memcpy_peer_async: sym(handle, "cuMemcpyPeerAsync")?,
            memset_d32_async: sym(handle, "cuMemsetD32Async")?,
            event_create: sym(handle, "cuEventCreate")?,
            event_record: sym(handle, "cuEventRecord")?,
            stream_wait_event: sym(handle, "cuStreamWaitEvent")?,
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
    pub(crate) ptr: DevicePtr,
    pub(crate) bytes: usize,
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

/// A GPU: a context on one device, a stream every launch goes to, and the kernels. Every call makes its context the
/// thread's current one first, so one thread can drive several GPUs (gpu_tp.rs).
pub struct Gpu {
    driver: Driver,
    kernels: std::collections::HashMap<String, Kernel>,
    ctx: *mut c_void,
    stream: *mut c_void,
    pub launches: usize,
}

/// An event on a GPU's stream: another GPU's stream can wait for it ([`Gpu::wait_for`])
pub struct Event {
    event: *mut c_void,
}

/// A CUDA graph, instantiated: a sequence of launches recorded once and replayed as one
pub struct Graph {
    exec: *mut c_void,
}

impl Gpu {
    /// Device 0, with each kernel NAME of `names` loaded from DIR/NAME.cubin and DIR/NAME.json
    pub fn open(dir: &Path, names: &[&str]) -> Result<Gpu, Error> {
        Gpu::open_device(dir, names, 0)
    }

    /// How many GPUs the machine has
    pub fn count() -> Result<usize, Error> {
        let driver = Driver::open()?;
        let mut n = 0;
        // SAFETY: driver calls with valid out-pointers
        unsafe {
            driver.check((driver.init)(0), "cuInit")?;
            driver.check((driver.device_count)(&mut n), "cuDeviceGetCount")?;
        }
        Ok(n as usize)
    }

    /// Device `device`, with each kernel NAME of `names` loaded from DIR/NAME.cubin and DIR/NAME.json
    pub fn open_device(dir: &Path, names: &[&str], device: usize) -> Result<Gpu, Error> {
        let driver = Driver::open()?;
        let mut ctx = std::ptr::null_mut();
        // SAFETY: driver calls with valid out-pointers
        unsafe {
            driver.check((driver.init)(0), "cuInit")?;
            let mut handle = 0;
            driver.check((driver.device_get)(&mut handle, device as c_int), "cuDeviceGet")?;
            driver.check(
                (driver.primary_ctx_retain)(&mut ctx, handle),
                "cuDevicePrimaryCtxRetain",
            )?;
            driver.check((driver.ctx_set_current)(ctx), "cuCtxSetCurrent")?;
        }
        let mut stream = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; flags 0, a blocking stream, so the copies on the default stream wait for it
        unsafe { driver.check((driver.stream_create)(&mut stream, 0), "cuStreamCreate")? };
        let mut gpu = Gpu {
            driver,
            kernels: Default::default(),
            ctx,
            stream,
            launches: 0,
        };
        for name in names {
            gpu.load(dir, name)?;
        }
        Ok(gpu)
    }

    /// This GPU's context made the thread's current one: every call below begins so
    fn enter(&self) -> Result<(), Error> {
        // SAFETY: a context this GPU retained
        unsafe {
            self.driver
                .check((self.driver.ctx_set_current)(self.ctx), "cuCtxSetCurrent")
        }
    }

    fn load(&mut self, dir: &Path, name: &str) -> Result<(), Error> {
        self.enter()?;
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
        self.enter()?;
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
        self.enter()?;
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
        self.enter()?;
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
        let _ = self.enter();
        // SAFETY: a buffer this GPU allocated, freed once (it is moved in)
        unsafe { (self.driver.mem_free)(b.ptr) };
    }

    /// Kernel NAME on a grid, with its arguments in order
    pub fn launch(&mut self, name: &str, grid: (u32, u32, u32), args: &[Arg]) -> Result<(), Error> {
        self.enter()?;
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
                    self.stream,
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
        self.enter()?;
        // SAFETY: no arguments
        unsafe { self.driver.check((self.driver.synchronize)(), "cuCtxSynchronize") }
    }

    /// From here to [`Gpu::end_capture`], launches are recorded into a graph instead of run
    pub fn begin_capture(&mut self) -> Result<(), Error> {
        self.enter()?;
        let d = &self.driver;
        // SAFETY: the stream is this GPU's; mode 2, CU_STREAM_CAPTURE_MODE_RELAXED
        unsafe { d.check((d.begin_capture)(self.stream, 2), "cuStreamBeginCapture") }
    }

    /// The launches since [`Gpu::begin_capture`], as a graph: replayed by [`Gpu::replay`], the same kernels with the
    /// same arguments, as one launch
    pub fn end_capture(&mut self) -> Result<Graph, Error> {
        self.enter()?;
        let d = &self.driver;
        let mut graph = std::ptr::null_mut();
        // SAFETY: ends the capture begun on this stream; a valid out-pointer
        unsafe { d.check((d.end_capture)(self.stream, &mut graph), "cuStreamEndCapture")? };
        let mut exec = std::ptr::null_mut();
        // SAFETY: a graph just captured; valid out-pointer; no flags
        unsafe { d.check((d.graph_instantiate)(&mut exec, graph, 0), "cuGraphInstantiate")? };
        Ok(Graph { exec })
    }

    /// A captured graph, run once on the stream
    pub fn replay(&mut self, g: &Graph) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: an instantiated graph of this context, launched on its stream
        unsafe {
            self.driver
                .check((self.driver.graph_launch)(g.exec, self.stream), "cuGraphLaunch")?
        };
        self.launches += 1;
        Ok(())
    }

    /// `out.len()` floats from `offset` floats into a buffer, copied to the host
    pub fn read_at(&self, b: &Buffer, offset: usize, out: &mut [f32]) -> Result<(), Error> {
        self.enter()?;
        assert!((offset + out.len()) * 4 <= b.bytes, "a read past a buffer's end");
        // SAFETY: out holds out.len() floats, and the buffer at least offset + that
        unsafe {
            self.driver.check(
                (self.driver.memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    b.ptr + offset as u64 * 4,
                    out.len() * 4,
                ),
                "cuMemcpyDtoH",
            )
        }
    }

    /// Another GPU's memory made reachable from this one's kernels and copies (over NVLink, where there is one);
    /// enabling it twice is not an error
    pub fn reach(&self, other: &Gpu) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: the other GPU's retained context; flags 0
        let r = unsafe { (self.driver.ctx_enable_peer_access)(other.ctx, 0) };
        if r == 704 {
            return Ok(()); // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        }
        self.driver.check(r, "cuCtxEnablePeerAccess")
    }

    /// A buffer set to zeros, on the stream (after what is launched before it)
    pub fn zero(&self, b: &Buffer) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: the buffer is this GPU's, b.bytes long
        unsafe {
            self.driver.check(
                (self.driver.memset_d32_async)(b.ptr, 0, b.bytes / 4, self.stream),
                "cuMemsetD32Async",
            )
        }
    }

    /// `bytes` of another GPU's buffer `from` copied into this one's `to` at `offset` bytes, on this GPU's stream
    pub fn copy_from(&self, to: &Buffer, offset: usize, other: &Gpu, from: &Buffer, bytes: usize) -> Result<(), Error> {
        self.enter()?;
        assert!(
            offset + bytes <= to.bytes && bytes <= from.bytes,
            "a copy past a buffer's end"
        );
        // SAFETY: both buffers hold the bytes copied; each pointer with its own GPU's context
        unsafe {
            self.driver.check(
                (self.driver.memcpy_peer_async)(
                    to.ptr + offset as u64,
                    self.ctx,
                    from.ptr,
                    other.ctx,
                    bytes,
                    self.stream,
                ),
                "cuMemcpyPeerAsync",
            )
        }
    }

    /// An event of this GPU's
    pub fn event(&self) -> Result<Event, Error> {
        self.enter()?;
        let mut event = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; flags 2, CU_EVENT_DISABLE_TIMING (only ordering is wanted)
        unsafe {
            self.driver
                .check((self.driver.event_create)(&mut event, 2), "cuEventCreate")?
        };
        Ok(Event { event })
    }

    /// The event marks this point of the stream: what is launched before it
    pub fn record(&self, e: &Event) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: an event of this GPU's, on its stream
        unsafe {
            self.driver
                .check((self.driver.event_record)(e.event, self.stream), "cuEventRecord")
        }
    }

    /// What is launched on this GPU from here waits for another GPU's event (as last recorded)
    pub fn wait_for(&self, e: &Event) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: a recorded event, any GPU's; flags 0
        unsafe {
            self.driver.check(
                (self.driver.stream_wait_event)(self.stream, e.event, 0),
                "cuStreamWaitEvent",
            )
        }
    }

    /// Wait for everything launched on the stream
    pub fn wait(&self) -> Result<(), Error> {
        self.enter()?;
        // SAFETY: the stream is this GPU's
        unsafe {
            self.driver
                .check((self.driver.stream_synchronize)(self.stream), "cuStreamSynchronize")
        }
    }
}

/// The kernels the forward pass launches, as compiled from NovaComp's examples/kernels/llama.nova
pub const KERNELS: [&str; 19] = [
    "embed",
    "norm_matvec",
    "rmsnorm",
    "matvec",
    "matvec_head",
    "matvec_add",
    "swiglu_matvec_add",
    "rope_store",
    "attend_split",
    "attend_combine",
    "argmax_blocks",
    "argmax_final",
    "advance",
    "embed_bf16",
    "norm_matvec_bf16",
    "matvec_bf16",
    "matvec_head_bf16",
    "matvec_add_bf16",
    "swiglu_matvec_add_bf16",
];

pub(crate) fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// Rows of a layer projection a program takes (llama.nova's matvec kernels, whose columns go 1024 at a time), and of
/// the output layer: the shapes a sweep on an A100 found fastest (NovaComp's run_sweep.py)
pub(crate) const ROWS: usize = 1;
pub(crate) const HEAD_ROWS: usize = 8;

/// Decode attention's parts (llama.nova's attend_split): up to 16 parts of the cache's capacity, each a multiple of
/// the kernel's 16 positions a step. Returns (positions a part, parts).
pub(crate) fn split_plan(capacity: usize) -> (usize, usize) {
    let chunk = 16 * capacity.div_ceil(16).div_ceil(16);
    (chunk, capacity.div_ceil(chunk))
}

/// The device pointer `bytes` into a buffer: a view, as the kernels take q, k and v inside one buffer
fn at(b: &Buffer, bytes: usize) -> Arg {
    assert!(bytes <= b.bytes, "a view past a buffer's end");
    Arg::Ptr(b.ptr + bytes as u64)
}

/// A model's weights on the GPU, as the kernels read them: q/k/v joined into one matrix and gate/up into another (so
/// each is one projection), the norms' weights f32, and the matrices (the projections and the embedding table) f32,
/// or bf16 when `bf16` (a model stored in bf16 keeps exactly its values; an f32 one is rounded to the nearest bf16)
pub(crate) fn upload_weights(
    gpu: &Gpu,
    model: &Model,
    bf16: bool,
) -> Result<std::collections::HashMap<String, Buffer>, Error> {
    let c = &model.config;
    let w = model.weights();
    let read = |name: &str| -> Result<Vec<f32>, Error> {
        let t = w
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("no tensor '{name}'")))?;
        Ok((0..t.len()).map(|i| t.get(i)).collect())
    };
    let mut weights = std::collections::HashMap::new();
    let mut one = |name: String, values: Vec<f32>, matrix: bool| -> Result<(), Error> {
        let buffer = if matrix && bf16 {
            let bits: Vec<u16> = values.iter().map(|&x| crate::weights::f32_to_bf16(x)).collect();
            gpu.upload(&bits)?
        } else {
            gpu.upload(&values)?
        };
        weights.insert(name, buffer);
        Ok(())
    };
    one(
        "model.embed_tokens.weight".into(),
        read("model.embed_tokens.weight")?,
        true,
    )?;
    one("model.norm.weight".into(), read("model.norm.weight")?, false)?;
    if !c.tied {
        one("lm_head.weight".into(), read("lm_head.weight")?, true)?;
    }
    for l in 0..c.layers {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        for (s, matrix) in [
            ("input_layernorm.weight", false),
            ("post_attention_layernorm.weight", false),
            ("self_attn.o_proj.weight", true),
            ("mlp.down_proj.weight", true),
        ] {
            one(p(s), read(&p(s))?, matrix)?;
        }
        let mut qkv = read(&p("self_attn.q_proj.weight"))?;
        qkv.extend(read(&p("self_attn.k_proj.weight"))?);
        qkv.extend(read(&p("self_attn.v_proj.weight"))?);
        one(p("qkv"), qkv, true)?;
        let mut gu = read(&p("mlp.gate_proj.weight"))?;
        gu.extend(read(&p("mlp.up_proj.weight"))?);
        one(p("gate_up"), gu, true)?;
    }
    Ok(weights)
}

/// A model on the GPU: its weights, its KV cache for one sequence, and the buffers of a step. Fused as llama.nova's
/// kernels are, a layer is 8 launches: RMSNorm with the q/k/v projection (their weights joined into one matrix when
/// loaded), RoPE on q's and k's heads together with the key and value written into the pool, attention in parts along the sequence and their sum, the output projection
/// added into the residual, RMSNorm once, gate/up (joined too), and SwiGLU's product into the down projection, added
/// into the residual. Gate/up and the output layer read x normalized once: with one row (or 8) a program, every
/// program recomputing the norm cost more than the extra launch. RoPE's angles and the lengths are tables on the device, indexed by position (a pointer offset),
/// and the token stays on the device: argmax writes it and embed reads it, so a generated token costs the host four
/// bytes.
pub struct GpuModel {
    pub gpu: Gpu,
    config: Config,
    weights: std::collections::HashMap<String, Buffer>,
    keys: Buffer,
    values: Buffer,
    table: Buffer,
    state: Buffer, // the position and the length after it, as floats, on the device: rope_store and attend_split read it
    cos: Buffer,   // [capacity, head_dim / 2]
    sin: Buffer,
    capacity: usize, // positions the cache holds
    scratch: std::collections::HashMap<&'static str, Buffer>,
    pos: usize,           // the host's count of the steps taken, for the cache's capacity
    graph: Option<Graph>, // a step's launches, recorded once (GpuModel::capture)
    bf16: bool,           // the matrices in bf16, read by the *_bf16 kernels
}

impl GpuModel {
    /// The model's weights copied to the GPU, q/k/v and gate/up joined, and a cache of `capacity` positions. The
    /// matrices (the projections and the embedding table) are f32, or bf16 when `bf16`: half the bytes each step
    /// reads, through llama.nova's `*_bf16` kernels. A model stored in bf16 then keeps exactly its values; an f32 one
    /// is rounded to the nearest bf16. The norms' weights, the activations and the KV cache stay f32.
    pub fn new(model: &Model, kernels: &Path, capacity: usize, bf16: bool) -> Result<GpuModel, Error> {
        let gpu = Gpu::open(kernels, &KERNELS)?;
        let c = model.config.clone();
        let weights = upload_weights(&gpu, model, bf16)?;
        let kv_dim = c.kv_heads * c.head_dim;
        let max_blocks = capacity.div_ceil(16);
        let pool = max_blocks * c.layers * 16 * kv_dim * 4;
        let table: Vec<i32> = (0..max_blocks as i32).collect();
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for pos in 0..capacity {
            let (c2, s2) = crate::model::rope_angles(pos, c.head_dim, c.rope_theta);
            cos.extend(c2);
            sin.extend(s2);
        }
        let mut scratch = std::collections::HashMap::new();
        for (name, n) in [
            ("x", c.hidden),
            ("xn", c.hidden), // x normalized, the input of gate/up and the output layer
            ("qkv", (c.heads + 2 * c.kv_heads) * c.head_dim),
            ("att", c.heads * c.head_dim),
            ("pm", c.heads * 16),                // attention's parts: each one's largest score,
            ("pl", c.heads * 16),                // its sum of weights,
            ("pacc", c.heads * 16 * c.head_dim), // and its weighted values
            ("gu", 2 * c.intermediate),
            ("logits", c.vocab),
            ("best", c.vocab.div_ceil(1024)), // each block of logits' largest value
            ("at", c.vocab.div_ceil(1024)),   // and its first index
            ("token", 1),
        ] {
            scratch.insert(name, gpu.alloc(n * 4)?);
        }
        Ok(GpuModel {
            keys: gpu.alloc(pool)?,
            values: gpu.alloc(pool)?,
            table: gpu.upload(&table)?,
            state: gpu.upload(&[0.0f32, 1.0])?,
            cos: gpu.upload(&cos)?,
            sin: gpu.upload(&sin)?,
            gpu,
            config: c,
            weights,
            capacity,
            scratch,
            pos: 0,
            graph: None,
            bf16,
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

    /// Back to an empty cache (the weights and a captured graph stay)
    pub fn reset(&mut self) -> Result<(), Error> {
        self.gpu.write(&self.state, &[0.0f32, 1.0])?;
        self.pos = 0;
        Ok(())
    }

    /// One step's launches recorded once as a CUDA graph; from here, [`GpuModel::step`] replays it as one launch.
    /// Nothing in a step's arguments changes from token to token (the position and the token are read from the
    /// device), which is what makes a recording replayable.
    pub fn capture(&mut self) -> Result<(), Error> {
        self.gpu.wait()?;
        self.gpu.begin_capture()?;
        let launched = self.launch_step();
        let graph = self.gpu.end_capture();
        launched?;
        self.graph = Some(graph?);
        Ok(())
    }

    /// One step: `token` given (a prompt's), or None for the token the last step's argmax left on the device.
    /// Leaves the logits and the next token (their argmax) on the device: [`GpuModel::logits`], [`GpuModel::next`].
    pub fn step(&mut self, token: Option<u32>) -> Result<(), Error> {
        if self.pos == self.capacity {
            return Err(Error::CacheFull(format!(
                "the GPU cache holds {} positions",
                self.capacity
            )));
        }
        if let Some(t) = token {
            self.gpu.wait()?;
            self.gpu.write(&self.scratch["token"], &[t as f32])?;
        }
        match self.graph.take() {
            Some(g) => {
                let r = self.gpu.replay(&g);
                self.graph = Some(g);
                r?
            }
            None => self.launch_step()?,
        }
        self.pos += 1;
        Ok(())
    }

    // Every launch of a step, the same arguments for every token
    fn launch_step(&mut self) -> Result<(), Error> {
        let c = self.config.clone();
        let hd = c.head_dim;
        let (q_rows, gu_rows) = ((c.heads + 2 * c.kv_heads) * hd, 2 * c.intermediate);
        let eps = Arg::F32(c.eps);
        let i = |n: usize| Arg::I32(n as i32);
        // The kernels that read a matrix: each one's bf16 version when the matrices are bf16
        let bf16 = self.bf16;
        let k = |name: &str| -> String { if bf16 { format!("{name}_bf16") } else { name.to_string() } };
        let args = [
            self.w("model.embed_tokens.weight")?,
            self.s("token"),
            self.s("x"),
            i(c.hidden),
        ];
        self.gpu.launch(&k("embed"), (cdiv(c.hidden, 64), 1, 1), &args)?;
        let q = self.s("qkv"); // q's heads, then k's and v's: rope_store and attend_split find theirs by head
        let (cos, sin, state) = (Arg::Ptr(self.cos.ptr), Arg::Ptr(self.sin.ptr), Arg::Ptr(self.state.ptr));
        let (table, len) = (Arg::Ptr(self.table.ptr), at(&self.state, 4));
        let pool = (Arg::Ptr(self.keys.ptr), Arg::Ptr(self.values.ptr));
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            let args = [
                self.s("x"),
                self.w(&p("input_layernorm.weight"))?,
                self.w(&p("qkv"))?,
                q,
                i(q_rows),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch(&k("norm_matvec"), (cdiv(q_rows, ROWS), 1, 1), &args)?;
            let args = [
                q,
                cos,
                sin,
                state,
                pool.0,
                pool.1,
                table,
                i(c.heads),
                i(c.kv_heads),
                i(hd),
                i(l),
                i(c.layers),
            ];
            self.gpu
                .launch("rope_store", ((c.heads + c.kv_heads) as u32, 1, 1), &args)?;
            let (chunk, parts) = split_plan(self.capacity);
            let args = [
                q,
                pool.0,
                pool.1,
                table,
                len,
                self.s("pm"),
                self.s("pl"),
                self.s("pacc"),
                i(chunk),
                i(l),
                i(c.layers),
                i(c.heads),
                i(c.kv_heads),
                i(hd),
                Arg::F32(1.0 / (hd as f32).sqrt()),
            ];
            self.gpu
                .launch("attend_split", (parts as u32, c.heads as u32, 1), &args)?;
            let args = [
                self.s("pm"),
                self.s("pl"),
                self.s("pacc"),
                self.s("att"),
                i(parts),
                i(hd),
            ];
            self.gpu.launch("attend_combine", (c.heads as u32, 1, 1), &args)?;
            let args = [
                self.w(&p("self_attn.o_proj.weight"))?,
                self.s("att"),
                self.s("x"),
                i(c.hidden),
                i(c.heads * hd),
            ];
            self.gpu.launch(&k("matvec_add"), (cdiv(c.hidden, ROWS), 1, 1), &args)?;
            let args = [
                self.s("x"),
                self.w(&p("post_attention_layernorm.weight"))?,
                self.s("xn"),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch("rmsnorm", (1, 1, 1), &args)?;
            let args = [
                self.w(&p("gate_up"))?,
                self.s("xn"),
                self.s("gu"),
                i(gu_rows),
                i(c.hidden),
            ];
            self.gpu.launch(&k("matvec"), (cdiv(gu_rows, ROWS), 1, 1), &args)?;
            let args = [
                self.w(&p("mlp.down_proj.weight"))?,
                self.s("gu"),
                self.s("x"),
                i(c.hidden),
                i(c.intermediate),
            ];
            self.gpu
                .launch(&k("swiglu_matvec_add"), (cdiv(c.hidden, ROWS), 1, 1), &args)?;
        }
        let head = if c.tied {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let args = [
            self.s("x"),
            self.w("model.norm.weight")?,
            self.s("xn"),
            i(c.hidden),
            eps,
        ];
        self.gpu.launch("rmsnorm", (1, 1, 1), &args)?;
        let args = [self.w(head)?, self.s("xn"), self.s("logits"), i(c.vocab), i(c.hidden)];
        self.gpu
            .launch(&k("matvec_head"), (cdiv(c.vocab, HEAD_ROWS), 1, 1), &args)?;
        // The next token in two stages: each block of 1024 logits in parallel, then the blocks
        let blocks = c.vocab.div_ceil(1024);
        let args = [self.s("logits"), self.s("best"), self.s("at"), i(c.vocab)];
        self.gpu.launch("argmax_blocks", (blocks as u32, 1, 1), &args)?;
        let args = [self.s("best"), self.s("at"), self.s("token"), i(blocks)];
        self.gpu.launch("argmax_final", (1, 1, 1), &args)?;
        self.gpu.launch("advance", (1, 1, 1), &[state])?;
        Ok(())
    }

    /// The last step's logits, copied to the host
    pub fn logits(&self) -> Result<Vec<f32>, Error> {
        let mut logits = vec![0.0f32; self.config.vocab];
        self.gpu.wait()?;
        self.gpu.read(&self.scratch["logits"], &mut logits)?;
        Ok(logits)
    }

    /// The token the last step's argmax chose, copied to the host (four bytes)
    pub fn next(&self) -> Result<u32, Error> {
        let mut t = [0.0f32];
        self.gpu.wait()?;
        self.gpu.read(&self.scratch["token"], &mut t)?;
        Ok(t[0] as u32)
    }

    /// The logits after `token`, its key and value added to the cache: model.rs's forward pass, on the GPU
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        self.step(Some(token))?;
        self.logits()
    }
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        let none = || Buffer { ptr: 0, bytes: 0 };
        let mut all: Vec<Buffer> = self.weights.drain().map(|(_, b)| b).collect();
        all.extend(self.scratch.drain().map(|(_, b)| b));
        for b in [
            &mut self.keys,
            &mut self.values,
            &mut self.table,
            &mut self.state,
            &mut self.cos,
            &mut self.sin,
        ] {
            all.push(std::mem::replace(b, none()));
        }
        for b in all {
            self.gpu.free(b);
        }
    }
}
