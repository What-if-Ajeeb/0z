//! Minimal safe wrapper around the CUDA Driver API, loaded dynamically from
//! `libcuda.so.1` (no build-time CUDA SDK / no third-party crates).
//!
//! When the `cuda` cargo feature is enabled, the PTX compiled from
//! `cuda/kernels.cu` is embedded and loaded into a module on the device's
//! primary context. Without that feature every device open returns
//! [`GpuError::FeatureDisabled`], so the workspace still builds on machines
//! without a CUDA toolkit.
//!
//! Device buffers own a shared handle to the device/context, so they can be
//! stored in long-lived training structs without self-referential lifetimes.

#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex};

use crate::GpuError;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
const CUDA_SUCCESS: CUresult = 0;
const RTLD_NOW: c_int = 2;

#[cfg(feature = "cuda")]
static KERNELS_PTX: &[u8] =
    concat!(include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx")), "\0").as_bytes();

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

fn dlerror_string() -> String {
    unsafe {
        let p = dlerror();
        if p.is_null() {
            "unknown dynamic loader error".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

type CuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type CuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
type CuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
type CuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult;
type CuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type CuDevicePrimaryCtxRelease = unsafe extern "C" fn(CUdevice) -> CUresult;
type CuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type CuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type CuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type CuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> CUresult;
type CuMemFree = unsafe extern "C" fn(u64) -> CUresult;
type CuMemsetD8 = unsafe extern "C" fn(u64, u8, usize) -> CUresult;
type CuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> CUresult;
type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> CUresult;
type CuMemcpyDtoD = unsafe extern "C" fn(u64, u64, usize) -> CUresult;
type CuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type CuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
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
) -> CUresult;
type CuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

struct CudaLib {
    handle: *mut c_void,
    cu_init: CuInit,
    cu_driver_get_version: CuDriverGetVersion,
    cu_device_get_count: CuDeviceGetCount,
    cu_device_get: CuDeviceGet,
    cu_device_get_name: CuDeviceGetName,
    cu_device_total_mem: CuDeviceTotalMem,
    cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: Option<CuDevicePrimaryCtxRelease>,
    cu_ctx_set_current: CuCtxSetCurrent,
    cu_ctx_synchronize: CuCtxSynchronize,
    cu_module_load_data: CuModuleLoadData,
    cu_module_unload: CuModuleUnload,
    cu_module_get_function: CuModuleGetFunction,
    cu_mem_alloc: CuMemAlloc,
    cu_mem_free: CuMemFree,
    cu_memset_d8: CuMemsetD8,
    cu_memcpy_htod: CuMemcpyHtoD,
    cu_memcpy_dtoh: CuMemcpyDtoH,
    cu_memcpy_dtod: CuMemcpyDtoD,
    cu_mem_get_info: CuMemGetInfo,
    cu_launch_kernel: CuLaunchKernel,
    cu_get_error_string: CuGetErrorString,
}

// The function pointers are immutable and the CUDA driver is thread-safe for
// the entry points used here; device contexts are still managed explicitly.
unsafe impl Send for CudaLib {}
unsafe impl Sync for CudaLib {}

impl Drop for CudaLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

impl CudaLib {
    fn load() -> Result<Self, GpuError> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut last_err = String::new();
        for candidate in ["libcuda.so.1", "libcuda.so"] {
            let c_name = CString::new(candidate).unwrap();
            unsafe {
                dlerror();
                handle = dlopen(c_name.as_ptr(), RTLD_NOW);
            }
            if !handle.is_null() {
                break;
            }
            last_err = dlerror_string();
        }
        if handle.is_null() {
            return Err(GpuError::DriverUnavailable(format!(
                "cannot load libcuda.so.1 ({last_err}); install an NVIDIA driver or run on a CUDA machine"
            )));
        }

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let cname = concat!($name, "\0");
                let p = unsafe { dlsym(handle, cname.as_ptr() as *const c_char) };
                if p.is_null() {
                    unsafe {
                        dlclose(handle);
                    }
                    return Err(GpuError::DriverUnavailable(format!(
                        "missing CUDA driver symbol '{}'",
                        $name
                    )));
                }
                let f: $ty = unsafe { std::mem::transmute_copy(&p) };
                f
            }};
        }

        let cu_init = sym!("cuInit", CuInit);
        let cu_driver_get_version = sym!("cuDriverGetVersion", CuDriverGetVersion);
        let cu_device_get_count = sym!("cuDeviceGetCount", CuDeviceGetCount);
        let cu_device_get = sym!("cuDeviceGet", CuDeviceGet);
        let cu_device_get_name = sym!("cuDeviceGetName", CuDeviceGetName);
        let cu_device_total_mem = sym!("cuDeviceTotalMem_v2", CuDeviceTotalMem);
        let cu_device_primary_ctx_retain =
            sym!("cuDevicePrimaryCtxRetain", CuDevicePrimaryCtxRetain);
        let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
        let cu_ctx_synchronize = sym!("cuCtxSynchronize", CuCtxSynchronize);
        let cu_module_load_data = sym!("cuModuleLoadData", CuModuleLoadData);
        let cu_module_unload = sym!("cuModuleUnload", CuModuleUnload);
        let cu_module_get_function = sym!("cuModuleGetFunction", CuModuleGetFunction);
        let cu_mem_alloc = sym!("cuMemAlloc_v2", CuMemAlloc);
        let cu_mem_free = sym!("cuMemFree_v2", CuMemFree);
        let cu_memset_d8 = sym!("cuMemsetD8_v2", CuMemsetD8);
        let cu_memcpy_htod = sym!("cuMemcpyHtoD_v2", CuMemcpyHtoD);
        let cu_memcpy_dtoh = sym!("cuMemcpyDtoH_v2", CuMemcpyDtoH);
        let cu_memcpy_dtod = sym!("cuMemcpyDtoD_v2", CuMemcpyDtoD);
        let cu_mem_get_info = sym!("cuMemGetInfo_v2", CuMemGetInfo);
        let cu_launch_kernel = sym!("cuLaunchKernel", CuLaunchKernel);
        let cu_get_error_string = sym!("cuGetErrorString", CuGetErrorString);

        // Optional: some very old drivers only export the unversioned name.
        let mut release_ptr = unsafe {
            dlsym(
                handle,
                c"cuDevicePrimaryCtxRelease_v2".as_ptr() as *const c_char,
            )
        };
        if release_ptr.is_null() {
            release_ptr = unsafe {
                dlsym(
                    handle,
                    c"cuDevicePrimaryCtxRelease".as_ptr() as *const c_char,
                )
            };
        }
        let cu_device_primary_ctx_release = if release_ptr.is_null() {
            None
        } else {
            Some(unsafe {
                std::mem::transmute_copy::<*mut c_void, CuDevicePrimaryCtxRelease>(&release_ptr)
            })
        };

        Ok(CudaLib {
            handle,
            cu_init,
            cu_driver_get_version,
            cu_device_get_count,
            cu_device_get,
            cu_device_get_name,
            cu_device_total_mem,
            cu_device_primary_ctx_retain,
            cu_device_primary_ctx_release,
            cu_ctx_set_current,
            cu_ctx_synchronize,
            cu_module_load_data,
            cu_module_unload,
            cu_module_get_function,
            cu_mem_alloc,
            cu_mem_free,
            cu_memset_d8,
            cu_memcpy_htod,
            cu_memcpy_dtoh,
            cu_memcpy_dtod,
            cu_mem_get_info,
            cu_launch_kernel,
            cu_get_error_string,
        })
    }

    fn error_message(&self, code: CUresult) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        let res = unsafe { (self.cu_get_error_string)(code, &mut ptr) };
        if res == CUDA_SUCCESS && !ptr.is_null() {
            unsafe { std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        } else {
            format!("CUDA driver error {code}")
        }
    }

    fn check(&self, function: &'static str, code: CUresult) -> Result<(), GpuError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(GpuError::Cuda {
                function,
                code,
                message: self.error_message(code),
            })
        }
    }
}

/// Basic properties of an opened CUDA device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub total_memory: usize,
    pub driver_version: i32,
}

/// A handle to a kernel in the loaded CUDA module.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    func: CUfunction,
}

struct CudaInner {
    lib: Arc<CudaLib>,
    device: CUdevice,
    context: CUcontext,
    module: CUmodule,
    info: DeviceInfo,
    kernels: Mutex<HashMap<String, Kernel>>,
}

impl CudaInner {
    fn set_current(&self) -> Result<(), GpuError> {
        self.lib.check("cuCtxSetCurrent", unsafe {
            (self.lib.cu_ctx_set_current)(self.context)
        })
    }
}

impl Drop for CudaInner {
    fn drop(&mut self) {
        unsafe {
            // Best-effort cleanup; errors during teardown are ignored.
            let _ = (self.lib.cu_ctx_set_current)(self.context);
            let _ = (self.lib.cu_module_unload)(self.module);
            if let Some(release) = self.lib.cu_device_primary_ctx_release {
                let _ = release(self.device);
            }
        }
    }
}

/// A CUDA device with its primary context, its embedded 0z kernel module and
/// a cache of resolved kernel handles. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct CudaDevice {
    inner: Arc<CudaInner>,
}

/// Number of CUDA devices visible to the driver. Returns `FeatureDisabled`
/// when the workspace was built without `--features cuda`.
pub fn device_count() -> Result<usize, GpuError> {
    #[cfg(not(feature = "cuda"))]
    {
        Err(GpuError::FeatureDisabled)
    }
    #[cfg(feature = "cuda")]
    {
        let lib = CudaLib::load()?;
        unsafe {
            lib.check("cuInit", (lib.cu_init)(0))?;
            let mut count: c_int = 0;
            lib.check("cuDeviceGetCount", (lib.cu_device_get_count)(&mut count))?;
            Ok(count.max(0) as usize)
        }
    }
}

impl CudaDevice {
    /// Open device `ordinal` (0-based), retain its primary context, make it
    /// current on this thread and load the embedded kernel module.
    pub fn open(ordinal: usize) -> Result<Self, GpuError> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ordinal;
            Err(GpuError::FeatureDisabled)
        }
        #[cfg(feature = "cuda")]
        {
            Self::open_impl(ordinal)
        }
    }

    #[cfg(feature = "cuda")]
    fn open_impl(ordinal: usize) -> Result<Self, GpuError> {
        let lib = Arc::new(CudaLib::load()?);
        unsafe {
            lib.check("cuInit", (lib.cu_init)(0))?;
            let mut count: c_int = 0;
            lib.check("cuDeviceGetCount", (lib.cu_device_get_count)(&mut count))?;
            if ordinal >= count.max(0) as usize {
                return Err(GpuError::InvalidArgument(format!(
                    "CUDA device ordinal {ordinal} out of range (found {count} device(s))"
                )));
            }
            let mut device: CUdevice = 0;
            lib.check(
                "cuDeviceGet",
                (lib.cu_device_get)(&mut device, ordinal as c_int),
            )?;

            let mut ctx: CUcontext = std::ptr::null_mut();
            lib.check(
                "cuDevicePrimaryCtxRetain",
                (lib.cu_device_primary_ctx_retain)(&mut ctx, device),
            )?;
            lib.check("cuCtxSetCurrent", (lib.cu_ctx_set_current)(ctx))?;

            let mut name_buf = [0i8; 128];
            lib.check(
                "cuDeviceGetName",
                (lib.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, device),
            )?;
            let name = std::ffi::CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();

            let mut total_mem: usize = 0;
            lib.check(
                "cuDeviceTotalMem_v2",
                (lib.cu_device_total_mem)(&mut total_mem, device),
            )?;

            let mut driver_version: c_int = 0;
            lib.check(
                "cuDriverGetVersion",
                (lib.cu_driver_get_version)(&mut driver_version),
            )?;

            let mut module: CUmodule = std::ptr::null_mut();
            lib.check(
                "cuModuleLoadData",
                (lib.cu_module_load_data)(&mut module, KERNELS_PTX.as_ptr() as *const c_void),
            )?;

            Ok(CudaDevice {
                inner: Arc::new(CudaInner {
                    lib,
                    device,
                    context: ctx,
                    module,
                    info: DeviceInfo {
                        ordinal,
                        name,
                        total_memory: total_mem,
                        driver_version: driver_version as i32,
                    },
                    kernels: Mutex::new(HashMap::new()),
                }),
            })
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Free / total device memory in bytes, queried under the current context.
    pub fn memory_info(&self) -> Result<(usize, usize), GpuError> {
        self.inner.set_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.inner.lib.check("cuMemGetInfo_v2", unsafe {
            (self.inner.lib.cu_mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.inner.set_current()?;
        self.inner.lib.check("cuCtxSynchronize", unsafe {
            (self.inner.lib.cu_ctx_synchronize)()
        })
    }

    /// Allocate `bytes` of device memory. Zero-sized allocations are rejected.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuffer, GpuError> {
        if bytes == 0 {
            return Err(GpuError::InvalidArgument("cannot allocate 0 bytes".into()));
        }
        self.inner.set_current()?;
        let mut ptr: u64 = 0;
        let res = unsafe { (self.inner.lib.cu_mem_alloc)(&mut ptr, bytes) };
        if res != CUDA_SUCCESS {
            return Err(GpuError::Cuda {
                function: "cuMemAlloc_v2",
                code: res,
                message: format!(
                    "{} (requested {} bytes)",
                    self.inner.lib.error_message(res),
                    bytes
                ),
            });
        }
        Ok(DeviceBuffer {
            inner: Arc::clone(&self.inner),
            ptr,
            bytes,
        })
    }

    /// Allocate zero-filled device memory.
    pub fn alloc_zeroed(&self, bytes: usize) -> Result<DeviceBuffer, GpuError> {
        let buf = self.alloc(bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    /// Allocate device memory and upload an f32 slice.
    pub fn alloc_f32(&self, data: &[f32]) -> Result<DeviceBuffer, GpuError> {
        let bytes = Self::byte_len(data.len(), 4, "alloc_f32")?;
        let buf = self.alloc(bytes)?;
        buf.copy_from_f32(data)?;
        Ok(buf)
    }

    /// Allocate device memory and upload an i32 slice.
    pub fn alloc_i32(&self, data: &[i32]) -> Result<DeviceBuffer, GpuError> {
        let bytes = Self::byte_len(data.len(), 4, "alloc_i32")?;
        let buf = self.alloc(bytes)?;
        buf.copy_from_i32(data)?;
        Ok(buf)
    }

    /// Allocate device memory and upload raw bytes.
    pub fn alloc_bytes(&self, data: &[u8]) -> Result<DeviceBuffer, GpuError> {
        let buf = self.alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Look up a kernel function by its `extern "C"` symbol name (cached).
    pub fn kernel(&self, name: &str) -> Result<Kernel, GpuError> {
        if let Ok(map) = self.inner.kernels.lock() {
            if let Some(k) = map.get(name) {
                return Ok(*k);
            }
        }
        let c_name = CString::new(name)
            .map_err(|_| GpuError::InvalidArgument("kernel name contains NUL".into()))?;
        let mut func: CUfunction = std::ptr::null_mut();
        self.inner.lib.check("cuModuleGetFunction", unsafe {
            (self.inner.lib.cu_module_get_function)(&mut func, self.inner.module, c_name.as_ptr())
        })?;
        let kernel = Kernel { func };
        if let Ok(mut map) = self.inner.kernels.lock() {
            map.insert(name.to_string(), kernel);
        }
        Ok(kernel)
    }

    /// Launch a kernel on the default stream (null stream).
    ///
    /// # Safety
    /// `params` must point to argument values matching the kernel signature
    /// (and to device pointers that stay alive until synchronisation).
    pub unsafe fn launch_raw(
        &self,
        kernel: Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.inner.set_current()?;
        let res = (self.inner.lib.cu_launch_kernel)(
            kernel.func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        self.inner.lib.check("cuLaunchKernel", res)
    }

    // ---- High-level forward kernel wrappers (own kernels in cuda/kernels.cu) ----

    fn require_bytes(buf: &DeviceBuffer, need: usize, what: &str) -> Result<(), GpuError> {
        if buf.bytes < need {
            Err(GpuError::InvalidArgument(format!(
                "{what}: buffer has {} bytes, need {need}",
                buf.bytes
            )))
        } else {
            Ok(())
        }
    }

    fn byte_len(count: usize, elem_bytes: usize, what: &str) -> Result<usize, GpuError> {
        count
            .checked_mul(elem_bytes)
            .ok_or_else(|| GpuError::InvalidArgument(format!("{what}: size overflow")))
    }

    fn require_elems(
        buf: &DeviceBuffer,
        count: usize,
        elem_bytes: usize,
        what: &str,
    ) -> Result<(), GpuError> {
        let need = Self::byte_len(count, elem_bytes, what)?;
        Self::require_bytes(buf, need, what)
    }

    fn as_i32(v: usize, what: &str) -> Result<i32, GpuError> {
        i32::try_from(v)
            .map_err(|_| GpuError::InvalidArgument(format!("{what} exceeds i32 range")))
    }

    fn as_u32(v: usize, what: &str) -> Result<u32, GpuError> {
        u32::try_from(v)
            .map_err(|_| GpuError::InvalidArgument(format!("{what} exceeds u32 range")))
    }

    fn grid_1d(n: usize) -> Result<(u32, u32, u32), GpuError> {
        let blocks = n.div_ceil(256).max(1);
        Ok((Self::as_u32(blocks, "grid_1d")?, 1, 1))
    }

    /// Cast f32 -> bf16 elementwise: `y[0..n] = bf16(x[0..n])`.
    pub fn cast_f32_to_bf16(
        &self,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_elems(x, n, 4, "cast_f32_to_bf16 x")?;
        Self::require_elems(y, n, 2, "cast_f32_to_bf16 y")?;
        let mut args = KernelArgs::new();
        args.ptr(x).ptr(y).i32(Self::as_i32(n, "cast_f32_to_bf16 n")?);
        args.launch(
            self,
            "cast_f32_to_bf16",
            Self::grid_1d(n)?,
            (256, 1, 1),
            0,
        )
    }

    /// Cast bf16 -> f32 elementwise.
    pub fn cast_bf16_to_f32(
        &self,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_elems(x, n, 2, "cast_bf16_to_f32 x")?;
        Self::require_elems(y, n, 4, "cast_bf16_to_f32 y")?;
        let mut args = KernelArgs::new();
        args.ptr(x).ptr(y).i32(Self::as_i32(n, "cast_bf16_to_f32 n")?);
        args.launch(
            self,
            "cast_bf16_to_f32",
            Self::grid_1d(n)?,
            (256, 1, 1),
            0,
        )
    }

    /// f32 GEMM: `C[M,N] = op(A) @ op(B)` (+ C when `accum`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || k == 0 || n == 0 {
            return Err(GpuError::InvalidArgument(
                "gemm_f32 dimensions must be > 0".into(),
            ));
        }
        let mk = m
            .checked_mul(k)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_f32: M*K overflow".into()))?;
        let kn = k
            .checked_mul(n)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_f32: K*N overflow".into()))?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_f32: M*N overflow".into()))?;
        Self::require_elems(a, mk, 4, "gemm_f32 A")?;
        Self::require_elems(b, kn, 4, "gemm_f32 B")?;
        Self::require_elems(c, mn, 4, "gemm_f32 C")?;
        let mut args = KernelArgs::new();
        args.ptr(a)
            .ptr(b)
            .ptr(c)
            .i32(Self::as_i32(m, "gemm_f32 M")?)
            .i32(Self::as_i32(n, "gemm_f32 N")?)
            .i32(Self::as_i32(k, "gemm_f32 K")?)
            .i32(trans_a as i32)
            .i32(trans_b as i32)
            .i32(accum as i32);
        let grid = (
            Self::as_u32(n.div_ceil(16), "gemm_f32 grid x")?,
            Self::as_u32(m.div_ceil(16), "gemm_f32 grid y")?,
            1,
        );
        args.launch(self, "gemm_f32", grid, (16, 16, 1), 0)
    }

    /// bf16 GEMM with fp32 accumulation: `C[M,N] = op(A) @ op(B)` (+ C when `accum`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || k == 0 || n == 0 {
            return Err(GpuError::InvalidArgument(
                "gemm_bf16 dimensions must be > 0".into(),
            ));
        }
        let mk = m
            .checked_mul(k)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_bf16: M*K overflow".into()))?;
        let kn = k
            .checked_mul(n)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_bf16: K*N overflow".into()))?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| GpuError::InvalidArgument("gemm_bf16: M*N overflow".into()))?;
        Self::require_elems(a, mk, 2, "gemm_bf16 A")?;
        Self::require_elems(b, kn, 2, "gemm_bf16 B")?;
        Self::require_elems(c, mn, 2, "gemm_bf16 C")?;
        let mut args = KernelArgs::new();
        args.ptr(a)
            .ptr(b)
            .ptr(c)
            .i32(Self::as_i32(m, "gemm_bf16 M")?)
            .i32(Self::as_i32(n, "gemm_bf16 N")?)
            .i32(Self::as_i32(k, "gemm_bf16 K")?)
            .i32(trans_a as i32)
            .i32(trans_b as i32)
            .i32(accum as i32);
        let grid = (
            Self::as_u32(n.div_ceil(16), "gemm_bf16 grid x")?,
            Self::as_u32(m.div_ceil(16), "gemm_bf16 grid y")?,
            1,
        );
        args.launch(self, "gemm_bf16", grid, (16, 16, 1), 0)
    }

    /// RMSNorm over rows: `y[r,i] = x[r,i] / rms(x[r]) * w[i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("rmsnorm: rows*cols overflow".into()))?;
        Self::require_elems(x, elems, 4, "rmsnorm x")?;
        Self::require_elems(w, cols, 4, "rmsnorm w")?;
        Self::require_elems(y, elems, 4, "rmsnorm y")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .ptr(w)
            .ptr(y)
            .i32(Self::as_i32(rows, "rmsnorm rows")?)
            .i32(Self::as_i32(cols, "rmsnorm cols")?)
            .f32(eps);
        args.launch(
            self,
            "rmsnorm_f32",
            (Self::as_u32(rows, "rmsnorm grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// SwiGLU elementwise: `out = silu(gate) * up`.
    pub fn swiglu_f32(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_elems(gate, n, 4, "swiglu gate")?;
        Self::require_elems(up, n, 4, "swiglu up")?;
        Self::require_elems(out, n, 4, "swiglu out")?;
        let mut args = KernelArgs::new();
        args.ptr(gate)
            .ptr(up)
            .ptr(out)
            .i32(Self::as_i32(n, "swiglu n")?);
        args.launch(self, "swiglu_f32", Self::grid_1d(n)?, (256, 1, 1), 0)
    }

    /// In-place `dst += scale * src`.
    pub fn add_scaled_f32(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        scale: f32,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_elems(dst, n, 4, "add_scaled dst")?;
        Self::require_elems(src, n, 4, "add_scaled src")?;
        let mut args = KernelArgs::new();
        args.ptr(dst)
            .ptr(src)
            .f32(scale)
            .i32(Self::as_i32(n, "add_scaled n")?);
        args.launch(
            self,
            "add_scaled_f32",
            Self::grid_1d(n)?,
            (256, 1, 1),
            0,
        )
    }

    /// In-place RoPE for `rows` tokens starting at absolute position `pos_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &self,
        x: &DeviceBuffer,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| GpuError::InvalidArgument("rope: size overflow".into()))?;
        Self::require_elems(x, elems, 4, "rope x")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .i32(Self::as_i32(rows, "rope rows")?)
            .i32(Self::as_i32(n_heads, "rope n_heads")?)
            .i32(Self::as_i32(head_dim, "rope head_dim")?)
            .i32(Self::as_i32(pos_offset, "rope pos_offset")?)
            .f32(theta);
        args.launch(
            self,
            "rope_f32",
            (Self::as_u32(rows, "rope grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    // ---- Backward / training kernel wrappers ---- //

    /// RMSNorm backward: writes `dx`, accumulates `dw`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_f32(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        dy: &DeviceBuffer,
        dx: &DeviceBuffer,
        dw: &DeviceBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("rmsnorm_bwd: rows*cols overflow".into()))?;
        Self::require_elems(x, elems, 4, "rmsnorm_bwd x")?;
        Self::require_elems(w, cols, 4, "rmsnorm_bwd w")?;
        Self::require_elems(dy, elems, 4, "rmsnorm_bwd dy")?;
        Self::require_elems(dx, elems, 4, "rmsnorm_bwd dx")?;
        Self::require_elems(dw, cols, 4, "rmsnorm_bwd dw")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .ptr(w)
            .ptr(dy)
            .ptr(dx)
            .ptr(dw)
            .i32(Self::as_i32(rows, "rmsnorm_bwd rows")?)
            .i32(Self::as_i32(cols, "rmsnorm_bwd cols")?)
            .f32(eps);
        args.launch(
            self,
            "rmsnorm_bwd_f32",
            (Self::as_u32(rows, "rmsnorm_bwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// RoPE backward (inverse rotation), out-of-place.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd_f32(
        &self,
        dy: &DeviceBuffer,
        dx: &DeviceBuffer,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| GpuError::InvalidArgument("rope_bwd: size overflow".into()))?;
        Self::require_elems(dy, elems, 4, "rope_bwd dy")?;
        Self::require_elems(dx, elems, 4, "rope_bwd dx")?;
        let mut args = KernelArgs::new();
        args.ptr(dy)
            .ptr(dx)
            .i32(Self::as_i32(rows, "rope_bwd rows")?)
            .i32(Self::as_i32(n_heads, "rope_bwd n_heads")?)
            .i32(Self::as_i32(head_dim, "rope_bwd head_dim")?)
            .i32(Self::as_i32(pos_offset, "rope_bwd pos_offset")?)
            .f32(theta);
        args.launch(
            self,
            "rope_bwd_f32",
            (Self::as_u32(rows, "rope_bwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// SwiGLU backward: writes `dgate` and `dup`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd_f32(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        dout: &DeviceBuffer,
        dgate: &DeviceBuffer,
        dup: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_elems(gate, n, 4, "swiglu_bwd gate")?;
        Self::require_elems(up, n, 4, "swiglu_bwd up")?;
        Self::require_elems(dout, n, 4, "swiglu_bwd dout")?;
        Self::require_elems(dgate, n, 4, "swiglu_bwd dgate")?;
        Self::require_elems(dup, n, 4, "swiglu_bwd dup")?;
        let mut args = KernelArgs::new();
        args.ptr(gate)
            .ptr(up)
            .ptr(dout)
            .ptr(dgate)
            .ptr(dup)
            .i32(Self::as_i32(n, "swiglu_bwd n")?);
        args.launch(
            self,
            "swiglu_bwd_f32",
            Self::grid_1d(n)?,
            (256, 1, 1),
            0,
        )
    }

    /// Causal GQA attention forward.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_fwd_f32(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if t == 0 || n_kv == 0 || !n_q.is_multiple_of(n_kv) {
            return Err(GpuError::InvalidArgument(
                "attention: invalid t / head counts".into(),
            ));
        }
        let q_dim = n_q
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_fwd: q_dim overflow".into()))?;
        let kv_dim = n_kv
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_fwd: kv_dim overflow".into()))?;
        let q_elems = t
            .checked_mul(q_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_fwd: q size overflow".into()))?;
        let kv_elems = t
            .checked_mul(kv_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_fwd: kv size overflow".into()))?;
        Self::require_elems(q, q_elems, 4, "attention_fwd q")?;
        Self::require_elems(k, kv_elems, 4, "attention_fwd k")?;
        Self::require_elems(v, kv_elems, 4, "attention_fwd v")?;
        Self::require_elems(out, q_elems, 4, "attention_fwd out")?;
        let shared = Self::byte_len(t, 4, "attention_fwd shared_mem")?;
        let shared = u32::try_from(shared)
            .map_err(|_| GpuError::InvalidArgument("attention_fwd: shared_mem overflow".into()))?;
        let mut args = KernelArgs::new();
        args.ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(out)
            .i32(Self::as_i32(t, "attention_fwd t")?)
            .i32(Self::as_i32(n_q, "attention_fwd n_q")?)
            .i32(Self::as_i32(n_kv, "attention_fwd n_kv")?)
            .i32(Self::as_i32(head_dim, "attention_fwd head_dim")?);
        args.launch(
            self,
            "attention_fwd_f32",
            (
                Self::as_u32(n_q, "attention_fwd grid x")?,
                Self::as_u32(t, "attention_fwd grid y")?,
                1,
            ),
            (256, 1, 1),
            shared,
        )
    }

    /// Causal GQA attention backward: writes `dq`, `dk`, `dv` (zeroes dk/dv
    /// first, then atomic-accumulates).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bwd_f32(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        out: &DeviceBuffer,
        dout: &DeviceBuffer,
        dq: &DeviceBuffer,
        dk: &DeviceBuffer,
        dv: &DeviceBuffer,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if t == 0 || n_kv == 0 || !n_q.is_multiple_of(n_kv) {
            return Err(GpuError::InvalidArgument(
                "attention_bwd: invalid t / head counts".into(),
            ));
        }
        let q_dim = n_q
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_bwd: q_dim overflow".into()))?;
        let kv_dim = n_kv
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_bwd: kv_dim overflow".into()))?;
        let q_elems = t
            .checked_mul(q_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_bwd: q size overflow".into()))?;
        let kv_elems = t
            .checked_mul(kv_dim)
            .ok_or_else(|| GpuError::InvalidArgument("attention_bwd: kv size overflow".into()))?;
        Self::require_elems(q, q_elems, 4, "attention_bwd q")?;
        Self::require_elems(k, kv_elems, 4, "attention_bwd k")?;
        Self::require_elems(v, kv_elems, 4, "attention_bwd v")?;
        Self::require_elems(out, q_elems, 4, "attention_bwd out")?;
        Self::require_elems(dout, q_elems, 4, "attention_bwd dout")?;
        Self::require_elems(dq, q_elems, 4, "attention_bwd dq")?;
        Self::require_elems(dk, kv_elems, 4, "attention_bwd dk")?;
        Self::require_elems(dv, kv_elems, 4, "attention_bwd dv")?;
        dk.zero()?;
        dv.zero()?;
        let shared = Self::byte_len(2, 1, "attention_bwd shared_mem")?;
        let shared = shared
            .checked_mul(t)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                GpuError::InvalidArgument("attention_bwd: shared_mem overflow".into())
            })?;
        let mut args = KernelArgs::new();
        args.ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(out)
            .ptr(dout)
            .ptr(dq)
            .ptr(dk)
            .ptr(dv)
            .i32(Self::as_i32(t, "attention_bwd t")?)
            .i32(Self::as_i32(n_q, "attention_bwd n_q")?)
            .i32(Self::as_i32(n_kv, "attention_bwd n_kv")?)
            .i32(Self::as_i32(head_dim, "attention_bwd head_dim")?);
        args.launch(
            self,
            "attention_bwd_f32",
            (
                Self::as_u32(n_q, "attention_bwd grid x")?,
                Self::as_u32(t, "attention_bwd grid y")?,
                1,
            ),
            (256, 1, 1),
            shared,
        )
    }

    /// Gather rows: `out[r, :] = table[ids[r], :]`.
    pub fn gather_rows_f32(
        &self,
        table: &DeviceBuffer,
        ids: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("gather_rows: rows*cols overflow".into()))?;
        Self::require_elems(ids, rows, 4, "gather ids")?;
        Self::require_elems(out, elems, 4, "gather out")?;
        Self::require_elems(table, cols, 4, "gather table")?;
        let mut args = KernelArgs::new();
        args.ptr(table)
            .ptr(ids)
            .ptr(out)
            .i32(Self::as_i32(rows, "gather rows")?)
            .i32(Self::as_i32(cols, "gather cols")?);
        let blocks = Self::as_u32(elems.div_ceil(256).max(1), "gather blocks")?.min(65535);
        args.launch(
            self,
            "gather_rows_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Scatter-add rows: `dst[ids[r], :] += src[r, :]` (atomicAdd).
    pub fn scatter_add_rows_f32(
        &self,
        dst: &DeviceBuffer,
        ids: &DeviceBuffer,
        src: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows.checked_mul(cols).ok_or_else(|| {
            GpuError::InvalidArgument("scatter_add_rows: rows*cols overflow".into())
        })?;
        Self::require_elems(ids, rows, 4, "scatter ids")?;
        Self::require_elems(src, elems, 4, "scatter src")?;
        let mut args = KernelArgs::new();
        args.ptr(dst)
            .ptr(ids)
            .ptr(src)
            .i32(Self::as_i32(rows, "scatter rows")?)
            .i32(Self::as_i32(cols, "scatter cols")?);
        let blocks = Self::as_u32(elems.div_ceil(256).max(1), "scatter blocks")?.min(65535);
        args.launch(
            self,
            "scatter_add_rows_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Scatter-add weighted rows: `dst[ids[r], :] += weights[r] * src[r, :]`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add_weighted_rows_f32(
        &self,
        dst: &DeviceBuffer,
        ids: &DeviceBuffer,
        weights: &DeviceBuffer,
        src: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows.checked_mul(cols).ok_or_else(|| {
            GpuError::InvalidArgument("scatter_add_weighted_rows: rows*cols overflow".into())
        })?;
        Self::require_elems(ids, rows, 4, "scatter_w ids")?;
        Self::require_elems(weights, rows, 4, "scatter_w weights")?;
        Self::require_elems(src, elems, 4, "scatter_w src")?;
        let mut args = KernelArgs::new();
        args.ptr(dst)
            .ptr(ids)
            .ptr(weights)
            .ptr(src)
            .i32(Self::as_i32(rows, "scatter_w rows")?)
            .i32(Self::as_i32(cols, "scatter_w cols")?);
        let blocks = Self::as_u32(elems.div_ceil(256).max(1), "scatter_w blocks")?.min(65535);
        args.launch(
            self,
            "scatter_add_weighted_rows_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// In place: `x[r, :] *= weights[r]`.
    pub fn scale_rows_f32(
        &self,
        x: &DeviceBuffer,
        weights: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("scale_rows: rows*cols overflow".into()))?;
        Self::require_elems(x, elems, 4, "scale_rows x")?;
        Self::require_elems(weights, rows, 4, "scale_rows weights")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .ptr(weights)
            .i32(Self::as_i32(rows, "scale_rows rows")?)
            .i32(Self::as_i32(cols, "scale_rows cols")?);
        let blocks = Self::as_u32(elems.div_ceil(256).max(1), "scale_rows blocks")?.min(65535);
        args.launch(
            self,
            "scale_rows_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Row-wise dot products: `out[r] = dot(a[r], b[r])`.
    #[allow(clippy::too_many_arguments)]
    pub fn row_dot_f32(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("row_dot: rows*cols overflow".into()))?;
        Self::require_elems(a, elems, 4, "row_dot a")?;
        Self::require_elems(b, elems, 4, "row_dot b")?;
        Self::require_elems(out, rows, 4, "row_dot out")?;
        let mut args = KernelArgs::new();
        args.ptr(a)
            .ptr(b)
            .ptr(out)
            .i32(Self::as_i32(rows, "row_dot rows")?)
            .i32(Self::as_i32(cols, "row_dot cols")?);
        args.launch(
            self,
            "row_dot_f32",
            (Self::as_u32(rows, "row_dot grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// `out[r, j] = x[r, j] + table[row, j]`.
    #[allow(clippy::too_many_arguments)]
    pub fn row_broadcast_add_f32(
        &self,
        x: &DeviceBuffer,
        table: &DeviceBuffer,
        out: &DeviceBuffer,
        row: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows.checked_mul(cols).ok_or_else(|| {
            GpuError::InvalidArgument("row_broadcast_add: rows*cols overflow".into())
        })?;
        let table_rows = row.checked_add(1).ok_or_else(|| {
            GpuError::InvalidArgument("row_broadcast_add: row overflow".into())
        })?;
        let table_elems = table_rows.checked_mul(cols).ok_or_else(|| {
            GpuError::InvalidArgument("row_broadcast_add: table size overflow".into())
        })?;
        Self::require_elems(x, elems, 4, "row_broadcast_add x")?;
        Self::require_elems(out, elems, 4, "row_broadcast_add out")?;
        Self::require_elems(table, table_elems, 4, "row_broadcast_add table")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .ptr(table)
            .ptr(out)
            .i32(Self::as_i32(row, "row_broadcast_add row")?)
            .i32(Self::as_i32(rows, "row_broadcast_add rows")?)
            .i32(Self::as_i32(cols, "row_broadcast_add cols")?);
        let blocks = Self::as_u32(elems.div_ceil(256).max(1), "row_broadcast_add blocks")?
            .min(65535);
        args.launch(
            self,
            "row_broadcast_add_f32",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// `dw[row, j] += sum_r dy[r, j]`.
    #[allow(clippy::too_many_arguments)]
    pub fn row_sum_add_f32(
        &self,
        dy: &DeviceBuffer,
        dw: &DeviceBuffer,
        row: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("row_sum_add: rows*cols overflow".into()))?;
        let table_rows = row
            .checked_add(1)
            .ok_or_else(|| GpuError::InvalidArgument("row_sum_add: row overflow".into()))?;
        let dw_elems = table_rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::InvalidArgument("row_sum_add: dw size overflow".into()))?;
        Self::require_elems(dy, elems, 4, "row_sum_add dy")?;
        Self::require_elems(dw, dw_elems, 4, "row_sum_add dw")?;
        let mut args = KernelArgs::new();
        args.ptr(dy)
            .ptr(dw)
            .i32(Self::as_i32(row, "row_sum_add row")?)
            .i32(Self::as_i32(rows, "row_sum_add rows")?)
            .i32(Self::as_i32(cols, "row_sum_add cols")?);
        args.launch(
            self,
            "row_sum_add_f32",
            Self::grid_1d(cols)?,
            (256, 1, 1),
            0,
        )
    }

    /// Cross-entropy forward: writes per-row loss into `losses[t]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_fwd_f32(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        losses: &DeviceBuffer,
        t: usize,
        v: usize,
    ) -> Result<(), GpuError> {
        let elems = t
            .checked_mul(v)
            .ok_or_else(|| GpuError::InvalidArgument("ce_fwd: t*v overflow".into()))?;
        Self::require_elems(logits, elems, 4, "ce_fwd logits")?;
        Self::require_elems(targets, t, 4, "ce_fwd targets")?;
        Self::require_elems(losses, t, 4, "ce_fwd losses")?;
        let mut args = KernelArgs::new();
        args.ptr(logits)
            .ptr(targets)
            .ptr(losses)
            .i32(Self::as_i32(t, "ce_fwd t")?)
            .i32(Self::as_i32(v, "ce_fwd v")?);
        args.launch(
            self,
            "cross_entropy_fwd_f32",
            (Self::as_u32(t, "ce_fwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Cross-entropy backward: `dlogits = grad_scale * (softmax - onehot) / t`.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_bwd_f32(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        dlogits: &DeviceBuffer,
        t: usize,
        v: usize,
        grad_scale: f32,
    ) -> Result<(), GpuError> {
        let elems = t
            .checked_mul(v)
            .ok_or_else(|| GpuError::InvalidArgument("ce_bwd: t*v overflow".into()))?;
        Self::require_elems(logits, elems, 4, "ce_bwd logits")?;
        Self::require_elems(targets, t, 4, "ce_bwd targets")?;
        Self::require_elems(dlogits, elems, 4, "ce_bwd dlogits")?;
        let mut args = KernelArgs::new();
        args.ptr(logits)
            .ptr(targets)
            .ptr(dlogits)
            .i32(Self::as_i32(t, "ce_bwd t")?)
            .i32(Self::as_i32(v, "ce_bwd v")?)
            .f32(grad_scale);
        args.launch(
            self,
            "cross_entropy_bwd_f32",
            (Self::as_u32(t, "ce_bwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Masked cross-entropy forward: writes `weights[row] * CE[row]` per row.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_masked_fwd_f32(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        weights: &DeviceBuffer,
        losses: &DeviceBuffer,
        t: usize,
        v: usize,
    ) -> Result<(), GpuError> {
        let elems = t
            .checked_mul(v)
            .ok_or_else(|| GpuError::InvalidArgument("ce_masked_fwd: t*v overflow".into()))?;
        Self::require_elems(logits, elems, 4, "ce_masked_fwd logits")?;
        Self::require_elems(targets, t, 4, "ce_masked_fwd targets")?;
        Self::require_elems(weights, t, 4, "ce_masked_fwd weights")?;
        Self::require_elems(losses, t, 4, "ce_masked_fwd losses")?;
        let mut args = KernelArgs::new();
        args.ptr(logits)
            .ptr(targets)
            .ptr(weights)
            .ptr(losses)
            .i32(Self::as_i32(t, "ce_masked_fwd t")?)
            .i32(Self::as_i32(v, "ce_masked_fwd v")?);
        args.launch(
            self,
            "cross_entropy_masked_fwd_f32",
            (Self::as_u32(t, "ce_masked_fwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Masked cross-entropy backward:
    /// `dlogits[row] = grad_scale * inv_denom * weights[row] * (softmax - onehot)`.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_masked_bwd_f32(
        &self,
        logits: &DeviceBuffer,
        targets: &DeviceBuffer,
        weights: &DeviceBuffer,
        dlogits: &DeviceBuffer,
        t: usize,
        v: usize,
        grad_scale: f32,
        inv_denom: f32,
    ) -> Result<(), GpuError> {
        let elems = t
            .checked_mul(v)
            .ok_or_else(|| GpuError::InvalidArgument("ce_masked_bwd: t*v overflow".into()))?;
        Self::require_elems(logits, elems, 4, "ce_masked_bwd logits")?;
        Self::require_elems(targets, t, 4, "ce_masked_bwd targets")?;
        Self::require_elems(weights, t, 4, "ce_masked_bwd weights")?;
        Self::require_elems(dlogits, elems, 4, "ce_masked_bwd dlogits")?;
        let mut args = KernelArgs::new();
        args.ptr(logits)
            .ptr(targets)
            .ptr(weights)
            .ptr(dlogits)
            .i32(Self::as_i32(t, "ce_masked_bwd t")?)
            .i32(Self::as_i32(v, "ce_masked_bwd v")?)
            .f32(grad_scale)
            .f32(inv_denom);
        args.launch(
            self,
            "cross_entropy_masked_bwd_f32",
            (Self::as_u32(t, "ce_masked_bwd grid")?, 1, 1),
            (256, 1, 1),
            0,
        )
    }

    /// Elementwise AdamW update.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_f32(
        &self,
        param: &DeviceBuffer,
        grad: &DeviceBuffer,
        m: &DeviceBuffer,
        v: &DeviceBuffer,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        grad_scale: f32,
    ) -> Result<(), GpuError> {
        Self::require_elems(param, n, 4, "adamw param")?;
        Self::require_elems(grad, n, 4, "adamw grad")?;
        Self::require_elems(m, n, 4, "adamw m")?;
        Self::require_elems(v, n, 4, "adamw v")?;
        let mut args = KernelArgs::new();
        args.ptr(param)
            .ptr(grad)
            .ptr(m)
            .ptr(v)
            .i32(Self::as_i32(n, "adamw n")?)
            .f32(lr)
            .f32(beta1)
            .f32(beta2)
            .f32(eps)
            .f32(weight_decay)
            .f32(bc1)
            .f32(bc2)
            .f32(grad_scale);
        args.launch(
            self,
            "adamw_step_f32",
            Self::grid_1d(n)?,
            (256, 1, 1),
            0,
        )
    }

    /// In-place `x *= scale`.
    pub fn scale_f32(&self, x: &DeviceBuffer, scale: f32, n: usize) -> Result<(), GpuError> {
        Self::require_elems(x, n, 4, "scale x")?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .f32(scale)
            .i32(Self::as_i32(n, "scale n")?);
        args.launch(self, "scale_f32", Self::grid_1d(n)?, (256, 1, 1), 0)
    }

    /// Sum of squares over all elements (two-stage reduction on device).
    pub fn sum_sq_f32(&self, x: &DeviceBuffer, n: usize) -> Result<f64, GpuError> {
        Self::require_elems(x, n, 4, "sum_sq x")?;
        let blocks = n.div_ceil(256).clamp(1, 1024);
        let partial_bytes = Self::byte_len(blocks, 4, "sum_sq partial")?;
        let partial = self.alloc_zeroed(partial_bytes)?;
        let mut args = KernelArgs::new();
        args.ptr(x)
            .ptr(&partial)
            .i32(Self::as_i32(n, "sum_sq n")?);
        args.launch(
            self,
            "sum_sq_partial_f32",
            (Self::as_u32(blocks, "sum_sq blocks")?, 1, 1),
            (256, 1, 1),
            0,
        )?;
        let mut host = vec![0.0f32; blocks];
        partial.copy_to_f32(&mut host)?;
        Ok(host.iter().map(|&v| v as f64).sum())
    }
}

/// Builder for kernel arguments. Each argument occupies an 8-byte slot holding
/// the raw value (device pointer, i32 or f32 bits); on little-endian hosts the
/// driver reads the low 4 bytes for 32-bit kernel parameters.
#[derive(Debug, Default, Clone)]
pub struct KernelArgs {
    slots: Vec<u64>,
}

impl KernelArgs {
    pub fn new() -> Self {
        KernelArgs { slots: Vec::new() }
    }

    pub fn ptr(&mut self, buf: &DeviceBuffer) -> &mut Self {
        self.slots.push(buf.device_ptr());
        self
    }

    pub fn raw_ptr(&mut self, ptr: u64) -> &mut Self {
        self.slots.push(ptr);
        self
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.slots.push(v as u32 as u64);
        self
    }

    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.slots.push(v.to_bits() as u64);
        self
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.slots.push(v);
        self
    }

    /// Launch the named kernel with the accumulated arguments.
    pub fn launch(
        &mut self,
        dev: &CudaDevice,
        kernel_name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
    ) -> Result<(), GpuError> {
        let kernel = dev.kernel(kernel_name)?;
        self.launch_kernel(dev, kernel, grid, block, shared_mem)
    }

    pub fn launch_kernel(
        &mut self,
        dev: &CudaDevice,
        kernel: Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
    ) -> Result<(), GpuError> {
        let mut ptrs: Vec<*mut c_void> = self
            .slots
            .iter_mut()
            .map(|slot| slot as *mut u64 as *mut c_void)
            .collect();
        unsafe { dev.launch_raw(kernel, grid, block, shared_mem, &mut ptrs) }
    }
}

/// A device allocation tied to the lifetime of its [`CudaDevice`].
pub struct DeviceBuffer {
    inner: Arc<CudaInner>,
    ptr: u64,
    bytes: usize,
}

impl DeviceBuffer {
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Zero the buffer (byte memset).
    pub fn zero(&self) -> Result<(), GpuError> {
        self.inner.set_current()?;
        self.inner.lib.check("cuMemsetD8_v2", unsafe {
            (self.inner.lib.cu_memset_d8)(self.ptr, 0, self.bytes)
        })
    }

    /// Device-to-device copy of the whole buffer (`src` and `self` must be
    /// the same size).
    pub fn copy_from_device(&self, src: &DeviceBuffer) -> Result<(), GpuError> {
        if src.bytes != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_from_device: dst is {} bytes, src is {}",
                self.bytes, src.bytes
            )));
        }
        if self.bytes == 0 {
            return Ok(());
        }
        self.inner.set_current()?;
        self.inner.lib.check("cuMemcpyDtoD_v2", unsafe {
            (self.inner.lib.cu_memcpy_dtod)(self.ptr, src.ptr, self.bytes)
        })
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), GpuError> {
        if src.len() != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_from_host: buffer is {} bytes, got {}",
                self.bytes,
                src.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.inner.set_current()?;
        self.inner.lib.check("cuMemcpyHtoD_v2", unsafe {
            (self.inner.lib.cu_memcpy_htod)(self.ptr, src.as_ptr() as *const c_void, src.len())
        })
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), GpuError> {
        if dst.len() != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_to_host: buffer is {} bytes, got {}",
                self.bytes,
                dst.len()
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.inner.set_current()?;
        self.inner.lib.check("cuMemcpyDtoH_v2", unsafe {
            (self.inner.lib.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len())
        })
    }

    pub fn copy_from_f32(&self, data: &[f32]) -> Result<(), GpuError> {
        let len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidArgument("copy_from_f32: size overflow".into()))?;
        if len != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_from_f32: buffer is {} bytes, got {} f32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, len) };
        self.copy_from_host(bytes)
    }

    pub fn copy_to_f32(&self, data: &mut [f32]) -> Result<(), GpuError> {
        let len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidArgument("copy_to_f32: size overflow".into()))?;
        if len != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_to_f32: buffer is {} bytes, got {} f32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, len) };
        self.copy_to_host(bytes)
    }

    pub fn copy_from_i32(&self, data: &[i32]) -> Result<(), GpuError> {
        let len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidArgument("copy_from_i32: size overflow".into()))?;
        if len != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_from_i32: buffer is {} bytes, got {} i32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, len) };
        self.copy_from_host(bytes)
    }

    pub fn copy_to_i32(&self, data: &mut [i32]) -> Result<(), GpuError> {
        let len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidArgument("copy_to_i32: size overflow".into()))?;
        if len != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_to_i32: buffer is {} bytes, got {} i32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, len) };
        self.copy_to_host(bytes)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.inner.lib.cu_ctx_set_current)(self.inner.context);
            let _ = (self.inner.lib.cu_mem_free)(self.ptr);
        }
    }
}
