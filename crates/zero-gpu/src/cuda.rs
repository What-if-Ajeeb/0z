//! Minimal safe wrapper around the CUDA Driver API, loaded dynamically from
//! `libcuda.so.1` (no build-time CUDA SDK / no third-party crates).
//!
//! When the `cuda` cargo feature is enabled, the PTX compiled from
//! `cuda/kernels.cu` is embedded and loaded into a module on the device's
//! primary context. Without that feature every device open returns
//! [`GpuError::FeatureDisabled`], so the workspace still builds on machines
//! without a CUDA toolkit.

#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::Arc;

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
type CuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> CUresult;
type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> CUresult;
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
    cu_memcpy_htod: CuMemcpyHtoD,
    cu_memcpy_dtoh: CuMemcpyDtoH,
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
        let cu_memcpy_htod = sym!("cuMemcpyHtoD_v2", CuMemcpyHtoD);
        let cu_memcpy_dtoh = sym!("cuMemcpyDtoH_v2", CuMemcpyDtoH);
        let cu_mem_get_info = sym!("cuMemGetInfo_v2", CuMemGetInfo);
        let cu_launch_kernel = sym!("cuLaunchKernel", CuLaunchKernel);
        let cu_get_error_string = sym!("cuGetErrorString", CuGetErrorString);

        // Optional: some very old drivers only export the unversioned name.
        let mut release_ptr =
            unsafe { dlsym(handle, "cuDevicePrimaryCtxRelease_v2\0".as_ptr() as *const c_char) };
        if release_ptr.is_null() {
            release_ptr = unsafe {
                dlsym(handle, "cuDevicePrimaryCtxRelease\0".as_ptr() as *const c_char)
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
            cu_memcpy_htod,
            cu_memcpy_dtoh,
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
            Err(GpuError::Cuda { function, code, message: self.error_message(code) })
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

/// A CUDA device with its primary context and the embedded 0z kernel module.
pub struct CudaDevice {
    lib: Arc<CudaLib>,
    device: CUdevice,
    context: CUcontext,
    module: CUmodule,
    info: DeviceInfo,
}

/// Number of CUDA devices visible to the driver. Returns 0 when the workspace
/// was built without `--features cuda` or no driver/device is present.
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
            lib.check("cuDeviceGet", (lib.cu_device_get)(&mut device, ordinal as c_int))?;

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
            })
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Free / total device memory in bytes, queried under the current context.
    pub fn memory_info(&self) -> Result<(usize, usize), GpuError> {
        self.lib.check("cuCtxSetCurrent", unsafe {
            (self.lib.cu_ctx_set_current)(self.context)
        })?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.lib.check("cuMemGetInfo_v2", unsafe {
            (self.lib.cu_mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.lib.check("cuCtxSynchronize", unsafe {
            (self.lib.cu_ctx_synchronize)()
        })
    }

    /// Allocate `bytes` of device memory. Zero-sized allocations are rejected.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuffer<'_>, GpuError> {
        if bytes == 0 {
            return Err(GpuError::InvalidArgument("cannot allocate 0 bytes".into()));
        }
        self.lib.check("cuCtxSetCurrent", unsafe {
            (self.lib.cu_ctx_set_current)(self.context)
        })?;
        let mut ptr: u64 = 0;
        let res = unsafe { (self.lib.cu_mem_alloc)(&mut ptr, bytes) };
        if res != CUDA_SUCCESS {
            return Err(GpuError::Cuda {
                function: "cuMemAlloc_v2",
                code: res,
                message: format!("{} (requested {} bytes)", self.lib.error_message(res), bytes),
            });
        }
        Ok(DeviceBuffer { dev: self, ptr, bytes })
    }

    /// Allocate device memory and upload an f32 slice.
    pub fn alloc_f32(&self, data: &[f32]) -> Result<DeviceBuffer<'_>, GpuError> {
        let buf = self.alloc(data.len() * 4)?;
        buf.copy_from_f32(data)?;
        Ok(buf)
    }

    /// Allocate device memory and upload raw bytes.
    pub fn alloc_bytes(&self, data: &[u8]) -> Result<DeviceBuffer<'_>, GpuError> {
        let buf = self.alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Look up a kernel function by its `extern "C"` symbol name.
    pub fn kernel(&self, name: &str) -> Result<Kernel, GpuError> {
        let c_name = CString::new(name)
            .map_err(|_| GpuError::InvalidArgument("kernel name contains NUL".into()))?;
        let mut func: CUfunction = std::ptr::null_mut();
        self.lib.check("cuModuleGetFunction", unsafe {
            (self.lib.cu_module_get_function)(&mut func, self.module, c_name.as_ptr())
        })?;
        Ok(Kernel { func })
    }

    /// Launch a kernel on the default stream (null stream).
    ///
    /// # Safety
    /// `params` must point to argument values matching the kernel signature
    /// (and to device pointers that stay alive until synchronisation).
    pub unsafe fn launch(
        &self,
        kernel: Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.lib.check("cuCtxSetCurrent", (self.lib.cu_ctx_set_current)(self.context))?;
        let res = (self.lib.cu_launch_kernel)(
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
        self.lib.check("cuLaunchKernel", res)
    }

    // ---- High-level kernel wrappers (own kernels in cuda/kernels.cu) ----

    fn require_bytes(buf: &DeviceBuffer<'_>, need: usize, what: &str) -> Result<(), GpuError> {
        if buf.bytes < need {
            Err(GpuError::InvalidArgument(format!(
                "{what}: buffer has {} bytes, need {need}",
                buf.bytes
            )))
        } else {
            Ok(())
        }
    }

    fn grid_1d(n: usize) -> (u32, u32, u32) {
        (((n + 255) / 256) as u32, 1, 1)
    }

    /// Cast f32 -> bf16 elementwise: `y[0..n] = bf16(x[0..n])`.
    pub fn cast_f32_to_bf16(
        &self,
        x: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_bytes(x, n * 4, "cast_f32_to_bf16 x")?;
        Self::require_bytes(y, n * 2, "cast_f32_to_bf16 y")?;
        let k = self.kernel("cast_f32_to_bf16")?;
        let mut xp = x.ptr;
        let mut yp = y.ptr;
        let mut ni = n as c_int;
        let mut params = [
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
        ];
        unsafe { self.launch(k, Self::grid_1d(n), (256, 1, 1), 0, &mut params) }
    }

    /// Cast bf16 -> f32 elementwise.
    pub fn cast_bf16_to_f32(
        &self,
        x: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_bytes(x, n * 2, "cast_bf16_to_f32 x")?;
        Self::require_bytes(y, n * 4, "cast_bf16_to_f32 y")?;
        let k = self.kernel("cast_bf16_to_f32")?;
        let mut xp = x.ptr;
        let mut yp = y.ptr;
        let mut ni = n as c_int;
        let mut params = [
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
        ];
        unsafe { self.launch(k, Self::grid_1d(n), (256, 1, 1), 0, &mut params) }
    }

    /// f32 GEMM: `C[M,N] = op(A) @ op(B)` (+ C when `accum`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        c: &DeviceBuffer<'_>,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> Result<(), GpuError> {
        Self::require_bytes(a, m * k * 4, "gemm_f32 A")?;
        Self::require_bytes(b, k * n * 4, "gemm_f32 B")?;
        Self::require_bytes(c, m * n * 4, "gemm_f32 C")?;
        let kernel = self.kernel("gemm_f32")?;
        let mut ap = a.ptr;
        let mut bp = b.ptr;
        let mut cp = c.ptr;
        let mut mi = m as c_int;
        let mut ni = n as c_int;
        let mut ki = k as c_int;
        let mut ta = trans_a as c_int;
        let mut tb = trans_b as c_int;
        let mut ac = accum as c_int;
        let mut params = [
            &mut ap as *mut u64 as *mut c_void,
            &mut bp as *mut u64 as *mut c_void,
            &mut cp as *mut u64 as *mut c_void,
            &mut mi as *mut c_int as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
            &mut ki as *mut c_int as *mut c_void,
            &mut ta as *mut c_int as *mut c_void,
            &mut tb as *mut c_int as *mut c_void,
            &mut ac as *mut c_int as *mut c_void,
        ];
        let grid = (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1);
        unsafe { self.launch(kernel, grid, (16, 16, 1), 0, &mut params) }
    }

    /// bf16 GEMM with fp32 accumulation: `C[M,N] = op(A) @ op(B)` (+ C when `accum`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        c: &DeviceBuffer<'_>,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> Result<(), GpuError> {
        Self::require_bytes(a, m * k * 2, "gemm_bf16 A")?;
        Self::require_bytes(b, k * n * 2, "gemm_bf16 B")?;
        Self::require_bytes(c, m * n * 2, "gemm_bf16 C")?;
        let kernel = self.kernel("gemm_bf16")?;
        let mut ap = a.ptr;
        let mut bp = b.ptr;
        let mut cp = c.ptr;
        let mut mi = m as c_int;
        let mut ni = n as c_int;
        let mut ki = k as c_int;
        let mut ta = trans_a as c_int;
        let mut tb = trans_b as c_int;
        let mut ac = accum as c_int;
        let mut params = [
            &mut ap as *mut u64 as *mut c_void,
            &mut bp as *mut u64 as *mut c_void,
            &mut cp as *mut u64 as *mut c_void,
            &mut mi as *mut c_int as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
            &mut ki as *mut c_int as *mut c_void,
            &mut ta as *mut c_int as *mut c_void,
            &mut tb as *mut c_int as *mut c_void,
            &mut ac as *mut c_int as *mut c_void,
        ];
        let grid = (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1);
        unsafe { self.launch(kernel, grid, (16, 16, 1), 0, &mut params) }
    }

    /// RMSNorm over rows: `y[r,i] = x[r,i] / rms(x[r]) * w[i]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        Self::require_bytes(x, rows * cols * 4, "rmsnorm x")?;
        Self::require_bytes(w, cols * 4, "rmsnorm w")?;
        Self::require_bytes(y, rows * cols * 4, "rmsnorm y")?;
        let kernel = self.kernel("rmsnorm_f32")?;
        let mut xp = x.ptr;
        let mut wp = w.ptr;
        let mut yp = y.ptr;
        let mut ri = rows as c_int;
        let mut ci = cols as c_int;
        let mut ei = eps;
        let mut params = [
            &mut xp as *mut u64 as *mut c_void,
            &mut wp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut ri as *mut c_int as *mut c_void,
            &mut ci as *mut c_int as *mut c_void,
            &mut ei as *mut f32 as *mut c_void,
        ];
        // rmsnorm kernel uses a fixed 256-float reduction buffer.
        unsafe { self.launch(kernel, (rows as u32, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// SwiGLU elementwise: `out = silu(gate) * up`.
    pub fn swiglu_f32(
        &self,
        gate: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        out: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_bytes(gate, n * 4, "swiglu gate")?;
        Self::require_bytes(up, n * 4, "swiglu up")?;
        Self::require_bytes(out, n * 4, "swiglu out")?;
        let kernel = self.kernel("swiglu_f32")?;
        let mut gp = gate.ptr;
        let mut up_p = up.ptr;
        let mut op = out.ptr;
        let mut ni = n as c_int;
        let mut params = [
            &mut gp as *mut u64 as *mut c_void,
            &mut up_p as *mut u64 as *mut c_void,
            &mut op as *mut u64 as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
        ];
        unsafe { self.launch(kernel, Self::grid_1d(n), (256, 1, 1), 0, &mut params) }
    }

    /// In-place `dst += scale * src`.
    pub fn add_scaled_f32(
        &self,
        dst: &DeviceBuffer<'_>,
        src: &DeviceBuffer<'_>,
        scale: f32,
        n: usize,
    ) -> Result<(), GpuError> {
        Self::require_bytes(dst, n * 4, "add_scaled dst")?;
        Self::require_bytes(src, n * 4, "add_scaled src")?;
        let kernel = self.kernel("add_scaled_f32")?;
        let mut dp = dst.ptr;
        let mut sp = src.ptr;
        let mut si = scale;
        let mut ni = n as c_int;
        let mut params = [
            &mut dp as *mut u64 as *mut c_void,
            &mut sp as *mut u64 as *mut c_void,
            &mut si as *mut f32 as *mut c_void,
            &mut ni as *mut c_int as *mut c_void,
        ];
        unsafe { self.launch(kernel, Self::grid_1d(n), (256, 1, 1), 0, &mut params) }
    }

    /// In-place RoPE for `rows` tokens starting at absolute position `pos_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &self,
        x: &DeviceBuffer<'_>,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<(), GpuError> {
        Self::require_bytes(x, rows * n_heads * head_dim * 4, "rope x")?;
        let kernel = self.kernel("rope_f32")?;
        let mut xp = x.ptr;
        let mut ri = rows as c_int;
        let mut hi = n_heads as c_int;
        let mut di = head_dim as c_int;
        let mut pi = pos_offset as c_int;
        let mut ti = theta;
        let mut params = [
            &mut xp as *mut u64 as *mut c_void,
            &mut ri as *mut c_int as *mut c_void,
            &mut hi as *mut c_int as *mut c_void,
            &mut di as *mut c_int as *mut c_void,
            &mut pi as *mut c_int as *mut c_void,
            &mut ti as *mut f32 as *mut c_void,
        ];
        unsafe { self.launch(kernel, (rows as u32, 1, 1), (256, 1, 1), 0, &mut params) }
    }
}

impl Drop for CudaDevice {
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

/// A handle to a kernel in the loaded CUDA module.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    func: CUfunction,
}

/// A device allocation tied to the lifetime of its [`CudaDevice`].
pub struct DeviceBuffer<'a> {
    dev: &'a CudaDevice,
    ptr: u64,
    bytes: usize,
}

impl<'a> DeviceBuffer<'a> {
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    pub fn device_ptr(&self) -> u64 {
        self.ptr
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
        self.dev.lib.check("cuCtxSetCurrent", unsafe {
            (self.dev.lib.cu_ctx_set_current)(self.dev.context)
        })?;
        self.dev.lib.check("cuMemcpyHtoD_v2", unsafe {
            (self.dev.lib.cu_memcpy_htod)(self.ptr, src.as_ptr() as *const c_void, src.len())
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
        self.dev.lib.check("cuCtxSetCurrent", unsafe {
            (self.dev.lib.cu_ctx_set_current)(self.dev.context)
        })?;
        self.dev.lib.check("cuMemcpyDtoH_v2", unsafe {
            (self.dev.lib.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len())
        })
    }

    pub fn copy_from_f32(&self, data: &[f32]) -> Result<(), GpuError> {
        if data.len() * 4 != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_from_f32: buffer is {} bytes, got {} f32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.copy_from_host(bytes)
    }

    pub fn copy_to_f32(&self, data: &mut [f32]) -> Result<(), GpuError> {
        if data.len() * 4 != self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_to_f32: buffer is {} bytes, got {} f32 values",
                self.bytes,
                data.len()
            )));
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, data.len() * 4)
        };
        self.copy_to_host(bytes)
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.dev.lib.cu_ctx_set_current)(self.dev.context);
            let _ = (self.dev.lib.cu_mem_free)(self.ptr);
        }
    }
}
