//! Lightweight, zero-overhead dynamic FFI wrapper for the ONNX Runtime C API (v17+).
//!
//! Uses `libloading` (already in the dependency tree) so `lma` builds cleanly offline
//! on macOS, Linux, and Windows while loading any compatible `libonnxruntime` at runtime
//! (including VS Code's `chatDictationRuntime`, Homebrew, system paths, or `ORT_DYLIB_PATH`).
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::{Path, PathBuf},
    ptr,
    sync::{Arc, OnceLock},
};

use libloading::Library;

const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_LEVEL_WARNING: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_DEVICE_ALLOCATOR: c_int = 0;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;

pub(crate) const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
pub(crate) const ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: c_int = 7;

// Stable, append-only vtable slot indices in `struct OrtApi` (ORT API v17+).
const SLOT_GET_ERROR_MESSAGE: usize = 2;
const SLOT_CREATE_ENV: usize = 3;
const SLOT_CREATE_SESSION: usize = 7;
const SLOT_RUN: usize = 9;
const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
const SLOT_SET_GRAPH_OPT: usize = 23;
const SLOT_SET_INTRA_OP_THREADS: usize = 24;
const SLOT_SET_INTER_OP_THREADS: usize = 25;
const SLOT_SESSION_GET_INPUT_COUNT: usize = 30;
const SLOT_SESSION_GET_OUTPUT_COUNT: usize = 31;
const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
const SLOT_GET_DIMENSIONS_COUNT: usize = 61;
const SLOT_GET_DIMENSIONS: usize = 62;
const SLOT_GET_TENSOR_SHAPE_ELEMENT_COUNT: usize = 64;
const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
const SLOT_ALLOCATOR_FREE: usize = 76;
const SLOT_GET_ALLOCATOR_DEFAULT: usize = 78;
const SLOT_RELEASE_ENV: usize = 92;
const SLOT_RELEASE_STATUS: usize = 93;
const SLOT_RELEASE_MEMORY_INFO: usize = 94;
const SLOT_RELEASE_SESSION: usize = 95;
const SLOT_RELEASE_VALUE: usize = 96;
const SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;
const SLOT_ADD_SESSION_CONFIG_ENTRY: usize = 130;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

#[cfg(windows)]
type OrtChar = u16;
#[cfg(not(windows))]
type OrtChar = c_char;

type FnGetErrorMessage = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnCreateEnv = unsafe extern "C" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
type FnCreateSession = unsafe extern "C" fn(
    *const c_void,
    *const OrtChar,
    *const c_void,
    *mut *mut c_void,
) -> *mut c_void;
type FnRun = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const *const c_char,
    *const *const c_void,
    usize,
    *const *const c_char,
    usize,
    *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionOptions = unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void;
type FnSetGraphOpt = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FnSetThreads = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FnSessionGetCount = unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void;
type FnSessionGetName =
    unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void;
type FnCreateTensorWithData = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorMutableData = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetTensorTypeAndShape = unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> *mut c_void;
type FnGetDimensionsCount = unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void;
type FnGetDimensions = unsafe extern "C" fn(*const c_void, *mut i64, usize) -> *mut c_void;
type FnGetElementCount = unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void;
type FnCreateCpuMemInfo = unsafe extern "C" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
type FnGetAllocatorDefault = unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void;
type FnAllocatorFree = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type FnRelease = unsafe extern "C" fn(*mut c_void);
type FnAddConfigEntry =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void;
type FnAppendCoreMl = unsafe extern "C" fn(*mut c_void, u32) -> *mut c_void;
type FnAppendCuda = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FnAppendDml = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;

pub(crate) struct OrtRuntime {
    _lib: Library,
    vtable: *const *const c_void,
    env: *mut c_void,
    mem_info: *mut c_void,
    append_coreml: Option<FnAppendCoreMl>,
    append_cuda: Option<FnAppendCuda>,
    append_dml: Option<FnAppendDml>,
    #[allow(dead_code)]
    pub(crate) library_path: PathBuf,
    #[allow(dead_code)]
    pub(crate) version: String,
}

// SAFETY: OrtEnv and CPU OrtMemoryInfo are thread-safe immutable handles in ONNX Runtime.
unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.mem_info.is_null() {
                let release: FnRelease = std::mem::transmute(*self.vtable.add(SLOT_RELEASE_MEMORY_INFO));
                release(self.mem_info);
            }
            if !self.env.is_null() {
                let release: FnRelease = std::mem::transmute(*self.vtable.add(SLOT_RELEASE_ENV));
                release(self.env);
            }
        }
    }
}

static SHARED_RUNTIME: OnceLock<Result<Arc<OrtRuntime>, String>> = OnceLock::new();

pub(crate) fn shared_runtime() -> Result<Arc<OrtRuntime>, String> {
    SHARED_RUNTIME
        .get_or_init(|| OrtRuntime::load().map(Arc::new))
        .clone()
}

pub(crate) fn discover_library_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for env_key in ["ORT_DYLIB_PATH", "LMA_ONNXRUNTIME"] {
        if let Some(val) = std::env::var_os(env_key)
            && !val.is_empty()
        {
            candidates.push(PathBuf::from(val));
        }
    }
    let lib_name = if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    };
    if let Ok(root) = crate::models::storage::root() {
        candidates.push(root.join("runtime").join(lib_name));
    }
    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/opt/homebrew/lib/libonnxruntime.dylib"));
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.dylib"));
        if let Ok(home) = crate::models::storage::home_dir() {
            for app in ["Code", "Code - Insiders"] {
                let base = home
                    .join("Library/Application Support")
                    .join(app)
                    .join("chatDictationRuntime");
                collect_vscode_runtime_libs(&base, lib_name, &mut candidates);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/lib/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/lib64/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu/libonnxruntime.so"));
        if let Ok(home) = crate::models::storage::home_dir() {
            candidates.push(home.join(".local/lib/libonnxruntime.so"));
            for app in ["Code", "Code - Insiders"] {
                let base = home.join(".config").join(app).join("chatDictationRuntime");
                collect_vscode_runtime_libs(&base, lib_name, &mut candidates);
            }
        }
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            for app in ["Code", "Code - Insiders"] {
                let base = PathBuf::from(&appdata)
                    .join(app)
                    .join("chatDictationRuntime");
                collect_vscode_runtime_libs(&base, lib_name, &mut candidates);
            }
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            for app in ["Microsoft VS Code", "Microsoft VS Code Insiders"] {
                candidates.push(PathBuf::from(&local).join("Programs").join(app).join(lib_name));
            }
        }
    }
    candidates.push(PathBuf::from(lib_name));
    candidates
}

fn collect_vscode_runtime_libs(base: &Path, lib_name: &str, out: &mut Vec<PathBuf>) {
    let Ok(versions) = std::fs::read_dir(base) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = versions
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    // Prefer newest runtime version first.
    dirs.sort();
    dirs.reverse();
    for ver in dirs {
        let core = ver.join("foundry-local-core");
        if let Ok(platforms) = std::fs::read_dir(&core) {
            for plat in platforms.flatten() {
                let candidate = plat.path().join(lib_name);
                if candidate.is_file() {
                    out.push(candidate);
                }
            }
        }
    }
}

impl OrtRuntime {
    fn load() -> Result<Self, String> {
        let candidates = discover_library_candidates();
        let mut last_err = String::new();
        for path in candidates {
            if path.components().count() > 1 && !path.is_file() {
                continue;
            }
            // SAFETY: loading a user/system/VS Code ONNX Runtime shared library.
            let lib = match unsafe { Library::new(&path) } {
                Ok(lib) => lib,
                Err(err) => {
                    last_err = format!("{}: {err}", path.display());
                    continue;
                }
            };
            unsafe {
                let get_base: libloading::Symbol<unsafe extern "C" fn() -> *const OrtApiBase> =
                    match lib.get(b"OrtGetApiBase\0") {
                        Ok(sym) => sym,
                        Err(err) => {
                            last_err = format!("{}: missing OrtGetApiBase ({err})", path.display());
                            continue;
                        }
                    };
                let base = get_base();
                if base.is_null() {
                    last_err = format!("{}: OrtGetApiBase returned null", path.display());
                    continue;
                }
                let version = CStr::from_ptr(((*base).get_version_string)())
                    .to_string_lossy()
                    .into_owned();
                let vtable = ((*base).get_api)(ORT_API_VERSION);
                if vtable.is_null() {
                    last_err = format!(
                        "{}: ONNX Runtime {version} does not support C API v{ORT_API_VERSION}",
                        path.display()
                    );
                    continue;
                }
                let append_coreml = lib
                    .get::<FnAppendCoreMl>(b"OrtSessionOptionsAppendExecutionProvider_CoreML\0")
                    .ok()
                    .map(|sym| *sym);
                let append_cuda = lib
                    .get::<FnAppendCuda>(b"OrtSessionOptionsAppendExecutionProvider_CUDA\0")
                    .ok()
                    .map(|sym| *sym);
                let append_dml = lib
                    .get::<FnAppendDml>(b"OrtSessionOptionsAppendExecutionProvider_DML\0")
                    .ok()
                    .map(|sym| *sym);

                let create_env: FnCreateEnv = std::mem::transmute(*vtable.add(SLOT_CREATE_ENV));
                let mut env = ptr::null_mut();
                let tag = CString::new("lma").unwrap();
                let st = create_env(ORT_LOGGING_LEVEL_WARNING, tag.as_ptr(), &mut env);
                if !st.is_null() {
                    let msg = status_message(vtable, st);
                    last_err = format!("{}: OrtCreateEnv failed: {msg}", path.display());
                    continue;
                }

                let create_mem: FnCreateCpuMemInfo =
                    std::mem::transmute(*vtable.add(SLOT_CREATE_CPU_MEMORY_INFO));
                let mut mem_info = ptr::null_mut();
                let st = create_mem(ORT_DEVICE_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut mem_info);
                if !st.is_null() {
                    let msg = status_message(vtable, st);
                    let rel_env: FnRelease = std::mem::transmute(*vtable.add(SLOT_RELEASE_ENV));
                    rel_env(env);
                    last_err = format!("{}: OrtCreateCpuMemoryInfo failed: {msg}", path.display());
                    continue;
                }

                crate::tui::logs::emit(
                    "onnx_runtime_init",
                    &format!(
                        "loaded {} | ort_version={} | c_api=v{} | has_coreml={} | has_cuda={} | has_dml={}",
                        path.display(),
                        version,
                        ORT_API_VERSION,
                        append_coreml.is_some(),
                        append_cuda.is_some(),
                        append_dml.is_some(),
                    ),
                );
                return Ok(Self {
                    _lib: lib,
                    vtable,
                    env,
                    mem_info,
                    append_coreml,
                    append_cuda,
                    append_dml,
                    library_path: path,
                    version,
                });
            }
        }
        Err(format!(
            "ONNX Runtime library not found (set ORT_DYLIB_PATH or install onnxruntime; last error: {last_err})"
        ))
    }

    pub(crate) fn check(&self, status: *mut c_void) -> Result<(), String> {
        if status.is_null() {
            Ok(())
        } else {
            Err(unsafe { status_message(self.vtable, status) })
        }
    }

    pub(crate) fn create_session(
        self: &Arc<Self>,
        model_path: &Path,
        threads: usize,
        use_coreml: bool,
        disable_spinning: bool,
    ) -> Result<OrtSession, String> {
        unsafe {
            let create_opts: FnCreateSessionOptions =
                std::mem::transmute(*self.vtable.add(SLOT_CREATE_SESSION_OPTIONS));
            let rel_opts: FnRelease =
                std::mem::transmute(*self.vtable.add(SLOT_RELEASE_SESSION_OPTIONS));
            let mut opts = ptr::null_mut();
            self.check(create_opts(&mut opts))?;

            let result = (|| -> Result<*mut c_void, String> {
                let set_opt: FnSetGraphOpt =
                    std::mem::transmute(*self.vtable.add(SLOT_SET_GRAPH_OPT));
                self.check(set_opt(opts, ORT_ENABLE_ALL))?;

                let set_intra: FnSetThreads =
                    std::mem::transmute(*self.vtable.add(SLOT_SET_INTRA_OP_THREADS));
                let set_inter: FnSetThreads =
                    std::mem::transmute(*self.vtable.add(SLOT_SET_INTER_OP_THREADS));
                self.check(set_intra(opts, threads.clamp(1, 64) as c_int))?;
                self.check(set_inter(opts, 1))?;

                if disable_spinning {
                    let add_cfg: FnAddConfigEntry =
                        std::mem::transmute(*self.vtable.add(SLOT_ADD_SESSION_CONFIG_ENTRY));
                    let k = CString::new("session.intra_op.allow_spinning").unwrap();
                    let v = CString::new("0").unwrap();
                    let _ = self.check(add_cfg(opts, k.as_ptr(), v.as_ptr()));
                }

                let mut active_ep = "CPU";
                if use_coreml {
                    let rel_st: FnRelease =
                        std::mem::transmute(*self.vtable.add(SLOT_RELEASE_STATUS));
                    if let Some(append_coreml) = self.append_coreml {
                        // Best-effort CoreML EP (flag 0 = default ANE+GPU+CPU); ignore failure so
                        // INT4/MatMulNBits models fall back smoothly to optimized CPU kernels.
                        let st = append_coreml(opts, 0);
                        if st.is_null() {
                            active_ep = "CoreML+CPU";
                        } else {
                            rel_st(st);
                        }
                    } else if let Some(append_cuda) = self.append_cuda {
                        let st = append_cuda(opts, 0);
                        if st.is_null() {
                            active_ep = "CUDA+CPU";
                        } else {
                            rel_st(st);
                        }
                    } else if let Some(append_dml) = self.append_dml {
                        let st = append_dml(opts, 0);
                        if st.is_null() {
                            active_ep = "DirectML+CPU";
                        } else {
                            rel_st(st);
                        }
                    }
                }

                let create_sess: FnCreateSession =
                    std::mem::transmute(*self.vtable.add(SLOT_CREATE_SESSION));
                let mut session = ptr::null_mut();
                let encoded = encode_ort_path(model_path)?;
                let t0 = std::time::Instant::now();
                self.check(create_sess(self.env, encoded.as_ptr(), opts, &mut session))
                    .map_err(|e| format!("failed to load ONNX model {}: {e}", model_path.display()))?;
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                crate::tui::logs::emit(
                    "onnx_session_load",
                    &format!(
                        "file={} | ep={} | intra_threads={} | inter_threads=1 | spin={} | graph_opt=ALL | load={:.1} ms",
                        model_path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| model_path.display().to_string()),
                        active_ep,
                        threads.clamp(1, 64),
                        if disable_spinning { "off" } else { "on" },
                        load_ms,
                    ),
                );
                Ok(session)
            })();

            rel_opts(opts);
            let session = result?;
            Ok(OrtSession {
                runtime: Arc::clone(self),
                raw: session,
            })
        }
    }

    pub(crate) fn tensor_f32(
        self: &Arc<Self>,
        data: Vec<f32>,
        shape: &[i64],
    ) -> Result<OrtValue, String> {
        let mut backing = TensorBacking::F32(data);
        let (ptr, bytes) = backing.ptr_and_len();
        self.create_tensor_from_backing(backing, ptr, bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    }

    pub(crate) fn tensor_i64(
        self: &Arc<Self>,
        data: Vec<i64>,
        shape: &[i64],
    ) -> Result<OrtValue, String> {
        let mut backing = TensorBacking::I64(data);
        let (ptr, bytes) = backing.ptr_and_len();
        self.create_tensor_from_backing(backing, ptr, bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
    }

    fn create_tensor_from_backing(
        self: &Arc<Self>,
        backing: TensorBacking,
        ptr: *mut c_void,
        bytes: usize,
        shape: &[i64],
        elem_type: c_int,
    ) -> Result<OrtValue, String> {
        unsafe {
            let create: FnCreateTensorWithData =
                std::mem::transmute(*self.vtable.add(SLOT_CREATE_TENSOR_WITH_DATA));
            let mut val = ptr::null_mut();
            self.check(create(
                self.mem_info,
                ptr,
                bytes,
                shape.as_ptr(),
                shape.len(),
                elem_type,
                &mut val,
            ))?;
            Ok(OrtValue {
                runtime: Arc::clone(self),
                raw: val,
                _backing: Some(backing),
            })
        }
    }
}

unsafe fn status_message(vtable: *const *const c_void, status: *mut c_void) -> String {
    let get_msg: FnGetErrorMessage = unsafe { std::mem::transmute(*vtable.add(SLOT_GET_ERROR_MESSAGE)) };
    let rel: FnRelease = unsafe { std::mem::transmute(*vtable.add(SLOT_RELEASE_STATUS)) };
    let ptr = unsafe { get_msg(status) };
    let msg = if ptr.is_null() {
        "unknown ONNX Runtime error".to_string()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    };
    unsafe { rel(status) };
    msg
}

#[cfg(not(windows))]
fn encode_ort_path(path: &Path) -> Result<Vec<c_char>, String> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    let cstr = CString::new(bytes)
        .map_err(|_| format!("ONNX path contains NUL byte: {}", path.display()))?;
    Ok(cstr.into_bytes_with_nul().into_iter().map(|b| b as c_char).collect())
}

#[cfg(windows)]
fn encode_ort_path(path: &Path) -> Result<Vec<u16>, String> {
    use std::os::windows::ffi::OsStrExt;
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(format!("ONNX path contains NUL: {}", path.display()));
    }
    wide.push(0);
    Ok(wide)
}

enum TensorBacking {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

impl TensorBacking {
    fn ptr_and_len(&mut self) -> (*mut c_void, usize) {
        match self {
            Self::F32(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<f32>()),
            Self::I64(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<i64>()),
        }
    }
}

pub(crate) struct OrtValue {
    runtime: Arc<OrtRuntime>,
    raw: *mut c_void,
    _backing: Option<TensorBacking>,
}

// SAFETY: OrtValue owns its underlying memory (either ORT-allocated or owned Vec).
unsafe impl Send for OrtValue {}

impl Drop for OrtValue {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let release: FnRelease =
                    std::mem::transmute(*self.runtime.vtable.add(SLOT_RELEASE_VALUE));
                release(self.raw);
            }
        }
    }
}

impl OrtValue {
    pub(crate) fn shape(&self) -> Result<Vec<i64>, String> {
        unsafe {
            let get_info: FnGetTensorTypeAndShape =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_TENSOR_TYPE_AND_SHAPE));
            let get_ndims: FnGetDimensionsCount =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_DIMENSIONS_COUNT));
            let get_dims: FnGetDimensions =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_DIMENSIONS));
            let rel_info: FnRelease = std::mem::transmute(
                *self.runtime.vtable.add(SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO),
            );
            let mut info = ptr::null_mut();
            self.runtime.check(get_info(self.raw, &mut info))?;
            let res = (|| {
                let mut ndims = 0usize;
                self.runtime.check(get_ndims(info, &mut ndims))?;
                let mut dims = vec![0i64; ndims];
                self.runtime.check(get_dims(info, dims.as_mut_ptr(), ndims))?;
                Ok(dims)
            })();
            rel_info(info);
            res
        }
    }

    pub(crate) fn element_count(&self) -> Result<usize, String> {
        unsafe {
            let get_info: FnGetTensorTypeAndShape =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_TENSOR_TYPE_AND_SHAPE));
            let get_count: FnGetElementCount =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_TENSOR_SHAPE_ELEMENT_COUNT));
            let rel_info: FnRelease = std::mem::transmute(
                *self.runtime.vtable.add(SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO),
            );
            let mut info = ptr::null_mut();
            self.runtime.check(get_info(self.raw, &mut info))?;
            let mut count = 0usize;
            let res = self.runtime.check(get_count(info, &mut count));
            rel_info(info);
            res?;
            Ok(count)
        }
    }

    pub(crate) fn as_f32_slice(&self) -> Result<&[f32], String> {
        let len = self.element_count()?;
        unsafe {
            let get_data: FnGetTensorMutableData =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_TENSOR_MUTABLE_DATA));
            let mut ptr = ptr::null_mut();
            self.runtime.check(get_data(self.raw, &mut ptr))?;
            if len == 0 {
                return Ok(&[]);
            }
            if ptr.is_null() {
                return Err("ONNX tensor returned null data pointer".into());
            }
            Ok(std::slice::from_raw_parts(ptr.cast::<f32>(), len))
        }
    }

    pub(crate) fn as_i64_slice(&self) -> Result<&[i64], String> {
        let len = self.element_count()?;
        unsafe {
            let get_data: FnGetTensorMutableData =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_TENSOR_MUTABLE_DATA));
            let mut ptr = ptr::null_mut();
            self.runtime.check(get_data(self.raw, &mut ptr))?;
            if len == 0 {
                return Ok(&[]);
            }
            if ptr.is_null() {
                return Err("ONNX tensor returned null data pointer".into());
            }
            Ok(std::slice::from_raw_parts(ptr.cast::<i64>(), len))
        }
    }
}

pub(crate) struct OrtSession {
    runtime: Arc<OrtRuntime>,
    raw: *mut c_void,
}

// SAFETY: OrtSession::Run is thread-safe in ONNX Runtime when callers serialize mutable use.
unsafe impl Send for OrtSession {}
unsafe impl Sync for OrtSession {}

impl Drop for OrtSession {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let release: FnRelease =
                    std::mem::transmute(*self.runtime.vtable.add(SLOT_RELEASE_SESSION));
                release(self.raw);
            }
        }
    }
}

impl OrtSession {
    pub(crate) fn runtime(&self) -> &Arc<OrtRuntime> {
        &self.runtime
    }

    pub(crate) fn input_names(&self) -> Result<Vec<String>, String> {
        self.io_names(SLOT_SESSION_GET_INPUT_COUNT, SLOT_SESSION_GET_INPUT_NAME)
    }

    pub(crate) fn output_names(&self) -> Result<Vec<String>, String> {
        self.io_names(SLOT_SESSION_GET_OUTPUT_COUNT, SLOT_SESSION_GET_OUTPUT_NAME)
    }

    fn io_names(&self, count_slot: usize, name_slot: usize) -> Result<Vec<String>, String> {
        unsafe {
            let get_count: FnSessionGetCount =
                std::mem::transmute(*self.runtime.vtable.add(count_slot));
            let get_name: FnSessionGetName =
                std::mem::transmute(*self.runtime.vtable.add(name_slot));
            let get_alloc: FnGetAllocatorDefault =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_GET_ALLOCATOR_DEFAULT));
            let alloc_free: FnAllocatorFree =
                std::mem::transmute(*self.runtime.vtable.add(SLOT_ALLOCATOR_FREE));

            let mut count = 0usize;
            self.runtime.check(get_count(self.raw, &mut count))?;
            let mut alloc = ptr::null_mut();
            self.runtime.check(get_alloc(&mut alloc))?;

            let mut names = Vec::with_capacity(count);
            for i in 0..count {
                let mut name_ptr = ptr::null_mut();
                self.runtime.check(get_name(self.raw, i, alloc, &mut name_ptr))?;
                let name = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
                let _ = alloc_free(alloc, name_ptr.cast());
                names.push(name);
            }
            Ok(names)
        }
    }

    pub(crate) fn run(
        &self,
        inputs: &[(&CStr, &OrtValue)],
        output_names: &[&CStr],
    ) -> Result<Vec<OrtValue>, String> {
        let in_name_ptrs: Vec<*const c_char> = inputs.iter().map(|(n, _)| n.as_ptr()).collect();
        let in_val_ptrs: Vec<*const c_void> = inputs.iter().map(|(_, v)| v.raw as *const c_void).collect();
        let out_name_ptrs: Vec<*const c_char> = output_names.iter().map(|n| n.as_ptr()).collect();
        let mut out_val_ptrs: Vec<*mut c_void> = vec![ptr::null_mut(); output_names.len()];

        unsafe {
            let run_fn: FnRun = std::mem::transmute(*self.runtime.vtable.add(SLOT_RUN));
            let st = run_fn(
                self.raw,
                ptr::null(),
                in_name_ptrs.as_ptr(),
                in_val_ptrs.as_ptr(),
                inputs.len(),
                out_name_ptrs.as_ptr(),
                output_names.len(),
                out_val_ptrs.as_mut_ptr(),
            );
            if !st.is_null() {
                let rel: FnRelease =
                    std::mem::transmute(*self.runtime.vtable.add(SLOT_RELEASE_VALUE));
                for ptr in out_val_ptrs {
                    if !ptr.is_null() {
                        rel(ptr);
                    }
                }
                return Err(status_message(self.runtime.vtable, st));
            }
        }

        Ok(out_val_ptrs
            .into_iter()
            .map(|raw| OrtValue {
                runtime: Arc::clone(&self.runtime),
                raw,
                _backing: None,
            })
            .collect())
    }
}
