//! The MLX thread.
//!
//! MLX 0.32 binds streams to the thread that created them, and a graph exported to `.mlxfn`
//! refers to the streams it was traced on by index. Exports made by `mx.export_function` in
//! a Python process use the default streams of its first thread — GPU `0`, CPU `1` — so an
//! imported graph only runs on a thread owning streams with those indices (any other thread
//! fails with "There is no Stream(gpu, 0) in current thread").
//!
//! This module runs one process-wide thread that claims the default streams in that order
//! when it starts. [`run`] executes work on it; [`Confined`] keeps values (arrays, functions,
//! models) on it while `Send + Sync` handles to them are used from any thread. Do all MLX work
//! through this module, or at least make sure no other thread creates MLX streams first.

use std::{
    panic::{self, AssertUnwindSafe},
    ptr::NonNull,
    sync::{OnceLock, mpsc},
    thread::{self, ThreadId},
};

use crate::{Device, Error, Result, Stream};

/// Environment variable MLX reads when it first uses the GPU: how much memory (MB) the
/// operations of one Metal command buffer may touch before MLX commits it. Buffers that
/// operations used are released only when their command buffer completes, so large command
/// buffers keep several layers' temporaries alive: a Whisper large-v3 encoder window peaks
/// ~300 MB higher with MLX's default than with [`RECOMMENDED_MAX_MB_PER_BUFFER`], at the
/// same speed.
pub const MAX_MB_PER_BUFFER: &str = "MLX_MAX_MB_PER_BUFFER";

/// Command-buffer size that keeps transient memory low without slowing transcription.
pub const RECOMMENDED_MAX_MB_PER_BUFFER: usize = 10;

/// Sets [`MAX_MB_PER_BUFFER`] to `megabytes` unless the environment already sets it. Must
/// run before MLX starts (before the first MLX call); fails afterwards.
///
/// # Safety
/// Writes the process environment, like [`std::env::set_var`]: no other thread may read or
/// write the environment at the same time. Call it at the start of `main`.
pub unsafe fn limit_command_buffers(megabytes: usize) -> Result<()> {
    if THREAD.get().is_some() {
        return Err(Error::Mlx(format!(
            "{MAX_MB_PER_BUFFER} must be set before MLX starts"
        )));
    }
    if std::env::var_os(MAX_MB_PER_BUFFER).is_none() {
        // SAFETY: guaranteed by the caller.
        unsafe { std::env::set_var(MAX_MB_PER_BUFFER, megabytes.to_string()) };
    }
    Ok(())
}

/// Stream indices of graphs exported from a fresh Python process.
pub const EXPORT_GPU_STREAM: i32 = 0;
pub const EXPORT_CPU_STREAM: i32 = 1;

type Job = Box<dyn FnOnce() + Send>;

struct MlxThread {
    jobs: mpsc::Sender<Job>,
    id: ThreadId,
    /// Indices of the default (GPU, CPU) streams the thread got, or why it got none.
    streams: std::result::Result<(i32, i32), String>,
}

static THREAD: OnceLock<MlxThread> = OnceLock::new();

fn mlx_thread() -> &'static MlxThread {
    THREAD.get_or_init(|| {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (ready, started) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("mlx".to_owned())
            .spawn(move || {
                // Same order as Python's `import mlx.core`: GPU first, then CPU.
                let claim = || -> Result<(i32, i32)> {
                    let gpu = Stream::new(Device::Gpu)?.index()?;
                    let cpu = Stream::new(Device::Cpu)?.index()?;
                    Ok((gpu, cpu))
                };
                ready.send(claim().map_err(|e| e.to_string())).ok();
                for job in queue {
                    job();
                }
            })
            .expect("spawning the MLX thread");
        let streams = started.recv().expect("the MLX thread started");
        MlxThread {
            jobs,
            id: handle.thread().id(),
            streams,
        }
    })
}

/// Runs `f` on the MLX thread and returns its result; panics in `f` propagate to the caller.
/// Calls are serialized; calling from the MLX thread itself runs `f` directly.
pub fn run<R, F>(f: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let mlx = mlx_thread();
    if thread::current().id() == mlx.id {
        return f();
    }
    let (done, result) = mpsc::sync_channel(1);
    let job: Job = Box::new(move || {
        done.send(panic::catch_unwind(AssertUnwindSafe(f))).ok();
    });
    mlx.jobs.send(job).expect("the MLX thread is alive");
    match result.recv().expect("the MLX thread is alive") {
        Ok(value) => value,
        Err(payload) => panic::resume_unwind(payload),
    }
}

/// Whether the MLX thread owns the stream indices exported graphs refer to
/// ([`EXPORT_GPU_STREAM`], [`EXPORT_CPU_STREAM`]). Fails if another thread created MLX
/// streams before the MLX thread started.
pub fn check_export_streams() -> Result<()> {
    match &mlx_thread().streams {
        Ok((EXPORT_GPU_STREAM, EXPORT_CPU_STREAM)) => Ok(()),
        Ok((gpu, cpu)) => Err(Error::Mlx(format!(
            "the MLX thread got default streams gpu={gpu}, cpu={cpu}, but exported graphs use \
             gpu={EXPORT_GPU_STREAM}, cpu={EXPORT_CPU_STREAM}: another thread used MLX before \
             transcribe_mlx::runtime started; run all MLX work through it"
        ))),
        Err(message) => Err(Error::Mlx(format!(
            "the MLX thread has no default streams: {message}"
        ))),
    }
}

/// A pointer that may cross to the MLX thread; only dereferenced there.
struct Pointer<T>(NonNull<T>);

// SAFETY: the pointee is only accessed on the MLX thread (see `Confined`).
unsafe impl<T> Send for Pointer<T> {}

impl<T> Pointer<T> {
    /// Takes the whole wrapper by value so closures capture it (not the `!Send` field).
    fn get(self) -> NonNull<T> {
        self.0
    }
}

/// A value that lives on the MLX thread. The handle is `Send + Sync`; the value is created,
/// accessed ([`Confined::with`]) and dropped on the MLX thread only.
pub struct Confined<T: 'static> {
    value: NonNull<T>,
}

// SAFETY: the value is never touched outside the MLX thread, and `with` needs `&mut self`.
unsafe impl<T: 'static> Send for Confined<T> {}
// SAFETY: `&Confined<T>` gives no access to the value.
unsafe impl<T: 'static> Sync for Confined<T> {}

impl<T: 'static> Confined<T> {
    /// Creates the value on the MLX thread.
    pub fn new<F>(init: F) -> Self
    where
        F: FnOnce() -> T + Send + 'static,
    {
        let value = run(move || Pointer(NonNull::from(Box::leak(Box::new(init())))));
        Self { value: value.get() }
    }

    /// Creates the value on the MLX thread, if `init` succeeds.
    pub fn try_new<E, F>(init: F) -> std::result::Result<Self, E>
    where
        F: FnOnce() -> std::result::Result<T, E> + Send + 'static,
        E: Send + 'static,
    {
        let value =
            run(move || init().map(|value| Pointer(NonNull::from(Box::leak(Box::new(value))))))?;
        Ok(Self { value: value.get() })
    }

    /// Runs `f` with the value on the MLX thread.
    pub fn with<R, F>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut T) -> R + Send + 'static,
        R: Send + 'static,
    {
        let value = Pointer(self.value);
        // SAFETY: `run` blocks until `f` returns, `&mut self` makes this the only access, and
        // the value lives until `Drop`.
        run(move || f(unsafe { value.get().as_mut() }))
    }
}

impl<T: 'static> Drop for Confined<T> {
    fn drop(&mut self) {
        let value = Pointer(self.value);
        // SAFETY: created by `Box::leak` in `new`/`try_new`, dropped once, on the MLX thread.
        run(move || drop(unsafe { Box::from_raw(value.get().as_ptr()) }));
    }
}
