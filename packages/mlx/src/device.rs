use std::ffi::c_int;

use crate::{
    error::{self, Result, check},
    sys,
};

/// Where MLX runs computations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    /// Metal GPU.
    Gpu,
}

impl Device {
    fn raw_type(self) -> sys::mlx_device_type {
        match self {
            Self::Cpu => 0,
            Self::Gpu => 1,
        }
    }

    fn with_raw<T>(self, f: impl FnOnce(sys::mlx_device) -> T) -> T {
        // SAFETY: a fresh device handle, freed after use.
        unsafe {
            let raw = sys::mlx_device_new_type(self.raw_type(), 0);
            let out = f(raw);
            sys::mlx_device_free(raw);
            out
        }
    }

    /// The device new operations and imported graphs default to.
    pub fn default_device() -> Result<Self> {
        error::init();
        // SAFETY: fresh handle filled by mlx, freed below.
        unsafe {
            let mut raw = sys::mlx_device_new_type(1, 0);
            check(sys::mlx_get_default_device(&mut raw))?;
            let mut kind: sys::mlx_device_type = 0;
            let code = sys::mlx_device_get_type(&mut kind, raw);
            sys::mlx_device_free(raw);
            check(code)?;
            Ok(if kind == 0 { Self::Cpu } else { Self::Gpu })
        }
    }

    /// Makes `self` the default device (process-wide).
    pub fn set_default(self) -> Result<()> {
        error::init();
        // SAFETY: valid device handle.
        self.with_raw(|raw| check(unsafe { sys::mlx_set_default_device(raw) }))
    }
}

/// A queue of work on a device. Every operation takes the stream to run on explicitly.
#[derive(Debug)]
pub struct Stream {
    pub(crate) raw: sys::mlx_stream,
    device: Device,
}

impl Stream {
    /// The default stream of `device`.
    pub fn new(device: Device) -> Result<Self> {
        error::init();
        // SAFETY: empty handle filled by mlx, freed on drop.
        let mut raw = unsafe { sys::mlx_stream_new() };
        let code: c_int =
            device.with_raw(|dev| unsafe { sys::mlx_get_default_stream(&mut raw, dev) });
        let stream = Self { raw, device };
        check(code)?;
        Ok(stream)
    }

    /// The default stream of the default device.
    pub fn current() -> Result<Self> {
        Self::new(Device::default_device()?)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Waits until all work scheduled on the stream has finished (and buffers it held are
    /// released).
    pub fn synchronize(&self) -> Result<()> {
        error::init();
        // SAFETY: valid handle.
        check(unsafe { sys::mlx_synchronize(self.raw) })
    }

    /// MLX's index of the stream. Graphs exported to `.mlxfn` record the indices of the
    /// streams they were traced on (see [`crate::runtime`]).
    pub fn index(&self) -> Result<i32> {
        let mut index: c_int = 0;
        // SAFETY: valid handle and out pointer.
        check(unsafe { sys::mlx_stream_get_index(&mut index, self.raw) })?;
        Ok(index)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed once.
        unsafe { sys::mlx_stream_free(self.raw) };
    }
}
