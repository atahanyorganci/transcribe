use crate::{
    Array,
    array::VectorArray,
    error::{self, Result, check},
    sys,
};

/// Computes `arrays` and everything they depend on; blocks until done.
pub fn eval(arrays: &[&Array]) -> Result<()> {
    error::init();
    let vec = VectorArray::from_arrays(arrays);
    // SAFETY: valid vector.
    check(unsafe { sys::mlx_eval(vec.0) })
}

/// Schedules `arrays` for computation and returns immediately. Reading them (or calling
/// [`eval`]) waits for the result. Lets the host build the next step of a loop while the
/// device works on the current one.
pub fn async_eval(arrays: &[&Array]) -> Result<()> {
    error::init();
    let vec = VectorArray::from_arrays(arrays);
    // SAFETY: valid vector.
    check(unsafe { sys::mlx_async_eval(vec.0) })
}
