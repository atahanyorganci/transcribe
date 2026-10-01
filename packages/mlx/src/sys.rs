//! Raw declarations for the subset of the mlx-c API (`vendor/mlx-c`) this crate wraps.
//!
//! Every mlx-c object is a `{ void* ctx }` handle passed by value. Objects returned by
//! `*_new*` (or filled through `*res` out-parameters) are owned and must be freed with the
//! matching `*_free`. Fallible functions return `0` on success and report errors through
//! the handler installed with `mlx_set_error_handler`.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

macro_rules! handles {
    ($($name:ident),* $(,)?) => {$(
        #[repr(C)]
        #[derive(Clone, Copy, Debug)]
        pub struct $name {
            pub ctx: *mut c_void,
        }
    )*};
}

handles!(
    mlx_array,
    mlx_vector_array,
    mlx_stream,
    mlx_device,
    mlx_closure,
    mlx_imported_function,
    mlx_string,
    mlx_closure_kwargs,
    mlx_map_string_to_array,
    mlx_map_string_to_string,
);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct mlx_map_string_to_array_iterator {
    pub ctx: *mut c_void,
    pub map_ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct mlx_map_string_to_string_iterator {
    pub ctx: *mut c_void,
    pub map_ctx: *mut c_void,
}

/// `mlx_dtype` (C enum, declaration order of `mlx/c/array.h`).
pub type mlx_dtype = c_int;
/// `mlx_device_type`: `MLX_CPU = 0`, `MLX_GPU = 1`.
pub type mlx_device_type = c_int;

pub type mlx_error_handler_func = unsafe extern "C" fn(msg: *const c_char, data: *mut c_void);
pub type mlx_closure_func = unsafe extern "C" fn(
    res: *mut mlx_vector_array,
    input: mlx_vector_array,
    payload: *mut c_void,
) -> c_int;
pub type mlx_closure_kwargs_func = unsafe extern "C" fn(
    res: *mut mlx_vector_array,
    input: mlx_vector_array,
    kwargs: mlx_map_string_to_array,
    payload: *mut c_void,
) -> c_int;
pub type mlx_payload_dtor = unsafe extern "C" fn(payload: *mut c_void);

unsafe extern "C" {
    // error.h
    pub fn mlx_set_error_handler(
        handler: Option<mlx_error_handler_func>,
        data: *mut c_void,
        dtor: Option<mlx_payload_dtor>,
    );

    // string.h / version.h / metal.h
    pub fn mlx_string_new() -> mlx_string;
    pub fn mlx_string_data(s: mlx_string) -> *const c_char;
    pub fn mlx_string_free(s: mlx_string) -> c_int;
    pub fn mlx_version(res: *mut mlx_string) -> c_int;
    pub fn mlx_metal_is_available(res: *mut bool) -> c_int;

    // memory.h
    pub fn mlx_get_active_memory(res: *mut usize) -> c_int;
    pub fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    pub fn mlx_get_cache_memory(res: *mut usize) -> c_int;
    pub fn mlx_reset_peak_memory() -> c_int;
    pub fn mlx_clear_cache() -> c_int;
    pub fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;

    // array.h
    pub fn mlx_array_new() -> mlx_array;
    pub fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: mlx_dtype,
    ) -> mlx_array;
    pub fn mlx_array_set(arr: *mut mlx_array, src: mlx_array) -> c_int;
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    pub fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    pub fn mlx_array_eval(arr: mlx_array) -> c_int;

    pub fn mlx_array_item_bool(res: *mut bool, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_uint8(res: *mut u8, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_uint16(res: *mut u16, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_uint32(res: *mut u32, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_uint64(res: *mut u64, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_int8(res: *mut i8, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_int16(res: *mut i16, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_int32(res: *mut i32, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_int64(res: *mut i64, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_float32(res: *mut f32, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_float64(res: *mut f64, arr: mlx_array) -> c_int;

    pub fn mlx_array_data_bool(arr: mlx_array) -> *const bool;
    pub fn mlx_array_data_uint8(arr: mlx_array) -> *const u8;
    pub fn mlx_array_data_uint16(arr: mlx_array) -> *const u16;
    pub fn mlx_array_data_uint32(arr: mlx_array) -> *const u32;
    pub fn mlx_array_data_uint64(arr: mlx_array) -> *const u64;
    pub fn mlx_array_data_int8(arr: mlx_array) -> *const i8;
    pub fn mlx_array_data_int16(arr: mlx_array) -> *const i16;
    pub fn mlx_array_data_int32(arr: mlx_array) -> *const i32;
    pub fn mlx_array_data_int64(arr: mlx_array) -> *const i64;
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    pub fn mlx_array_data_float64(arr: mlx_array) -> *const f64;

    // vector.h
    pub fn mlx_vector_array_new() -> mlx_vector_array;
    pub fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    pub fn mlx_vector_array_set_data(
        vec: *mut mlx_vector_array,
        data: *const mlx_array,
        size: usize,
    ) -> c_int;
    pub fn mlx_vector_array_size(vec: mlx_vector_array) -> usize;
    pub fn mlx_vector_array_get(res: *mut mlx_array, vec: mlx_vector_array, idx: usize) -> c_int;

    // device.h / stream.h
    pub fn mlx_device_new_type(kind: mlx_device_type, index: c_int) -> mlx_device;
    pub fn mlx_device_free(dev: mlx_device) -> c_int;
    pub fn mlx_device_get_type(res: *mut mlx_device_type, dev: mlx_device) -> c_int;
    pub fn mlx_get_default_device(dev: *mut mlx_device) -> c_int;
    pub fn mlx_set_default_device(dev: mlx_device) -> c_int;
    pub fn mlx_stream_new() -> mlx_stream;
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
    pub fn mlx_get_default_stream(res: *mut mlx_stream, dev: mlx_device) -> c_int;
    pub fn mlx_stream_get_index(index: *mut c_int, stream: mlx_stream) -> c_int;

    // transforms.h
    pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_synchronize(stream: mlx_stream) -> c_int;

    // ops.h
    pub fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_matmul(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_argmax_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    pub fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_softmax_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        precise: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_zeros(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_contiguous(
        res: *mut mlx_array,
        a: mlx_array,
        allow_col_major: bool,
        s: mlx_stream,
    ) -> c_int;

    // closure.h / compile.h
    pub fn mlx_closure_new() -> mlx_closure;
    pub fn mlx_closure_new_func_payload(
        fun: mlx_closure_func,
        payload: *mut c_void,
        dtor: Option<mlx_payload_dtor>,
    ) -> mlx_closure;
    pub fn mlx_closure_free(cls: mlx_closure) -> c_int;
    pub fn mlx_closure_apply(
        res: *mut mlx_vector_array,
        cls: mlx_closure,
        input: mlx_vector_array,
    ) -> c_int;
    pub fn mlx_compile(res: *mut mlx_closure, fun: mlx_closure, shapeless: bool) -> c_int;
    pub fn mlx_closure_kwargs_new_func_payload(
        fun: mlx_closure_kwargs_func,
        payload: *mut c_void,
        dtor: Option<mlx_payload_dtor>,
    ) -> mlx_closure_kwargs;
    pub fn mlx_closure_kwargs_free(cls: mlx_closure_kwargs) -> c_int;

    // map.h
    pub fn mlx_map_string_to_array_new() -> mlx_map_string_to_array;
    pub fn mlx_map_string_to_array_free(map: mlx_map_string_to_array) -> c_int;
    pub fn mlx_map_string_to_array_insert(
        map: mlx_map_string_to_array,
        key: *const c_char,
        value: mlx_array,
    ) -> c_int;
    pub fn mlx_map_string_to_array_iterator_new(
        map: mlx_map_string_to_array,
    ) -> mlx_map_string_to_array_iterator;
    pub fn mlx_map_string_to_array_iterator_free(it: mlx_map_string_to_array_iterator) -> c_int;
    /// `0`: `key`/`value` filled; `2`: end of the map; `1`: error.
    pub fn mlx_map_string_to_array_iterator_next(
        key: *mut *const c_char,
        value: *mut mlx_array,
        it: mlx_map_string_to_array_iterator,
    ) -> c_int;
    pub fn mlx_map_string_to_string_new() -> mlx_map_string_to_string;
    pub fn mlx_map_string_to_string_free(map: mlx_map_string_to_string) -> c_int;
    pub fn mlx_map_string_to_string_insert(
        map: mlx_map_string_to_string,
        key: *const c_char,
        value: *const c_char,
    ) -> c_int;
    pub fn mlx_map_string_to_string_iterator_new(
        map: mlx_map_string_to_string,
    ) -> mlx_map_string_to_string_iterator;
    pub fn mlx_map_string_to_string_iterator_free(it: mlx_map_string_to_string_iterator) -> c_int;
    /// `0`: `key`/`value` filled; `2`: end of the map; `1`: error.
    pub fn mlx_map_string_to_string_iterator_next(
        key: *mut *const c_char,
        value: *mut *const c_char,
        it: mlx_map_string_to_string_iterator,
    ) -> c_int;

    // io.h
    pub fn mlx_load_safetensors(
        arrays: *mut mlx_map_string_to_array,
        metadata: *mut mlx_map_string_to_string,
        file: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_save_safetensors(
        file: *const c_char,
        arrays: mlx_map_string_to_array,
        metadata: mlx_map_string_to_string,
    ) -> c_int;

    // export.h
    pub fn mlx_export_function(
        file: *const c_char,
        fun: mlx_closure,
        args: mlx_vector_array,
        shapeless: bool,
    ) -> c_int;
    pub fn mlx_imported_function_new(file: *const c_char) -> mlx_imported_function;
    pub fn mlx_imported_function_free(f: mlx_imported_function) -> c_int;
    pub fn mlx_imported_function_apply(
        res: *mut mlx_vector_array,
        f: mlx_imported_function,
        args: mlx_vector_array,
    ) -> c_int;
    pub fn mlx_export_function_kwargs(
        file: *const c_char,
        fun: mlx_closure_kwargs,
        args: mlx_vector_array,
        kwargs: mlx_map_string_to_array,
        shapeless: bool,
    ) -> c_int;
    pub fn mlx_imported_function_apply_kwargs(
        res: *mut mlx_vector_array,
        f: mlx_imported_function,
        args: mlx_vector_array,
        kwargs: mlx_map_string_to_array,
    ) -> c_int;
}
