//! MLX work runs on the MLX thread (`runtime::run`): test threads run in parallel, and MLX
//! streams are bound to the thread that created them.

#![cfg(target_os = "macos")]

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use transcribe_mlx::{
    Array, Device, Dtype, Error, Function, ImportedFunction, Result, Stream, async_eval, eval,
    export_function_kwargs, load_safetensors, ops,
    runtime::{self, Confined},
    save_safetensors,
};

fn temp_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("transcribe-mlx-{}-{name}", std::process::id()))
}

fn on_mlx(f: impl FnOnce() -> Result<()> + Send + 'static) {
    runtime::run(f).unwrap();
}

#[test]
fn version_and_metal() {
    on_mlx(|| {
        assert!(transcribe_mlx::version()?.starts_with("0."));
        assert!(transcribe_mlx::metal_is_available()?);
        Ok(())
    });
}

#[test]
fn array_roundtrip() {
    on_mlx(|| {
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
        assert_eq!(a.shape(), [2, 3]);
        assert_eq!((a.ndim(), a.size(), a.dtype()), (2, 6, Dtype::F32));
        assert_eq!(a.to_vec::<f32>()?, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(Array::scalar(7i32)?.item::<i32>()?, 7);
        assert!(Array::scalar(7i32)?.shape().is_empty());
        let shared = a.clone();
        drop(a);
        assert_eq!(shared.to_vec::<f32>()?.len(), 6);
        Ok(())
    });
}

#[test]
fn dtype_names() {
    for name in ["float32", "float16", "bfloat16", "int32", "uint32", "bool"] {
        assert_eq!(Dtype::from_name(name).unwrap().name(), name);
    }
    assert_eq!(Dtype::from_name("float16"), Some(Dtype::F16));
    assert_eq!(Dtype::from_name("half"), None);
}

#[test]
fn shape_and_dtype_errors() {
    on_mlx(|| {
        assert!(matches!(
            Array::from_slice(&[1.0f32, 2.0], &[3]),
            Err(Error::ShapeMismatch { len: 2, .. })
        ));
        let a = Array::from_slice(&[1i32, 2], &[2])?;
        assert!(matches!(
            a.to_vec::<f32>(),
            Err(Error::DtypeMismatch {
                expected: Dtype::F32,
                actual: Dtype::I32
            })
        ));
        Ok(())
    });
}

#[test]
fn mlx_errors_are_results_not_exits() {
    on_mlx(|| {
        let stream = Stream::new(Device::Cpu)?;
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
        // Reshaping 3 elements to 2x2 throws in MLX; its default handler would exit(-1).
        let err = ops::reshape(&a, &[2, 2], &stream).unwrap_err();
        assert!(
            matches!(&err, Error::Mlx(message) if message.contains("reshape")),
            "{err}"
        );
        assert_eq!(ops::reshape(&a, &[3, 1], &stream)?.shape(), [3, 1]);
        assert!(ImportedFunction::load("/nonexistent/model.mlxfn").is_err());
        Ok(())
    });
}

#[test]
fn ops_on_every_device() {
    on_mlx(|| {
        for device in [Device::Cpu, Device::Gpu] {
            let stream = Stream::new(device)?;
            let a = Array::from_slice(&[1.0f32, 5.0, 3.0, 9.0, 2.0, 4.0], &[2, 3])?;
            let b = Array::from_slice(&[10.0f32, 20.0, 30.0], &[3])?;
            assert_eq!(
                ops::add(&a, &b, &stream)?.to_vec::<f32>()?,
                [11.0, 25.0, 33.0, 19.0, 22.0, 34.0]
            );
            assert_eq!(
                ops::multiply(&a, &b, &stream)?.to_vec::<f32>()?,
                [10.0, 100.0, 90.0, 90.0, 40.0, 120.0]
            );

            let indices = ops::argmax(&a, -1, false, &stream)?;
            assert_eq!(indices.dtype(), Dtype::U32);
            assert_eq!(indices.to_vec::<u32>()?, [1, 0]);
            let indices = ops::astype(&indices, Dtype::I32, &stream)?;
            assert_eq!(
                ops::reshape(&indices, &[1, 2], &stream)?.to_vec::<i32>()?,
                [1, 0]
            );

            assert_eq!(
                ops::slice(&a, &[1, 1], &[2, 3], &stream)?.to_vec::<f32>()?,
                [2.0, 4.0]
            );
            let probs = ops::softmax(&b, -1, &stream)?.to_vec::<f32>()?;
            assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(probs[2] > probs[1] && probs[1] > probs[0]);

            let identity =
                Array::from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3])?;
            assert_eq!(
                ops::matmul(&a, &identity, &stream)?.to_vec::<f32>()?,
                a.to_vec::<f32>()?
            );
            assert_eq!(
                Array::zeros(&[2, 2], Dtype::F32, &stream)?.to_vec::<f32>()?,
                [0.0; 4]
            );
        }
        Ok(())
    });
}

#[test]
fn lazy_evaluation() {
    on_mlx(|| {
        let stream = Stream::new(Device::Gpu)?;
        let a = Array::from_slice(&[1.0f32, 2.0], &[2])?;
        let b = ops::add(&a, &a, &stream)?;
        let c = ops::multiply(&b, &b, &stream)?;
        async_eval(&[&c])?;
        eval(&[&b, &c])?;
        assert_eq!(c.to_vec::<f32>()?, [4.0, 16.0]);
        Ok(())
    });
}

/// `(x * w + w, x)` on the default GPU stream.
fn affine() -> Function {
    Function::new(|args: &[Array]| {
        let stream = Stream::new(Device::Gpu)?;
        let y = ops::add(
            &ops::multiply(&args[0], &args[1], &stream)?,
            &args[1],
            &stream,
        )?;
        Ok(vec![y, args[0].clone()])
    })
}

#[test]
fn closures_and_compile() {
    on_mlx(|| {
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
        let w = Array::from_slice(&[2.0f32, 2.0, 2.0], &[3])?;
        let f = affine();
        let out = f.call(&[&x, &w])?;
        assert_eq!(out[0].to_vec::<f32>()?, [4.0, 6.0, 8.0]);
        assert_eq!(out[1].to_vec::<f32>()?, [1.0, 2.0, 3.0]);

        let compiled = f.compile(false)?;
        drop(f); // The compiled function keeps the closure alive.
        for _ in 0..3 {
            assert_eq!(
                compiled.call(&[&x, &w])?[0].to_vec::<f32>()?,
                [4.0, 6.0, 8.0]
            );
        }
        Ok(())
    });
}

#[test]
fn closure_errors_and_panics_propagate() {
    on_mlx(|| {
        let x = Array::scalar(1.0f32)?;
        let err = Function::new(|_| Err(Error::Mlx("custom failure".into())))
            .call(&[&x])
            .unwrap_err();
        assert!(err.to_string().contains("custom failure"), "{err}");
        let err = Function::new(|_| panic!("boom")).call(&[&x]).unwrap_err();
        assert!(err.to_string().contains("panicked"), "{err}");
        Ok(())
    });
}

#[test]
fn export_import_roundtrip() {
    on_mlx(|| {
        let path =
            std::env::temp_dir().join(format!("transcribe-mlx-{}.mlxfn", std::process::id()));
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
        let w = Array::from_slice(&[0.5f32, 0.5, 0.5], &[3])?;
        affine().export(&path, &[&x, &w], false)?;

        let imported = ImportedFunction::load(&path)?;
        assert_eq!(
            imported.call(&[&x, &w])?[0].to_vec::<f32>()?,
            [1.0, 1.5, 2.0]
        );
        let compiled = imported.into_function().compile(false)?;
        let x2 = Array::from_slice(&[4.0f32, 5.0, 6.0], &[3])?;
        assert_eq!(
            compiled.call(&[&x2, &w])?[0].to_vec::<f32>()?,
            [2.5, 3.0, 3.5]
        );
        std::fs::remove_file(path).ok();
        Ok(())
    });
}

#[test]
fn safetensors_roundtrip() {
    on_mlx(|| {
        let path = temp_file("weights.safetensors");
        let arrays = BTreeMap::from([
            (
                "layer.0.weight".to_owned(),
                Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2])?,
            ),
            ("tokens".to_owned(), Array::from_slice(&[7i32, 8, 9], &[3])?),
        ]);
        let metadata = BTreeMap::from([("format".to_owned(), "mlx".to_owned())]);
        save_safetensors(&path, &arrays, &metadata)?;

        let loaded = load_safetensors(&path, &Stream::new(Device::Cpu)?)?;
        assert_eq!(loaded.metadata, metadata);
        assert_eq!(
            loaded.arrays.keys().collect::<Vec<_>>(),
            ["layer.0.weight", "tokens"]
        );
        let weight = &loaded.arrays["layer.0.weight"];
        assert_eq!((weight.shape(), weight.dtype()), (vec![2, 2], Dtype::F32));
        assert_eq!(weight.to_vec::<f32>()?, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(loaded.arrays["tokens"].to_vec::<i32>()?, [7, 8, 9]);
        std::fs::remove_file(path).ok();

        assert!(
            load_safetensors(
                "/nonexistent/weights.safetensors",
                &Stream::new(Device::Cpu)?
            )
            .is_err()
        );
        let bad = BTreeMap::from([("nul\0key".to_owned(), Array::scalar(1.0f32)?)]);
        assert!(matches!(
            save_safetensors(temp_file("bad.safetensors"), &bad, &BTreeMap::new()),
            Err(Error::InvalidName(_))
        ));
        Ok(())
    });
}

/// `x * w.scale + w.shift` with the weights as keyword arguments.
fn scale_shift(args: &[Array], weights: &BTreeMap<String, Array>) -> Result<Vec<Array>> {
    let stream = Stream::new(Device::Gpu)?;
    let y = ops::multiply(&args[0], &weights["w.scale"], &stream)?;
    Ok(vec![ops::add(&y, &weights["w.shift"], &stream)?])
}

#[test]
fn keyword_arguments_and_bound_weights() {
    on_mlx(|| {
        let path = temp_file("kwargs.mlxfn");
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
        let weights = BTreeMap::from([
            (
                "w.scale".to_owned(),
                Array::from_slice(&[2.0f32, 2.0, 2.0], &[3])?,
            ),
            (
                "w.shift".to_owned(),
                Array::from_slice(&[1.0f32, 0.0, -1.0], &[3])?,
            ),
        ]);
        export_function_kwargs(&path, scale_shift, &[&x], &weights, false)?;
        // The weights are inputs, not stored in the graph.
        assert!(std::fs::metadata(&path).unwrap().len() < 4096);

        let imported = ImportedFunction::load(&path)?;
        assert_eq!(
            imported.call_kwargs(&[&x], &weights)?[0].to_vec::<f32>()?,
            [3.0, 4.0, 5.0]
        );
        let other = BTreeMap::from([
            (
                "w.scale".to_owned(),
                Array::from_slice(&[1.0f32, 1.0, 1.0], &[3])?,
            ),
            (
                "w.shift".to_owned(),
                Array::from_slice(&[0.0f32, 0.0, 0.0], &[3])?,
            ),
        ]);
        assert_eq!(
            imported.call_kwargs(&[&x], &other)?[0].to_vec::<f32>()?,
            [1.0, 2.0, 3.0]
        );
        // Missing, renamed or reshaped weights match no exported signature.
        let missing = BTreeMap::from([("w.scale".to_owned(), weights["w.scale"].clone())]);
        assert!(imported.call_kwargs(&[&x], &missing).is_err());
        let reshaped = BTreeMap::from([
            ("w.scale".to_owned(), Array::from_slice(&[2.0f32; 4], &[4])?),
            ("w.shift".to_owned(), weights["w.shift"].clone()),
        ]);
        assert!(imported.call_kwargs(&[&x], &reshaped).is_err());
        assert!(imported.call(&[&x]).is_err());

        let bound = imported.bind(&weights)?.compile(false)?;
        for _ in 0..2 {
            assert_eq!(bound.call(&[&x])?[0].to_vec::<f32>()?, [3.0, 4.0, 5.0]);
        }
        std::fs::remove_file(path).ok();
        Ok(())
    });
}

#[test]
fn memory_statistics() {
    on_mlx(|| {
        transcribe_mlx::memory::reset_peak()?;
        // Real data: `zeros` would be a broadcast scalar.
        let a = Array::from_slice(&vec![1.0f32; 1 << 20], &[1024, 1024])?;
        a.eval()?;
        // Other buffers are released asynchronously as GPU work completes, so compare with
        // what is live now rather than with a baseline taken before.
        let active = transcribe_mlx::memory::active()?;
        assert!(active >= 4 * (1 << 20));
        assert!(transcribe_mlx::memory::peak()? >= active);
        drop(a);
        transcribe_mlx::memory::cache()?;
        transcribe_mlx::memory::clear_cache()?;
        let previous = transcribe_mlx::memory::set_cache_limit(1 << 20)?;
        assert_eq!(transcribe_mlx::memory::set_cache_limit(previous)?, 1 << 20);
        Ok(())
    });
}

#[test]
fn runtime_owns_export_streams() {
    runtime::check_export_streams().unwrap();
    let (gpu, cpu) = runtime::run(|| {
        (
            Stream::new(Device::Gpu).unwrap().index().unwrap(),
            Stream::new(Device::Cpu).unwrap().index().unwrap(),
        )
    });
    assert_eq!(
        (gpu, cpu),
        (runtime::EXPORT_GPU_STREAM, runtime::EXPORT_CPU_STREAM)
    );
}

#[test]
fn run_from_many_threads() {
    let threads: Vec<_> = (0..8)
        .map(|i| {
            std::thread::spawn(move || {
                runtime::run(move || {
                    let stream = Stream::new(Device::Gpu).unwrap();
                    let a = Array::scalar(i as f32).unwrap();
                    ops::add(&a, &a, &stream).unwrap().item::<f32>().unwrap()
                })
            })
        })
        .collect();
    let sums: Vec<f32> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(sums, (0..8).map(|i| 2.0 * i as f32).collect::<Vec<_>>());
}

#[test]
fn confined_values_are_used_from_any_thread() {
    let drops = Arc::new(AtomicUsize::new(0));
    struct Model {
        weights: Array,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for Model {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let counter = drops.clone();
    let mut model = Confined::new(move || Model {
        weights: Array::from_slice(&[1.0f32, 2.0], &[2]).unwrap(),
        drops: counter,
    });
    let handle = std::thread::spawn(move || {
        let sum = model.with(|m| {
            let stream = Stream::new(Device::Gpu).unwrap();
            ops::add(&m.weights, &m.weights, &stream)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });
        (sum, model)
    });
    let (sum, model) = handle.join().unwrap();
    assert_eq!(sum, [2.0, 4.0]);
    drop(model);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    let failed: std::result::Result<Confined<Model>, &str> = Confined::try_new(|| Err("nope"));
    assert!(failed.is_err());
}

#[test]
fn panics_propagate_from_the_mlx_thread() {
    let result = std::panic::catch_unwind(|| runtime::run(|| panic!("inside")));
    assert!(result.is_err());
    // The MLX thread survives.
    assert_eq!(runtime::run(|| 1 + 1), 2);
}
