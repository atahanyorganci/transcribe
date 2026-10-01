//! Loads the fixture models (`tests/fixtures/make_fixtures.py`) and runs them on every
//! compute unit.

#![cfg(target_os = "macos")]

use std::path::PathBuf;

use transcribe_coreml::{
    ComputeUnits, DataType, Error, F16, Model, ModelOptions, MultiArray, compiled_models,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn options(compute_units: ComputeUnits) -> ModelOptions {
    ModelOptions {
        compute_units,
        function: None,
    }
}

#[test]
fn stateful_model_accumulates_on_every_compute_unit() {
    for units in ComputeUnits::ALL {
        let model = Model::load(fixture("accumulate.mlmodelc"), &options(units)).unwrap();
        let inputs = model.inputs();
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].name, "x");
        assert_eq!(inputs[0].shape, [2, 3]);
        assert_eq!(inputs[0].data_type, Some(DataType::Float32));
        let states = model.states();
        assert_eq!(states[0].name, "acc");
        assert_eq!(states[0].data_type, Some(DataType::Float16));
        let names: Vec<String> = model.outputs().into_iter().map(|f| f.name).collect();
        assert_eq!(names, ["n", "y"]);

        let mut state = model.new_state();
        let x = MultiArray::from_slice(&[1f32, 2.0, 3.0, 4.0, 6.0, 5.0], &[2, 3]).unwrap();
        let out = model.predict_with_state(&[("x", &x)], &mut state).unwrap();
        assert_eq!(out.names(), ["n", "y"]);
        assert_eq!(
            out.get("y").unwrap().to_f32().unwrap(),
            [2., 4., 6., 8., 12., 10.]
        );
        assert_eq!(out.get("n").unwrap().to_vec::<i32>().unwrap(), [4]);
        let out = model.predict_with_state(&[("x", &x)], &mut state).unwrap();
        assert_eq!(
            out.get("y").unwrap().to_f32().unwrap(),
            [4., 8., 12., 16., 24., 20.]
        );
        assert_eq!(
            state.read_f32("acc").unwrap(),
            [2., 4., 6., 8., 12., 10.],
            "{units:?}"
        );

        // Writing the state between predictions.
        let halves: Vec<F16> = [0.5f32; 6].iter().map(|&v| F16::from_f32(v)).collect();
        state.write("acc", &halves).unwrap();
        let out = model.predict_with_state(&[("x", &x)], &mut state).unwrap();
        assert_eq!(
            out.get("y").unwrap().to_f32().unwrap(),
            [3., 5., 7., 9., 13., 11.]
        );
        let ones = MultiArray::from_slice(&[1f32; 6], &[2, 3]).unwrap();
        state.copy_from("acc", &ones).unwrap();
        assert_eq!(state.read_f32("acc").unwrap(), [1.0; 6]);
        assert_eq!(
            state.buffer_shape("acc").unwrap(),
            (vec![2, 3], DataType::Float16)
        );
        assert!(matches!(
            state.read_f32("nope"),
            Err(Error::MissingFeature(_))
        ));
        assert!(state.write("acc", &[1f32; 6]).is_err(), "wrong data type");

        // A fresh state starts from zeros.
        let mut fresh = model.new_state();
        let out = model.predict_with_state(&[("x", &x)], &mut fresh).unwrap();
        assert_eq!(
            out.get("y").unwrap().to_f32().unwrap(),
            [2., 4., 6., 8., 12., 10.]
        );
        assert!(out.get("missing").is_err());
    }
}

#[test]
fn multifunction_models_load_one_function() {
    let x = MultiArray::from_slice(&[1f32, -2.0, 3.5, 0.0], &[4]).unwrap();
    for (function, expected) in [
        (None, [2f32, -4.0, 7.0, 0.0]),
        (Some("double"), [2.0, -4.0, 7.0, 0.0]),
        (Some("negate"), [-1.0, 2.0, -3.5, -0.0]),
    ] {
        let model = Model::load(
            fixture("multi.mlmodelc"),
            &ModelOptions {
                compute_units: ComputeUnits::CpuOnly,
                function: function.map(str::to_owned),
            },
        )
        .unwrap();
        let out = model.predict(&[("x", &x)]).unwrap();
        assert_eq!(out.get("y").unwrap().to_vec::<f32>().unwrap(), expected);
    }
    let missing = Model::load(
        fixture("multi.mlmodelc"),
        &ModelOptions {
            compute_units: ComputeUnits::CpuOnly,
            function: Some("missing".into()),
        },
    );
    assert!(matches!(missing, Err(Error::CoreMl { .. })));
}

#[test]
fn errors_are_reported() {
    assert!(matches!(
        Model::load(fixture("nothing.mlmodelc"), &ModelOptions::default()),
        Err(Error::NotAModel(_))
    ));
    let model = Model::load(fixture("multi.mlmodelc"), &options(ComputeUnits::CpuOnly)).unwrap();
    let wrong = MultiArray::from_slice(&[1f32; 3], &[3]).unwrap();
    assert!(matches!(
        model.predict(&[("x", &wrong)]),
        Err(Error::CoreMl { .. })
    ));
    assert!(model.predict(&[]).is_err());
    let found = compiled_models(&fixture("")).unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(
        ComputeUnits::parse("ane"),
        Some(ComputeUnits::CpuAndNeuralEngine)
    );
    assert_eq!(ComputeUnits::parse("npu"), None);
}
