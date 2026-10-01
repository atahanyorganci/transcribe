// C ABI over libtorch for the `engine-torch` Rust engine.
//
// Loads AOTInductor packages (`.pt2`) and TorchScript modules (`.pt`), and exposes the few
// tensor operations the Whisper driver needs. Tensors cross the boundary as opaque heap
// handles; C++ exceptions never escape (errors are reported through `ts_last_error`).

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/mps.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace {

thread_local std::string last_error;

struct Model {
  std::variant<std::unique_ptr<torch::inductor::AOTIModelPackageLoader>, torch::jit::Module>
      impl;
  c10::Device device;
};

template <typename F>
auto guarded(F&& f, decltype(f()) fallback) -> decltype(f()) {
  try {
    c10::InferenceMode guard;
    return f();
  } catch (const std::exception& e) {
    last_error = e.what();
  } catch (...) {
    last_error = "unknown C++ exception";
  }
  return fallback;
}

std::vector<int64_t> dims(const int64_t* shape, size_t ndim) {
  return std::vector<int64_t>(shape, shape + ndim);
}

}  // namespace

extern "C" {

typedef struct Model ts_model;
typedef at::Tensor ts_tensor;

const char* ts_last_error() { return last_error.c_str(); }

// kind: 0 = AOTInductor package, 1 = TorchScript module. device: "cpu" or "mps".
ts_model* ts_load(const char* path, int kind, const char* device) {
  return guarded(
      [&]() -> ts_model* {
        c10::Device dev(device);
        if (kind == 0) {
          auto loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(path);
          return new Model{std::move(loader), dev};
        }
        auto module = torch::jit::load(path, dev);
        module.eval();
        return new Model{torch::jit::freeze(module), dev};
      },
      nullptr);
}

void ts_model_free(ts_model* model) { delete model; }

// Runs the model; writes `n_out` new tensor handles into `outputs`. Returns 0 on success.
int ts_run(ts_model* model, ts_tensor* const* inputs, size_t n_in, ts_tensor** outputs,
           size_t n_out) {
  return guarded(
      [&]() -> int {
        std::vector<at::Tensor> results;
        if (auto* aoti = std::get_if<0>(&model->impl)) {
          std::vector<at::Tensor> args;
          args.reserve(n_in);
          for (size_t i = 0; i < n_in; ++i) args.push_back(*inputs[i]);
          results = (*aoti)->run(args);
        } else {
          auto& module = std::get<1>(model->impl);
          std::vector<c10::IValue> args;
          args.reserve(n_in);
          for (size_t i = 0; i < n_in; ++i) args.emplace_back(*inputs[i]);
          auto out = module.forward(args);
          if (out.isTuple()) {
            for (auto& value : out.toTupleRef().elements()) results.push_back(value.toTensor());
          } else {
            results.push_back(out.toTensor());
          }
        }
        if (results.size() != n_out) {
          last_error = "expected " + std::to_string(n_out) + " outputs, got " +
                       std::to_string(results.size());
          return 1;
        }
        for (size_t i = 0; i < n_out; ++i) outputs[i] = new at::Tensor(std::move(results[i]));
        return 0;
      },
      1);
}

ts_tensor* ts_from_f32(const float* data, const int64_t* shape, size_t ndim,
                       const char* device) {
  return guarded(
      [&]() -> ts_tensor* {
        auto host = torch::from_blob(const_cast<float*>(data), dims(shape, ndim), torch::kFloat32);
        return new at::Tensor(host.to(c10::Device(device), /*non_blocking=*/false, /*copy=*/true));
      },
      nullptr);
}

ts_tensor* ts_from_i32(const int32_t* data, const int64_t* shape, size_t ndim,
                       const char* device) {
  return guarded(
      [&]() -> ts_tensor* {
        auto host = torch::from_blob(const_cast<int32_t*>(data), dims(shape, ndim), torch::kInt32);
        return new at::Tensor(host.to(c10::Device(device), /*non_blocking=*/false, /*copy=*/true));
      },
      nullptr);
}

ts_tensor* ts_zeros_f32(const int64_t* shape, size_t ndim, const char* device) {
  return guarded(
      [&]() -> ts_tensor* {
        return new at::Tensor(torch::zeros(dims(shape, ndim),
                                           torch::dtype(torch::kFloat32).device(c10::Device(device))));
      },
      nullptr);
}

// argmax over the last dimension of `[1, 1, V]` logits -> `[1, 1]` int32, on the same device.
ts_tensor* ts_argmax_i32(const ts_tensor* logits) {
  return guarded(
      [&]() -> ts_tensor* { return new at::Tensor(logits->argmax(-1).to(torch::kInt32)); },
      nullptr);
}

int ts_to_host_f32(const ts_tensor* tensor, float* out, size_t len) {
  return guarded(
      [&]() -> int {
        auto host = tensor->to(torch::kCPU).contiguous();
        if (static_cast<size_t>(host.numel()) != len) {
          last_error = "size mismatch";
          return 1;
        }
        std::memcpy(out, host.data_ptr<float>(), len * sizeof(float));
        return 0;
      },
      1);
}

int ts_item_i32(const ts_tensor* tensor, int32_t* out) {
  return guarded(
      [&]() -> int {
        *out = tensor->to(torch::kCPU).item<int32_t>();
        return 0;
      },
      1);
}

int ts_sync(const char* device) {
  return guarded(
      [&]() -> int {
        if (c10::Device(device).is_mps()) torch::mps::synchronize();
        return 0;
      },
      1);
}

void ts_tensor_free(ts_tensor* tensor) { delete tensor; }

}  // extern "C"
