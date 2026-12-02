#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr size_t kArenaSize = 256 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

struct ModelBytes {
  uint8_t* data = nullptr;
  size_t size = 0;
  ~ModelBytes() { std::free(data); }
};

bool LoadModel(const char* path, ModelBytes* out, std::string* error) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    *error = "cannot open model";
    return false;
  }
  const std::streamsize size = file.tellg();
  if (size <= 0) {
    *error = "empty model";
    return false;
  }
  file.seekg(0, std::ios::beg);
  const size_t aligned_size = (static_cast<size_t>(size) + 15) & ~size_t{15};
  out->data = static_cast<uint8_t*>(std::aligned_alloc(16, aligned_size));
  if (out->data == nullptr) {
    *error = "aligned_alloc failed";
    return false;
  }
  std::memset(out->data, 0, aligned_size);
  if (!file.read(reinterpret_cast<char*>(out->data), size)) {
    *error = "read failed";
    return false;
  }
  out->size = static_cast<size_t>(size);
  return true;
}

bool Measure(const char* path) {
  ModelBytes bytes;
  std::string error;
  if (!LoadModel(path, &bytes, &error)) {
    std::fprintf(stderr, "ERROR\t%s\t%s\n", path, error.c_str());
    return false;
  }

  const tflite::Model* model = tflite::GetModel(bytes.data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    std::fprintf(stderr, "ERROR\t%s\tschema version mismatch\n", path);
    return false;
  }

  tflite::MicroMutableOpResolver<8> resolver;
  resolver.AddExpandDims();
  resolver.AddConv2D();
  resolver.AddReshape();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddConcatenation();

  tflite::MicroInterpreter interpreter(model, resolver, g_arena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::fprintf(stderr, "ERROR\t%s\tAllocateTensors failed\n", path);
    return false;
  }

  size_t input_bytes = 0;
  for (size_t i = 0; i < interpreter.inputs_size(); ++i) {
    input_bytes += interpreter.input(i)->bytes;
  }
  size_t output_bytes = 0;
  for (size_t i = 0; i < interpreter.outputs_size(); ++i) {
    output_bytes += interpreter.output(i)->bytes;
  }

  const size_t used = interpreter.arena_used_bytes();
  std::printf(
      "model\t%s\tmodel_bytes\t%zu\tinput_bytes\t%zu\toutput_bytes\t%zu\t"
      "arena_used\t%zu\tarena_used_plus_16\t%zu\tinputs\t%zu\toutputs\t%zu\n",
      path, bytes.size, input_bytes, output_bytes, used, used + 16,
      interpreter.inputs_size(), interpreter.outputs_size());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s MODEL.tflite [MODEL.tflite ...]\n", argv[0]);
    return 2;
  }
  int failures = 0;
  for (int i = 1; i < argc; ++i) {
    if (!Measure(argv[i])) {
      ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}
