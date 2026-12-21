// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Qwen3-TTS native backend through the C ABI (Qwen3-TTS-12Hz-1.7B-CustomVoice,
// CUDA): model metadata detection, load, sample rate, deterministic synthesis
// into a 24 kHz mono PCM16 WAV, and segment-script synthesis matching a single
// call byte-for-byte. Skips (exit 77) without a CUDA device or the model.

#include <sonicboom/capi.h>
#include <sonicboom/model/qwen3_tts.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void check(bool ok, const char *what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++g_failures;
  }
}

std::string read_bytes(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

void clear_err(boom_error **err) {
  if (err && *err) {
    boom_error_free(*err);
    *err = nullptr;
  }
}

}  // namespace

int main() {
  std::string dir;
  if (const char *env = std::getenv("SONICBOOM_QWEN3_TTS_DIR"))
    dir = env;
  if (dir.empty())
    dir = std::string(SONICBOOM_SRC_DIR) +
          "/models/Qwen3-TTS-12Hz-1.7B-CustomVoice";
  if (!fs::is_directory(dir) ||
      !sonicboom::model::is_qwen3_tts_model_dir(dir)) {
    std::cout << "skip: Qwen3-TTS model not found at " << dir << "\n";
    return 77;
  }

  boom_tts_model *model = nullptr;
  boom_error *err = nullptr;
  boom_status st = boom_tts_model_load(dir.c_str(), &model, &err);
  if (st != BOOM_OK) {
    std::cerr << "FAIL: load: " << (err ? boom_error_message(err) : "unknown") << "\n";
    clear_err(&err);
    return 1;
  }
  check(boom_tts_model_sample_rate(model) == 24000,
        "Qwen3-TTS sample rate is 24000 Hz");

  boom_tts_options opts{};
  opts.struct_size = sizeof(opts);
  opts.instruct = "Speak warmly.";
  opts.speaker = "aiden";
  opts.language = "english";

  const std::string p1 = "/tmp/boom-test-qwen3-tts-a.wav";
  const std::string p2 = "/tmp/boom-test-qwen3-tts-b.wav";
  size_t n1 = 0, n2 = 0;
  st = boom_tts_synthesize_wav_ex(model, "Hi.", 9, p1.c_str(), &opts, &n1,
                                  &err);
  check(st == BOOM_OK, "single-text synthesis succeeds");
  if (st != BOOM_OK) {
    std::cerr << "  error: " << (err ? boom_error_message(err) : "unknown") << "\n";
    clear_err(&err);
  }
  check(n1 > 0, "single-text synthesis produced samples");

  const char *segments =
      "[{\"text\":\"Hi.\",\"instruct\":\"Speak warmly.\"}]";
  st = boom_tts_synthesize_segments_wav(model, segments, 9, p2.c_str(), &opts,
                                        &n2, &err);
  check(st == BOOM_OK, "segment script synthesis succeeds");
  if (st != BOOM_OK) {
    std::cerr << "  error: " << (err ? boom_error_message(err) : "unknown") << "\n";
    clear_err(&err);
  }
  check(n1 == n2, "segment script produces the same sample count");
  const std::string b1 = read_bytes(p1);
  const std::string b2 = read_bytes(p2);
  check(!b1.empty() && b1.size() == b2.size() && b1 == b2,
        "same seed and options give byte-identical WAV (single vs segment)");
  check(b1.size() == 44 + n1 * 2, "WAV header + PCM16 byte count matches");

  // Invalid segment JSON is rejected as a binding error, not a crash.
  size_t bad_n = 0;
  err = nullptr;
  st = boom_tts_synthesize_segments_wav(model, "not json", 9, p2.c_str(),
                                        &opts, &bad_n, &err);
  check(st == BOOM_ERR_BINDING, "invalid segments JSON is BOOM_ERR_BINDING");
  clear_err(&err);

  // A short struct_size must be refused.
  boom_tts_options bad_opts{};
  bad_opts.struct_size = 0;
  err = nullptr;
  st = boom_tts_synthesize_wav_ex(model, "Hi.", 9, p2.c_str(), &bad_opts,
                                  &bad_n, &err);
  check(st == BOOM_ERR_BINDING, "zero struct_size is BOOM_ERR_BINDING");
  clear_err(&err);

  fs::remove(p1);
  fs::remove(p2);
  boom_tts_model_free(model);
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_qwen3_tts: ok\n";
  return 0;
}
