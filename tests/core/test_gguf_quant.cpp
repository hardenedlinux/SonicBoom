// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// Native quantization coverage:
//   - Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K round-trip SNR and byte-identical
//     determinism against the reference dequantizers
//   - GGUF v3 writer -> reader round-trip (metadata, tensor directory, data)
//   - safetensors -> GGUF conversion: name mapping, tied output head, type
//     selection and byte-identical re-runs

#include <sonicboom/gguf/quantize.h>
#include <sonicboom/gguf/reader.h>
#include <sonicboom/gguf/writer.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/safetensors/reader.h>

#include "../../core/src/quant/foreign_dequant.h"
#include "../../core/src/quant/quantize_legacy.h"
#include "../../core/src/quant/quantize_q5_k.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace sbq = sonicboom::quant;
namespace sbgguf = sonicboom::gguf;
namespace sbst = sonicboom::safetensors;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

// Deterministic pseudo-random values (LCG), no <random> dependency on the
// standard library's unspecified distributions.
std::vector<float> make_values(uint64_t n, uint32_t seed) {
  std::vector<float> v(n);
  uint32_t s = seed;
  for (uint64_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    v[i] = (float(int32_t(s)) / 2147483648.0f) * 2.0f;
  }
  return v;
}

double snr_db(const std::vector<float>& x, const std::vector<float>& y) {
  double sig = 0, err = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    sig += double(x[i]) * x[i];
    const double d = double(x[i]) - y[i];
    err += d * d;
  }
  if (err == 0) return 999.0;
  return 10.0 * std::log10(sig / err);
}

struct RoundTrip {
  const char* name;
  std::vector<uint8_t> (*quantize)(const float*, uint64_t);
  std::vector<float> (*dequantize)(const std::vector<uint8_t>&, uint64_t);
  double min_snr;
};

std::vector<float> deq_q8_0(const std::vector<uint8_t>& q, uint64_t n) {
  std::vector<float> out(n);
  sbq::dequantize_q8_0(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(q.data()), q.size()),
      n / 32, out.data());
  return out;
}

std::vector<float> deq_q5_0(const std::vector<uint8_t>& q, uint64_t n) {
  std::vector<float> out(n);
  sbq::dequantize_q5_0(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(q.data()), q.size()),
      n / 32, out.data());
  return out;
}

std::vector<float> deq_q4_0(const std::vector<uint8_t>& q, uint64_t n) {
  auto out = sbq::dequant_foreign_to_f32(2, q.data(), n);
  return out ? *out : std::vector<float>();
}

std::vector<float> deq_q4_k(const std::vector<uint8_t>& q, uint64_t n) {
  std::vector<float> out(n);
  sbq::dequantize_q4_K(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(q.data()), q.size()),
      n / 256, out.data());
  return out;
}

std::vector<float> deq_q5_k(const std::vector<uint8_t>& q, uint64_t n) {
  std::vector<float> out(n);
  sbq::dequantize_q5_K(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(q.data()), q.size()),
      n / 256, out.data());
  return out;
}

std::vector<float> deq_q6_k(const std::vector<uint8_t>& q, uint64_t n) {
  std::vector<float> out(n);
  sbq::dequantize_q6_K(
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(q.data()), q.size()),
      n / 256, out.data());
  return out;
}

void test_quantizers() {
  const RoundTrip cases[] = {
      {"q8_0", sbq::quantize_f32_to_q8_0, deq_q8_0, 35.0},
      {"q4_0", sbq::quantize_f32_to_q4_0, deq_q4_0, 15.0},
      {"q5_0", sbq::quantize_f32_to_q5_0, deq_q5_0, 18.0},
      {"q4_K", sbq::quantize_f32_to_q4_k, deq_q4_k, 22.0},
      {"q5_K", sbq::quantize_f32_to_q5_k, deq_q5_k, 25.0},
      {"q6_K", sbq::quantize_f32_to_q6_k, deq_q6_k, 30.0},
  };
  const uint64_t n = 1024;
  const auto x = make_values(n, 12345);
  for (const RoundTrip& c : cases) {
    const auto q1 = c.quantize(x.data(), n);
    const auto q2 = c.quantize(x.data(), n);
    check(q1 == q2, "quantizer is byte-identical across runs");
    const auto back = c.dequantize(q1, n);
    check(back.size() == n, "dequantized element count");
    const double snr = snr_db(x, back);
    if (snr < c.min_snr) {
      std::cerr << "  " << c.name << " SNR " << snr << " dB < " << c.min_snr
                << "\n";
      ++g_failures;
    }
  }
}

std::vector<std::byte> bytes_of(const std::vector<uint8_t>& v) {
  return std::vector<std::byte>(reinterpret_cast<const std::byte*>(v.data()),
                                reinterpret_cast<const std::byte*>(v.data()) + v.size());
}

std::vector<std::byte> read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
  std::vector<std::byte> out(raw.size());
  if (!raw.empty())
    std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

void test_writer_roundtrip(const std::filesystem::path& dir) {
  using sbgguf::TensorSpec;
  using sbgguf::Value;
  using sbgguf::ValueType;

  std::vector<std::pair<std::string, Value>> metadata;
  Value arch;
  arch.type = ValueType::String;
  arch.s = "qwen2";
  metadata.emplace_back("general.architecture", arch);
  Value align;
  align.type = ValueType::UInt32;
  align.u = 32;
  metadata.emplace_back("general.alignment", align);
  Value arr;
  arr.type = ValueType::Array;
  arr.elem_type = ValueType::Int32;
  for (int i : {1, 2, 3}) {
    Value e;
    e.type = ValueType::Int32;
    e.i = i;
    arr.elems.push_back(e);
  }
  metadata.emplace_back("test.array", arr);

  const auto x32 = make_values(32, 7);
  const auto x256 = make_values(256, 8);
  const auto q8 = sbq::quantize_f32_to_q8_0(x32.data(), 32);
  const auto q4k = sbq::quantize_f32_to_q4_k(x256.data(), 256);
  std::vector<std::byte> f32(8 * sizeof(float));
  for (int i = 0; i < 8; ++i) std::memcpy(f32.data() + i * 4, &x32[i], 4);

  std::vector<TensorSpec> specs = {
      {"a.f32", {8}, 0, 32},
      {"b.q8", {32}, 8, 34},
      {"c.q4k", {256}, 12, 144},
  };
  std::vector<std::vector<std::byte>> data = {f32, bytes_of(q8), bytes_of(q4k)};
  auto produce = [&](size_t i) -> std::expected<std::vector<std::byte>, std::string> {
    return data[i];
  };

  const auto path = dir / "writer.gguf";
  auto written = sbgguf::write_file(path, 3, 32, metadata, specs, produce);
  check(bool(written), "writer accepts a valid GGUF");

  auto r = sbgguf::Reader::load(path);
  check(bool(r), "reader loads the written GGUF");
  if (!r) return;
  check(r->version() == 3, "version");
  check(r->tensor_count() == 3, "tensor count");
  check(r->kv_count() == 3, "kv count");
  const auto* a = r->find("general.architecture");
  check(a && a->type == ValueType::String && a->s == "qwen2", "string metadata");
  const auto* al = r->find("general.alignment");
  check(al && al->u == 32, "alignment metadata");
  const auto* ta = r->find("test.array");
  check(ta && ta->elems.size() == 3 && ta->elems[0].i == 1 &&
            ta->elems[2].i == 3,
        "array metadata");
  for (const auto& t : r->tensors())
    check(t.offset % 32 == 0, "tensor offset is 32-byte aligned");
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto* t = r->tensor(specs[i].name);
    check(t && t->type == specs[i].type && t->dims == specs[i].dims,
          "tensor directory entry");
    auto bytes = r->tensor_data(specs[i].name);
    check(bytes && bytes->size() == data[i].size() &&
              std::memcmp(bytes->data(), data[i].data(), data[i].size()) == 0,
          "tensor data");
  }
}

// Write a minimal single-file safetensors image: two F32 tensors, no lm_head
// (the head is tied to the embedding).
void write_mini_safetensors(const std::filesystem::path& path,
                            const std::vector<float>& embed,
                            const std::vector<float>& norm,
                            uint64_t rows = 4) {
  const uint64_t embed_bytes = rows * 32 * 4;
  const std::string json =
      "{\"model.embed_tokens.weight\":{\"dtype\":\"F32\",\"shape\":[" +
      std::to_string(rows) + ",32],\"data_offsets\":[0," +
      std::to_string(embed_bytes) + "]},"
      "\"model.norm.weight\":{\"dtype\":\"F32\",\"shape\":[32],"
      "\"data_offsets\":[" + std::to_string(embed_bytes) + "," +
      std::to_string(embed_bytes + 128) + "]}}";
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  const uint64_t len = json.size();
  f.write(reinterpret_cast<const char*>(&len), 8);
  f.write(json.data(), std::streamsize(json.size()));
  f.write(reinterpret_cast<const char*>(embed.data()),
          std::streamsize(embed.size() * 4));
  f.write(reinterpret_cast<const char*>(norm.data()),
          std::streamsize(norm.size() * 4));
}

void write_text_file(const std::filesystem::path& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f << text;
}

void test_convert(const std::filesystem::path& dir) {
  using sbgguf::TensorSpec;
  using sbgguf::Value;
  using sbgguf::ValueType;

  const auto embed = make_values(4 * 32, 11);
  const auto norm = make_values(32, 12);
  const auto st = dir / "mini.safetensors";
  write_mini_safetensors(st, embed, norm);

  // Template: the same tensor names/dims a real Qwen2 GGUF has, with bytes
  // that are never read.
  std::vector<std::pair<std::string, Value>> metadata;
  Value arch;
  arch.type = ValueType::String;
  arch.s = "qwen2";
  metadata.emplace_back("general.architecture", arch);
  Value align;
  align.type = ValueType::UInt32;
  align.u = 32;
  metadata.emplace_back("general.alignment", align);

  std::vector<TensorSpec> specs = {
      {"output.weight", {32, 4}, 8, 4 * 34},
      {"output_norm.weight", {32}, 0, 128},
      {"token_embd.weight", {32, 4}, 8, 4 * 34},
  };
  std::vector<std::vector<std::byte>> zeros;
  for (const auto& s : specs) zeros.emplace_back(s.byte_size);
  auto produce = [&](size_t i) -> std::expected<std::vector<std::byte>, std::string> {
    return zeros[i];
  };
  const auto tmpl = dir / "template.gguf";
  auto written = sbgguf::write_file(tmpl, 3, 32, metadata, specs, produce);
  check(bool(written), "template written");

  const auto out1 = dir / "out1.gguf";
  const auto out2 = dir / "out2.gguf";
  auto res1 = sbgguf::quantize_model(st, tmpl, "q8_0", out1);
  check(bool(res1), "conversion succeeds");
  auto res2 = sbgguf::quantize_model(st, tmpl, "q8_0", out2);
  check(bool(res2), "conversion re-runs");
  check(read_file(out1) == read_file(out2), "conversion is byte-identical");

  auto r = sbgguf::Reader::load(out1);
  check(bool(r), "converted file loads");
  if (!r) return;
  check(r->tensor_count() == 3, "converted tensor count");
  const auto* te = r->tensor("token_embd.weight");
  const auto* ow = r->tensor("output.weight");
  const auto* on = r->tensor("output_norm.weight");
  check(te && te->type == 8 && te->dims == std::vector<uint64_t>({32, 4}),
        "token_embd is Q8_0 [32,4]");
  check(ow && ow->type == 8, "tied output head is Q8_0");
  check(on && on->type == 0, "1D norm is F32");

  // Row 0 of the embedding must equal the reference quantizer's output.
  const auto q8 = sbq::quantize_f32_to_q8_0(embed.data(), 32);
  auto te0 = r->tensor_data("token_embd.weight");
  check(te0 && te0->size() == 4 * 34 &&
            std::memcmp(te0->data(), q8.data(), q8.size()) == 0,
        "token_embd row 0 matches the reference quantizer");

  // The tied head repeats the embedding bytes.
  auto owd = r->tensor_data("output.weight");
  check(owd && te0 && owd->size() == te0->size() &&
            std::memcmp(owd->data(), te0->data(), te0->size()) == 0,
        "tied output head equals the embedding");

  // The F32 norm is copied value for value.
  auto ond = r->tensor_data("output_norm.weight");
  check(ond && ond->size() == 128 &&
            std::memcmp(ond->data(), norm.data(), 128) == 0,
        "F32 tensor is copied verbatim");
}

// A pruned-vocabulary conversion: the template's 5 tokens lose "c" (old id 3)
// and the embedding follows new_to_old = [0,1,2,4].
void test_convert_pruned(const std::filesystem::path& dir) {
  using sbgguf::TensorSpec;
  using sbgguf::Value;
  using sbgguf::ValueType;

  const auto vstr = [](std::string s) {
    Value v;
    v.type = ValueType::String;
    v.s = std::move(s);
    return v;
  };
  const auto vu32 = [](uint64_t n) {
    Value v;
    v.type = ValueType::UInt32;
    v.u = n;
    return v;
  };
  const auto vi32 = [](int64_t n) {
    Value v;
    v.type = ValueType::Int32;
    v.i = n;
    return v;
  };
  const auto vf32 = [](double x) {
    Value v;
    v.type = ValueType::Float32;
    v.f = x;
    return v;
  };
  const auto varray = [](ValueType elem_type, std::vector<Value> elems) {
    Value v;
    v.type = ValueType::Array;
    v.elem_type = elem_type;
    v.elems = std::move(elems);
    return v;
  };

  const std::vector<std::string> old_tokens = {"a", "b", "ab", "c", "<s>"};
  std::vector<float> old_embed;
  for (uint64_t row = 0; row < 5; ++row) {
    const auto r = make_values(32, 100 + uint32_t(row));
    old_embed.insert(old_embed.end(), r.begin(), r.end());
  }
  const auto norm = make_values(32, 12);
  const auto st = dir / "pruned.safetensors";
  const uint64_t kept_rows[] = {0, 1, 2, 4};
  std::vector<float> embed;
  for (uint64_t row : kept_rows)
    embed.insert(embed.end(), old_embed.begin() + row * 32,
                 old_embed.begin() + (row + 1) * 32);
  write_mini_safetensors(st, embed, norm, 4);

  std::vector<std::pair<std::string, Value>> metadata;
  metadata.emplace_back("general.architecture", vstr("qwen2"));
  metadata.emplace_back("general.alignment", vu32(32));
  metadata.emplace_back("qwen2.vocab_size", vu32(5));
  std::vector<Value> tokens;
  for (const auto& t : old_tokens) tokens.push_back(vstr(t));
  metadata.emplace_back("tokenizer.ggml.tokens",
                        varray(ValueType::String, std::move(tokens)));
  metadata.emplace_back("tokenizer.ggml.token_type",
                        varray(ValueType::Int32,
                               {vi32(1), vi32(1), vi32(1), vi32(1), vi32(3)}));
  metadata.emplace_back("tokenizer.ggml.scores",
                        varray(ValueType::Float32,
                               {vf32(0), vf32(0), vf32(0), vf32(0), vf32(0)}));
  metadata.emplace_back("tokenizer.ggml.merges",
                        varray(ValueType::String, {vstr("a b")}));
  metadata.emplace_back("tokenizer.ggml.bos_token_id", vu32(4));
  metadata.emplace_back("tokenizer.ggml.eos_token_id", vu32(4));
  metadata.emplace_back("tokenizer.ggml.padding_token_id", vu32(4));

  std::vector<TensorSpec> specs = {
      {"output.weight", {32, 5}, 8, 5 * 34},
      {"output_norm.weight", {32}, 0, 128},
      {"token_embd.weight", {32, 5}, 8, 5 * 34},
  };
  std::vector<std::vector<std::byte>> zeros;
  for (const auto& s : specs) zeros.emplace_back(s.byte_size);
  auto produce = [&](size_t i) -> std::expected<std::vector<std::byte>, std::string> {
    return zeros[i];
  };
  const auto tmpl = dir / "pruned-template.gguf";
  check(bool(sbgguf::write_file(tmpl, 3, 32, metadata, specs, produce)),
        "pruned template written");

  const auto remap = dir / "vocab_remap.json";
  write_text_file(remap,
                  "{\"old_vocab_size\":5,\"vocab_size\":4,"
                  "\"new_to_old\":[0,1,2,4]}");
  const auto out = dir / "pruned-out.gguf";
  auto res = sbgguf::quantize_model(st, tmpl, "q8_0", out, remap);
  check(bool(res), "pruned conversion succeeds");
  if (!res) {
    std::cerr << "  " << res.error().message << "\n";
    return;
  }

  auto r = sbgguf::Reader::load(out);
  check(bool(r), "pruned file loads");
  if (!r) return;

  const auto* v_tokens = r->find("tokenizer.ggml.tokens");
  check(v_tokens && v_tokens->elems.size() == 4 &&
            v_tokens->elems[0].s == "a" && v_tokens->elems[1].s == "b" &&
            v_tokens->elems[2].s == "ab" && v_tokens->elems[3].s == "<s>",
        "tokens follow new_to_old");
  const auto* types = r->find("tokenizer.ggml.token_type");
  check(types && types->elems.size() == 4 && types->elems[3].i == 3,
        "token types follow new_to_old");
  const auto* scores = r->find("tokenizer.ggml.scores");
  check(scores && scores->elems.size() == 4, "scores follow new_to_old");
  const auto* merges = r->find("tokenizer.ggml.merges");
  check(merges && merges->elems.size() == 1 && merges->elems[0].s == "a b",
        "surviving merges are kept");
  for (const char* key : {"tokenizer.ggml.bos_token_id",
                          "tokenizer.ggml.eos_token_id",
                          "tokenizer.ggml.padding_token_id"}) {
    const auto* id = r->find(key);
    check(id && id->u == 3, "special id is renumbered");
  }
  const auto* vs = r->find("qwen2.vocab_size");
  check(vs && vs->u == 4, "vocab_size metadata is renumbered");

  const auto* te = r->tensor("token_embd.weight");
  const auto* ow = r->tensor("output.weight");
  check(te && te->dims == std::vector<uint64_t>({32, 4}),
        "pruned token_embd is [32,4]");
  check(ow && ow->dims == std::vector<uint64_t>({32, 4}),
        "pruned output is [32,4]");

  std::vector<uint8_t> expect;
  for (uint64_t row : kept_rows) {
    const auto q8 = sbq::quantize_f32_to_q8_0(old_embed.data() + row * 32, 32);
    expect.insert(expect.end(), q8.begin(), q8.end());
  }
  auto te0 = r->tensor_data("token_embd.weight");
  check(te0 && te0->size() == expect.size() &&
            std::memcmp(te0->data(), expect.data(), expect.size()) == 0,
        "pruned embedding keeps the surviving rows exactly");
  auto owd = r->tensor_data("output.weight");
  check(owd && te0 && owd->size() == te0->size() &&
            std::memcmp(owd->data(), te0->data(), owd->size()) == 0,
        "pruned tied head equals the embedding");

  // A remap that disagrees with the template's token count is refused.
  const auto bad_remap = dir / "bad_remap.json";
  write_text_file(bad_remap,
                  "{\"old_vocab_size\":6,\"vocab_size\":4,"
                  "\"new_to_old\":[0,1,2,4]}");
  auto bad = sbgguf::quantize_model(st, tmpl, "q8_0", dir / "bad.gguf",
                                    bad_remap);
  check(!bad, "mismatched remap is rejected");
}

} // namespace

int main() {
  test_quantizers();

  const auto dir =
      std::filesystem::temp_directory_path() / "boom-gguf-quant-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  test_writer_roundtrip(dir);
  test_convert(dir);
  test_convert_pruned(dir);
  std::filesystem::remove_all(dir);

  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all gguf/quant tests passed\n";
  return 0;
}
