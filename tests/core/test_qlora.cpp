// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// QLoRA fine-tuning of a quantized GGUF base model (C ABI, CPU path):
//  - a tiny Qwen2 Q8_0 GGUF and deterministic SBDS shards exercise the full
//    forward/backward path without loading a real model,
//  - training loss decreases, checkpoints and the PEFT adapter are written,
//  - two identical runs produce byte-identical checkpoints,
//  - --resume continues from the saved step,
//  - invalid config / checkpoint_mode "none" are rejected.

#include <sonicboom/capi.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>

#include <unistd.h>

namespace fs = std::filesystem;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond      \
                << '\n';                                                     \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

namespace {

struct Writer {
  std::vector<std::byte> b;
  template <class T>
  void le(T v) {
    const size_t off = b.size();
    b.resize(off + sizeof(T));
    std::memcpy(b.data() + off, &v, sizeof(T));
  }
  void u8(uint8_t v) { b.push_back(std::byte(v)); }
  void u16(uint16_t v) { le(v); }
  void u32(uint32_t v) { le(v); }
  void u64(uint64_t v) { le(v); }
  void f32(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u32(u);
  }
  void str(const std::string& s) {
    u64(s.size());
    for (char c : s) u8(uint8_t(c));
  }
  void raw(const void* p, size_t n) {
    const auto* c = static_cast<const std::byte*>(p);
    b.insert(b.end(), c, c + n);
  }
  void pad_to(size_t align) {
    while (b.size() % align != 0) u8(0);
  }
};

// Deterministic Q8_0 tensor (type 8): rows of cols elements, cols % 32 == 0.
std::vector<std::byte> q8_0_bytes(uint64_t rows, uint64_t cols, int salt) {
  CHECK(cols % 32 == 0);
  Writer w;
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t b = 0; b < cols / 32; ++b) {
      const uint16_t scale_half = 0x2C00;  // 0.0625
      w.u16(scale_half);
      for (int i = 0; i < 32; ++i) {
        int q = int((i * 37 + int(r) * 11 + int(b) * 5 + salt * 7) % 17) - 8;
        w.u8(uint8_t(int8_t(q)));
      }
    }
  }
  return std::move(w.b);
}

std::vector<std::byte> f32_bytes(const std::vector<float>& v) {
  Writer w;
  for (float x : v) w.f32(x);
  return std::move(w.b);
}

struct TensorSpec {
  std::string name;
  uint32_t type;  // 0 = f32, 8 = Q8_0
  std::vector<uint64_t> dims;
  std::vector<std::byte> data;
};

fs::path write_tiny_gguf(const fs::path& dir) {
  constexpr uint32_t kD = 64, kFF = 64, kNq = 2, kNkv = 1, kVocab = 64;
  constexpr uint32_t kHeadDim = kD / kNq;
  constexpr uint32_t kQ = kNq * kHeadDim, kKV = kNkv * kHeadDim;
  std::vector<TensorSpec> ts;
  auto add_q = [&](const std::string& n, uint64_t rows, uint64_t cols, int salt) {
    TensorSpec t;
    t.name = n;
    t.type = 8;
    t.dims = {cols, rows};
    t.data = q8_0_bytes(rows, cols, salt);
    ts.push_back(std::move(t));
  };
  auto add_f = [&](const std::string& n, std::vector<uint64_t> dims,
                   const std::vector<float>& v) {
    TensorSpec t;
    t.name = n;
    t.type = 0;
    t.dims = std::move(dims);
    t.data = f32_bytes(v);
    ts.push_back(std::move(t));
  };
  add_q("token_embd.weight", kVocab, kD, 1);
  add_q("output.weight", kVocab, kD, 2);
  add_f("output_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
  add_f("blk.0.attn_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
  add_f("blk.0.ffn_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
  add_q("blk.0.attn_q.weight", kQ, kD, 3);
  add_q("blk.0.attn_k.weight", kKV, kD, 4);
  add_q("blk.0.attn_v.weight", kKV, kD, 5);
  add_q("blk.0.attn_output.weight", kD, kQ, 6);
  add_f("blk.0.attn_q.bias", {kQ}, std::vector<float>(kQ, 0.0f));
  add_f("blk.0.attn_k.bias", {kKV}, std::vector<float>(kKV, 0.0f));
  add_f("blk.0.attn_v.bias", {kKV}, std::vector<float>(kKV, 0.0f));
  add_q("blk.0.ffn_gate.weight", kFF, kD, 7);
  add_q("blk.0.ffn_up.weight", kFF, kD, 8);
  add_q("blk.0.ffn_down.weight", kD, kFF, 9);

  Writer w;
  w.u32(0x46554747u);  // GGUF
  w.u32(3);
  w.u64(ts.size());
  w.u64(10);
  auto kv_u32 = [&](const char* k, uint32_t v) {
    w.str(k);
    w.u32(4);
    w.u32(v);
  };
  auto kv_f32 = [&](const char* k, float v) {
    w.str(k);
    w.u32(6);
    w.f32(v);
  };
  w.str("general.architecture");
  w.u32(8);
  w.str("qwen2");
  kv_u32("general.alignment", 32);
  kv_u32("qwen2.block_count", 1);
  kv_u32("qwen2.context_length", 8);
  kv_u32("qwen2.embedding_length", kD);
  kv_u32("qwen2.feed_forward_length", kFF);
  kv_u32("qwen2.attention.head_count", kNq);
  kv_u32("qwen2.attention.head_count_kv", kNkv);
  kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
  kv_f32("qwen2.rope.freq_base", 10000.0f);

  std::vector<uint64_t> offsets;
  uint64_t off = 0;
  for (const auto& t : ts) {
    w.str(t.name);
    w.u32(uint32_t(t.dims.size()));
    for (uint64_t d : t.dims) w.u64(d);
    w.u32(t.type);
    w.u64(off);
    offsets.push_back(off);
    off = (off + t.data.size() + 31) / 32 * 32;
  }
  w.pad_to(32);
  for (const auto& t : ts) {
    while (w.b.size() % 32 != 0) w.u8(0);
    w.b.insert(w.b.end(), t.data.begin(), t.data.end());
  }
  fs::create_directories(dir);
  const fs::path path = dir / "tiny.gguf";
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(w.b.data()),
            std::streamsize(w.b.size()));
  CHECK(static_cast<bool>(out));
  return path;
}

void write_split_shard(const fs::path& dir, const std::string& split,
                       uint32_t bucket, uint32_t cap, uint32_t pad_id,
                       const std::vector<std::vector<uint32_t>>& ids_all,
                       const std::vector<std::vector<int32_t>>& labels_all) {
  // ids_all.size() = row count; each row id is the index.
  const uint32_t count = uint32_t(ids_all.size());
  const uint32_t record = 4 + 8 * bucket;
  Writer w;
  w.u32(0x53424453u);  // SBDS
  w.u32(1);
  w.u32(bucket);
  w.u32(count);
  w.u32(cap);
  w.u32(record);
  w.u32(pad_id);
  w.u32(0);
  for (uint32_t r = 0; r < count; ++r) {
    w.u32(r);
    for (uint32_t i = 0; i < bucket; ++i) w.u32(ids_all[r][i]);
    for (uint32_t i = 0; i < bucket; ++i)
      w.u32(uint32_t(labels_all[r][i]));
  }
  const fs::path path = dir / (split + "-" + std::to_string(bucket) + ".sbds");
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(w.b.data()),
            std::streamsize(w.b.size()));
  CHECK(static_cast<bool>(out));
}

void write_shards(const fs::path& dir) {
  constexpr uint32_t T = 8, cap = 8, pad = 0;
  std::vector<std::vector<uint32_t>> train_ids, val_ids;
  std::vector<std::vector<int32_t>> train_lab, val_lab;
  for (int s = 0; s < 2; ++s) {
    std::vector<uint32_t> ids(T);
    std::vector<int32_t> lab(T, -100);
    for (uint32_t i = 0; i < T; ++i) {
      ids[i] = uint32_t((i * 7 + 1) % 64);
      if (i >= 4) lab[i] = int32_t((i * 5 + 3) % 64);
    }
    train_ids.push_back(ids);
    train_lab.push_back(lab);
  }
  {
    std::vector<uint32_t> ids(T);
    std::vector<int32_t> lab(T, -100);
    for (uint32_t i = 0; i < T; ++i) {
      ids[i] = uint32_t((i * 11 + 3) % 64);
      if (i >= 4) lab[i] = int32_t((i * 9 + 1) % 64);
    }
    val_ids.push_back(ids);
    val_lab.push_back(lab);
  }
  write_split_shard(dir, "train", T, cap, pad, train_ids, train_lab);
  write_split_shard(dir, "val", T, cap, pad, val_ids, val_lab);
  std::ofstream man(dir / "manifest.txt");
  man << "train " << T << " " << train_ids.size() << " " << cap
      << " train-" << T << ".sbds\n";
  man << "val " << T << " " << val_ids.size() << " " << cap
      << " val-" << T << ".sbds\n";
  CHECK(static_cast<bool>(man));
}

struct RunOut {
  boom_status status = BOOM_OK;
  boom_qlora_train_stats stats{};
  std::string err;
};

RunOut run_cfg(const fs::path& model, const fs::path& shards,
               const fs::path& save, const fs::path& export_adapter,
               int64_t epochs, int64_t max_steps, const fs::path& resume,
               const char* ckpt_mode, double lr, int64_t rank) {
  // Keep the C strings alive for the call.
  const std::string ms = model.string();
  const std::string ss = shards.string();
  const std::string sp = save.string();
  const std::string ep = export_adapter.string();
  const std::string rp = resume.string();
  boom_qlora_train_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.model_path = ms.c_str();
  cfg.shards_dir = ss.c_str();
  cfg.save_path = sp.c_str();
  cfg.save_every_epoch = nullptr;
  cfg.resume_path = rp.empty() ? nullptr : rp.c_str();
  cfg.export_merged = nullptr;
  cfg.export_adapter = ep.empty() ? nullptr : ep.c_str();
  cfg.checkpoint_mode = ckpt_mode;
  cfg.lora_rank = rank;
  cfg.lora_alpha = 16.0;
  cfg.epochs = epochs;
  cfg.max_steps = max_steps;
  cfg.grad_accum = 1;
  cfg.lr = lr;
  cfg.min_lr = 1e-5;
  cfg.warmup_fraction = 0.05;
  cfg.weight_decay = 0.01;
  cfg.grad_clip = 1.0;
  cfg.seed = 20261209;
  cfg.save_every_steps = 0;
  cfg.use_cuda = std::getenv("QLORA_TEST_CUDA") ? 1 : 0;
  boom_qlora_train_stats stats{};
  stats.struct_size = sizeof(stats);
  boom_error* err = nullptr;
  RunOut out;
  out.status = boom_qlora_train_run(&cfg, &stats, &err);
  if (err) {
    out.err = boom_error_message(err);
    boom_error_free(err);
  }
  out.stats = stats;
  return out;
}

std::string read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

float read_ckpt_step(const fs::path& p) {
  const std::string b = read_bytes(p);
  CHECK(b.size() > 16);
  CHECK(b.compare(0, 8, "SBCKPT1\n") == 0);
  uint64_t count = 0;
  std::memcpy(&count, b.data() + 8, 8);
  size_t pos = 16;
  for (uint64_t e = 0; e < count; ++e) {
    uint32_t nlen = 0;
    std::memcpy(&nlen, b.data() + pos, 4);
    pos += 4;
    const std::string name = b.substr(pos, nlen);
    pos += nlen;
    pos += 1;  // dtype
    uint32_t rank = 0;
    std::memcpy(&rank, b.data() + pos, 4);
    pos += 4;
    pos += size_t(rank) * 8;
    uint64_t nbytes = 0;
    std::memcpy(&nbytes, b.data() + pos, 8);
    pos += 8;
    if (name == "step") {
      float step = 0.0f;
      CHECK(nbytes == 4);
      std::memcpy(&step, b.data() + pos, 4);
      return step;
    }
    pos += size_t(nbytes);
  }
  CHECK(false);
  return 0.0f;
}

}  // namespace

int main() {
  const fs::path root =
      fs::temp_directory_path() / ("sonicboom_qlora_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);
  const fs::path model_dir = root / "model";
  const fs::path shards = root / "shards";
  fs::create_directories(shards);
  const fs::path model = write_tiny_gguf(model_dir);
  write_shards(shards);

  // Rejects bad config and unsupported checkpoint mode.
  {
    boom_error* err = nullptr;
    CHECK(boom_qlora_train_run(nullptr, nullptr, &err) == BOOM_ERR_BINDING);
    if (err) boom_error_free(err);
    boom_qlora_train_config small{};
    small.struct_size = 4;
    err = nullptr;
    CHECK(boom_qlora_train_run(&small, nullptr, &err) == BOOM_ERR_BINDING);
    if (err) boom_error_free(err);
    RunOut bad = run_cfg(model, shards, root / "bad.ckpt", {}, 1, 1, {}, "none",
                         0.01, 4);
    CHECK(bad.status == BOOM_ERR_RUNTIME);
    CHECK(bad.err.find("not supported") != std::string::npos);
  }

  // Train, export adapter, deterministic repeat, validate loss trend.
  const fs::path save_a = root / "a.ckpt";
  const fs::path adapter_a = root / "adapter_a";
  const int64_t kSteps = 10;
  RunOut a = run_cfg(model, shards, save_a, adapter_a, 5, kSteps, {}, "auto",
                     0.02, 4);
  CHECK(a.status == BOOM_OK);
  CHECK(a.stats.steps == kSteps);
  CHECK(a.stats.final_step == kSteps);
  CHECK(a.stats.cuda == (std::getenv("QLORA_TEST_CUDA") ? 1 : 0));
  CHECK(std::isfinite(a.stats.first_loss) && std::isfinite(a.stats.final_loss));
  CHECK(a.stats.final_loss < a.stats.first_loss);
  CHECK(fs::exists(save_a));
  CHECK(fs::exists(root / "best.ckpt"));
  CHECK(fs::exists(root / "epoch-4.ckpt"));
  CHECK(std::fabs(read_ckpt_step(save_a) - float(kSteps + 1)) < 1e-3f);
  CHECK(fs::exists(adapter_a / "adapter_config.json"));
  CHECK(fs::exists(adapter_a / "adapter_model.safetensors"));
  {
    const std::string st = read_bytes(adapter_a / "adapter_model.safetensors");
    CHECK(st.size() > 8);
    uint64_t hlen = 0;
    std::memcpy(&hlen, st.data(), 8);
    CHECK(hlen > 0 && 8 + hlen <= st.size());
    const std::string hdr = st.substr(8, size_t(hlen));
    CHECK(hdr.find("lora_A") != std::string::npos);
    CHECK(hdr.find("lora_B") != std::string::npos);
    const std::string j = read_bytes(adapter_a / "adapter_config.json");
    CHECK(j.find("\"peft_type\": \"LORA\"") != std::string::npos);
    CHECK(j.find("\"r\": 4") != std::string::npos);
    CHECK(j.find("\"lora_alpha\": 16") != std::string::npos);
  }

  const fs::path save_c = root / "c.ckpt";
  RunOut c = run_cfg(model, shards, save_c, {}, 5, kSteps, {}, "auto", 0.02, 4);
  CHECK(c.status == BOOM_OK);
  CHECK(read_bytes(save_a) == read_bytes(save_c));

  // Resume continues from step 10 and reaches step 12.
  const fs::path save_b = root / "b.ckpt";
  RunOut b = run_cfg(model, shards, save_b, {}, 6, kSteps + 2, save_a, "auto",
                     0.02, 4);
  CHECK(b.status == BOOM_OK);
  CHECK(b.stats.steps == 2);
  CHECK(b.stats.final_step == kSteps + 2);
  CHECK(std::fabs(read_ckpt_step(save_b) - float(kSteps + 3)) < 1e-3f);
  CHECK(!read_bytes(save_b).empty());

  // Rank mismatch on resume is rejected.
  RunOut wrong = run_cfg(model, shards, root / "wrong.ckpt", {}, 1, kSteps + 1,
                         save_a, "auto", 0.05, 8);
  CHECK(wrong.status == BOOM_ERR_RUNTIME);
  CHECK(wrong.err.find("rank") != std::string::npos);

  fs::remove_all(root, ec);
  std::cout << "test_qlora: PASS\n";
  return 0;
}
