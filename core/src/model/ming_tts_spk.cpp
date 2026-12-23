// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Native CPU speaker conditioning for Ming-3.0-TTS: RIFF/WAVE reader,
// torchaudio sinc_hann resampler, Kaldi fbank(80), and a compact ONNX
// protobuf interpreter that evaluates the CAM++ speaker encoder graph.
// All arithmetic is plain C++; no runtime depends on Python or onnxruntime.

#include "ming_tts_spk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::model {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

uint16_t rd16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t rd32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t rd64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

// ------------------------------------------------------------------ WAV

}  // namespace

bool ming_read_wav_mono(const std::string& path, std::vector<float>* samples,
                        int* sample_rate, std::string* error) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail(error, "cannot open wav " + path);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
  if (data.size() < 12 || std::memcmp(data.data(), "RIFF", 4) != 0 ||
      std::memcmp(data.data() + 8, "WAVE", 4) != 0)
    return fail(error, "not a RIFF/WAVE file: " + path);

  uint16_t fmt_tag = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  bool have_fmt = false;
  const uint8_t* pcm = nullptr;
  size_t pcm_bytes = 0;
  size_t pos = 12;
  while (pos + 8 <= data.size()) {
    const uint8_t* id = data.data() + pos;
    uint32_t sz = rd32(data.data() + pos + 4);
    pos += 8;
    if (pos + sz > data.size()) sz = static_cast<uint32_t>(data.size() - pos);
    if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
      const uint8_t* p = data.data() + pos;
      fmt_tag = rd16(p);
      channels = rd16(p + 2);
      rate = rd32(p + 4);
      bits = rd16(p + 14);
      if (fmt_tag == 0xFFFE && sz >= 40) fmt_tag = rd16(p + 24);
      have_fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0) {
      pcm = data.data() + pos;
      pcm_bytes = sz;
      break;
    }
    pos += sz + (sz & 1u);
  }
  if (!have_fmt || !pcm) return fail(error, "wav missing fmt/data chunk");
  if (channels == 0) return fail(error, "wav has zero channels");
  int bytes_per_sample = 0;
  bool is_float = false;
  if (fmt_tag == 1) {
    if (bits != 8 && bits != 16 && bits != 24 && bits != 32)
      return fail(error, "unsupported PCM bit depth");
    bytes_per_sample = bits / 8;
  } else if (fmt_tag == 3) {
    if (bits != 32 && bits != 64)
      return fail(error, "unsupported float bit depth");
    bytes_per_sample = bits / 8;
    is_float = true;
  } else {
    return fail(error, "unsupported wav format tag");
  }
  const size_t frame_bytes =
      static_cast<size_t>(bytes_per_sample) * channels;
  if (frame_bytes == 0) return fail(error, "bad wav frame size");
  const size_t frames = pcm_bytes / frame_bytes;
  samples->resize(frames);
  for (size_t t = 0; t < frames; ++t) {
    double sum = 0.0;
    for (unsigned c = 0; c < channels; ++c) {
      const uint8_t* p = pcm + t * frame_bytes + c * bytes_per_sample;
      double v = 0.0;
      if (is_float) {
        if (bits == 32) {
          uint32_t u = rd32(p);
          float fv;
          std::memcpy(&fv, &u, 4);
          v = fv;
        } else {
          uint64_t u = rd64(p);
          double dv;
          std::memcpy(&dv, &u, 8);
          v = dv;
        }
      } else if (bits == 8) {
        v = (static_cast<int>(p[0]) - 128) / 128.0;
      } else if (bits == 16) {
        int16_t s = static_cast<int16_t>(rd16(p));
        v = s / 32768.0;
      } else if (bits == 24) {
        int32_t s = static_cast<int32_t>(p[0]) |
                    (static_cast<int32_t>(p[1]) << 8) |
                    (static_cast<int32_t>(p[2]) << 16);
        if (s & 0x800000) s |= ~0xFFFFFF;
        v = s / 8388608.0;
      } else {
        int32_t s;
        uint32_t u = rd32(p);
        std::memcpy(&s, &u, 4);
        v = s / 2147483648.0;
      }
      sum += v;
    }
    (*samples)[t] = static_cast<float>(sum / channels);
  }
  if (sample_rate) *sample_rate = static_cast<int>(rate);
  return true;
}

namespace {

// ------------------------------------------------------------------ FFT

void fft_radix2(std::vector<double>& re, std::vector<double>& im) {
  const size_t n = re.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * kPi / static_cast<double>(len);
    const double wr0 = std::cos(ang), wi0 = std::sin(ang);
    for (size_t i = 0; i < n; i += len) {
      double wr = 1.0, wi = 0.0;
      for (size_t j = 0; j < len / 2; ++j) {
        const size_t u = i + j, v = i + j + len / 2;
        const double tr = re[v] * wr - im[v] * wi;
        const double ti = re[v] * wi + im[v] * wr;
        re[v] = re[u] - tr;
        im[v] = im[u] - ti;
        re[u] += tr;
        im[u] += ti;
        const double nwr = wr * wr0 - wi * wi0;
        wi = wr * wi0 + wi * wr0;
        wr = nwr;
      }
    }
  }
}

}  // namespace

bool ming_resample_16k(const float* in, size_t n, int orig_sr,
                       std::vector<float>* out, std::string* error) {
  constexpr int kNew = 16000;
  if (orig_sr <= 0) return fail(error, "invalid sample rate");
  if (orig_sr == kNew) {
    out->assign(in, in + n);
    return true;
  }
  const int g = std::gcd(orig_sr, kNew);
  const int of = orig_sr / g;
  const int nf = kNew / g;
  const double rolloff = 0.99;
  const int width_lp = 6;
  double base_freq = static_cast<double>(std::min(of, nf)) * rolloff;
  const int width =
      static_cast<int>(std::ceil(width_lp * of / base_freq));
  const int ksize = 2 * width + of;
  std::vector<float> kernel(static_cast<size_t>(nf) * ksize);
  for (int p = 0; p < nf; ++p) {
    for (int j = 0; j < ksize; ++j) {
      // idx = (-width + j) / of; t = -p/nf + idx
      double t = -static_cast<double>(p) / nf +
                 static_cast<double>(-width + j) / of;
      t *= base_freq;
      t = std::clamp(t, -6.0, 6.0);
      const double win =
          std::pow(std::cos(t * kPi / width_lp / 2.0), 2.0);
      const double tp = t * kPi;
      const double sinc = (tp == 0.0) ? 1.0 : std::sin(tp) / tp;
      kernel[static_cast<size_t>(p) * ksize + j] =
          static_cast<float>(sinc * win * (base_freq / of));
    }
  }
  const size_t padded = n + 2 * width + of;
  std::vector<float> xpad(padded, 0.0f);
  for (size_t i = 0; i < n; ++i) xpad[width + i] = in[i];
  const size_t lout = (padded - ksize) / of + 1;
  std::vector<float> full(lout * nf, 0.0f);
  for (size_t m = 0; m < lout; ++m) {
    const float* base = xpad.data() + m * of;
    for (int p = 0; p < nf; ++p) {
      const float* k = kernel.data() + static_cast<size_t>(p) * ksize;
      float acc = 0.0f;
      for (int j = 0; j < ksize; ++j) acc += base[j] * k[j];
      full[m * nf + p] = acc;
    }
  }
  const size_t target = (static_cast<size_t>(nf) * n + of - 1) / of;
  out->assign(full.begin(), full.begin() + std::min(target, full.size()));
  return true;
}

bool ming_fbank80(const float* wav, size_t n, std::vector<float>* feats,
                  size_t* frames_out, std::string* error) {
  (void)error;
  constexpr int kWin = 400, kShift = 160, kPad = 512, kBins = 80;
  if (n < kWin) {
    feats->clear();
    if (frames_out) *frames_out = 0;
    return true;
  }
  const size_t m = 1 + (n - kWin) / kShift;
  // POVEY window: hann_window(400, periodic=False).pow(0.85), float32.
  std::vector<float> window(kWin);
  for (int i = 0; i < kWin; ++i) {
    const double h =
        0.5 - 0.5 * std::cos(2.0 * kPi * i / static_cast<double>(kWin - 1));
    window[i] = std::pow(static_cast<float>(h), 0.85f);
  }
  // Mel filterbank [80][257] (last column zero, matching the right pad).
  const double sample_freq = 16000.0;
  const double nyquist = 0.5 * sample_freq;
  const double low_freq = 20.0;
  double high_freq = 8000.0;
  const double fft_bin_width = sample_freq / kPad;
  auto mel_scale_scalar = [](double fr) {
    return 1127.0 * std::log(1.0 + fr / 700.0);
  };
  const double mel_low_freq = mel_scale_scalar(low_freq);
  const double mel_high_freq = mel_scale_scalar(high_freq);
  const double mel_freq_delta =
      (mel_high_freq - mel_low_freq) / (kBins + 1);
  (void)nyquist;
  std::vector<float> mel_bins(static_cast<size_t>(kBins) * (kPad / 2 + 1), 0.0f);
  {
    const float mlf = static_cast<float>(mel_low_freq);
    const float mfd = static_cast<float>(mel_freq_delta);
    for (int b = 0; b < kBins; ++b) {
      const float left = mlf + static_cast<float>(b) * mfd;
      const float center = mlf + static_cast<float>(b + 1) * mfd;
      const float right = mlf + static_cast<float>(b + 2) * mfd;
      for (int k = 0; k < kPad / 2; ++k) {
        const float freq =
            static_cast<float>(fft_bin_width) * static_cast<float>(k);
        const float mel =
            1127.0f * std::log(1.0f + freq / 700.0f);
        (void)mel_low_freq;
        (void)center;
        const float up = (mel - left) / (center - left);
        const float down = (right - mel) / (right - center);
        float v = std::min(up, down);
        if (v < 0.0f) v = 0.0f;
        mel_bins[static_cast<size_t>(b) * (kPad / 2 + 1) + k] = v;
      }
    }
  }
  feats->assign(m * kBins, 0.0f);
  std::vector<double> re(kPad), im(kPad);
  std::vector<float> spectrum(kPad / 2 + 1);
  std::vector<float> frame(kWin);
  for (size_t t = 0; t < m; ++t) {
    const float* src = wav + t * kShift;
    // Torch: row mean in float32 then subtract.
    float sum = 0.0f;
    for (int i = 0; i < kWin; ++i) sum += src[i];
    const float mean = sum / static_cast<float>(kWin);
    for (int i = 0; i < kWin; ++i) {
      const float centered = src[i] - mean;
      const float prev = (i == 0) ? centered : (src[i - 1] - mean);
      frame[i] = (centered - 0.97f * prev) * window[i];
    }
    for (int i = 0; i < kWin; ++i) {
      re[i] = frame[i];
      im[i] = 0.0;
    }
    for (int i = kWin; i < kPad; ++i) {
      re[i] = 0.0;
      im[i] = 0.0;
    }
    fft_radix2(re, im);
    for (int k = 0; k < kPad / 2 + 1; ++k) {
      const float mag =
          static_cast<float>(std::sqrt(re[k] * re[k] + im[k] * im[k]));
      spectrum[k] = mag * mag;
    }
    for (int b = 0; b < kBins; ++b) {
      const float* w = mel_bins.data() + static_cast<size_t>(b) * (kPad / 2 + 1);
      float acc = 0.0f;
      for (int k = 0; k < kPad / 2; ++k) acc += spectrum[k] * w[k];
      if (acc < 1.1920928955078125e-07f) acc = 1.1920928955078125e-07f;
      feats->at(t * kBins + b) = std::log(acc);
    }
  }
  // SpkembExtractor: feat -= feat.mean(dim=0, keepdim=True)
  for (int b = 0; b < kBins; ++b) {
    float sum = 0.0f;
    for (size_t t = 0; t < m; ++t) sum += feats->at(t * kBins + b);
    const float mean = sum / static_cast<float>(m);
    for (size_t t = 0; t < m; ++t) feats->at(t * kBins + b) -= mean;
  }
  if (frames_out) *frames_out = m;
  return true;
}

// ------------------------------------------------------------------ ONNX

namespace {

enum class Dt { F32, I64, BOOL };

struct OTensor {
  Dt dt = Dt::F32;
  std::vector<int64_t> dims;
  std::vector<float> f;
  std::vector<int64_t> i;
  std::vector<uint8_t> b;

  size_t numel() const {
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    return dims.empty() ? 1 : n;
  }
  float as_f(size_t k) const {
    if (dt == Dt::F32) return f[k];
    if (dt == Dt::I64) return static_cast<float>(i[k]);
    return b[k] ? 1.0f : 0.0f;
  }
  int64_t as_i(size_t k) const {
    if (dt == Dt::I64) return i[k];
    if (dt == Dt::F32) return static_cast<int64_t>(f[k]);
    return b[k] ? 1 : 0;
  }
  bool as_b(size_t k) const {
    if (dt == Dt::BOOL) return b[k] != 0;
    if (dt == Dt::I64) return i[k] != 0;
    return f[k] != 0.0f;
  }
};

struct PBuf {
  const uint8_t* p;
  size_t n;
  size_t pos = 0;

  bool eof() const { return pos >= n; }
  bool varint(uint64_t* out) {
    uint64_t v = 0;
    int shift = 0;
    while (pos < n && shift < 64) {
      uint8_t c = p[pos++];
      v |= static_cast<uint64_t>(c & 0x7f) << shift;
      if (!(c & 0x80)) {
        *out = v;
        return true;
      }
      shift += 7;
    }
    return false;
  }
  bool tag(uint32_t* field, uint32_t* wire) {
    uint64_t t;
    if (!varint(&t)) return false;
    *field = static_cast<uint32_t>(t >> 3);
    *wire = static_cast<uint32_t>(t & 7);
    return true;
  }
  bool bytes(const uint8_t** out, size_t* len) {
    uint64_t l;
    if (!varint(&l) || pos + l > n) return false;
    *out = p + pos;
    *len = static_cast<size_t>(l);
    pos += static_cast<size_t>(l);
    return true;
  }
  bool skip(uint32_t wire) {
    if (wire == 0) {
      uint64_t v;
      return varint(&v);
    }
    if (wire == 1) {
      if (pos + 8 > n) return false;
      pos += 8;
      return true;
    }
    if (wire == 2) {
      uint64_t l;
      if (!varint(&l) || pos + l > n) return false;
      pos += static_cast<size_t>(l);
      return true;
    }
    if (wire == 5) {
      if (pos + 4 > n) return false;
      pos += 4;
      return true;
    }
    return false;
  }
};

void parse_tensor_proto(const uint8_t* p, size_t len, OTensor* t, bool* ok) {
  *ok = true;
  int dtype = 0;
  std::vector<int64_t> dims;
  std::vector<float> fdata;
  std::vector<int64_t> idata;
  std::vector<uint8_t> raw;
  PBuf b{p, len};
  while (!b.eof()) {
    uint32_t field, wire;
    if (!b.tag(&field, &wire)) {
      *ok = false;
      return;
    }
    if (field == 1) {
      if (wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) { *ok = false; return; }
        PBuf pb{q, ql};
        while (!pb.eof()) {
          uint64_t v;
          if (!pb.varint(&v)) { *ok = false; return; }
          dims.push_back(static_cast<int64_t>(v));
        }
      } else if (wire == 0) {
        uint64_t v;
        if (!b.varint(&v)) { *ok = false; return; }
        dims.push_back(static_cast<int64_t>(v));
      } else {
        if (!b.skip(wire)) { *ok = false; return; }
      }
    } else if (field == 2 && wire == 0) {
      uint64_t v;
      if (!b.varint(&v)) { *ok = false; return; }
      dtype = static_cast<int>(v);
    } else if (field == 4) {
      if (wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) { *ok = false; return; }
        for (size_t k = 0; k + 4 <= ql; k += 4) {
          uint32_t u = rd32(q + k);
          float fv;
          std::memcpy(&fv, &u, 4);
          fdata.push_back(fv);
        }
      } else if (wire == 5) {
        if (b.pos + 4 > b.n) { *ok = false; return; }
        uint32_t u = rd32(b.p + b.pos);
        b.pos += 4;
        float fv;
        std::memcpy(&fv, &u, 4);
        fdata.push_back(fv);
      } else {
        if (!b.skip(wire)) { *ok = false; return; }
      }
    } else if (field == 5 || field == 7) {
      if (wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) { *ok = false; return; }
        PBuf pb{q, ql};
        while (!pb.eof()) {
          uint64_t v;
          if (!pb.varint(&v)) { *ok = false; return; }
          idata.push_back(static_cast<int64_t>(v));
        }
      } else if (wire == 0) {
        uint64_t v;
        if (!b.varint(&v)) { *ok = false; return; }
        idata.push_back(static_cast<int64_t>(v));
      } else {
        if (!b.skip(wire)) { *ok = false; return; }
      }
    } else if (field == 9 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) { *ok = false; return; }
      raw.assign(q, q + ql);
    } else {
      if (!b.skip(wire)) { *ok = false; return; }
    }
  }
  t->dims = std::move(dims);
  size_t nel = 1;
  for (int64_t d : t->dims) nel *= static_cast<size_t>(d);
  if (t->dims.empty()) nel = 1;
  if (dtype == 1) {
    t->dt = Dt::F32;
    t->f.resize(nel);
    if (!raw.empty()) {
      if (raw.size() != nel * 4) { *ok = false; return; }
      for (size_t k = 0; k < nel; ++k) {
        uint32_t u = rd32(raw.data() + k * 4);
        std::memcpy(&t->f[k], &u, 4);
      }
    } else {
      if (fdata.size() < nel) { *ok = false; return; }
      for (size_t k = 0; k < nel; ++k) t->f[k] = fdata[k];
    }
  } else if (dtype == 7) {
    t->dt = Dt::I64;
    t->i.resize(nel);
    if (!raw.empty()) {
      if (raw.size() != nel * 8) { *ok = false; return; }
      for (size_t k = 0; k < nel; ++k)
        t->i[k] = static_cast<int64_t>(rd64(raw.data() + k * 8));
    } else {
      if (idata.size() < nel) { *ok = false; return; }
      for (size_t k = 0; k < nel; ++k) t->i[k] = idata[k];
    }
  } else if (dtype == 9) {
    t->dt = Dt::BOOL;
    t->b.resize(nel);
    if (!raw.empty()) {
      for (size_t k = 0; k < nel && k < raw.size(); ++k)
        t->b[k] = raw[k] ? 1 : 0;
    } else {
      for (size_t k = 0; k < nel && k < idata.size(); ++k)
        t->b[k] = idata[k] ? 1 : 0;
    }
  } else {
    *ok = false;
  }
}

struct OAttr {
  float f = 0.0f;
  int64_t i = 0;
  std::vector<float> fs;
  std::vector<int64_t> is;
  std::string s;
  OTensor t;
  bool has_t = false;
};

void parse_attribute(const uint8_t* p, size_t len,
                     std::unordered_map<std::string, OAttr>* out,
                     bool* ok) {
  *ok = true;
  std::string name;
  OAttr a;
  PBuf b{p, len};
  while (!b.eof()) {
    uint32_t field, wire;
    if (!b.tag(&field, &wire)) { *ok = false; return; }
    if (field == 1 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) { *ok = false; return; }
      name.assign(reinterpret_cast<const char*>(q), ql);
    } else if (field == 2 && wire == 5) {
      if (b.pos + 4 > b.n) { *ok = false; return; }
      uint32_t u = rd32(b.p + b.pos);
      b.pos += 4;
      std::memcpy(&a.f, &u, 4);
    } else if (field == 3 && wire == 0) {
      uint64_t v;
      if (!b.varint(&v)) { *ok = false; return; }
      a.i = static_cast<int64_t>(v);
    } else if (field == 4 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) { *ok = false; return; }
      a.s.assign(reinterpret_cast<const char*>(q), ql);
    } else if (field == 5 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) { *ok = false; return; }
      bool tok = true;
      parse_tensor_proto(q, ql, &a.t, &tok);
      a.has_t = tok;
      if (!tok) { *ok = false; return; }
    } else if (field == 7) {
      if (wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) { *ok = false; return; }
        for (size_t k = 0; k + 4 <= ql; k += 4) {
          uint32_t u = rd32(q + k);
          float fv;
          std::memcpy(&fv, &u, 4);
          a.fs.push_back(fv);
        }
      } else if (wire == 5) {
        if (b.pos + 4 > b.n) { *ok = false; return; }
        uint32_t u = rd32(b.p + b.pos);
        b.pos += 4;
        float fv;
        std::memcpy(&fv, &u, 4);
        a.fs.push_back(fv);
      } else {
        if (!b.skip(wire)) { *ok = false; return; }
      }
    } else if (field == 8) {
      if (wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) { *ok = false; return; }
        PBuf pb{q, ql};
        while (!pb.eof()) {
          uint64_t v;
          if (!pb.varint(&v)) { *ok = false; return; }
          a.is.push_back(static_cast<int64_t>(v));
        }
      } else if (wire == 0) {
        uint64_t v;
        if (!b.varint(&v)) { *ok = false; return; }
        a.is.push_back(static_cast<int64_t>(v));
      } else {
        if (!b.skip(wire)) { *ok = false; return; }
      }
    } else {
      if (!b.skip(wire)) { *ok = false; return; }
    }
  }
  if (!name.empty()) (*out)[name] = std::move(a);
}

struct ONode {
  std::string op;
  std::string name;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::unordered_map<std::string, OAttr> attrs;
};

struct OGraph {
  std::vector<ONode> nodes;
  std::unordered_map<std::string, OTensor> initializers;
  std::string input_name;
};

bool parse_node(const uint8_t* p, size_t len, ONode* n, std::string* err) {
  PBuf b{p, len};
  while (!b.eof()) {
    uint32_t field, wire;
    if (!b.tag(&field, &wire)) return fail(err, "onnx bad node");
    if ((field == 1 || field == 2 || field == 3 || field == 4) && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return fail(err, "onnx bad node string");
      std::string s(reinterpret_cast<const char*>(q), ql);
      if (field == 1) n->inputs.push_back(std::move(s));
      else if (field == 2) n->outputs.push_back(std::move(s));
      else if (field == 3) n->name = std::move(s);
      else n->op = std::move(s);
    } else if (field == 5 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return fail(err, "onnx bad attr");
      bool ok = true;
      parse_attribute(q, ql, &n->attrs, &ok);
      if (!ok) return fail(err, "onnx bad attribute");
    } else {
      if (!b.skip(wire)) return fail(err, "onnx bad node field");
    }
  }
  return true;
}

bool parse_value_info_name(const uint8_t* p, size_t len, std::string* name) {
  PBuf b{p, len};
  while (!b.eof()) {
    uint32_t field, wire;
    if (!b.tag(&field, &wire)) return false;
    if (field == 1 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return false;
      name->assign(reinterpret_cast<const char*>(q), ql);
      return true;
    }
    if (!b.skip(wire)) return false;
  }
  return false;
}

bool parse_onnx(const std::string& path, OGraph* g, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail(err, "cannot open onnx " + path);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
  // ModelProto.graph = field 7 message.
  const uint8_t* gp = nullptr;
  size_t gl = 0;
  {
    PBuf b{data.data(), data.size()};
    while (!b.eof()) {
      uint32_t field, wire;
      if (!b.tag(&field, &wire)) return fail(err, "onnx bad model proto");
      if (field == 7 && wire == 2) {
        const uint8_t* q;
        size_t ql;
        if (!b.bytes(&q, &ql)) return fail(err, "onnx bad graph");
        gp = q;
        gl = ql;
      } else if (!b.skip(wire)) {
        return fail(err, "onnx bad model field");
      }
    }
  }
  if (!gp) return fail(err, "onnx model has no graph");
  PBuf b{gp, gl};
  while (!b.eof()) {
    uint32_t field, wire;
    if (!b.tag(&field, &wire)) return fail(err, "onnx bad graph proto");
    if (field == 1 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return fail(err, "onnx bad node");
      ONode n;
      if (!parse_node(q, ql, &n, err)) return false;
      g->nodes.push_back(std::move(n));
    } else if (field == 5 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return fail(err, "onnx bad initializer");
      // TensorProto name is field 8; parse name alongside values.
      PBuf tb{q, ql};
      std::string tname;
      const uint8_t* np = nullptr;
      size_t nl = 0;
      while (!tb.eof()) {
        uint32_t tf, tw;
        if (!tb.tag(&tf, &tw)) return fail(err, "onnx bad initializer");
        if (tf == 8 && tw == 2) {
          const uint8_t* s;
          size_t sl;
          if (!tb.bytes(&s, &sl)) return fail(err, "onnx bad tensor name");
          tname.assign(reinterpret_cast<const char*>(s), sl);
        } else if (!tb.skip(tw)) {
          return fail(err, "onnx bad initializer field");
        }
      }
      (void)np;
      (void)nl;
      if (tname.empty()) return fail(err, "onnx initializer without name");
      OTensor t;
      bool ok = true;
      parse_tensor_proto(q, ql, &t, &ok);
      if (!ok) return fail(err, "onnx unsupported initializer " + tname);
      g->initializers[tname] = std::move(t);
    } else if (field == 11 && wire == 2) {
      const uint8_t* q;
      size_t ql;
      if (!b.bytes(&q, &ql)) return fail(err, "onnx bad graph input");
      std::string nm;
      if (parse_value_info_name(q, ql, &nm) && g->input_name.empty())
        g->input_name = nm;
    } else {
      if (!b.skip(wire)) return fail(err, "onnx bad graph field");
    }
  }
  if (g->input_name.empty()) return fail(err, "onnx graph has no input");
  return true;
}

// --------------------------------------------------------- tensor helpers

std::vector<int64_t> bcast_dims(const std::vector<int64_t>& a,
                                const std::vector<int64_t>& b) {
  const size_t r = std::max(a.size(), b.size());
  std::vector<int64_t> out(r, 1);
  for (size_t i = 0; i < r; ++i) {
    int64_t da = i < r - a.size() ? 1 : a[i - (r - a.size())];
    int64_t db = i < r - b.size() ? 1 : b[i - (r - b.size())];
    out[i] = da == 1 ? db : (db == 1 ? da : da);
  }
  return out;
}

void row_strides(const std::vector<int64_t>& dims,
                 std::vector<int64_t>* st) {
  st->assign(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i)
    (*st)[i] = (*st)[i + 1] * dims[i + 1];
}

size_t bcast_offset(size_t idx, const std::vector<int64_t>& out_dims,
                    const std::vector<int64_t>& in_dims) {
  if (in_dims == out_dims) return idx;
  if (in_dims.empty()) return 0;
  const size_t orank = out_dims.size(), irank = in_dims.size();
  std::vector<int64_t> ost, ist;
  row_strides(out_dims, &ost);
  row_strides(in_dims, &ist);
  size_t off = 0;
  for (size_t a = 0; a < irank; ++a) {
    const size_t oa = orank - irank + a;
    const int64_t c = static_cast<int64_t>((idx / ost[oa]) % out_dims[oa]);
    if (in_dims[a] != 1) off += static_cast<size_t>(c) * ist[a];
  }
  return off;
}

void make_zeros(OTensor* t, Dt dt, std::vector<int64_t> dims) {
  t->dt = dt;
  t->dims = std::move(dims);
  const size_t n = t->numel();
  t->f.clear();
  t->i.clear();
  t->b.clear();
  if (dt == Dt::F32) t->f.assign(n, 0.0f);
  else if (dt == Dt::I64) t->i.assign(n, 0);
  else t->b.assign(n, 0);
}

const OAttr* attr_find(const ONode& n, const char* k) {
  auto it = n.attrs.find(k);
  return it == n.attrs.end() ? nullptr : &it->second;
}

int64_t attr_i(const ONode& n, const char* k, int64_t def) {
  const OAttr* a = attr_find(n, k);
  return a ? a->i : def;
}

float attr_f(const ONode& n, const char* k, float def) {
  const OAttr* a = attr_find(n, k);
  return a ? a->f : def;
}

std::vector<int64_t> attr_is(const ONode& n, const char* k,
                             const std::vector<int64_t>& def = {}) {
  const OAttr* a = attr_find(n, k);
  return a ? a->is : def;
}

std::vector<int64_t> tensor_i64_values(const OTensor& t) {
  std::vector<int64_t> v(t.numel());
  for (size_t k = 0; k < v.size(); ++k) v[k] = t.as_i(k);
  return v;
}

int64_t norm_axis(int64_t a, size_t rank) {
  if (a < 0) a += static_cast<int64_t>(rank);
  return a;
}

bool eval_binary(const std::string& op, const OTensor& a, const OTensor& b,
                 OTensor* out, std::string* err) {
  const std::vector<int64_t> od = bcast_dims(a.dims, b.dims);
  const size_t n = [&]() {
    size_t z = 1;
    for (int64_t d : od) z *= static_cast<size_t>(d);
    return od.empty() ? 1 : z;
  }();
  Dt dt = a.dt == Dt::F32 || b.dt == Dt::F32 ? Dt::F32 : a.dt;
  if (op == "Equal") dt = Dt::BOOL;
  make_zeros(out, dt, od);
  for (size_t k = 0; k < n; ++k) {
    const size_t ia = bcast_offset(k, od, a.dims);
    const size_t ib = bcast_offset(k, od, b.dims);
    if (op == "Equal") {
      if (a.dt == Dt::I64 || b.dt == Dt::I64)
        out->b[k] = (a.as_i(ia) == b.as_i(ib)) ? 1 : 0;
      else
        out->b[k] = (a.as_f(ia) == b.as_f(ib)) ? 1 : 0;
    } else if (dt == Dt::I64) {
      const int64_t x = a.as_i(ia), y = b.as_i(ib);
      if (op == "Add") out->i[k] = x + y;
      else if (op == "Sub") out->i[k] = x - y;
      else if (op == "Mul") out->i[k] = x * y;
      else if (op == "Div") out->i[k] = y ? x / y : 0;
      else return fail(err, "onnx unsupported int binary " + op);
    } else {
      const float x = a.as_f(ia), y = b.as_f(ib);
      if (op == "Add") out->f[k] = x + y;
      else if (op == "Sub") out->f[k] = x - y;
      else if (op == "Mul") out->f[k] = x * y;
      else if (op == "Div") out->f[k] = x / y;
      else return fail(err, "onnx unsupported float binary " + op);
    }
  }
  return true;
}

bool eval_node(const ONode& nd, std::unordered_map<std::string, OTensor>& env,
               std::string* err) {
  auto get = [&](size_t k) -> const OTensor* {
    if (k >= nd.inputs.size() || nd.inputs[k].empty()) return nullptr;
    auto it = env.find(nd.inputs[k]);
    if (it == env.end()) return nullptr;
    return &it->second;
  };
  const std::string& op = nd.op;
  if (op == "Constant") {
    const OAttr* a = attr_find(nd, "value");
    if (!a || !a->has_t) return fail(err, "onnx Constant without value");
    if (nd.outputs.empty()) return true;
    env[nd.outputs[0]] = a->t;
    return true;
  }
  const OTensor* a = get(0);
  if (!a) return fail(err, "onnx missing input 0 for " + op + " " + nd.name);
  if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" ||
      op == "Equal") {
    const OTensor* b = get(1);
    if (!b) return fail(err, "onnx missing input 1 for " + op);
    OTensor o;
    if (!eval_binary(op, *a, *b, &o, err)) return false;
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Relu" || op == "Sigmoid" || op == "Sqrt") {
    OTensor o;
    make_zeros(&o, a->dt, a->dims);
    const size_t n = a->numel();
    if (op == "Relu") {
      for (size_t k = 0; k < n; ++k)
        o.f[k] = a->as_f(k) > 0.0f ? a->as_f(k) : 0.0f;
    } else if (op == "Sigmoid") {
      for (size_t k = 0; k < n; ++k)
        o.f[k] = 1.0f / (1.0f + std::exp(-a->as_f(k)));
    } else {
      for (size_t k = 0; k < n; ++k) o.f[k] = std::sqrt(a->as_f(k));
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Cast") {
    const int64_t to = attr_i(nd, "to", 1);
    OTensor o;
    const Dt od = to == 1 ? Dt::F32 : (to == 7 ? Dt::I64 : Dt::BOOL);
    make_zeros(&o, od, a->dims);
    const size_t n = a->numel();
    for (size_t k = 0; k < n; ++k) {
      if (od == Dt::F32) o.f[k] = a->as_f(k);
      else if (od == Dt::I64) o.i[k] = a->as_i(k);
      else o.b[k] = a->as_b(k) ? 1 : 0;
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Shape") {
    OTensor o;
    make_zeros(&o, Dt::I64, {static_cast<int64_t>(a->dims.size())});
    for (size_t k = 0; k < a->dims.size(); ++k) o.i[k] = a->dims[k];
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Gather") {
    const OTensor* idx = get(1);
    if (!idx) return fail(err, "onnx Gather missing indices");
    const int64_t axis = norm_axis(attr_i(nd, "axis", 0), a->dims.size());
    if (axis < 0 || axis >= static_cast<int64_t>(a->dims.size()))
      return fail(err, "onnx Gather bad axis");
    const size_t outer = [&]() {
      size_t z = 1;
      for (int64_t k = 0; k < axis; ++k) z *= static_cast<size_t>(a->dims[k]);
      return z;
    }();
    const size_t inner = [&]() {
      size_t z = 1;
      for (size_t k = axis + 1; k < a->dims.size(); ++k)
        z *= static_cast<size_t>(a->dims[k]);
      return z;
    }();
    const size_t axis_dim = static_cast<size_t>(a->dims[axis]);
    const size_t ni = idx->numel();
    std::vector<int64_t> od;
    for (int64_t k = 0; k < axis; ++k) od.push_back(a->dims[k]);
    for (int64_t d : idx->dims) od.push_back(d);
    for (size_t k = axis + 1; k < a->dims.size(); ++k)
      od.push_back(a->dims[k]);
    OTensor o;
    make_zeros(&o, a->dt, od);
    for (size_t ou = 0; ou < outer; ++ou) {
      for (size_t k = 0; k < ni; ++k) {
        int64_t v = idx->as_i(k);
        if (v < 0) v += static_cast<int64_t>(axis_dim);
        if (v < 0 || v >= static_cast<int64_t>(axis_dim))
          return fail(err, "onnx Gather index out of range");
        for (size_t in = 0; in < inner; ++in) {
          const size_t dst = ((ou * ni + k) * inner) + in;
          const size_t src =
              ((ou * axis_dim + static_cast<size_t>(v)) * inner) + in;
          if (a->dt == Dt::F32) o.f[dst] = a->f[src];
          else if (a->dt == Dt::I64) o.i[dst] = a->i[src];
          else o.b[dst] = a->b[src];
        }
      }
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Unsqueeze") {
    const OTensor* axes = get(1);
    if (!axes) return fail(err, "onnx Unsqueeze missing axes");
    std::vector<int64_t> ax = tensor_i64_values(*axes);
    const size_t out_rank = a->dims.size() + ax.size();
    std::vector<int64_t> od = a->dims;
    for (int64_t& x : ax) {
      x = norm_axis(x, out_rank);
      if (x < 0 || x > static_cast<int64_t>(out_rank))
        return fail(err, "onnx Unsqueeze bad axis");
      od.insert(od.begin() + x, 1);
    }
    OTensor o = *a;
    o.dims = std::move(od);
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Squeeze") {
    std::vector<int64_t> ax;
    const OTensor* axes = get(1);
    if (axes) ax = tensor_i64_values(*axes);
    std::vector<int64_t> od;
    if (ax.empty()) {
      for (int64_t d : a->dims)
        if (d != 1) od.push_back(d);
    } else {
      std::vector<bool> drop(a->dims.size(), false);
      for (int64_t x : ax) {
        x = norm_axis(x, a->dims.size());
        if (x < 0 || x >= static_cast<int64_t>(a->dims.size()) ||
            a->dims[x] != 1)
          return fail(err, "onnx Squeeze bad axis");
        drop[x] = true;
      }
      for (size_t k = 0; k < a->dims.size(); ++k)
        if (!drop[k]) od.push_back(a->dims[k]);
    }
    OTensor o = *a;
    o.dims = std::move(od);
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Reshape") {
    const OTensor* shape = get(1);
    if (!shape) return fail(err, "onnx Reshape missing shape");
    std::vector<int64_t> target = tensor_i64_values(*shape);
    const bool allowzero = attr_i(nd, "allowzero", 0) != 0;
    size_t total = a->numel();
    size_t known = 1;
    int neg = -1;
    for (size_t k = 0; k < target.size(); ++k) {
      if (target[k] == -1) {
        if (neg >= 0) return fail(err, "onnx Reshape multiple -1");
        neg = static_cast<int>(k);
      } else if (target[k] == 0 && !allowzero) {
        if (k >= a->dims.size()) return fail(err, "onnx Reshape bad zero");
        target[k] = a->dims[k];
        known *= static_cast<size_t>(target[k]);
      } else {
        known *= static_cast<size_t>(target[k]);
      }
    }
    if (neg >= 0) {
      if (known == 0 || total % known) return fail(err, "onnx Reshape bad -1");
      target[neg] = static_cast<int64_t>(total / known);
    }
    OTensor o = *a;
    o.dims = target;
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Expand") {
    const OTensor* shape = get(1);
    if (!shape) return fail(err, "onnx Expand missing shape");
    const std::vector<int64_t> target = tensor_i64_values(*shape);
    const std::vector<int64_t> od = bcast_dims(a->dims, target);
    OTensor o;
    make_zeros(&o, a->dt, od);
    const size_t n = o.numel();
    for (size_t k = 0; k < n; ++k) {
      const size_t s = bcast_offset(k, od, a->dims);
      if (a->dt == Dt::F32) o.f[k] = a->f[s];
      else if (a->dt == Dt::I64) o.i[k] = a->i[s];
      else o.b[k] = a->b[s];
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Slice") {
    const OTensor* st = get(1);
    const OTensor* en = get(2);
    if (!st || !en) return fail(err, "onnx Slice missing starts/ends");
    const std::vector<int64_t> starts = tensor_i64_values(*st);
    const std::vector<int64_t> ends = tensor_i64_values(*en);
    std::vector<int64_t> axes = get(3) ? tensor_i64_values(*get(3)) : starts;
    std::vector<int64_t> steps =
        get(4) ? tensor_i64_values(*get(4)) : std::vector<int64_t>(starts.size(), 1);
    if (axes.size() != starts.size()) return fail(err, "onnx Slice axes size");
    const size_t rank = a->dims.size();
    std::vector<std::vector<int64_t>> indices(rank);
    for (size_t d = 0; d < rank; ++d) {
      indices[d].resize(static_cast<size_t>(a->dims[d]));
      std::iota(indices[d].begin(), indices[d].end(), 0);
    }
    for (size_t k = 0; k < axes.size(); ++k) {
      int64_t ax = norm_axis(axes[k], rank);
      if (ax < 0 || ax >= static_cast<int64_t>(rank))
        return fail(err, "onnx Slice bad axis");
      const int64_t dim = a->dims[ax];
      const int64_t step = steps[k] == 0 ? 1 : steps[k];
      int64_t s = starts[k], e = ends[k];
      if (s < 0) s += dim;
      if (e < 0) e += dim;
      std::vector<int64_t> vals;
      if (step > 0) {
        s = std::clamp(s, int64_t(0), dim);
        e = std::clamp(e, int64_t(0), dim);
        for (int64_t q = s; q < e; q += step) vals.push_back(q);
      } else {
        s = std::clamp(s, int64_t(-1), dim - 1);
        e = std::clamp(e, int64_t(-1), dim - 1);
        for (int64_t q = s; q > e; q += step) vals.push_back(q);
      }
      indices[ax] = std::move(vals);
    }
    std::vector<int64_t> od(rank);
    for (size_t d = 0; d < rank; ++d)
      od[d] = static_cast<int64_t>(indices[d].size());
    OTensor o;
    make_zeros(&o, a->dt, od);
    std::vector<int64_t> ist;
    row_strides(a->dims, &ist);
    const size_t on = o.numel();
    std::vector<int64_t> coords(rank, 0);
    for (size_t k = 0; k < on; ++k) {
      size_t rem = k;
      for (size_t d = 0; d < rank; ++d) {
        const size_t dd = static_cast<size_t>(od[d]);
        coords[d] = static_cast<int64_t>((rem / (on / dd == 0 ? 1 : 1)) % dd);
        rem = 0;
      }
      // compute row-major input offset
      size_t oi = 0;
      {
        size_t tmp = k;
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
          const size_t dd = static_cast<size_t>(od[d]);
          const size_t c = tmp % dd;
          tmp /= dd;
          oi += static_cast<size_t>(indices[d][c]) *
                static_cast<size_t>(ist[d]);
        }
      }
      if (a->dt == Dt::F32) o.f[k] = a->f[oi];
      else if (a->dt == Dt::I64) o.i[k] = a->i[oi];
      else o.b[k] = a->b[oi];
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Concat") {
    const int64_t axis = norm_axis(attr_i(nd, "axis", 0), a->dims.size());
    if (axis < 0 || axis >= static_cast<int64_t>(a->dims.size()))
      return fail(err, "onnx Concat bad axis");
    std::vector<const OTensor*> ins;
    for (const auto& nm : nd.inputs) {
      auto it = env.find(nm);
      if (it == env.end()) return fail(err, "onnx Concat missing input");
      ins.push_back(&it->second);
    }
    std::vector<int64_t> od = ins[0]->dims;
    od[axis] = 0;
    for (const OTensor* t : ins) od[axis] += t->dims[axis];
    const size_t outer = [&]() {
      size_t z = 1;
      for (int64_t k = 0; k < axis; ++k) z *= static_cast<size_t>(a->dims[k]);
      return z;
    }();
    const size_t inner = [&]() {
      size_t z = 1;
      for (size_t k = axis + 1; k < a->dims.size(); ++k)
        z *= static_cast<size_t>(a->dims[k]);
      return z;
    }();
    OTensor o;
    make_zeros(&o, ins[0]->dt, od);
    size_t dst_axis = 0;
    size_t dst_axis_total = static_cast<size_t>(od[axis]);
    for (const OTensor* t : ins) {
      const size_t src_axis = static_cast<size_t>(t->dims[axis]);
      for (size_t ou = 0; ou < outer; ++ou) {
        for (size_t ai = 0; ai < src_axis; ++ai) {
          for (size_t in = 0; in < inner; ++in) {
            const size_t src = ((ou * src_axis + ai) * inner) + in;
            const size_t dst =
                ((ou * dst_axis_total + dst_axis + ai) * inner) + in;
            if (o.dt == Dt::F32) o.f[dst] = t->f[src];
            else if (o.dt == Dt::I64) o.i[dst] = t->i[src];
            else o.b[dst] = t->b[src];
          }
        }
      }
      dst_axis += src_axis;
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Where") {
    const OTensor* c = get(0);
    const OTensor* x = get(1);
    const OTensor* y = get(2);
    if (!c || !x || !y) return fail(err, "onnx Where missing input");
    std::vector<int64_t> od = bcast_dims(bcast_dims(c->dims, x->dims), y->dims);
    OTensor o;
    make_zeros(&o, x->dt, od);
    const size_t n = o.numel();
    for (size_t k = 0; k < n; ++k) {
      const size_t ic = bcast_offset(k, od, c->dims);
      const bool cond = c->as_b(ic);
      const OTensor* src = cond ? x : y;
      const size_t is = bcast_offset(k, od, src->dims);
      if (o.dt == Dt::F32) o.f[k] = src->as_f(is);
      else if (o.dt == Dt::I64) o.i[k] = src->as_i(is);
      else o.b[k] = src->as_b(is) ? 1 : 0;
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "ConstantOfShape") {
    const std::vector<int64_t> od = tensor_i64_values(*a);
    OTensor o;
    Dt dt = Dt::F32;
    float fv = 0.0f;
    int64_t iv = 0;
    const OAttr* va = attr_find(nd, "value");
    if (va && va->has_t) {
      dt = va->t.dt;
      if (dt == Dt::F32) fv = va->t.f.empty() ? 0.0f : va->t.f[0];
      if (dt == Dt::I64) iv = va->t.i.empty() ? 0 : va->t.i[0];
    }
    make_zeros(&o, dt, od);
    if (dt == Dt::F32) std::fill(o.f.begin(), o.f.end(), fv);
    else if (dt == Dt::I64) std::fill(o.i.begin(), o.i.end(), iv);
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Transpose") {
    std::vector<int64_t> perm = attr_is(nd, "perm");
    const size_t rank = a->dims.size();
    if (perm.empty())
      for (size_t k = 0; k < rank; ++k)
        perm.push_back(static_cast<int64_t>(rank - 1 - k));
    if (perm.size() != rank) return fail(err, "onnx Transpose bad perm");
    std::vector<int64_t> od(rank);
    for (size_t k = 0; k < rank; ++k) od[k] = a->dims[perm[k]];
    OTensor o;
    make_zeros(&o, a->dt, od);
    std::vector<int64_t> ist;
    row_strides(a->dims, &ist);
    const size_t on = o.numel();
    for (size_t k = 0; k < on; ++k) {
      size_t tmp = k;
      size_t src = 0;
      std::vector<int64_t> oc(rank);
      for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        oc[d] = static_cast<int64_t>(tmp % static_cast<size_t>(od[d]));
        tmp /= static_cast<size_t>(od[d]);
      }
      for (size_t d = 0; d < rank; ++d)
        src += static_cast<size_t>(oc[d]) *
               static_cast<size_t>(ist[perm[d]]);
      if (a->dt == Dt::F32) o.f[k] = a->f[src];
      else if (a->dt == Dt::I64) o.i[k] = a->i[src];
      else o.b[k] = a->b[src];
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Pad") {
    const OTensor* pads = get(1);
    if (!pads) return fail(err, "onnx Pad missing pads");
    const std::vector<int64_t> pv = tensor_i64_values(*pads);
    const size_t rank = a->dims.size();
    if (pv.size() != rank * 2) return fail(err, "onnx Pad bad pads");
    bool allzero = true;
    for (int64_t v : pv) allzero = allzero && v == 0;
    if (allzero) {
      env[nd.outputs[0]] = *a;
      return true;
    }
    std::vector<int64_t> od(rank);
    for (size_t d = 0; d < rank; ++d)
      od[d] = a->dims[d] + pv[d] + pv[rank + d];
    float cval = 0.0f;
    if (const OTensor* cv = get(2)) cval = cv->as_f(0);
    OTensor o;
    make_zeros(&o, a->dt, od);
    if (o.dt == Dt::F32) std::fill(o.f.begin(), o.f.end(), cval);
    std::vector<int64_t> ist;
    row_strides(a->dims, &ist);
    const size_t on = o.numel();
    for (size_t k = 0; k < on; ++k) {
      size_t tmp = k;
      bool inside = true;
      size_t src = 0;
      for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        const size_t c = tmp % static_cast<size_t>(od[d]);
        tmp /= static_cast<size_t>(od[d]);
        const int64_t ic = static_cast<int64_t>(c) - pv[d];
        if (ic < 0 || ic >= a->dims[d]) {
          inside = false;
          break;
        }
        src += static_cast<size_t>(ic) * static_cast<size_t>(ist[d]);
      }
      if (inside) {
        if (a->dt == Dt::F32) o.f[k] = a->f[src];
        else if (a->dt == Dt::I64) o.i[k] = a->i[src];
        else o.b[k] = a->b[src];
      }
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "ReduceMean" || op == "ReduceProd") {
    std::vector<int64_t> axes = attr_is(nd, "axes");
    const bool keepdims = attr_i(nd, "keepdims", 1) != 0;
    const size_t rank = a->dims.size();
    if (axes.empty()) {
      for (size_t d = 0; d < rank; ++d) axes.push_back(static_cast<int64_t>(d));
    }
    std::vector<bool> red(rank, false);
    for (int64_t x : axes) {
      x = norm_axis(x, rank);
      if (x < 0 || x >= static_cast<int64_t>(rank))
        return fail(err, "onnx Reduce bad axes");
      red[x] = true;
    }
    std::vector<int64_t> od;
    for (size_t d = 0; d < rank; ++d) {
      if (!red[d]) od.push_back(a->dims[d]);
      else if (keepdims) od.push_back(1);
    }
    OTensor o;
    make_zeros(&o, a->dt, od);
    size_t nred = 1;
    for (size_t d = 0; d < rank; ++d)
      if (red[d]) nred *= static_cast<size_t>(a->dims[d]);
    std::vector<int64_t> ist, ost;
    row_strides(a->dims, &ist);
    row_strides(od, &ost);
    const size_t on = o.numel();
    const size_t in_n = a->numel();
    // Map each input axis to its output axis (or -1 if reduced).
    std::vector<int> out_axis(rank, -1);
    {
      int oa = 0;
      for (size_t d = 0; d < rank; ++d)
        if (!red[d]) out_axis[d] = oa++;
    }
    if (op == "ReduceMean") {
      std::fill(o.f.begin(), o.f.end(), 0.0f);
      for (size_t k = 0; k < in_n; ++k) {
        size_t tmp = k;
        size_t oi = 0;
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
          const size_t c = tmp % static_cast<size_t>(a->dims[d]);
          tmp /= static_cast<size_t>(a->dims[d]);
          if (out_axis[d] >= 0)
            oi += c * static_cast<size_t>(ost[out_axis[d]]);
        }
        o.f[oi] += a->as_f(k);
      }
      for (size_t k = 0; k < on; ++k)
        o.f[k] /= static_cast<float>(nred);
    } else {
      std::fill(o.i.begin(), o.i.end(), int64_t(1));
      for (size_t k = 0; k < in_n; ++k) {
        size_t tmp = k;
        size_t oi = 0;
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
          const size_t c = tmp % static_cast<size_t>(a->dims[d]);
          tmp /= static_cast<size_t>(a->dims[d]);
          if (out_axis[d] >= 0)
            oi += c * static_cast<size_t>(ost[out_axis[d]]);
        }
        o.i[oi] *= a->as_i(k);
      }
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "Conv") {
    const OTensor* w = get(1);
    if (!w) return fail(err, "onnx Conv missing weight");
    const OTensor* bi = get(2);
    const size_t srank = a->dims.size() - 2;
    if (srank != 1 && srank != 2) return fail(err, "onnx Conv rank unsupported");
    std::vector<int64_t> strides = attr_is(nd, "strides", std::vector<int64_t>(srank, 1));
    std::vector<int64_t> pads = attr_is(nd, "pads", std::vector<int64_t>(srank * 2, 0));
    std::vector<int64_t> dils = attr_is(nd, "dilations", std::vector<int64_t>(srank, 1));
    const int64_t group = attr_i(nd, "group", 1);
    if (strides.size() != srank || pads.size() != srank * 2 ||
        dils.size() != srank)
      return fail(err, "onnx Conv attr sizes");
    const int64_t N = a->dims[0], Cin = a->dims[1];
    const int64_t Cout = w->dims[0];
    if (Cout % group || Cin % group)
      return fail(err, "onnx Conv group mismatch");
    const int64_t cin_g = Cin / group;
    const int64_t cout_g = Cout / group;
    std::vector<int64_t> od = {N, Cout};
    for (size_t d = 0; d < srank; ++d) {
      const int64_t in = a->dims[2 + d];
      const int64_t k = w->dims[2 + d];
      const int64_t num = in + pads[d] + pads[srank + d] -
                          dils[d] * (k - 1) - 1;
      if (num < 0) return fail(err, "onnx Conv empty output");
      od.push_back(num / strides[d] + 1);
    }
    OTensor o;
    make_zeros(&o, Dt::F32, od);
    if (srank == 1) {
      const int64_t inL = a->dims[2], kL = w->dims[2], outL = od[2];
      for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < Cout; ++oc) {
          const int64_t g = oc / cout_g;
          const float bv = bi ? bi->as_f(oc) : 0.0f;
          for (int64_t q = 0; q < outL; ++q) {
            float acc = bv;
            for (int64_t ig = 0; ig < cin_g; ++ig) {
              const int64_t ic = g * cin_g + ig;
              const float* xp =
                  a->f.data() + (static_cast<size_t>(n * Cin + ic) * inL);
              const float* wp =
                  w->f.data() + static_cast<size_t>((oc * cin_g + ig) * kL);
              for (int64_t k = 0; k < kL; ++k) {
                const int64_t ip = q * strides[0] + k * dils[0] - pads[0];
                if (ip >= 0 && ip < inL) acc += xp[ip] * wp[k];
              }
            }
            o.f[static_cast<size_t>((n * Cout + oc) * outL + q)] = acc;
          }
        }
      }
    } else {
      const int64_t inH = a->dims[2], inW = a->dims[3];
      const int64_t kH = w->dims[2], kW = w->dims[3];
      const int64_t outH = od[2], outW = od[3];
      for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < Cout; ++oc) {
          const int64_t g = oc / cout_g;
          const float bv = bi ? bi->as_f(oc) : 0.0f;
          for (int64_t oh = 0; oh < outH; ++oh) {
            for (int64_t ow = 0; ow < outW; ++ow) {
              float acc = bv;
              for (int64_t ig = 0; ig < cin_g; ++ig) {
                const int64_t ic = g * cin_g + ig;
                const float* xp =
                    a->f.data() +
                    (static_cast<size_t>(n * Cin + ic) * inH * inW);
                const float* wp =
                    w->f.data() +
                    static_cast<size_t>((oc * cin_g + ig) * kH * kW);
                for (int64_t kh = 0; kh < kH; ++kh) {
                  const int64_t ih =
                      oh * strides[0] + kh * dils[0] - pads[0];
                  if (ih < 0 || ih >= inH) continue;
                  for (int64_t kw = 0; kw < kW; ++kw) {
                    const int64_t iw =
                        ow * strides[1] + kw * dils[1] - pads[1];
                    if (iw < 0 || iw >= inW) continue;
                    acc += xp[ih * inW + iw] * wp[kh * kW + kw];
                  }
                }
              }
              o.f[static_cast<size_t>(((n * Cout + oc) * outH + oh) * outW +
                                     ow)] = acc;
            }
          }
        }
      }
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "AveragePool") {
    const size_t srank = a->dims.size() - 2;
    if (srank != 1 && srank != 2)
      return fail(err, "onnx AveragePool rank unsupported");
    std::vector<int64_t> k = attr_is(nd, "kernel_shape");
    std::vector<int64_t> strides = attr_is(nd, "strides", std::vector<int64_t>(srank, 1));
    std::vector<int64_t> pads = attr_is(nd, "pads", std::vector<int64_t>(srank * 2, 0));
    const bool ceil_mode = attr_i(nd, "ceil_mode", 0) != 0;
    if (k.size() != srank || strides.size() != srank || pads.size() != srank * 2)
      return fail(err, "onnx AveragePool attrs");
    std::vector<int64_t> od = {a->dims[0], a->dims[1]};
    for (size_t d = 0; d < srank; ++d) {
      const int64_t in = a->dims[2 + d];
      const int64_t num = in + pads[d] + pads[srank + d] - k[d];
      int64_t out;
      if (ceil_mode)
        out = (num + strides[d] - 1) / strides[d] + 1;
      else
        out = num / strides[d] + 1;
      od.push_back(std::max<int64_t>(out, 0));
    }
    OTensor o;
    make_zeros(&o, Dt::F32, od);
    const int64_t N = a->dims[0], C = a->dims[1];
    if (srank == 1) {
      const int64_t inL = a->dims[2], outL = od[2], kl = k[0];
      for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < C; ++c) {
          const float* xp =
              a->f.data() + static_cast<size_t>(n * C + c) * inL;
          for (int64_t q = 0; q < outL; ++q) {
            const int64_t s = q * strides[0] - pads[0];
            int64_t e = s + kl;
            const int64_t cs = std::max<int64_t>(s, 0);
            const int64_t ce = std::min<int64_t>(e, inL);
            float acc = 0.0f;
            int64_t cnt = 0;
            for (int64_t i = cs; i < ce; ++i) {
              acc += xp[i];
              ++cnt;
            }
            o.f[static_cast<size_t>(n * C + c) * outL + q] =
                cnt ? acc / static_cast<float>(cnt) : 0.0f;
          }
        }
    } else {
      const int64_t inH = a->dims[2], inW = a->dims[3];
      const int64_t outH = od[2], outW = od[3];
      for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < C; ++c) {
          const float* xp =
              a->f.data() + static_cast<size_t>(n * C + c) * inH * inW;
          for (int64_t oh = 0; oh < outH; ++oh) {
            const int64_t sh = oh * strides[0] - pads[0];
            const int64_t eh = sh + k[0];
            for (int64_t ow = 0; ow < outW; ++ow) {
              const int64_t sw = ow * strides[1] - pads[1];
              const int64_t ew = sw + k[1];
              float acc = 0.0f;
              int64_t cnt = 0;
              for (int64_t ih = std::max<int64_t>(sh, 0);
                   ih < std::min<int64_t>(eh, inH); ++ih)
                for (int64_t iw = std::max<int64_t>(sw, 0);
                     iw < std::min<int64_t>(ew, inW); ++iw) {
                  acc += xp[ih * inW + iw];
                  ++cnt;
                }
              o.f[static_cast<size_t>(((n * C + c) * outH + oh) * outW + ow)] =
                  cnt ? acc / static_cast<float>(cnt) : 0.0f;
            }
          }
        }
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  if (op == "BatchNormalization") {
    const OTensor* scale = get(1);
    const OTensor* bias = get(2);
    const OTensor* mean = get(3);
    const OTensor* var = get(4);
    if (!scale || !bias || !mean || !var)
      return fail(err, "onnx BatchNormalization missing params");
    const float eps = attr_f(nd, "epsilon", 1.0e-5f);
    const size_t rank = a->dims.size();
    const size_t C = static_cast<size_t>(a->dims[1]);
    size_t inner = 1;
    for (size_t d = 2; d < rank; ++d) inner *= static_cast<size_t>(a->dims[d]);
    const size_t n = a->numel();
    OTensor o;
    make_zeros(&o, Dt::F32, a->dims);
    for (size_t k = 0; k < n; ++k) {
      const size_t c = (k / inner) % C;
      const float inv = 1.0f / std::sqrt(var->as_f(c) + eps);
      o.f[k] = (a->as_f(k) - mean->as_f(c)) * inv * scale->as_f(c) +
               bias->as_f(c);
    }
    env[nd.outputs[0]] = std::move(o);
    return true;
  }
  return fail(err, "onnx unsupported op " + op + " (" + nd.name + ")");
}

}  // namespace

bool ming_campplus_embed(const std::string& onnx_path,
                         const std::vector<float>& feats, size_t frames,
                         std::array<float, 192>* emb, std::string* error) {
  OGraph g;
  if (!parse_onnx(onnx_path, &g, error)) return false;
  if (frames == 0 || feats.size() != frames * 80)
    return fail(error, "campplus: empty or bad feature input");
  std::unordered_map<std::string, OTensor> env;
  for (const auto& kv : g.initializers) env[kv.first] = kv.second;
  OTensor input;
  input.dt = Dt::F32;
  input.dims = {1, static_cast<int64_t>(frames), 80};
  input.f = feats;
  env[g.input_name] = std::move(input);
  // Reference-use counts so intermediates can be freed as soon as possible.
  std::unordered_map<std::string, size_t> uses;
  for (const ONode& nd : g.nodes)
    for (const auto& in : nd.inputs) uses[in]++;
  std::string out_name;
  for (const ONode& nd : g.nodes) {
    if (!eval_node(nd, env, error)) return false;
    for (const auto& in : nd.inputs) {
      if (in.empty()) continue;
      auto it = uses.find(in);
      if (it != uses.end() && it->second > 0) {
        if (--it->second == 0) env.erase(in);
      }
    }
  }
  // The graph's final node output is named "output"; grab whatever remains.
  if (env.find("output") == env.end()) {
    // Find a remaining non-initializer tensor that is not the input.
    bool found = false;
    for (const auto& kv : env) {
      if (kv.first != g.input_name && !g.initializers.count(kv.first)) {
        out_name = kv.first;
        found = true;
      }
    }
    if (!found) return fail(error, "campplus: no output tensor");
  } else {
    out_name = "output";
  }
  const OTensor& out = env.at(out_name);
  if (out.dt != Dt::F32 || out.numel() != 192)
    return fail(error, "campplus: unexpected output shape");
  for (size_t k = 0; k < 192; ++k) (*emb)[k] = out.f[k];
  return true;
}

bool ming_speaker_embedding(const std::string& wav_path,
                            const std::string& onnx_path,
                            std::array<float, 192>* emb, std::string* error) {
  std::vector<float> mono;
  int sr = 0;
  if (!ming_read_wav_mono(wav_path, &mono, &sr, error)) return false;
  std::vector<float> wav16;
  if (!ming_resample_16k(mono.data(), mono.size(), sr, &wav16, error))
    return false;
  std::vector<float> feats;
  size_t frames = 0;
  if (!ming_fbank80(wav16.data(), wav16.size(), &feats, &frames, error))
    return false;
  return ming_campplus_embed(onnx_path, feats, frames, emb, error);
}

}  // namespace sonicboom::model
