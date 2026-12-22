// Standard image I/O tests (boom_image_read_file, boom_image_write_png_rgba):
// compressed PNG (gray/RGB/RGBA), JPEG, WebP (lossless/lossy), PPM/PGM, RGBA
// PNG round-trip, two-call sizing and error paths.

#include <sonicboom/capi.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "image_io_fixtures.h"

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

// The deterministic 4x4 source pattern the fixtures encode, RGB HWC.
const uint8_t kSrc[48] = {
    0x14, 0x1e, 0x0a, 0x50, 0x1e, 0x28, 0x8c, 0x1e, 0x46, 0xc8, 0x1e, 0x64,
    0x14, 0x5a, 0x3c, 0x50, 0x5a, 0x5a, 0x8c, 0x5a, 0x78, 0xc8, 0x5a, 0x96,
    0x14, 0x96, 0x6e, 0x50, 0x96, 0x8c, 0x8c, 0x96, 0xaa, 0xc8, 0x96, 0xc8,
    0x14, 0xd2, 0xa0, 0x50, 0xd2, 0xbe, 0x8c, 0xd2, 0xdc, 0xc8, 0xd2, 0xfa};

const uint8_t kGray48[48] = {
    0x19, 0x19, 0x19, 0x2e, 0x2e, 0x2e, 0x43, 0x43, 0x43, 0x59, 0x59, 0x59,
    0x42, 0x42, 0x42, 0x57, 0x57, 0x57, 0x6c, 0x6c, 0x6c, 0x82, 0x82, 0x82,
    0x6b, 0x6b, 0x6b, 0x80, 0x80, 0x80, 0x95, 0x95, 0x95, 0xab, 0xab, 0xab,
    0x93, 0x93, 0x93, 0xa9, 0xa9, 0xa9, 0xbe, 0xbe, 0xbe, 0xd4, 0xd4, 0xd4};

std::string temp_path(const char *suffix) {
  return (std::filesystem::temp_directory_path() /
          ("sb-image-io-" + std::to_string(::getpid()) + suffix))
      .string();
}

void write_file(const std::string &path, const uint8_t *data, size_t n) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(data),
            static_cast<std::streamsize>(n));
}

bool read_image(const std::string &path, uint32_t &w, uint32_t &h,
                std::vector<uint8_t> &rgb, boom_status *status = nullptr) {
  boom_error *err = nullptr;
  size_t need = 0;
  const boom_status st1 = boom_image_read_file(
      path.c_str(), nullptr, 0, &w, &h, &need, &err);
  if (st1 != BOOM_ERR_BINDING) {
    std::cerr << "  sizing status " << st1 << " "
              << (err ? boom_error_message(err) : "") << "\n";
    if (err) boom_error_free(err);
    if (status) *status = st1;
    return false;
  }
  if (err) boom_error_free(err);
  err = nullptr;
  rgb.assign(need, 0);
  const boom_status st2 =
      boom_image_read_file(path.c_str(), rgb.data(), rgb.size(), &w, &h,
                           &need, &err);
  if (err) boom_error_free(err);
  if (status) *status = st2;
  return st2 == BOOM_OK;
}

void check_exact_fixture(const char *name, const uint8_t *bytes, size_t len,
                         const char *suffix, const uint8_t *expected) {
  const std::string path = temp_path(suffix);
  write_file(path, bytes, len);
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> rgb;
  const bool ok = read_image(path, w, h, rgb);
  check(ok, (std::string(name) + ": decodes").c_str());
  check(w == 4 && h == 4, (std::string(name) + ": is 4x4").c_str());
  check(rgb.size() == 48 && std::equal(rgb.begin(), rgb.end(), expected),
        (std::string(name) + ": pixels match").c_str());
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

void check_lossy_fixture(const char *name, const uint8_t *bytes, size_t len,
                         const char *suffix) {
  const std::string path = temp_path(suffix);
  write_file(path, bytes, len);
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> rgb;
  const bool ok = read_image(path, w, h, rgb);
  check(ok, (std::string(name) + ": decodes").c_str());
  check(w == 4 && h == 4, (std::string(name) + ": is 4x4").c_str());
  if (rgb.size() == 48) {
    double sum = 0.0;
    for (int i = 0; i < 48; ++i)
      sum += std::fabs(static_cast<double>(rgb[i]) - kSrc[i]);
    check(sum / 48.0 < 35.0,
          (std::string(name) + ": pixels are close to source").c_str());
  } else {
    check(false, (std::string(name) + ": RGB size").c_str());
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

void test_formats() {
  check_exact_fixture("compressed RGB PNG", rgb_png, rgb_png_len, ".png", kSrc);
  check_exact_fixture("gray PNG", gray_png, gray_png_len, ".png", kGray48);
  check_exact_fixture("RGBA PNG", rgba_png, rgba_png_len, ".png", kSrc);
  check_exact_fixture("P6 PPM", src_ppm, src_ppm_len, ".ppm", kSrc);
  check_exact_fixture("lossless WebP", lossless_webp, lossless_webp_len,
                      ".webp", kSrc);
  check_lossy_fixture("lossy WebP", lossy_webp, lossy_webp_len, ".webp");
  check_lossy_fixture("baseline JPEG", base_jpg, base_jpg_len, ".jpg");

  // P5 PGM, 4x4 with values 0,17,...,255.
  std::vector<uint8_t> pgm = {'P', '5', '\n', '4', ' ', '4', '\n',
                              '2', '5', '5', '\n'};
  uint8_t expected[48];
  for (int i = 0; i < 16; ++i) {
    const uint8_t v = static_cast<uint8_t>(i * 17);
    pgm.push_back(v);
    expected[i * 3] = expected[i * 3 + 1] = expected[i * 3 + 2] = v;
  }
  const std::string path = temp_path(".pgm");
  write_file(path, pgm.data(), pgm.size());
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> rgb;
  check(read_image(path, w, h, rgb), "P5 PGM: decodes");
  check(w == 4 && h == 4 && rgb.size() == 48 &&
            std::equal(rgb.begin(), rgb.end(), expected),
        "P5 PGM: gray expands to RGB");
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

void test_rgba_write_roundtrip() {
  // 3x2 RGBA: varying alpha, distinct RGB per pixel.
  std::vector<uint8_t> rgba(3 * 2 * 4);
  for (int i = 0; i < 6; ++i) {
    rgba[i * 4 + 0] = static_cast<uint8_t>(i * 40 + 5);
    rgba[i * 4 + 1] = static_cast<uint8_t>(255 - i * 30);
    rgba[i * 4 + 2] = static_cast<uint8_t>(i * 20 + 11);
    rgba[i * 4 + 3] = static_cast<uint8_t>(i == 0 ? 0 : i * 51);
  }
  const std::string path = temp_path("-rgba.png");
  boom_error *err = nullptr;
  const boom_status st = boom_image_write_png_rgba(path.c_str(), rgba.data(), 3,
                                                   2, &err);
  check(st == BOOM_OK, "write_png_rgba returns BOOM_OK");
  if (err) boom_error_free(err);

  std::ifstream in(path, std::ios::binary);
  std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
  in.close();
  check(file.size() > 33 && file[0] == 0x89 && file[1] == 'P', "RGBA PNG signature");
  check(file.size() > 25 && file[25] == 6, "IHDR colour type is RGBA (6)");

  // Read it back through the decoder: RGB matches, alpha is dropped.
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> rgb;
  check(read_image(path, w, h, rgb), "RGBA round-trip: decodes");
  check(w == 3 && h == 2 && rgb.size() == 18, "RGBA round-trip: dimensions");
  bool rgb_ok = rgb.size() == 18;
  for (int i = 0; rgb_ok && i < 6; ++i)
    for (int c = 0; c < 3; ++c)
      rgb_ok = rgb_ok && rgb[i * 3 + c] == rgba[i * 4 + c];
  check(rgb_ok, "RGBA round-trip: RGB preserved");

  // The stored-deflate IDAT carries the RGBA rows verbatim, so every pixel's
  // four bytes (including its alpha) must appear in the file.
  bool alpha_ok = true;
  for (int i = 0; alpha_ok && i < 6; ++i) {
    const uint8_t px[4] = {rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2],
                           rgba[i * 4 + 3]};
    bool found = false;
    for (size_t off = 0; off + 4 <= file.size() && !found; ++off)
      found = std::equal(px, px + 4, file.begin() + off);
    alpha_ok = found;
  }
  check(alpha_ok, "RGBA PNG carries the alpha bytes");
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

void test_errors() {
  const std::string missing = temp_path("-missing.png");
  uint32_t w = 0, h = 0;
  size_t n = 0;
  boom_error *err = nullptr;
  const boom_status st =
      boom_image_read_file(missing.c_str(), nullptr, 0, &w, &h, &n, &err);
  check(st != BOOM_OK, "missing file returns an error");
  if (err) boom_error_free(err);

  const std::string path = temp_path("-small.png");
  write_file(path, rgb_png, rgb_png_len);
  err = nullptr;
  uint8_t one = 0;
  const boom_status st2 =
      boom_image_read_file(path.c_str(), &one, 1, &w, &h, &n, &err);
  check(st2 == BOOM_ERR_BINDING && n == 48,
        "a too-small buffer returns BOOM_ERR_BINDING with the byte count");
  if (err) boom_error_free(err);

  err = nullptr;
  check(boom_image_write_png_rgba(nullptr, nullptr, 1, 1, &err) != BOOM_OK,
        "write_png_rgba rejects NULL");
  if (err) boom_error_free(err);
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
  test_formats();
  test_rgba_write_roundtrip();
  test_errors();
  if (g_failures != 0) {
    std::cerr << g_failures << " image I/O failure(s)\n";
    return 1;
  }
  std::cout << "test_image_io: all checks passed\n";
  return 0;
}
