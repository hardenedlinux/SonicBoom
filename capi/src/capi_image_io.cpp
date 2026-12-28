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

// Standard image I/O through the stable C ABI (boom_image_read_file and
// boom_image_write_png_rgba): PNG (libpng), JPEG (libjpeg), WebP (libwebp)
// and binary PPM/PGM. The file format is sniffed from its magic bytes, not
// its extension.

#include <sonicboom/capi.h>

#include "capi_private.h"

#if defined(SONICBOOM_USE_IMAGE_CODECS) && SONICBOOM_USE_IMAGE_CODECS
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#endif

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

namespace {

bool read_all(const char *path, std::vector<uint8_t> &out, std::string &err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = std::string("cannot open image file: ") + path;
    return false;
  }
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) {
    err = "cannot determine image file size";
    return false;
  }
  in.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(size));
  if (size > 0) {
    in.read(reinterpret_cast<char *>(out.data()),
            static_cast<std::streamsize>(size));
    if (!in) {
      err = "failed to read image file";
      return false;
    }
  }
  return true;
}

#if defined(SONICBOOM_USE_IMAGE_CODECS) && SONICBOOM_USE_IMAGE_CODECS
bool decode_png(const uint8_t *data, size_t len, uint32_t &w, uint32_t &h,
                std::vector<uint8_t> &rgb, std::string &err) {
  png_image image;
  std::memset(&image, 0, sizeof(image));
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, data, len)) {
    err = std::string("png: ") + image.message;
    return false;
  }
  // Decode to RGBA and drop alpha here: libpng composites an alpha channel
  // against the background when the output format is RGB, while the CLI's
  // contract (and the old stored-PNG reader) keeps the colour channels as-is.
  image.format = PNG_FORMAT_RGBA;
  const size_t bytes = PNG_IMAGE_SIZE(image);
  if (bytes == 0 || bytes / 4 > (uint64_t{1} << 32)) {
    png_image_free(&image);
    err = "png: image too large or invalid dimensions";
    return false;
  }
  std::vector<uint8_t> pixels(bytes);
  if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr)) {
    err = std::string("png: ") + image.message;
    png_image_free(&image);
    return false;
  }
  w = image.width;
  h = image.height;
  const size_t count = static_cast<size_t>(w) * h;
  rgb.resize(count * 3);
  for (size_t i = 0; i < count; ++i) {
    rgb[i * 3 + 0] = pixels[i * 4 + 0];
    rgb[i * 3 + 1] = pixels[i * 4 + 1];
    rgb[i * 3 + 2] = pixels[i * 4 + 2];
  }
  png_image_free(&image);
  return true;
}

struct JpegErrorMgr {
  jpeg_error_mgr pub;
  std::jmp_buf jump;
};

void jpeg_error_exit(j_common_ptr cinfo) {
  auto *mgr = reinterpret_cast<JpegErrorMgr *>(cinfo->err);
  std::longjmp(mgr->jump, 1);
}

void jpeg_emit_message(j_common_ptr, int) {
  // Warnings (e.g. truncated coding tables) are ignored in favour of the
  // decoder's output; hard errors still go through jpeg_error_exit.
}

bool decode_jpeg(const uint8_t *data, size_t len, uint32_t &w, uint32_t &h,
                 std::vector<uint8_t> &rgb, std::string &err) {
  jpeg_decompress_struct cinfo;
  JpegErrorMgr jerr;
  std::memset(&cinfo, 0, sizeof(cinfo));
  std::memset(&jerr, 0, sizeof(jerr));
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_error_exit;
  jerr.pub.emit_message = jpeg_emit_message;
  unsigned char *volatile row = nullptr;
  unsigned char *volatile full = nullptr;
  volatile int created = 0;
  if (setjmp(jerr.jump)) {
    std::free(row);
    std::free(full);
    if (created) jpeg_destroy_decompress(&cinfo);
    err = "jpeg: decode failed";
    return false;
  }
  jpeg_create_decompress(&cinfo);
  created = 1;
  jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(len));
  jpeg_read_header(&cinfo, TRUE);
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  if (cinfo.output_components != 3) {
    jpeg_destroy_decompress(&cinfo);
    err = "jpeg: unexpected colour space";
    return false;
  }
  const uint32_t dw = cinfo.output_width;
  const uint32_t dh = cinfo.output_height;
  if (dw == 0 || dh == 0) {
    jpeg_destroy_decompress(&cinfo);
    err = "jpeg: empty image";
    return false;
  }
  row = static_cast<unsigned char *>(
      std::malloc(static_cast<size_t>(dw) * cinfo.output_components));
  full = static_cast<unsigned char *>(
      std::malloc(static_cast<size_t>(dw) * dh * 3));
  if (!row || !full) {
    jpeg_destroy_decompress(&cinfo);
    std::free(row);
    std::free(full);
    err = "jpeg: out of memory";
    return false;
  }
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW scan = row;
    jpeg_read_scanlines(&cinfo, &scan, 1);
    std::memcpy(full + static_cast<size_t>(cinfo.output_scanline - 1) * dw * 3,
                row, static_cast<size_t>(dw) * 3);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  created = 0;
  w = dw;
  h = dh;
  rgb.assign(full, full + static_cast<size_t>(dw) * dh * 3);
  std::free(row);
  std::free(full);
  return true;
}

bool decode_webp(const uint8_t *data, size_t len, uint32_t &w, uint32_t &h,
                 std::vector<uint8_t> &rgb, std::string &err) {
  int iw = 0, ih = 0;
  uint8_t *decoded = WebPDecodeRGB(data, len, &iw, &ih);
  if (!decoded) {
    err = "webp: decode failed";
    return false;
  }
  if (iw <= 0 || ih <= 0) {
    WebPFree(decoded);
    err = "webp: empty image";
    return false;
  }
  w = static_cast<uint32_t>(iw);
  h = static_cast<uint32_t>(ih);
  rgb.assign(decoded, decoded + static_cast<size_t>(w) * h * 3);
  WebPFree(decoded);
  return true;
}
#endif  // SONICBOOM_USE_IMAGE_CODECS

// PPM/PGM token parser: skips whitespace and '#' comments to end of line.
bool ppm_next_token(const uint8_t *data, size_t len, size_t &pos,
                    std::string &tok) {
  while (pos < len) {
    const uint8_t c = data[pos];
    if (c == '#' ) {
      while (pos < len && data[pos] != '\n') ++pos;
      continue;
    }
    if (c == 9 || c == 10 || c == 11 || c == 12 || c == 13 || c == 32) {
      ++pos;
      continue;
    }
    break;
  }
  const size_t start = pos;
  while (pos < len) {
    const uint8_t c = data[pos];
    if (c == 9 || c == 10 || c == 11 || c == 12 || c == 13 || c == 32) break;
    if (c == '#') break;
    ++pos;
  }
  if (pos == start) return false;
  tok.assign(reinterpret_cast<const char *>(data + start), pos - start);
  return true;
}

bool decode_ppm(const uint8_t *data, size_t len, uint32_t &w, uint32_t &h,
                std::vector<uint8_t> &rgb, std::string &err) {
  size_t pos = 0;
  std::string magic, ws, hs, ms;
  if (!ppm_next_token(data, len, pos, magic) ||
      (magic != "P6" && magic != "P5")) {
    err = "ppm: unsupported format (expected P6 or P5)";
    return false;
  }
  if (!ppm_next_token(data, len, pos, ws) ||
      !ppm_next_token(data, len, pos, hs) ||
      !ppm_next_token(data, len, pos, ms)) {
    err = "ppm: truncated header";
    return false;
  }
  char *end = nullptr;
  const long lw = std::strtol(ws.c_str(), &end, 10);
  if (!end || *end != '\0' || lw <= 0) {
    err = "ppm: bad width";
    return false;
  }
  const long lh = std::strtol(hs.c_str(), &end, 10);
  if (!end || *end != '\0' || lh <= 0) {
    err = "ppm: bad height";
    return false;
  }
  const long lm = std::strtol(ms.c_str(), &end, 10);
  if (!end || *end != '\0' || lm != 255) {
    err = "ppm: only 8-bit PPM/PGM is supported";
    return false;
  }
  // Exactly one whitespace byte separates the maxval token from the raster.
  if (pos >= len) {
    err = "ppm: truncated pixel data";
    return false;
  }
  if (data[pos] == 9 || data[pos] == 10 || data[pos] == 11 || data[pos] == 12 ||
      data[pos] == 13 || data[pos] == 32)
    ++pos;
  const bool gray = magic == "P5";
  const size_t pixels = static_cast<size_t>(lw) * static_cast<size_t>(lh);
  const size_t need = pixels * (gray ? 1 : 3);
  if (len - pos < need) {
    err = "ppm: truncated pixel data";
    return false;
  }
  w = static_cast<uint32_t>(lw);
  h = static_cast<uint32_t>(lh);
  rgb.resize(pixels * 3);
  if (gray) {
    for (size_t i = 0; i < pixels; ++i) {
      const uint8_t v = data[pos + i];
      rgb[i * 3] = v;
      rgb[i * 3 + 1] = v;
      rgb[i * 3 + 2] = v;
    }
  } else {
    std::memcpy(rgb.data(), data + pos, need);
  }
  return true;
}

uint32_t crc32_bytes(const uint8_t *data, size_t n) {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? 0xedb88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
  return c ^ 0xffffffffu;
}

uint32_t adler32_bytes(const uint8_t *data, size_t n) {
  uint32_t a = 1, b = 0;
  constexpr uint32_t kMod = 65521u;
  for (size_t i = 0; i < n; ++i) {
    a = (a + data[i]) % kMod;
    b = (b + a) % kMod;
  }
  return (b << 16) | a;
}

void put_be32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 24));
  out.push_back(static_cast<uint8_t>(v >> 16));
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v));
}

void put_chunk(std::vector<uint8_t> &out, const char type[4],
               const uint8_t *data, size_t n) {
  put_be32(out, static_cast<uint32_t>(n));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  if (n) out.insert(out.end(), data, data + n);
  put_be32(out, crc32_bytes(out.data() + start, 4 + n));
}

std::vector<uint8_t> zlib_stored(const std::vector<uint8_t> &raw) {
  std::vector<uint8_t> z;
  z.reserve(raw.size() + raw.size() / 65535 * 5 + 16);
  z.push_back(0x78);
  z.push_back(0x01);
  size_t off = 0;
  do {
    const size_t n = std::min<size_t>(65535, raw.size() - off);
    const bool final = off + n == raw.size();
    z.push_back(final ? 1 : 0);
    z.push_back(static_cast<uint8_t>(n & 0xff));
    z.push_back(static_cast<uint8_t>(n >> 8));
    const uint16_t nlen = static_cast<uint16_t>(~n);
    z.push_back(static_cast<uint8_t>(nlen & 0xff));
    z.push_back(static_cast<uint8_t>(nlen >> 8));
    if (n) z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    off += n;
  } while (off < raw.size());
  put_be32(z, adler32_bytes(raw.data(), raw.size()));
  return z;
}

}  // namespace

extern "C" boom_status boom_image_read_file(const char *path, uint8_t *rgb,
                                            size_t cap, uint32_t *width,
                                            uint32_t *height, size_t *bytes_out,
                                            boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!path || !width || !height) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "image read: path, width and height are required");
          return BOOM_ERR_INTERNAL;
        }
        std::vector<uint8_t> data;
        std::string err;
        if (!read_all(path, data, err)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, err.c_str());
          return BOOM_ERR_RUNTIME;
        }
        if (data.empty()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "image read: empty file");
          return BOOM_ERR_RUNTIME;
        }
        uint32_t w = 0, h = 0;
        std::vector<uint8_t> pixels;
        bool ok = false;
        const bool is_png = data.size() >= 8 && data[0] == 137 &&
                            data[1] == 80 && data[2] == 78 && data[3] == 71;
        const bool is_jpeg =
            data.size() >= 2 && data[0] == 0xff && data[1] == 0xd8;
        const bool is_webp =
            data.size() >= 12 && std::memcmp(data.data(), "RIFF", 4) == 0 &&
            std::memcmp(data.data() + 8, "WEBP", 4) == 0;
        const bool is_ppm =
            data.size() >= 2 && data[0] == 'P' &&
            (data[1] == '6' || data[1] == '5');
#if defined(SONICBOOM_USE_IMAGE_CODECS) && SONICBOOM_USE_IMAGE_CODECS
        if (is_png) {
          ok = decode_png(data.data(), data.size(), w, h, pixels, err);
        } else if (is_jpeg) {
          ok = decode_jpeg(data.data(), data.size(), w, h, pixels, err);
        } else if (is_webp) {
          ok = decode_webp(data.data(), data.size(), w, h, pixels, err);
        } else if (is_ppm) {
          ok = decode_ppm(data.data(), data.size(), w, h, pixels, err);
        } else {
          err = "unsupported image format (need PNG, JPEG, WebP or PPM/PGM)";
        }
#else
        if (is_png || is_jpeg || is_webp) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "PNG/JPEG/WebP image decoding is unavailable in this build "
                    "(SONICBOOM_USE_IMAGE_CODECS=OFF)");
          return BOOM_ERR_UNSUPPORTED;
        }
        if (is_ppm) {
          ok = decode_ppm(data.data(), data.size(), w, h, pixels, err);
        } else {
          err = "unsupported image format (need PPM/PGM in this build)";
        }
#endif
        if (!ok) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, err.c_str());
          return BOOM_ERR_RUNTIME;
        }
        const size_t need = static_cast<size_t>(w) * h * 3;
        *width = w;
        *height = h;
        if (bytes_out) *bytes_out = need;
        if (!rgb || cap < need) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "image read: output buffer is too small");
          return BOOM_ERR_BINDING;
        }
        std::memcpy(rgb, pixels.data(), need);
        return BOOM_OK;
      },
      err_out);
}

extern "C" boom_status boom_image_write_png_rgba(const char *path,
                                                 const uint8_t *rgba,
                                                 uint32_t width, uint32_t height,
                                                 boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!path || !rgba || width == 0 || height == 0) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "png: path, rgba, width and height are required");
          return BOOM_ERR_INTERNAL;
        }
        const size_t row_bytes = static_cast<size_t>(width) * 4;
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(height) * (row_bytes + 1));
        for (uint32_t y = 0; y < height; ++y) {
          raw.push_back(0);
          const uint8_t *row = rgba + static_cast<size_t>(y) * row_bytes;
          raw.insert(raw.end(), row, row + row_bytes);
        }
        std::vector<uint8_t> file;
        static const uint8_t kSignature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        file.insert(file.end(), kSignature, kSignature + 8);
        uint8_t ihdr[13];
        ihdr[0] = static_cast<uint8_t>(width >> 24);
        ihdr[1] = static_cast<uint8_t>(width >> 16);
        ihdr[2] = static_cast<uint8_t>(width >> 8);
        ihdr[3] = static_cast<uint8_t>(width);
        ihdr[4] = static_cast<uint8_t>(height >> 24);
        ihdr[5] = static_cast<uint8_t>(height >> 16);
        ihdr[6] = static_cast<uint8_t>(height >> 8);
        ihdr[7] = static_cast<uint8_t>(height);
        ihdr[8] = 8;  // bit depth
        ihdr[9] = 6;  // colour type: truecolour with alpha
        ihdr[10] = 0;
        ihdr[11] = 0;
        ihdr[12] = 0;
        put_chunk(file, "IHDR", ihdr, sizeof ihdr);
        const std::vector<uint8_t> z = zlib_stored(raw);
        put_chunk(file, "IDAT", z.data(), z.size());
        put_chunk(file, "IEND", nullptr, 0);
        std::ofstream out(path, std::ios::binary);
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "png: cannot open the output file");
          return BOOM_ERR_RUNTIME;
        }
        out.write(reinterpret_cast<const char *>(file.data()),
                  static_cast<std::streamsize>(file.size()));
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "png: write failed");
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}
