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

// The generated FlashAttention-2 kernel (compiler/AttentionCodegen.h).
//
// The kernel text is emitted directly in the GPU dialect: one gpu.func, a
// gpu.block_id x/y grid (query tile, query head), 16-row sub-tiles mma'd with
// m16n8k16, online softmax in f32 and P rounded to f16 for the PV product.
// Everything is runtime-shaped except (head_dim, gqa, mask kind, Br, Bc):
// sequence length, cache length, window, scale, and the batch/cache split of
// the key sequence are kernel arguments, so one compiled kernel serves every
// launch of its shape class.
//
// The generated kernel's numerics contract: a key's value depends only on its
// absolute position, and key tiles are aligned to multiples of Bc, so a prefix
// reuse is bit-identical to the equivalent full prefill. That is checked by
// test_cuda_attention_codegen.
//
// Fragment sources (C3; verified in the cached kernel's SASS. Neither half
// needed a change because both were already true in the emitted kernel):
//   - Q is staged once and read with ldmatrix (non-transpose) into fragments
//     held in registers for the whole key-tile loop; the loop body contains
//     no Q ldmatrix.
//   - K and V are both read with ldmatrix.trans (LDSM.MT88.2) from their
//     natural, non-transposed shared layouts, so neither needs a separate
//     transposed staging copy.
// For d256 br64 bc16 dps4 the loop body is 8 K + 8 V ldmatrix.trans per key
// tile and the 4 Q ldmatrix sit outside it; the warp-head d256 bc16 variant
// is 32 + 32 inside and 16 outside. These counts follow from the fragment
// loops below and were confirmed with cuobjdump -sass on the cached PTX.
//
// The shared tiles are row-padded by 8 f16 (16 bytes) so the rows a single
// LDSM wavefront touches land in distinct 16-byte bank segments; the pad also
// keeps the converted async stage tiles conflict-free. Values and iteration
// order are unchanged, so the padded layout is bit-identical.

#include <sonicboom/compiler/AttentionCodegen.h>

#include <llvm/Config/llvm-config.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include <sonicboom/compiler/GlueCodegen.h>

namespace sonicboom::compiler {
namespace {

struct Emitter {
  std::string body;
  int next = 0;

  void op(const std::string &s) { body += "      " + s + "\n"; }

  std::string val(const std::string &expr) {
    std::string v = "%v" + std::to_string(++next);
    body += "      " + v + " = " + expr + "\n";
    return v;
  }

  // Two-result op (gpu.shuffle returns value + predicate).
  std::pair<std::string, std::string> val2(const std::string &expr) {
    std::string a = "%v" + std::to_string(next + 1);
    std::string b = "%v" + std::to_string(next + 2);
    next += 2;
    body += "      " + a + ", " + b + " = " + expr + "\n";
    return {a, b};
  }
};

std::string attention_region_text(const AttentionShape &sh, int sm_arch) {
  const int D = sh.head_dim;
  const int GQA = sh.gqa;
  const int BR = sh.br;
  const int BC = sh.bc;
  const bool WH = sh.warp_head;  // one warp per (query head, 16 rows)
  // The warp-head variant does not split head_dim: each warp keeps the whole
  // row's f32 output accumulator and the full Q fragment set in registers.
  const int DPS = WH ? 1 : sh.dps;
  const int DC = D / DPS;     // output columns per warp
  const int WROW = BR / 16;   // 16-row query chunks per block
  // Query heads per block (GQA packing). The warp-head variant packs one warp
  // per (query head, 16-row chunk) already, so its pack factor is implicit.
  const int PACK = WH ? 1 : sh.gqa_pack;
  // Warp-head blocks hold gqa * WROW warps: head-major, warp = headloc*WROW +
  // rowchunk, so the block's warps share one K/V tile per KV head and each
  // owns distinct query rows and the whole head_dim.
  const int NW = WH ? GQA * WROW : WROW * DPS * PACK;  // warps per block
  // Full attention (non-causal, no cache, no window): keys [0, n), batch
  // K/V only.
  const bool FULL = sh.full_attn;
  const int THREADS = NW * 32;
  const int SUBS = BC / 16;
  const int NT = DC / 8;   // output n-tiles of 8 columns per warp
  const int KT = DC / 16;  // Q/K k-steps of 16 per warp
  // Rows of the staged Q tile: one 16-row tile per query head (warp-head
  // variant) or gqa_pack br-row tiles, one per packed query head.
  const int QROWS = WH ? GQA * BR : PACK * BR;
  // cp.async staging pipeline (C4). Zero keeps the synchronous staging.
  // ABUF is the number of f32 prefetch buffers: a depth-S pipeline holds the
  // tile being converted/consumed plus S-1 tiles in flight, and the f32
  // buffers are the only per-stage shared-memory cost.
  // f16 KV pipelines only the batch half of a tile: cp.async copies raw bytes,
  // so the f32 stage buffer can only be filled from the f32 batch tile. Keys
  // that live in the f16 cache are read directly by the conversion step, and
  // the issue step skips their chunks. A fresh prefill has every key in the
  // batch, so it gets the full pipeline; a reused prefix runs the pipeline for
  // the suffix and reads the cached prefix the way the synchronous path does.
  const bool ASYNC = sh.async_stages >= 2;
  // A narrower-than-f32 KV cache (f16 or q8) means the cache and the batch
  // rows have different element types, so the staging reads the cache in the
  // convert step (typed loads) and only batch keys go through cp.async.
  const bool KVCACHE = !FULL && (sh.kv_f16 || sh.kv_q8);
  const int ABUF = ASYNC ? sh.async_stages - 1 : 0;
  // Q fragments held in registers across the key loop (default) or reloaded
  // from the staged Q tile per key tile.
  const bool QREG = sh.q_in_reg;
  // exp2 softmax (opt-in): fold log2(e) into the score scale and exponentiate
  // in log2 units. `scl` is the score scale either way.
  const bool EXP2 = sh.exp2;

  Emitter e;
  std::map<std::string, std::string> C;
  const auto s = [](int v) { return std::to_string(v); };
  const auto c32 = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : i32");
  };
  const auto c64 = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : i64");
  };
  const auto cf = [&](const char *n, const char *v) {
    C[n] = e.val(std::string("arith.constant ") + v + " : f32");
  };
  const auto ci = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : index");
  };

  c32("c0", 0); c32("c1", 1); c32("c2", 2); c32("c3", 3); c32("c4", 4);
  c32("c5", 5); c32("c7", 7); c32("c8", 8); c32("c15", 15); c32("c16", 16);
  c32("c31", 31); c32("c32", 32); c32("c63", 63); c32("c64", 64);
  c32("c128", 128); c32("cbr", BR);
  c64("l0", 0); c64("l1", 1); c64("l4", 4); c64("l8", 8);
  c64("lbc", BC);
  c64("lbr", BR);
  c64("ld", D);
  c64("lq", D + 4);  // q8 row stride: D int8 values then the f32 scale
  if (ASYNC) {
    c64("lbcd", BC * D);         // one f32 K (or V) tile
    c64("ladv", ABUF * BC);      // key-tile lead of the prefetch
  }
  cf("cf0", "0.0"); cf("cneg", "-1.0e+30"); cf("cone", "1.0");
  // exp2 arm: the softmax scale carries log2(e), so the scores are already in
  // log2 units when the exponential runs.
  std::string scl = "%scale";
  if (EXP2) {
    cf("clog2e", "1.44269502e+00");
    scl = e.val("arith.mulf %scale, " + C["clog2e"] + " : f32");
  }
  ci("x0", 0);
  ci("xD", D);
  ci("xbc", BC);
  ci("xq", QROWS * D);    // Q staging elements
  ci("xkv", D * BC);      // K/V staging elements
  ci("xthr", THREADS);    // staging stride
  if (ASYNC) {
    ci("x4i", 4);
    ci("xstage", 2 * BC * D);      // one f32 K|V stage buffer
    if (ABUF > 1) ci("xabuf", ABUF);
    ci("xd4", D / 4);              // 16-byte f32 chunks per key row
    ci("xckv4", BC * D / 4);       // 16-byte chunks per K (or V) tile
  }
  // Dynamic shared memory: Q [QROWS][D] f16, K^T [D][BC] f16, V [BC][D] f16,
  // and (when the head_dim is split across warps) the f32 partial-S buffer
  // [DPS][BR][BC]. The warp-head variant has no partial-S buffer: S never
  // leaves the warp.
  //
  // Every f16 tile row is padded by 8 elements (16 bytes) — the swizzle. A
  // row's natural stride is a multiple of 128 bytes for every supported
  // head_dim and for BC=16 (D=64/256/512 -> 128/512/1024 bytes; BC=16 -> 32
  // bytes), so the rows one LDSM wavefront touches all start in the same
  // bank segment. The 16-byte pad rotates each successive row by four banks,
  // so the 8 rows a tile reads occupy 8 distinct 16-byte segments in both
  // directions. The pad is a multiple of 16 bytes, so every row start (and
  // every following buffer offset) stays 16-byte aligned for ldmatrix and
  // cp.async.
  const int QD = D + 8;    // Q row stride (f16 elements)
  const int KBC = BC + 8;  // K^T row stride
  const int qBytes = QROWS * QD * 2;
  const int kByteOff = qBytes;
  const int vByteOff = kByteOff + D * KBC * 2;
  const int afterV = vByteOff + BC * QD * 2;
  // The partial-S buffer is only live after every warp has loaded its Q
  // fragments, so it reuses the Q staging bytes when it fits (traffic and
  // capacity both); the barrier after the fragment loads orders the handoff.
  // It cannot share the region with the cp.async buffers: those are written
  // from the prologue on.
  const int sBytes = DPS > 1 ? DPS * QROWS * BC * 4 : 0;
  const int abBytes = ASYNC ? ABUF * 2 * BC * D * 4 : 0;
  const bool abOverlap = ASYNC && abBytes <= qBytes && QREG;
  const bool sOverlap = !abOverlap && sBytes > 0 && sBytes <= qBytes && QREG;
  const int sByteOff = sOverlap ? 0 : afterV;
  // The cp.async variant needs ABUF f32 stage buffers of K|V tile data. Q is
  // staged once and then lives in registers for the whole key-tile loop, so
  // when the stage buffers fit in Q's bytes they reuse that region (no extra
  // shared memory); a barrier after the Q fragment loads makes the handoff
  // safe. Larger stage buffers append after the partial-S buffer.
  const int aByteOff = abOverlap ? 0 : afterV + (sOverlap ? 0 : sBytes);
  ci("xkb", kByteOff);
  ci("xvb", vByteOff);
  ci("xsb", sByteOff);
  ci("xab", aByteOff);
  if (GQA != 4 && GQA != 7) c32("gqa", GQA);

  const std::string FUNC =
      "gpu.func @fa(%q: !llvm.ptr, %kb: !llvm.ptr, %vb: !llvm.ptr, "
      "%kc: !llvm.ptr, %vc: !llvm.ptr, %startp: !llvm.ptr, %nslots: i64, "
      "%nhq: i32, %nhkv: i32, %n: i32, %window: i64, %scale: f32, "
      "%out: !llvm.ptr) kernel {";

  const std::string tid = e.val("gpu.thread_id x");
  // head_fast swaps the two grid dimensions: bx still means the query tile
  // and by the head throughout, only the launch order changes.
  const std::string bx = e.val(sh.head_fast ? "gpu.block_id y" : "gpu.block_id x");
  const std::string by = e.val(sh.head_fast ? "gpu.block_id x" : "gpu.block_id y");
  const std::string smem =
      e.val("gpu.dynamic_shared_memory : memref<?xi8, "
            "#gpu.address_space<workgroup>>");
  const std::string qmem = e.val("memref.view " + smem + "[" + C["x0"] +
                                 "][] : memref<?xi8, "
                                 "#gpu.address_space<workgroup>> to memref<" +
                                 s(QROWS) + "x" + s(QD) +
                                 "xf16, #gpu.address_space<workgroup>>");
  const std::string ktmem = e.val("memref.view " + smem + "[" + C["xkb"] +
                                  "][] : memref<?xi8, "
                                  "#gpu.address_space<workgroup>> to memref<" +
                                  s(D) + "x" + s(KBC) +
                                  "xf16, #gpu.address_space<workgroup>>");
  const std::string vmem = e.val("memref.view " + smem + "[" + C["xvb"] +
                                 "][] : memref<?xi8, "
                                 "#gpu.address_space<workgroup>> to memref<" +
                                 s(BC) + "x" + s(QD) +
                                 "xf16, #gpu.address_space<workgroup>>");
  const std::string smem_s =
      DPS > 1 ? e.val("memref.view " + smem + "[" + C["xsb"] +
                      "][] : memref<?xi8, "
                      "#gpu.address_space<workgroup>> to memref<" +
                      s(DPS) + "x" + s(QROWS) + "x" + s(BC) +
                      "xf32, #gpu.address_space<workgroup>>")
              : std::string();
  // [ABUF][K tile | V tile] f32 staging buffers for the cp.async pipeline,
  // plus the shared-space base pointer cp.async writes through.
  const std::string amem =
      ASYNC ? e.val("memref.view " + smem + "[" + C["xab"] +
                    "][] : memref<?xi8, "
                    "#gpu.address_space<workgroup>> to memref<" +
                    s(ABUF) + "x" + s(2 * BC * D) +
                    "xf32, #gpu.address_space<workgroup>>")
            : std::string();
  // Vector-element views for the in-shared conversion: one element is the
  // 16-byte f32 chunk / its 8-byte f16 quad. memref.load/store of a vector
  // element lowers through the memref converter (vector.load on a workgroup
  // memref does not).
  const std::string amemv =
      ASYNC ? e.val("memref.view " + smem + "[" + C["xab"] +
                    "][] : memref<?xi8, #gpu.address_space<workgroup>> to memref<" +
                    s(ABUF) + "x" + s(2 * BC * D / 4) +
                    "xvector<4xf32>, #gpu.address_space<workgroup>>")
            : std::string();
  const std::string vmemv =
      ASYNC ? e.val("memref.view " + smem + "[" + C["xvb"] +
                    "][] : memref<?xi8, #gpu.address_space<workgroup>> to memref<" +
                    s(BC) + "x" + s(QD / 4) +
                    "xvector<4xf16>, #gpu.address_space<workgroup>>")
            : std::string();
  std::string abase;
  if (ASYNC) {
    const std::string ai =
        e.val("memref.extract_aligned_pointer_as_index " + amem +
              " : memref<" + s(ABUF) + "x" + s(2 * BC * D) +
              "xf32, #gpu.address_space<workgroup>> -> index");
    const std::string ai64 = e.val("arith.index_cast " + ai + " : index to i64");
    abase = e.val("llvm.inttoptr " + ai64 + " : i64 to !llvm.ptr<3>");
  }

  const std::string tid_i =
      e.val("arith.index_cast " + tid + " : index to i32");
  const std::string lane =
      e.val("arith.andi " + tid_i + ", " + C["c31"] + " : i32");
  const std::string warp =
      e.val("arith.shrui " + tid_i + ", " + C["c5"] + " : i32");
  // Warp w owns query rows [rowchunk*16, rowchunk*16+16) and output columns
  // [dchunk*DC, dchunk*DC+DC). With dps = 1 the row chunk is the whole warp
  // role and the D split is trivial.
  if (DPS != 1) c32("cdps", DPS);
  // Warp-head: every warp covers one 16-row chunk and the whole head_dim.
  // Warp roles are head-major: warp = headloc * WROW + rowchunk, so the first
  // WROW warps serve the first query head's chunks and all warps of one KV
  // head share the staged K/V tile.
  // With GQA packing the warp index also selects which packed query head the
  // warp serves: warp = headloc * (WROW * DPS) + rowchunk * DPS + dchunk.
  std::string headloc = C["c0"];
  std::string wrem = warp;
  if (WH && WROW > 1) {
    const std::string wd = e.val("arith.constant " + s(WROW) + " : i32");
    headloc = e.val("arith.divui " + warp + ", " + wd + " : i32");
    wrem = e.val("arith.remui " + warp + ", " + wd + " : i32");
  } else if (!WH && PACK > 1) {
    const std::string wd = e.val("arith.constant " + s(WROW * DPS) + " : i32");
    headloc = e.val("arith.divui " + warp + ", " + wd + " : i32");
    wrem = e.val("arith.remui " + warp + ", " + wd + " : i32");
  }
  const std::string rowchunk = WH ? (WROW > 1 ? wrem : C["c0"])
      : DPS == 1
      ? wrem
      : e.val("arith.divui " + wrem + ", " + C["cdps"] + " : i32");
  const std::string dchunk = DPS == 1
      ? C["c0"]
      : e.val("arith.remui " + wrem + ", " + C["cdps"] + " : i32");
  const std::string dbase = DPS == 1
      ? C["c0"]
      : e.val("arith.muli " + dchunk + ", " +
              e.val("arith.constant " + s(DC) + " : i32") + " : i32");
  // dbase as an index (smem views / V columns) and as i64 (output offsets).
  const std::string dbase_i = e.val("arith.index_cast " + dbase +
                                    " : i32 to index");
  const std::string dbase64 = e.val("arith.extsi " + dbase + " : i32 to i64");
  const std::string g = e.val("arith.shrui " + lane + ", " + C["c2"] + " : i32");
  const std::string tc = e.val("arith.andi " + lane + ", " + C["c3"] + " : i32");
  const std::string lane15 =
      e.val("arith.andi " + lane + ", " + C["c15"] + " : i32");
  const std::string lsh16 =
      e.val("arith.shrui " + lane + ", " + C["c4"] + " : i32");  // lane>>4
  const std::string bx_i = e.val("arith.index_cast " + bx + " : index to i32");
  const std::string by_i = e.val("arith.index_cast " + by + " : index to i32");
  const std::string bx64 = e.val("arith.extsi " + bx_i + " : i32 to i64");
  const std::string n64 = e.val("arith.extsi %n : i32 to i64");
  const std::string nhq64 = e.val("arith.extui %nhq : i32 to i64");
  const std::string nhkv64 = e.val("arith.extui %nhkv : i32 to i64");
  // Full attention has no cache and no reused prefix: every key is in the
  // batch plane, so the start position is the constant 0 and %startp is never
  // dereferenced (the launch passes no start buffer).
  const std::string start =
      FULL ? C["l0"] : e.val("llvm.load %startp : !llvm.ptr -> i64");
  const std::string divc =
      GQA == 7 ? C["c7"] : GQA == 4 ? C["c4"] : C["gqa"];
  // Grid y is the KV head in the warp-head variant (each warp takes one of its
  // gqa query heads); otherwise it is the packed query-head group, which
  // covers gqa_pack consecutive query heads of one KV head.
  std::string hq = by_i;
  if (WH) {
    const std::string gqac = GQA == 4 ? C["c4"] : GQA == 7 ? C["c7"] : C["gqa"];
    hq = e.val("arith.muli " + by_i + ", " + gqac + " : i32");
    // one 16-row chunk per head (WROW == 1): the warp index is the head
    hq = e.val("arith.addi " + hq + ", " +
               (WROW > 1 ? headloc : warp) + " : i32");
  } else if (PACK > 1) {
    const std::string packc = e.val("arith.constant " + s(PACK) + " : i32");
    hq = e.val("arith.muli " + by_i + ", " + packc + " : i32");
    hq = e.val("arith.addi " + hq + ", " + headloc + " : i32");
  }
  const std::string hkv =
      WH ? by_i : e.val("arith.divui " + hq + ", " + divc + " : i32");
  const std::string hkv64 = e.val("arith.extui " + hkv + " : i32 to i64");
  const std::string hq64 = e.val("arith.extui " + hq + " : i32 to i64");
  const std::string g64 = e.val("arith.extsi " + g + " : i32 to i64");
  const std::string tc64 = e.val("arith.extsi " + tc + " : i32 to i64");
  // Absolute first query position of this block: bx * Br.
  const std::string bxbr =
      e.val("arith.muli " + bx64 + ", " + C["lbr"] + " : i64");

  // ---- Q tile: [QROWS][D] f16 ---------------------------------------------
  // Warp-head: QROWS = gqa * BR rows, one br-row tile per query head of this
  // KV head; the staged row's head is by*gqa + row/BR and its position within
  // the head is row%BR.
  e.op("scf.for %qi = " + tid + " to " + C["xq"] + " step " + C["xthr"] +
       " : index {");
  {
    const std::string kk = e.val("arith.divui %qi, " + C["xD"] + " : index");
    const std::string dd = e.val("arith.remui %qi, " + C["xD"] + " : index");
    const std::string dd64 = e.val("arith.index_cast " + dd + " : index to i64");
    std::string qrow, staged_hd64;
    if (WH) {
      const std::string kk32 =
          e.val("arith.index_cast " + kk + " : index to i32");
      const std::string hloc = e.val("arith.divui " + kk32 + ", " + C["cbr"] +
                                     " : i32");
      const std::string rloc = e.val("arith.remui " + kk32 + ", " + C["cbr"] +
                                     " : i32");
      const std::string rloc64 =
          e.val("arith.extsi " + rloc + " : i32 to i64");
      qrow = e.val("arith.addi " + bxbr + ", " + rloc64 + " : i64");
      const std::string gqac =
          GQA == 4 ? C["c4"] : GQA == 7 ? C["c7"] : C["gqa"];
      std::string hd = e.val("arith.muli " + by_i + ", " + gqac + " : i32");
      hd = e.val("arith.addi " + hd + ", " + hloc + " : i32");
      staged_hd64 = e.val("arith.extui " + hd + " : i32 to i64");
    } else if (PACK > 1) {
      // Staged row kk belongs to packed head kk/BR at row kk%BR.
      const std::string kk32 =
          e.val("arith.index_cast " + kk + " : index to i32");
      const std::string hloc =
          e.val("arith.divui " + kk32 + ", " + C["cbr"] + " : i32");
      const std::string rloc =
          e.val("arith.remui " + kk32 + ", " + C["cbr"] + " : i32");
      const std::string rloc64 =
          e.val("arith.extsi " + rloc + " : i32 to i64");
      qrow = e.val("arith.addi " + bxbr + ", " + rloc64 + " : i64");
      const std::string packc = e.val("arith.constant " + s(PACK) + " : i32");
      std::string hd = e.val("arith.muli " + by_i + ", " + packc + " : i32");
      hd = e.val("arith.addi " + hd + ", " + hloc + " : i32");
      staged_hd64 = e.val("arith.extui " + hd + " : i32 to i64");
    } else {
      const std::string kk64 =
          e.val("arith.index_cast " + kk + " : index to i64");
      qrow = e.val("arith.addi " + bxbr + ", " + kk64 + " : i64");
      staged_hd64 = hq64;
    }
    const std::string okq = e.val("arith.cmpi slt, " + qrow + ", " + n64 +
                                  " : i64");
    const std::string qv = e.val("scf.if " + okq + " -> f32 {");
    {
      const std::string off =
          e.val("arith.muli " + qrow + ", " + nhq64 + " : i64");
      const std::string off2 =
          e.val("arith.addi " + off + ", " + staged_hd64 + " : i64");
      const std::string off3 =
          e.val("arith.muli " + off2 + ", " + C["ld"] + " : i64");
      const std::string off4 =
          e.val("arith.addi " + off3 + ", " + dd64 + " : i64");
      const std::string qp = e.val("llvm.getelementptr %q[" + off4 +
                                   "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      const std::string qval = e.val("llvm.load " + qp + " : !llvm.ptr -> f32");
      e.op("scf.yield " + qval + " : f32");
    }
    e.op("} else {");
    e.op("scf.yield " + C["cf0"] + " : f32");
    e.op("}");
    const std::string qh = e.val("arith.truncf " + qv + " : f32 to f16");
    e.op("memref.store " + qh + ", " + qmem + "[" + kk + ", " + dd +
         "] : memref<" + s(QROWS) + "x" + s(QD) +
         "xf16, #gpu.address_space<workgroup>>");
  }
  e.op("}");
  e.op("gpu.barrier");

  // ---- Q fragments (invariant across key tiles) ---------------------------
  // Each warp loads its 16 query rows over its DC-column slice of head_dim
  // and holds them in registers for the whole key-tile loop.
  // Warp-head: warp = headloc*WROW + rowchunk, and the staged Q tile is
  // head-major with WROW chunks per head, so the warp index is its 16-row
  // chunk index directly.
  std::string qbase = WH ? warp : rowchunk;
  if (!WH && PACK > 1) {
    // 16-row chunk index within the packed Q tile: one tile of WROW chunks
    // per packed head.
    const std::string wrowc = e.val("arith.constant " + s(WROW) + " : i32");
    qbase = e.val("arith.muli " + headloc + ", " + wrowc + " : i32");
    qbase = e.val("arith.addi " + qbase + ", " + rowchunk + " : i32");
  }
  const std::string qrow16 =
      e.val("arith.muli " + qbase + ", " + C["c16"] + " : i32");
  // The warp's Q fragments: 16 rows x DC columns, KT ldmatrix of 4 tiles.
  // With q_in_reg they are emitted once and held in registers for the whole
  // key loop; without it every key tile reloads them from the staged Q tile
  // (llama.cpp's Q_in_reg=false), trading KT ldmatrix per tile for the
  // dc/4 registers the fragments would occupy.
  const auto emit_qfrags = [&]() {
    std::vector<std::string> out;
    for (int k0 = 0; k0 < DC; k0 += 16) {
      std::string row = e.val("arith.addi " + qrow16 + ", " + lane15 + " : i32");
      std::string col = e.val("arith.muli " + lsh16 + ", " + C["c8"] + " : i32");
      if (k0 != 0) {
        const std::string kc = e.val("arith.constant " + s(k0) + " : i32");
        col = e.val("arith.addi " + col + ", " + kc + " : i32");
      }
      if (DPS != 1)
        col = e.val("arith.addi " + col + ", " + dbase + " : i32");
      const std::string ri =
          e.val("arith.index_cast " + row + " : i32 to index");
      const std::string ci2 =
          e.val("arith.index_cast " + col + " : i32 to index");
      out.push_back(e.val("nvgpu.ldmatrix " + qmem + "[" + ri + ", " + ci2 +
                          "] {numTiles = 4 : i32, transpose = false} : memref<" +
                          s(QROWS) + "x" + s(QD) +
                          "xf16, #gpu.address_space<workgroup>> -> "
                          "vector<4x2xf16>"));
    }
    return out;
  };
  std::vector<std::string> aq =
      QREG ? emit_qfrags() : std::vector<std::string>();
  // Every warp holds its Q fragments now; the Q staging region can be reused
  // by the cp.async stage buffers or the partial-S buffer (see the
  // shared-memory layout above). The barrier orders the last Q read before
  // the first write to that region.
  if (sOverlap || (ASYNC && abOverlap)) e.op("gpu.barrier");

  // ---- key-tile loop bounds ----------------------------------------------
  // n_blk = min(BR, n - bx*BR); the last absolute key this block sees is
  // start + bx*BR + n_blk - 1, and the loop's upper bound is exclusive.
  const std::string nrem =
      e.val("arith.subi " + n64 + ", " + bxbr + " : i64");
  const std::string nblk =
      e.val("arith.minsi " + nrem + ", " + C["lbr"] + " : i64");
  const std::string keyend0 =
      e.val("arith.addi " + start + ", " + bxbr + " : i64");
  // Full attention: the key range is [0, n) for every block, independent of
  // the block's query rows (non-causal). The last key tile is partial
  // whenever n is not a multiple of bc; the mask keeps its tail out of the
  // softmax, and the staging clamps those keys to n-1.
  const std::string keyend1 = FULL
      ? n64
      : e.val("arith.addi " + keyend0 + ", " + nblk + " : i64");
  const std::string keyend =
      e.val("arith.subi " + keyend1 + ", " + C["l1"] + " : i64");
  const std::string &abs_pb = keyend0;
  std::string j0s = C["l0"];
  if (sh.window_mask) {
    const std::string haswin =
        e.val("arith.cmpi sgt, %window, " + C["l0"] + " : i64");
    const std::string big =
        e.val("arith.cmpi sge, " + abs_pb + ", %window : i64");
    const std::string ws =
        e.val("arith.subi " + abs_pb + ", %window : i64");
    const std::string ws1 = e.val("arith.addi " + ws + ", " + C["l1"] + " : i64");
    const std::string cond =
        e.val("arith.andi " + haswin + ", " + big + " : i1");
    const std::string key_start =
        e.val("arith.select " + cond + ", " + ws1 + ", " + C["l0"] + " : i64");
    j0s = e.val("arith.muli " +
                e.val("arith.divsi " + key_start + ", " + C["lbc"] + " : i64") +
                ", " + C["lbc"] + " : i64");
  }

  // ---- per-row absolute positions ----------------------------------------
  const std::string w16_64 = e.val("arith.constant 16 : i64");
  const std::string rowchunk64 =
      e.val("arith.extsi " + rowchunk + " : i32 to i64");
  const std::string warprow = e.val("arith.muli " + rowchunk64 + ", " + w16_64 +
                                    " : i64");
  const std::string rowbase =
      e.val("arith.addi " + abs_pb + ", " + warprow + " : i64");
  const std::string p0 = e.val("arith.addi " + rowbase + ", " + g64 + " : i64");
  const std::string p1 = e.val("arith.addi " + p0 + ", " + C["l8"] + " : i64");
  const auto low_of = [&](const std::string &p) -> std::string {
    if (!sh.window_mask) return C["l0"];
    const std::string hasw =
        e.val("arith.cmpi sgt, %window, " + C["l0"] + " : i64");
    const std::string big = e.val("arith.cmpi sge, " + p + ", %window : i64");
    const std::string ws = e.val("arith.subi " + p + ", %window : i64");
    const std::string ws1 = e.val("arith.addi " + ws + ", " + C["l1"] + " : i64");
    const std::string cond = e.val("arith.andi " + hasw + ", " + big + " : i1");
    return e.val("arith.select " + cond + ", " + ws1 + ", " + C["l0"] +
                 " : i64");
  };
  const std::string low0 = low_of(p0);
  const std::string low1 = low_of(p1);
  // Full attention: mask only the keys past the key range's end. The bound is
  // the same for every query row (no causal or window term), and keys before
  // 0 do not exist.
  const std::string maskhi0 = FULL ? keyend : p0;
  const std::string maskhi1 = FULL ? keyend : p1;
  const std::string masklo0 = FULL ? C["l0"] : low0;
  const std::string masklo1 = FULL ? C["l0"] : low1;

  // ---- online-softmax loop ------------------------------------------------
  // iter_args: O[0..NT-1] (2x2 f32 each), then m0, m1, l0, l1.
  std::vector<std::string> names;
  std::vector<std::string> init;
  std::vector<std::string> types;
  std::vector<std::string> o_cur(NT);
  for (int i = 0; i < NT; ++i) {
    o_cur[i] = e.val("arith.constant dense<0.0> : vector<2x2xf32>");
    names.push_back("%o" + s(i));
    init.push_back(o_cur[i]);
    types.push_back("vector<2x2xf32>");
  }
  names.push_back("%m0"); init.push_back(C["cneg"]); types.push_back("f32");
  names.push_back("%m1"); init.push_back(C["cneg"]); types.push_back("f32");
  names.push_back("%l0"); init.push_back(C["cf0"]); types.push_back("f32");
  names.push_back("%l1"); init.push_back(C["cf0"]); types.push_back("f32");
  std::string ia = "iter_args(";
  std::string ty = " -> (";
  std::string loopres;
  for (size_t i = 0; i < names.size(); ++i) {
    ia += (i ? ", " : "") + names[i] + " = " + init[i];
    ty += (i ? ", " : "") + types[i];
    loopres += (i ? ", " : "") + std::string("%r") + s(int(i));
  }
  ia += ")";
  ty += ")";
  const std::string j0sx = e.val("arith.index_cast " + j0s + " : i64 to index");
  const std::string kex = e.val("arith.index_cast " + keyend1 +
                                " : i64 to index");

  // ---- cp.async K/V staging (C4) -----------------------------------------
  // emit_issue copies the f32 key tile starting at absolute key `tstart` into
  // stage buffer `slot`: each thread moves 16-byte chunks of the K tile and of
  // the V tile. Keys past the last valid key are clamped to it -- the softmax
  // masks them, so their staged value never contributes, and the address stays
  // in range. The copies form one commit group per tile.
  const auto emit_issue = [&](const std::string &tstart,
                              const std::string &slot) {
    e.op("scf.for %ci = " + tid + " to " + C["xckv4"] + " step " + C["xthr"] +
         " : index {");
    const std::string key = e.val("arith.divui %ci, " + C["xd4"] + " : index");
    const std::string dq = e.val("arith.remui %ci, " + C["xd4"] + " : index");
    const std::string key64 =
        e.val("arith.index_cast " + key + " : index to i64");
    const std::string dq64 = e.val("arith.index_cast " + dq + " : index to i64");
    const std::string jr =
        e.val("arith.addi " + tstart + ", " + key64 + " : i64");
    const std::string j = e.val("arith.minsi " + jr + ", " + keyend + " : i64");
    std::string rp, rpv;
    if (FULL) {
      // Full attention reads the batch planes only: no cache pointer, no
      // %nslots modulo (the launch passes no cache and no start buffer).
      const std::string bi =
          e.val("arith.subi " + j + ", " + start + " : i64");
      const std::string bo1 =
          e.val("arith.muli " + bi + ", " + nhkv64 + " : i64");
      const std::string bo2 =
          e.val("arith.addi " + bo1 + ", " + hkv64 + " : i64");
      const std::string bo3 =
          e.val("arith.muli " + bo2 + ", " + C["ld"] + " : i64");
      const std::string d4 =
          e.val("arith.muli " + dq64 + ", " + C["l4"] + " : i64");
      const std::string bo4 =
          e.val("arith.addi " + bo3 + ", " + d4 + " : i64");
      rp = e.val("llvm.getelementptr %kb[" + bo4 +
                 "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      rpv = e.val("llvm.getelementptr %vb[" + bo4 +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
    } else {
      const std::string isc =
          e.val("arith.cmpi slt, " + j + ", " + start + " : i64");
      const std::string sl = e.val("arith.remui " + j + ", %nslots : i64");
      const std::string co1 = e.val("arith.muli " + sl + ", " + nhkv64 + " : i64");
      const std::string co2 = e.val("arith.addi " + co1 + ", " + hkv64 + " : i64");
      const std::string co3 = e.val("arith.muli " + co2 + ", " + C["ld"] + " : i64");
      const std::string d4 = e.val("arith.muli " + dq64 + ", " + C["l4"] + " : i64");
      const std::string co4 = e.val("arith.addi " + co3 + ", " + d4 + " : i64");
      const std::string bi =
          e.val("arith.subi " + j + ", " + start + " : i64");
      const std::string bo1 =
          e.val("arith.muli " + bi + ", " + nhkv64 + " : i64");
      const std::string bo2 =
          e.val("arith.addi " + bo1 + ", " + hkv64 + " : i64");
      const std::string bo3 =
          e.val("arith.muli " + bo2 + ", " + C["ld"] + " : i64");
      const std::string bo4 =
          e.val("arith.addi " + bo3 + ", " + d4 + " : i64");
      const std::string bp =
          e.val("llvm.getelementptr %kb[" + bo4 +
                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      const std::string bpv =
          e.val("llvm.getelementptr %vb[" + bo4 +
                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      if (KVCACHE) {
        // Only the f32 batch tile can be copied into the f32 stage buffer. A
        // chunk whose key lives in the cache is skipped: the conversion step
        // reads that key from the cache directly.
        const std::string inbatch =
            e.val("arith.cmpi sge, " + j + ", " + start + " : i64");
        e.op("scf.if " + inbatch + " {");
        rp = bp;
        rpv = bpv;
      } else {
        const std::string cp =
            e.val("llvm.getelementptr %kc[" + co4 +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
        const std::string cpv =
            e.val("llvm.getelementptr %vc[" + co4 +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
        rp = e.val("llvm.select " + isc + ", " + cp + ", " + bp +
                   " : i1, !llvm.ptr");
        rpv = e.val("llvm.select " + isc + ", " + cpv + ", " + bpv +
                    " : i1, !llvm.ptr");
      }
    }
    // Stage-buffer offsets: [slot][K tile][key][4 f32]; V follows at +BC*D.
    const std::string krow =
        e.val("arith.muli " + key + ", " + C["xD"] + " : index");
    const std::string koff =
        e.val("arith.addi " + krow + ", " +
              e.val("arith.muli " + dq + ", " + C["x4i"] + " : index") +
              " : index");
    const std::string soff =
        e.val("arith.addi " +
              e.val("arith.muli " + slot + ", " + C["xstage"] + " : index") +
              ", " + koff + " : index");
    const std::string soff64 =
        e.val("arith.index_cast " + soff + " : index to i64");
    const std::string voff64 =
        e.val("arith.addi " + soff64 + ", " + C["lbcd"] + " : i64");
    const std::string sp =
        e.val("llvm.getelementptr " + abase + "[" + soff64 +
              "] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32");
    const std::string spv =
        e.val("llvm.getelementptr " + abase + "[" + voff64 +
              "] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32");
    const std::string gp =
        e.val("llvm.addrspacecast " + rp + " : !llvm.ptr to !llvm.ptr<1>");
    const std::string gpv =
        e.val("llvm.addrspacecast " + rpv + " : !llvm.ptr to !llvm.ptr<1>");
    e.op("nvvm.cp.async.shared.global " + sp + ", " + gp +
         ", 16, cache = ca : !llvm.ptr<3>, !llvm.ptr<1>");
    e.op("nvvm.cp.async.shared.global " + spv + ", " + gpv +
         ", 16, cache = ca : !llvm.ptr<3>, !llvm.ptr<1>");
    if (KVCACHE) e.op("}");
    e.op("}");
  };
  // emit_convert turns stage buffer `slot` into the f16 K^T and V tiles with
  // vectorized in-shared loads/stores. The tile contents and the f32 -> f16
  // truncation are the synchronous path's. `tstart` is the tile's absolute
  // first key: with an f16 KV cache the stage buffer only holds batch keys, so
  // a key at or above `start` comes from the stage buffer and one below it is
  // loaded from the cache (already f16, stored as-is).
  const auto emit_convert = [&](const std::string &slot,
                                const std::string &tstart) {
    const std::string amt =
        "memref<" + s(ABUF) + "x" + s(2 * BC * D / 4) +
        "xvector<4xf32>, #gpu.address_space<workgroup>>";
    const std::string vmt =
        "memref<" + s(BC) + "x" + s(QD / 4) +
        "xvector<4xf16>, #gpu.address_space<workgroup>>";
    // The absolute key of this chunk's row and whether it is cache-resident.
    const auto chunk_key = [&]() { return e.val("arith.divui %ci, " + C["xd4"] + " : index"); };
    const auto cached_of = [&](const std::string &key) {
      const std::string key64 =
          e.val("arith.index_cast " + key + " : index to i64");
      const std::string j =
          e.val("arith.addi " + tstart + ", " + key64 + " : i64");
      return std::pair<std::string, std::string>{
          j, e.val("arith.cmpi slt, " + j + ", " + start + " : i64")};
    };
    // One f16 element of the cache row for this chunk's key, element `drow`.
    // A q8 row is D int8 values then the row's f32 scale at byte offset D, so
    // it is addressed in bytes and dequantized (the shared tile is f16 either
    // way).
    const auto cache_elem = [&](const std::string &which,
                                const std::string &j, const std::string &drow) {
      const std::string sl = e.val("arith.remui " + j + ", %nslots : i64");
      const std::string co1 =
          e.val("arith.muli " + sl + ", " + nhkv64 + " : i64");
      const std::string co2 =
          e.val("arith.addi " + co1 + ", " + hkv64 + " : i64");
      const std::string co3 =
          e.val("arith.muli " + co2 + ", " + (sh.kv_q8 ? C["lq"] : C["ld"]) +
                " : i64");
      const std::string dr64 =
          e.val("arith.index_cast " + drow + " : index to i64");
      const std::string co4 =
          e.val("arith.addi " + co3 + ", " + dr64 + " : i64");
      if (sh.kv_q8) {
        const std::string cp =
            e.val("llvm.getelementptr %" + which + "[" + co4 +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
        const std::string soff =
            e.val("arith.addi " + co3 + ", " + C["ld"] + " : i64");
        const std::string sp =
            e.val("llvm.getelementptr %" + which + "[" + soff +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
        const std::string sv = e.val("llvm.load " + sp + " : !llvm.ptr -> f32");
        const std::string q = e.val("llvm.load " + cp + " : !llvm.ptr -> i8");
        const std::string q32 = e.val("arith.extsi " + q + " : i8 to i32");
        const std::string qf = e.val("arith.sitofp " + q32 + " : i32 to f32");
        const std::string dv = e.val("arith.mulf " + qf + ", " + sv + " : f32");
        return e.val("arith.truncf " + dv + " : f32 to f16");
      }
      const std::string cp =
          e.val("llvm.getelementptr %" + which + "[" + co4 +
                "] : (!llvm.ptr, i64) -> !llvm.ptr, f16");
      return e.val("llvm.load " + cp + " : !llvm.ptr -> f16");
    };
    // K: the stage buffer's [key][D] f32 chunks (chunk %ci of the tile) ->
    // ktmem [D][BC] f16 elements.
    e.op("scf.for %ci = " + tid + " to " + C["xckv4"] + " step " + C["xthr"] +
         " : index {");
    {
      const std::string key = chunk_key();
      const std::string dq = e.val("arith.remui %ci, " + C["xd4"] + " : index");
      const std::string dq4 = e.val("arith.muli " + dq + ", " + C["x4i"] +
                                    " : index");
      const std::string kstore = " : memref<" + s(D) + "x" + s(KBC) +
                                 "xf16, #gpu.address_space<workgroup>>";
      if (KVCACHE) {
        const auto [j, cached] = cached_of(key);
        e.op("scf.if " + cached + " {");
        for (int i = 0; i < 4; ++i) {
          std::string drow = dq4;
          if (i) {
            const std::string ii = e.val("arith.constant " + s(i) + " : index");
            drow = e.val("arith.addi " + dq4 + ", " + ii + " : index");
          }
          e.op("memref.store " + cache_elem("kc", j, drow) + ", " + ktmem + "[" +
               drow + ", " + key + "]" + kstore);
        }
        e.op("} else {");
      }
      const std::string v = e.val("memref.load " + amemv + "[" + slot + ", %ci" +
                                  "] : " + amt);
      const std::string h =
          e.val("arith.truncf " + v + " : vector<4xf32> to vector<4xf16>");
      for (int i = 0; i < 4; ++i) {
        std::string drow = dq4;
        if (i) {
          const std::string ii = e.val("arith.constant " + s(i) + " : index");
          drow = e.val("arith.addi " + dq4 + ", " + ii + " : index");
        }
        e.op("memref.store " +
             e.val("vector.extract " + h + "[" + s(i) +
                   "] : f16 from vector<4xf16>") +
             ", " + ktmem + "[" + drow + ", " + key + "]" + kstore);
      }
      if (KVCACHE) e.op("}");
    }
    e.op("}");
    // V: the V half's [key][D] f32 chunks (chunk %ci + BC*D/4 of the stage
    // buffer) -> vmem [key][dq*4 .. +4] f16.
    e.op("scf.for %ci = " + tid + " to " + C["xckv4"] + " step " + C["xthr"] +
         " : index {");
    {
      const std::string key = chunk_key();
      const std::string dq = e.val("arith.remui %ci, " + C["xd4"] + " : index");
      const std::string dq4 = e.val("arith.muli " + dq + ", " + C["x4i"] +
                                    " : index");
      const std::string vstore =
          " : memref<" + s(BC) + "x" + s(QD) +
          "xf16, #gpu.address_space<workgroup>>";
      if (KVCACHE) {
        const auto [j, cached] = cached_of(key);
        e.op("scf.if " + cached + " {");
        for (int i = 0; i < 4; ++i) {
          std::string drow = dq4;
          if (i) {
            const std::string ii = e.val("arith.constant " + s(i) + " : index");
            drow = e.val("arith.addi " + dq4 + ", " + ii + " : index");
          }
          e.op("memref.store " + cache_elem("vc", j, drow) + ", " + vmem + "[" +
               key + ", " + drow + "]" + vstore);
        }
        e.op("} else {");
      }
      const std::string vidx =
          e.val("arith.addi %ci, " + C["xckv4"] + " : index");
      const std::string v = e.val("memref.load " + amemv + "[" + slot + ", " +
                                  vidx + "] : " + amt);
      const std::string h =
          e.val("arith.truncf " + v + " : vector<4xf32> to vector<4xf16>");
      e.op("memref.store " + h + ", " + vmemv + "[" + key + ", " + dq + "] : " +
           vmt);
      if (KVCACHE) e.op("}");
    }
    e.op("}");
  };
  if (ASYNC) {
    // Prologue: fill every stage buffer before the first conversion.
    for (int t = 0; t < ABUF; ++t) {
      std::string ts = j0s;
      if (t) {
        const std::string lt = e.val("arith.constant " + s(t * BC) + " : i64");
        ts = e.val("arith.addi " + j0s + ", " + lt + " : i64");
      }
      emit_issue(ts, e.val("arith.constant " + s(t) + " : index"));
      e.op("nvvm.cp.async.commit.group");
    }
  }
  e.op(loopres + " = scf.for %j0 = " + j0sx + " to " + kex + " step " +
       C["xbc"] + " " + ia + ty + " {");
  const std::string j0v = e.val("arith.index_cast %j0 : index to i64");
  std::map<std::string, std::string> cur;  // iter-arg name -> current value
  for (size_t i = 0; i < names.size(); ++i) cur[names[i]] = names[i];

  // ---- stage K/V for this key tile ---------------------------------------
  if (ASYNC) {
    // Wait for this tile's cp.async group; ABUF-1 newer groups may remain in
    // flight. Then every thread's copies are visible, and the f32 stage buffer
    // can be converted into the f16 mma tiles. The second barrier orders the
    // conversion's reads of the stage buffer before the prefetch that reuses
    // it; the copy overlaps the compute below.
    e.op("nvvm.cp.async.wait.group " + s(ABUF - 1));
    e.op("gpu.barrier");
    std::string slot;
    if (ABUF > 1) {
      const std::string dlt =
          e.val("arith.subi %j0, " + j0sx + " : index");
      const std::string di =
          e.val("arith.divui " + dlt + ", " + C["xbc"] + " : index");
      slot = e.val("arith.remui " + di + ", " + C["xabuf"] + " : index");
    } else {
      slot = C["x0"];
    }
    emit_convert(slot, j0v);
    e.op("gpu.barrier");
    const std::string nstart =
        e.val("arith.addi " + j0v + ", " + C["ladv"] + " : i64");
    emit_issue(nstart, slot);
    e.op("nvvm.cp.async.commit.group");
  } else {
  for (const char *which : {"k", "v"}) {
    const bool is_k = std::string(which) == "k";
    e.op("scf.for %si = " + tid + " to " + C["xkv"] + " step " + C["xthr"] +
         " : index {");
    const std::string keyoff =
        e.val("arith.divui %si, " + C["xD"] + " : index");
    const std::string dd = e.val("arith.remui %si, " + C["xD"] + " : index");
    const std::string keyoff64 =
        e.val("arith.index_cast " + keyoff + " : index to i64");
    const std::string dd64 =
        e.val("arith.index_cast " + dd + " : index to i64");
    const std::string j = e.val("arith.addi " + j0v + ", " + keyoff64 + " : i64");
    const std::string okj =
        e.val("arith.cmpi sle, " + j + ", " + keyend + " : i64");
    const std::string vv = e.val("scf.if " + okj + " -> f32 {");
    {
      std::string vf;
      if (FULL) {
        // Batch planes only: no cache slot, no %nslots modulo.
        const std::string bname = is_k ? "kb" : "vb";
        const std::string bi =
            e.val("arith.subi " + j + ", " + start + " : i64");
        const std::string bo1 =
            e.val("arith.muli " + bi + ", " + nhkv64 + " : i64");
        const std::string bo2 =
            e.val("arith.addi " + bo1 + ", " + hkv64 + " : i64");
        const std::string bo3 =
            e.val("arith.muli " + bo2 + ", " + C["ld"] + " : i64");
        const std::string bo4 =
            e.val("arith.addi " + bo3 + ", " + dd64 + " : i64");
        const std::string bp =
            e.val("llvm.getelementptr %" + bname + "[" + bo4 +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
        vf = e.val("llvm.load " + bp + " : !llvm.ptr -> f32");
      } else {
        const std::string isc =
            e.val("arith.cmpi slt, " + j + ", " + start + " : i64");
        const std::string slot = e.val("arith.remui " + j + ", %nslots : i64");
        const std::string co1 =
            e.val("arith.muli " + slot + ", " + nhkv64 + " : i64");
        const std::string co2 =
            e.val("arith.addi " + co1 + ", " + hkv64 + " : i64");
        const std::string co3 =
            e.val("arith.muli " + co2 + ", " + (sh.kv_q8 ? C["lq"] : C["ld"]) +
                  " : i64");
        const std::string co4 =
            e.val("arith.addi " + co3 + ", " + dd64 + " : i64");
        const std::string cname = is_k ? "kc" : "vc";
        const std::string bname = is_k ? "kb" : "vb";
        const std::string bi =
            e.val("arith.subi " + j + ", " + start + " : i64");
        const std::string bo1 =
            e.val("arith.muli " + bi + ", " + nhkv64 + " : i64");
        const std::string bo2 =
            e.val("arith.addi " + bo1 + ", " + hkv64 + " : i64");
        const std::string bo3 =
            e.val("arith.muli " + bo2 + ", " + C["ld"] + " : i64");
        const std::string bo4 =
            e.val("arith.addi " + bo3 + ", " + dd64 + " : i64");
        if (KVCACHE) {
          // Narrow cache: the two sources have different element types, so the
          // load is a typed branch, not a pointer select. Widening the stored
          // f16 is exact (the cache holds fp16-rounded values); a q8 element
          // is dequantized with its row's f32 scale.
          std::string cv;
          if (sh.kv_q8) {
            const std::string cp =
                e.val("llvm.getelementptr %" + cname + "[" + co4 +
                      "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
            const std::string soff =
                e.val("arith.addi " + co3 + ", " + C["ld"] + " : i64");
            const std::string sp =
                e.val("llvm.getelementptr %" + cname + "[" + soff +
                      "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
            const std::string sv =
                e.val("llvm.load " + sp + " : !llvm.ptr -> f32");
            const std::string q =
                e.val("llvm.load " + cp + " : !llvm.ptr -> i8");
            const std::string q32 = e.val("arith.extsi " + q + " : i8 to i32");
            const std::string qf =
                e.val("arith.sitofp " + q32 + " : i32 to f32");
            cv = e.val("arith.mulf " + qf + ", " + sv + " : f32");
          } else {
            const std::string cp =
                e.val("llvm.getelementptr %" + cname + "[" + co4 +
                      "] : (!llvm.ptr, i64) -> !llvm.ptr, f16");
            const std::string lh =
                e.val("llvm.load " + cp + " : !llvm.ptr -> f16");
            cv = e.val("arith.extf " + lh + " : f16 to f32");
          }
          vf = e.val("scf.if " + isc + " -> f32 {");
          { e.op("scf.yield " + cv + " : f32"); }
          e.op("} else {");
          {
            const std::string bp =
                e.val("llvm.getelementptr %" + bname + "[" + bo4 +
                      "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
            const std::string lf =
                e.val("llvm.load " + bp + " : !llvm.ptr -> f32");
            e.op("scf.yield " + lf + " : f32");
          }
          e.op("}");
        } else {
          const std::string cp =
              e.val("llvm.getelementptr %" + cname + "[" + co4 +
                    "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
          const std::string bp =
              e.val("llvm.getelementptr %" + bname + "[" + bo4 +
                    "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
          const std::string rp =
              e.val("llvm.select " + isc + ", " + cp + ", " + bp +
                    " : i1, !llvm.ptr");
          vf = e.val("llvm.load " + rp + " : !llvm.ptr -> f32");
        }
      }
      e.op("scf.yield " + vf + " : f32");
    }
    e.op("} else {");
    e.op("scf.yield " + C["cf0"] + " : f32");
    e.op("}");
    const std::string h = e.val("arith.truncf " + vv + " : f32 to f16");
    if (is_k)
      e.op("memref.store " + h + ", " + ktmem + "[" + dd + ", " + keyoff +
           "] : memref<" + s(D) + "x" + s(KBC) +
           "xf16, #gpu.address_space<workgroup>>");
    else
      e.op("memref.store " + h + ", " + vmem + "[" + keyoff + ", " + dd +
           "] : memref<" + s(BC) + "x" + s(QD) +
           "xf16, #gpu.address_space<workgroup>>");
    e.op("}");
  }
  e.op("gpu.barrier");
  }

  // q_in_reg = false: reload this warp's Q fragments from the staged Q tile
  // for every key tile (the tile stays live, so no overlap aliasing).
  if (!QREG) aq = emit_qfrags();

  // ---- S = Q K^T for every sub-tile --------------------------------------
  // Each warp accumulates S over its DC-column slice of head_dim. With the
  // head_dim split across warps (DPS > 1) the partials go through shared
  // memory; every warp then sums them in warp order, so the reduction order
  // is fixed and the result does not depend on scheduling (batch invariance).
  // C fragment: [0][0]=row r col 2c, [0][1]=col 2c+1, [1][*]=row r+8.
  const auto ext = [&](const std::string &v, int r, int c) {
    return e.val("vector.extract " + v + "[" + s(r) + ", " + s(c) +
                 "] : f32 from vector<2x2xf32>");
  };
  std::vector<std::string> s0v(SUBS), s1v(SUBS);
  for (int sub = 0; sub < SUBS; ++sub) {
    const int key_off = sub * 16;
    std::string s0 = e.val("arith.constant dense<0.0> : vector<2x2xf32>");
    std::string s1 = e.val("arith.constant dense<0.0> : vector<2x2xf32>");
    for (int k0i = 0; k0i < KT; ++k0i) {
      const std::string kc =
          e.val("arith.constant " + s(k0i * 16) + " : i32");
      std::string row32 = e.val("arith.addi " + lane15 + ", " + kc + " : i32");
      if (DPS != 1)
        row32 = e.val("arith.addi " + row32 + ", " + dbase + " : i32");
      const std::string ri =
          e.val("arith.index_cast " + row32 + " : i32 to index");
      for (int half = 0; half < 2; ++half) {
        const std::string cidx =
            e.val("arith.constant " + s(key_off + half * 8) + " : index");
        const std::string b = e.val(
            "nvgpu.ldmatrix " + ktmem + "[" + ri + ", " + cidx +
            "] {numTiles = 2 : i32, transpose = true} : memref<" + s(D) + "x" +
            s(KBC) +
            "xf16, #gpu.address_space<workgroup>> -> vector<2x2xf16>");
        std::string &acc = half == 0 ? s0 : s1;
        acc = e.val("nvgpu.mma.sync (" + aq[k0i] + ", " + b + ", " + acc +
                    ") {mmaShape = [16, 8, 16]} : (vector<4x2xf16>, "
                    "vector<2x2xf16>, vector<2x2xf32>) -> vector<2x2xf32>");
      }
    }
    s0v[sub] = s0;
    s1v[sub] = s1;
  }

  // The shared-S handoff: each warp stores the 16xBC partial of its column
  // slice; the barrier below makes all of them visible before the sums.
  std::string prow0i, prow1i, pdchi, ptc2i, ptc2p1i;
  if (DPS > 1) {
    // Block row = packed-head tile base + within-head 16-row chunk.
    std::string srowbase = rowchunk;
    if (PACK > 1) {
      const std::string wrowc = e.val("arith.constant " + s(WROW) + " : i32");
      srowbase = e.val("arith.muli " + headloc + ", " + wrowc + " : i32");
      srowbase = e.val("arith.addi " + srowbase + ", " + rowchunk + " : i32");
    }
    const std::string rowchunk16 =
        e.val("arith.muli " + srowbase + ", " + C["c16"] + " : i32");
    const std::string prow0 = e.val("arith.addi " + rowchunk16 + ", " + g +
                                    " : i32");
    const std::string prow1 =
        e.val("arith.addi " + prow0 + ", " + C["c8"] + " : i32");
    const std::string tc2 =
        e.val("arith.muli " + tc + ", " + C["c2"] + " : i32");
    const std::string tc2p1 =
        e.val("arith.addi " + tc2 + ", " + C["c1"] + " : i32");
    const auto idx = [&](const std::string &v) {
      return e.val("arith.index_cast " + v + " : i32 to index");
    };
    prow0i = idx(prow0);
    prow1i = idx(prow1);
    pdchi = idx(dchunk);
    ptc2i = idx(tc2);
    ptc2p1i = idx(tc2p1);
    const std::string stype = " : memref<" + s(DPS) + "x" + s(QROWS) + "x" +
                              s(BC) + "xf32, #gpu.address_space<workgroup>>";
    for (int sub = 0; sub < SUBS; ++sub) {
      const int key_off = sub * 16;
      for (int half = 0; half < 2; ++half) {
        const std::string hbase = e.val("arith.constant " +
                                        s(key_off + half * 8) + " : index");
        const std::string c0i =
            e.val("arith.addi " + hbase + ", " + ptc2i + " : index");
        const std::string c1i =
            e.val("arith.addi " + hbase + ", " + ptc2p1i + " : index");
        const std::string &vv = half == 0 ? s0v[sub] : s1v[sub];
        e.op("memref.store " + ext(vv, 0, 0) + ", " + smem_s + "[" + pdchi +
             ", " + prow0i + ", " + c0i + "]" + stype);
        e.op("memref.store " + ext(vv, 0, 1) + ", " + smem_s + "[" + pdchi +
             ", " + prow0i + ", " + c1i + "]" + stype);
        e.op("memref.store " + ext(vv, 1, 0) + ", " + smem_s + "[" + pdchi +
             ", " + prow1i + ", " + c0i + "]" + stype);
        e.op("memref.store " + ext(vv, 1, 1) + ", " + smem_s + "[" + pdchi +
             ", " + prow1i + ", " + c1i + "]" + stype);
      }
    }
    e.op("gpu.barrier");
  }

  // ---- per 16-key sub-tile: mask + online softmax + PV --------------------
  for (int sub = 0; sub < SUBS; ++sub) {
    const int key_off = sub * 16;

    // se: n-tile 0 (keys key_off+0..7); sf: n-tile 1 (keys key_off+8..15)
    std::string se00, se01, se10, se11, sf00, sf01, sf10, sf11;
    if (DPS == 1) {
      se00 = ext(s0v[sub], 0, 0);
      se01 = ext(s0v[sub], 0, 1);
      se10 = ext(s0v[sub], 1, 0);
      se11 = ext(s0v[sub], 1, 1);
      sf00 = ext(s1v[sub], 0, 0);
      sf01 = ext(s1v[sub], 0, 1);
      sf10 = ext(s1v[sub], 1, 0);
      sf11 = ext(s1v[sub], 1, 1);
    } else {
      const std::string stype =
          " : memref<" + s(DPS) + "x" + s(QROWS) + "x" + s(BC) +
          "xf32, #gpu.address_space<workgroup>>";
      const auto sum_d = [&](const std::string &ri,
                             const std::string &ci) -> std::string {
        std::string acc;
        for (int d = 0; d < DPS; ++d) {
          const std::string di =
              e.val("arith.constant " + s(d) + " : index");
          const std::string v = e.val("memref.load " + smem_s + "[" + di +
                                      ", " + ri + ", " + ci + "]" + stype);
          acc = d == 0 ? v : e.val("arith.addf " + acc + ", " + v + " : f32");
        }
        return acc;
      };
      const std::string ce = e.val("arith.constant " + s(key_off) + " : index");
      const std::string cf = e.val("arith.constant " + s(key_off + 8) +
                                   " : index");
      const std::string ce0 = e.val("arith.addi " + ce + ", " + ptc2i +
                                    " : index");
      const std::string ce1 = e.val("arith.addi " + ce + ", " + ptc2p1i +
                                    " : index");
      const std::string cf0 = e.val("arith.addi " + cf + ", " + ptc2i +
                                    " : index");
      const std::string cf1 = e.val("arith.addi " + cf + ", " + ptc2p1i +
                                    " : index");
      se00 = sum_d(prow0i, ce0);
      se01 = sum_d(prow0i, ce1);
      se10 = sum_d(prow1i, ce0);
      se11 = sum_d(prow1i, ce1);
      sf00 = sum_d(prow0i, cf0);
      sf01 = sum_d(prow0i, cf1);
      sf10 = sum_d(prow1i, cf0);
      sf11 = sum_d(prow1i, cf1);
    }

    // Absolute key of each of this lane's four columns (row r: two keys from
    // each n-tile; row r+8 shares them).
    const std::string kbase = e.val("arith.addi " + j0v + ", " +
                                    e.val("arith.constant " + s(key_off) +
                                          " : i64") +
                                    " : i64");
    const std::string k2 = e.val("arith.constant 2 : i64");
    const std::string k0a = e.val("arith.addi " + kbase + ", " +
                                  e.val("arith.muli " + tc64 + ", " + k2 +
                                        " : i64") +
                                  " : i64");
    const std::string k0b = e.val("arith.addi " + k0a + ", " + C["l1"] + " : i64");
    const std::string k1a = e.val("arith.addi " + k0a + ", " + C["l8"] + " : i64");
    const std::string k1b = e.val("arith.addi " + k0b + ", " + C["l8"] + " : i64");

    const auto masked = [&](const std::string &sv, const std::string &key,
                            const std::string &p,
                            const std::string &low) -> std::string {
      const std::string le = e.val("arith.cmpi sle, " + key + ", " + p + " : i64");
      const std::string ge = e.val("arith.cmpi sge, " + key + ", " + low +
                                   " : i64");
      const std::string ok = e.val("arith.andi " + le + ", " + ge + " : i1");
      const std::string sc = e.val("arith.mulf " + sv + ", " + scl + " : f32");
      return e.val("arith.select " + ok + ", " + sc + ", " + C["cneg"] +
                   " : f32");
    };
    const std::string m0a = masked(se00, k0a, maskhi0, masklo0);
    const std::string m0b = masked(se01, k0b, maskhi0, masklo0);
    const std::string m0c = masked(sf00, k1a, maskhi0, masklo0);
    const std::string m0d = masked(sf01, k1b, maskhi0, masklo0);
    const std::string m1a = masked(se10, k0a, maskhi1, masklo1);
    const std::string m1b = masked(se11, k0b, maskhi1, masklo1);
    const std::string m1c = masked(sf10, k1a, maskhi1, masklo1);
    const std::string m1d = masked(sf11, k1b, maskhi1, masklo1);

    // Row reductions over the four lanes that share a row. Width 32 with XOR
    // 1/2 keeps the shuffle closed over each 4-lane group (width 4 lowers to
    // a 0xF member mask, which only lanes 0-3 honour).
    const auto rmax4 = [&](const std::string &x) {
      const std::string a =
          e.val2("gpu.shuffle xor " + x + ", " + C["c1"] + ", " + C["c32"] +
                 " : f32").first;
      const std::string b = e.val("arith.maximumf " + x + ", " + a + " : f32");
      const std::string c =
          e.val2("gpu.shuffle xor " + b + ", " + C["c2"] + ", " + C["c32"] +
                 " : f32").first;
      return e.val("arith.maximumf " + b + ", " + c + " : f32");
    };
    const auto rsum4 = [&](const std::string &x) {
      const std::string a =
          e.val2("gpu.shuffle xor " + x + ", " + C["c1"] + ", " + C["c32"] +
                 " : f32").first;
      const std::string b = e.val("arith.addf " + x + ", " + a + " : f32");
      const std::string c =
          e.val2("gpu.shuffle xor " + b + ", " + C["c2"] + ", " + C["c32"] +
                 " : f32").first;
      return e.val("arith.addf " + b + ", " + c + " : f32");
    };
    const auto maxf = [&](const std::string &a, const std::string &b) {
      return e.val("arith.maximumf " + a + ", " + b + " : f32");
    };
    const std::string mx0 =
        rmax4(maxf(maxf(m0a, m0b), maxf(m0c, m0d)));
    const std::string mx1 =
        rmax4(maxf(maxf(m1a, m1b), maxf(m1c, m1d)));
    const std::string mn0 = maxf(cur["%m0"], mx0);
    const std::string mn1 = maxf(cur["%m1"], mx1);
    const auto exp_of = [&](const std::string &x) {
      return e.val(std::string(EXP2 ? "math.exp2 " : "math.exp ") + x +
                   " : f32");
    };
    const std::string rs0 =
        exp_of(e.val("arith.subf " + cur["%m0"] + ", " + mn0 + " : f32"));
    const std::string rs1 =
        exp_of(e.val("arith.subf " + cur["%m1"] + ", " + mn1 + " : f32"));
    const auto prob = [&](const std::string &sv, const std::string &mn) {
      return exp_of(e.val("arith.subf " + sv + ", " + mn + " : f32"));
    };
    const std::string p0a = prob(m0a, mn0), p0b = prob(m0b, mn0);
    const std::string p0c = prob(m0c, mn0), p0d = prob(m0d, mn0);
    const std::string p1a = prob(m1a, mn1), p1b = prob(m1b, mn1);
    const std::string p1c = prob(m1c, mn1), p1d = prob(m1d, mn1);
    const auto addf = [&](const std::string &a, const std::string &b) {
      return e.val("arith.addf " + a + ", " + b + " : f32");
    };
    // Sum association must match the hand-written tiled kernel's
    // `sum0 = fa_rsum4(p00 + p01 + p08 + p09)`, i.e. left-to-right:
    // ((a + b) + c) + d. A balanced tree rounds differently and changes the
    // token stream at the final division.
    const std::string sm0 =
        rsum4(addf(addf(addf(p0a, p0b), p0c), p0d));
    const std::string sm1 =
        rsum4(addf(addf(addf(p1a, p1b), p1c), p1d));
    // `l = l * rs + sum` is one FFMA in the hand-written kernel (nvcc's
    // default fmad=true); a separate mul+add rounds twice and changes the
    // final division. Same rule the generated decode path follows.
    const std::string nl0 =
        e.val("llvm.intr.fma(" + cur["%l0"] + ", " + rs0 + ", " + sm0 +
              ") : (f32, f32, f32) -> f32");
    const std::string nl1 =
        e.val("llvm.intr.fma(" + cur["%l1"] + ", " + rs1 + ", " + sm1 +
              ") : (f32, f32, f32) -> f32");

    // P fragment: A operand of O += P V (rows r / r+8, k = 16 keys).
    std::string pv3 = e.val("arith.constant dense<0.0> : vector<4x2xf16>");
    const std::string ph[8] = {p0a, p0b, p1a, p1b, p0c, p0d, p1c, p1d};
    for (int idx = 0; idx < 8; ++idx) {
      const std::string h = e.val("arith.truncf " + ph[idx] + " : f32 to f16");
      pv3 = e.val("vector.insert " + h + ", " + pv3 + "[" + s(idx / 2) + ", " +
                  s(idx % 2) + "] : f16 into vector<4x2xf16>");
    }
    // O rescale: row r by rs0, row r+8 by rs1.
    std::string rsv = e.val("arith.constant dense<0.0> : vector<2x2xf32>");
    const std::string rsel[4] = {rs0, rs0, rs1, rs1};
    for (int idx = 0; idx < 4; ++idx) {
      rsv = e.val("vector.insert " + rsel[idx] + ", " + rsv + "[" + s(idx / 2) +
                  ", " + s(idx % 2) + "] : f32 into vector<2x2xf32>");
    }
    std::string vri = e.val("arith.index_cast " + lane15 + " : i32 to index");
    if (key_off) {
      vri = e.val("arith.addi " + vri + ", " +
                  e.val("arith.constant " + s(key_off) + " : index") +
                  " : index");
    }
    // Conditional rescale: when neither row's running maximum grew in this
    // sub-tile, the rescale factor is exactly exp(0) = 1 and the whole
    // O rescale is skipped. Skipping it is bit-identical (multiplying by 1.0
    // is exact); l still goes through the same `l*rs + sum` expression.
    const std::string ch0 = e.val("arith.cmpf ogt, " + mn0 + ", " +
                                  cur["%m0"] + " : f32");
    const std::string ch1 = e.val("arith.cmpf ogt, " + mn1 + ", " +
                                  cur["%m1"] + " : f32");
    const std::string changed =
        e.val("arith.ori " + ch0 + ", " + ch1 + " : i1");
    for (int nt = 0; nt < NT; ++nt) {
      const std::string ifr = e.val("scf.if " + changed +
                                    " -> vector<2x2xf32> {");
      e.op("  scf.yield " +
           e.val("arith.mulf " + cur["%o" + s(nt)] + ", " + rsv +
                 " : vector<2x2xf32>") +
           " : vector<2x2xf32>");
      e.op("} else {");
      e.op("  scf.yield " + cur["%o" + s(nt)] + " : vector<2x2xf32>");
      e.op("}");
      const std::string &o = ifr;
      std::string ccol = e.val("arith.constant " + s(nt * 8) + " : index");
      if (DPS != 1)
        ccol = e.val("arith.addi " + ccol + ", " + dbase_i + " : index");
      const std::string bv = e.val(
          "nvgpu.ldmatrix " + vmem + "[" + vri + ", " + ccol +
          "] {numTiles = 2 : i32, transpose = true} : memref<" + s(BC) + "x" +
          s(QD) +
          "xf16, #gpu.address_space<workgroup>> -> vector<2x2xf16>");
      cur["%o" + s(nt)] =
          e.val("nvgpu.mma.sync (" + pv3 + ", " + bv + ", " + o +
                ") {mmaShape = [16, 8, 16]} : (vector<4x2xf16>, "
                "vector<2x2xf16>, vector<2x2xf32>) -> vector<2x2xf32>");
    }
    cur["%m0"] = mn0;
    cur["%m1"] = mn1;
    cur["%l0"] = nl0;
    cur["%l1"] = nl1;
  }
  e.op("gpu.barrier");
  {
    std::string y = "scf.yield ";
    std::string t;
    for (size_t i = 0; i < names.size(); ++i) {
      y += (i ? ", " : "") + cur[names[i]];
      t += (i ? ", " : "") + types[i];
    }
    e.op(y + " : " + t);
  }
  e.op("}");
  // The prefetches past the last key tile were clamped to the last valid key;
  // drain them before the block finishes with shared memory.
  if (ASYNC) e.op("nvvm.cp.async.wait.group 0");
  for (size_t i = 0; i < names.size(); ++i) cur[names[i]] = "%r" + s(int(i));

  // ---- finalize: O / l, guarded by the row's position in n -----------------
  const std::string inv0 =
      e.val("arith.divf " + C["cone"] + ", " + cur["%l0"] + " : f32");
  const std::string inv1 =
      e.val("arith.divf " + C["cone"] + ", " + cur["%l1"] + " : f32");
  std::string iq0 = e.val("arith.addi " +
                          e.val("arith.muli " + bx_i + ", " + C["cbr"] +
                                " : i32") +
                          ", " +
                          e.val("arith.muli " + rowchunk + ", " + C["c16"] +
                                " : i32") +
                          " : i32");
  iq0 = e.val("arith.addi " + iq0 + ", " + g + " : i32");
  const std::string iq1 = e.val("arith.addi " + iq0 + ", " + C["c8"] + " : i32");
  for (int row = 0; row < 2; ++row) {
    const std::string &iq = row == 0 ? iq0 : iq1;
    const std::string &inv = row == 0 ? inv0 : inv1;
    const std::string okr = e.val("arith.cmpi slt, " + iq + ", %n : i32");
    e.op("scf.if " + okr + " {");
    const std::string iq64 = e.val("arith.extsi " + iq + " : i32 to i64");
    const std::string ro1 =
        e.val("arith.muli " + iq64 + ", " + nhq64 + " : i64");
    const std::string ro2 = e.val("arith.addi " + ro1 + ", " + hq64 + " : i64");
    const std::string ro3 =
        e.val("arith.muli " + ro2 + ", " + C["ld"] + " : i64");
    for (int nt = 0; nt < NT; ++nt) {
      const std::string &o = cur["%o" + s(nt)];
      const std::string e0 =
          e.val("vector.extract " + o + "[" + s(row) +
                ", 0] : f32 from vector<2x2xf32>");
      const std::string e1 =
          e.val("vector.extract " + o + "[" + s(row) +
                ", 1] : f32 from vector<2x2xf32>");
      const std::string y0 = e.val("arith.mulf " + e0 + ", " + inv + " : f32");
      const std::string y1 = e.val("arith.mulf " + e1 + ", " + inv + " : f32");
      std::string off = e.val("arith.addi " + ro3 + ", " +
                              e.val("arith.constant " + s(nt * 8) + " : i64") +
                              " : i64");
      off = e.val("arith.addi " + off + ", " +
                  e.val("arith.muli " + tc64 + ", " + e.val("arith.constant 2 : i64") +
                        " : i64") +
                  " : i64");
      if (DPS != 1)
        off = e.val("arith.addi " + off + ", " + dbase64 + " : i64");
      const std::string pout = e.val("llvm.getelementptr %out[" + off +
                                     "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      e.op("llvm.store " + y0 + ", " + pout + " : f32, !llvm.ptr");
      const std::string p1p = e.val(
          "llvm.getelementptr %out[" + e.val("arith.addi " + off + ", " +
                                             C["l1"] + " : i64") +
          "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
      e.op("llvm.store " + y1 + ", " + p1p + " : f32, !llvm.ptr");
    }
    e.op("}");
  }
  e.op("gpu.return");
  e.op("}");

  std::string text = "module attributes {gpu.container_module} {\n";
  text += "  gpu.module @fa [#nvvm.target<chip = \"sm_" + s(sm_arch) +
          "\", features = \"" + ptx_feature_for_sm(sm_arch) + "\">] {\n";
  text += "      " + FUNC + "\n";
  text += e.body;
  text += "  }\n}\n";
  return text;
}

// Flash-decoding text: `fa_decode` (one warp per (query head, chunk) partial,
// gqa warps per block sharing one KV head's chunk) and `fa_combine` (one block
// per query head, ascending-chunk reduction). The split is
// over key chunks of a runtime length, aligned to absolute positions: chunk s
// covers keys [s*C, (s+1)*C), clamped to the window's valid lower bound and to
// the current position. Each lane owns head_dim/32 output columns and keeps
// them in registers. Rounding and reduction order match the hand-written
// split-KV pair exactly (fma chains for q·k, P·V and the combine; __shfl_down
// trees at o = 16, 8, 4, 2, 1; a final division), so for the same chunk length
// the two paths are bit-identical. The combine reads chunks in ascending
// order, so the output does not depend on scheduling.
//
// Block (bx, by) covers chunk bx of KV head by, with one warp per query head of
// that group (warp w handles query head by*gqa + w). All gqa warps read the
// same chunk of K and V, so the cache lines a warp pulls in are reused by the
// rest of the block through L1 instead of being re-read from DRAM once per
// query head. Nothing about the per-warp arithmetic changes: each warp keeps
// its own scores and its own partial, so the generated output (and the token
// stream) is bit-identical to the one-warp-per-(head, chunk) grid.
std::string attention_decode_region_text(const AttentionShape &sh, int sm_arch) {
  const int D = sh.head_dim;
  const int GQA = sh.gqa;
  const int K = D / 32;  // output columns per lane
  // Keys processed per decode-loop iteration (main step-N loop + one-key tail).
  // Four keys per iteration pays off while each key is a short load/FMA chain
  // (D <= 256, eight loads per key at most); at D = 512 a key is 16 loads and
  // holding four keys in flight thrashes instead (measured at depth 16K/32K:
  // gemma d512 2.90/5.14 ms with no unroll vs 3.56/7.01 ms unrolled, while
  // gemma d256 improves 0.68 -> 0.59 ms and DS d128 6.00 -> 4.87 ms).
  const int kKeyUnroll = D <= 256 ? 4 : 1;
  const bool EXP2 = sh.exp2;
  // f16 KV cache (standard profile): the decode kernel reads the cache only,
  // so it loads f16 and widens (exact: the stored values were fp16-rounded).
  const bool KV16 = sh.kv_f16;
  const bool KV8 = sh.kv_q8;

  Emitter e;
  std::map<std::string, std::string> C;
  const auto s = [](int v) { return std::to_string(v); };
  const auto c32 = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : i32");
  };
  const auto c64 = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : i64");
  };
  const auto cf = [&](const char *n, const char *v) {
    C[n] = e.val(std::string("arith.constant ") + v + " : f32");
  };
  const auto ci = [&](const char *n, int v) {
    C[n] = e.val("arith.constant " + s(v) + " : index");
  };

  e.op("gpu.func @fa_decode(%q: !llvm.ptr, %kc: !llvm.ptr, %vc: !llvm.ptr, "
       "%startp: !llvm.ptr, %nslots: i64, %nhq: i32, %nhkv: i32, "
       "%window: i64, %scale: f32, %part: !llvm.ptr, %chunk: i64) kernel {");
  c32("c0", 0); c32("c1", 1); c32("c4", 4); c32("c5", 5); c32("c7", 7);
  c32("c16", 16); c32("c31", 31); c32("c32", 32);
  c32("cmax", kAttentionDecodeMaxChunk);
  c64("l0", 0); c64("l1", 1); c64("l2", 2); c64("ldp", D + 2);
  c64("lD", D); c64("lDQ", D + 4);  // q8 row stride: D int8 values + f32 scale
  cf("cf0", "0.0"); cf("cneg", "-1.0e+30"); cf("cone", "1.0");
  // exp2 arm: scores and the partial m are in log2 units (see the prefill
  // generator); the combine kernel's exp2 then matches them.
  std::string scl = "%scale";
  if (EXP2) {
    cf("clog2e", "1.44269502e+00");
    scl = e.val("arith.mulf %scale, " + C["clog2e"] + " : f32");
  }
  ci("x0", 0); ci("x1", 1);
  if (GQA != 4 && GQA != 7) c32("gqa", GQA);

  const std::string tid = e.val("gpu.thread_id x");
  const std::string bx = e.val("gpu.block_id x");
  const std::string by = e.val("gpu.block_id y");  // KV head of the block
  const std::string tid_i = e.val("arith.index_cast " + tid + " : index to i32");
  const std::string bx_i = e.val("arith.index_cast " + bx + " : index to i32");
  const std::string by_i = e.val("arith.index_cast " + by + " : index to i32");
  // Warp index = query head inside the KV group, lane = column strip. The block
  // is gqa warps (one per query head of the group), so all warps read the same
  // K/V chunk and share it through L1.
  const std::string warp =
      e.val("arith.shrui " + tid_i + ", " + C["c5"] + " : i32");
  const std::string lane =
      e.val("arith.andi " + tid_i + ", " + C["c31"] + " : i32");
  const std::string lane64 = e.val("arith.extsi " + lane + " : i32 to i64");
  const std::string bx64 = e.val("arith.extsi " + bx_i + " : i32 to i64");
  const std::string nhq64 = e.val("arith.extui %nhq : i32 to i64");
  const std::string nhkv64 = e.val("arith.extui %nhkv : i32 to i64");
  const std::string start = e.val("llvm.load %startp : !llvm.ptr -> i64");
  const std::string gqa_c = GQA == 7 ? C["c7"] : GQA == 4 ? C["c4"] : C["gqa"];
  const std::string &hkv = by_i;
  const std::string hkv64 = e.val("arith.extui " + hkv + " : i32 to i64");
  // Query head this warp owns: hq = kv head * gqa + warp.
  const std::string hqw0 = e.val("arith.muli " + hkv + ", " + gqa_c + " : i32");
  const std::string hq = e.val("arith.addi " + hqw0 + ", " + warp + " : i32");
  const std::string hq64 = e.val("arith.extsi " + hq + " : i32 to i64");

  // Valid key window: [low, start] intersect the block's chunk.
  std::string low = C["l0"];
  if (sh.window_mask) {
    const std::string hasw = e.val("arith.cmpi sgt, %window, " + C["l0"] +
                                   " : i64");
    const std::string big = e.val("arith.cmpi sge, " + start + ", %window : i64");
    const std::string ws = e.val("arith.subi " + start + ", %window : i64");
    const std::string ws1 = e.val("arith.addi " + ws + ", " + C["l1"] + " : i64");
    const std::string cond = e.val("arith.andi " + hasw + ", " + big + " : i1");
    low = e.val("arith.select " + cond + ", " + ws1 + ", " + C["l0"] + " : i64");
  }
  // Chunks are aligned to ABSOLUTE key positions (0, C, 2C, ...): block bx
  // covers the absolute chunk that holds `low`, plus bx chunks. Every key
  // therefore always belongs to the same chunk index, so the reduction tree
  // (the combine's ascending chunk order) depends only on key positions --
  // never on the window length, the cache capacity or how much of the prompt
  // came from a reused prefix. The grid is sized for floor(window / C) + 1
  // chunks, the most a window of that length can overlap. Blocks whose chunk
  // holds no valid key write a neutral partial (m = -1e30, l = 0, O = 0),
  // which the combine treats as absent.
  const std::string first = e.val("arith.divsi " + low + ", %chunk : i64");
  const std::string cbo = e.val("arith.muli " + bx64 + ", %chunk : i64");
  const std::string cbase = e.val("arith.muli " + first + ", %chunk : i64");
  const std::string clo = e.val("arith.addi " + cbase + ", " + cbo + " : i64");
  const std::string chi = e.val("arith.addi " + clo + ", %chunk : i64");
  const std::string endp1 = e.val("arith.addi " + start + ", " + C["l1"] +
                                  " : i64");
  const std::string jlo = e.val("arith.maxsi " + clo + ", " + low + " : i64");
  const std::string jhi = e.val("arith.minsi " + chi + ", " + endp1 + " : i64");
  const std::string jlo_i = e.val("arith.index_cast " + jlo + " : i64 to index");
  const std::string jhi_i = e.val("arith.index_cast " + jhi + " : i64 to index");

  // q: [n_heads_q][head_dim] f32, one token.
  const std::string qbase = e.val("arith.muli " + hq64 + ", " + C["lD"] +
                                  " : i64");
  std::vector<std::string> qv(K);
  for (int i = 0; i < K; ++i) {
    const std::string oi = e.val("arith.constant " + s(i * 32) + " : i64");
    const std::string off = e.val("arith.addi " + qbase + ", " + lane64 +
                                  " : i64");
    const std::string offo = e.val("arith.addi " + off + ", " + oi + " : i64");
    const std::string p = e.val("llvm.getelementptr %q[" + offo +
                                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
    qv[i] = e.val("llvm.load " + p + " : !llvm.ptr -> f32");
  }

  // The chunk's scores go through a fixed shared-memory view with one chunk
  // slot per warp (each warp's scores are its own query head's): the P·V pass
  // needs every key's score in every lane of the warp. Two passes (scores +
  // max, then exp + accumulate) keep the computation identical to the
  // hand-written kernel's chunking — no online rescaling of O — and cost a
  // store plus a broadcast load per key.
  const std::string smem =
      e.val("gpu.dynamic_shared_memory : memref<?xi8, "
            "#gpu.address_space<workgroup>>");
  const std::string smemf = e.val(
      "memref.view " + smem + "[" + C["x0"] +
      "][] : memref<?xi8, #gpu.address_space<workgroup>> to memref<" +
      s(kAttentionDecodeMaxChunk * GQA) +
      "xf32, #gpu.address_space<workgroup>>");
  const std::string smtype = " : memref<" + s(kAttentionDecodeMaxChunk * GQA) +
                             "xf32, #gpu.address_space<workgroup>>";
  // Per-warp shared slot base: warp * kAttentionDecodeMaxChunk.
  const std::string smwarp =
      e.val("arith.muli " + warp + ", " + C["cmax"] + " : i32");
  const std::string smwarp_idx =
      e.val("arith.index_cast " + smwarp + " : i32 to index");
  // Lane 0 of each warp stores that head's m/l partial.
  const std::string is0 = e.val("arith.cmpi eq, " + lane + ", " + C["c0"] +
                                " : i32");

  // The first key's cache slot costs one 64-bit modulo; every later key's is
  // the predecessor plus one with a compare-and-reset (device division is a
  // software routine and dominated this loop before).
  const std::string slot0 = e.val("arith.remui " + jlo + ", %nslots : i64");

  // The key's cache slot is a pure function of its position:
  // slot(j) = (slot0 + (j - jlo)) mod nslots, and a chunk spans at most
  // kAttentionDecodeMaxChunk keys, so the sum wraps at most once. Computing
  // it per key (rather than carrying `%slot` through the loop) removes the
  // only loop-carried value from the score loop, so its iterations are
  // independent and the key loads can be unrolled and overlapped instead of
  // serialized on the predecessor's slot arithmetic.
  const auto slot_of = [&](const std::string &j) {
    const std::string off =
        e.val("arith.subi " + j + ", " + jlo_i + " : index");
    const std::string off64 =
        e.val("arith.index_cast " + off + " : index to i64");
    const std::string sj =
        e.val("arith.addi " + slot0 + ", " + off64 + " : i64");
    const std::string wrap =
        e.val("arith.cmpi sge, " + sj + ", %nslots : i64");
    const std::string sjm = e.val("arith.subi " + sj + ", %nslots : i64");
    return e.val("arith.select " + wrap + ", " + sjm + ", " + sj + " : i64");
  };

  // Pass 1: one q·k per key, stored by lane 0. Four keys per iteration (the
  // per-key work — the load stream and the shuffle-reduce chain — is latency
  // bound, and independent keys overlap; a remainder loop handles the tail).
  // Keys are processed in ascending order and each key's arithmetic is
  // unchanged, so the result is bit-identical to the one-key loop.
  const auto p1_body = [&](const std::string &jv) {
    const std::string slot = slot_of(jv);
    const std::string so1 =
        e.val("arith.muli " + slot + ", " + nhkv64 + " : i64");
    const std::string so2 = e.val("arith.addi " + so1 + ", " + hkv64 + " : i64");
    // Row stride: D elements for f32/f16, D + 4 bytes for q8 (D int8 values
    // then the row's f32 scale).
    const std::string so3 = e.val("arith.muli " + so2 + ", " +
                                  (KV8 ? C["lDQ"] : C["lD"]) + " : i64");
    const std::string base =
        e.val("arith.addi " + so3 + ", " + lane64 + " : i64");
    const auto at = [&](const std::string &ptr, int i) {
      const std::string oi = e.val("arith.constant " + s(i * 32) + " : i64");
      const std::string off = i == 0 ? base
                                     : e.val("arith.addi " + base + ", " + oi +
                                             " : i64");
      return e.val("llvm.getelementptr %" + ptr + "[" + off +
                   "] : (!llvm.ptr, i64) -> !llvm.ptr, " +
                   (KV8 ? "i8" : KV16 ? "f16" : "f32"));
    };
    // Load cache element i as f32: widen f16, or dequantize q8 (int8 times
    // the row's f32 scale, which sits at byte offset D of the row and is the
    // same for every element of it).
    const auto ld = [&](const std::string &ptr, int i) -> std::string {
      const std::string p = at(ptr, i);
      if (KV8) {
        const std::string soff =
            e.val("arith.addi " + so3 + ", " + C["lD"] + " : i64");
        const std::string spp =
            e.val("llvm.getelementptr %" + ptr + "[" + soff +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
        const std::string sv =
            e.val("llvm.load " + spp + " : !llvm.ptr -> f32");
        const std::string q8v =
            e.val("llvm.load " + p + " : !llvm.ptr -> i8");
        const std::string q32 = e.val("arith.extsi " + q8v + " : i8 to i32");
        const std::string qf =
            e.val("arith.sitofp " + q32 + " : i32 to f32");
        return e.val("arith.mulf " + qf + ", " + sv + " : f32");
      }
      if (!KV16) return e.val("llvm.load " + p + " : !llvm.ptr -> f32");
      const std::string h = e.val("llvm.load " + p + " : !llvm.ptr -> f16");
      return e.val("arith.extf " + h + " : f16 to f32");
    };
    // The dot product is a chain of fused multiply-adds in ascending i, and
    // the warp reduction is the hand-written kernel's __shfl_down tree
    // (o = 16, 8, 4, 2, 1), so lane 0 ends with the same f32 value the decode
    // reference path stores. Only lane 0's score is used (it is staged in
    // shared memory and re-read by every lane), so the other lanes' partial
    // sums are don't-care.
    std::string acc = C["cf0"];
    for (int i = 0; i < K; ++i) {
      const std::string k = ld("kc", i);
      acc = e.val("llvm.intr.fma(" + qv[i] + ", " + k + ", " + acc +
                  ") : (f32, f32, f32) -> f32");
    }
    for (int d = 16; d > 0; d >>= 1) {
      const std::string c = e.val("arith.constant " + s(d) + " : i32");
      const std::string sh =
          e.val2("gpu.shuffle down " + acc + ", " + c + ", " + C["c32"] +
                 " : f32").first;
      acc = e.val("arith.addf " + acc + ", " + sh + " : f32");
    }
    const std::string sc = e.val("arith.mulf " + acc + ", " + scl + " : f32");
    const std::string sid0 = e.val("arith.subi " + jv + ", " + jlo_i +
                                   " : index");
    const std::string sid =
        e.val("arith.addi " + sid0 + ", " + smwarp_idx + " : index");
    e.op("scf.if " + is0 + " {");
    e.op("memref.store " + sc + ", " + smemf + "[" + sid + "]" + smtype);
    e.op("}");
  };
  {
    const std::string one_i = e.val("arith.constant 1 : index");
    const std::string un_i = e.val("arith.constant " + s(kKeyUnroll) +
                                   " : index");
    // An inactive block (this chunk holds no valid key) has jlo > jhi, which
    // the one-key loop handled by scf.for's unsigned IV test (zero-trip). The
    // step-N prologue divides the span, so clamp it: an unsigned underflow
    // would wrap the trip count and run the loop over invalid keys.
    const std::string raw_span =
        e.val("arith.subi " + jhi_i + ", " + jlo_i + " : index");
    const std::string span_pos =
        e.val("arith.cmpi sgt, " + jhi_i + ", " + jlo_i + " : index");
    const std::string span =
        e.val("arith.select " + span_pos + ", " + raw_span + ", " + C["x0"] +
              " : index");
    const std::string q4 = e.val("arith.divui " + span + ", " + un_i +
                                 " : index");
    const std::string m4 = e.val("arith.muli " + q4 + ", " + un_i + " : index");
    const std::string main_end =
        e.val("arith.addi " + jlo_i + ", " + m4 + " : index");
    e.op("scf.for %j = " + jlo_i + " to " + main_end + " step " + un_i +
         " {");
    {
      p1_body("%j");
      for (int u = 1; u < kKeyUnroll; ++u) {
        const std::string ju =
            e.val("arith.addi %j, " + e.val("arith.constant " + s(u) +
                                             " : index") + " : index");
        p1_body(ju);
      }
    }
    e.op("}");
    e.op("scf.for %j = " + main_end + " to " + jhi_i + " step " + one_i +
         " {");
    { p1_body("%j"); }
    e.op("}");
  }
  e.op("gpu.barrier");

  // Pass 2: chunk maximum, lane-strided local max then an exact warp reduce.
  const std::string lane_idx =
      e.val("arith.index_cast " + lane + " : i32 to index");
  const std::string jstart = e.val("arith.addi " + jlo_i + ", " + lane_idx +
                                   " : index");
  std::map<std::string, std::string> cur;
  {
    const std::string m0 = e.val("arith.constant 32 : index");
    const std::string mr = e.val(
        "scf.for %j = " + jstart + " to " + jhi_i + " step " + m0 +
        " iter_args(%mm = " + C["cneg"] + ") -> (f32) {");
    const std::string sid0 = e.val("arith.subi %j, " + jlo_i + " : index");
    const std::string sid =
        e.val("arith.addi " + sid0 + ", " + smwarp_idx + " : index");
    const std::string sv = e.val("memref.load " + smemf + "[" + sid + "]" +
                                 smtype);
    const std::string nm = e.val("arith.maximumf %mm, " + sv + " : f32");
    e.op("scf.yield " + nm + " : f32");
    e.op("}");
    std::string mx = mr;
    for (int d = 1; d < 32; d *= 2) {
      const std::string c = e.val("arith.constant " + s(d) + " : i32");
      const std::string sh =
          e.val2("gpu.shuffle xor " + mx + ", " + c + ", " + C["c32"] +
                 " : f32").first;
      mx = e.val("arith.maximumf " + mx + ", " + sh + " : f32");
    }
    // Pass 3: exp + accumulate. Every lane iterates the whole chunk, so each
    // lane's l is the full sum (identical across lanes; lane 0 stores it).
    std::vector<std::string> names;
    std::vector<std::string> types;
    for (int i = 0; i < K; ++i) {
      names.push_back("%o" + s(i));
      types.push_back("f32");
    }
    names.push_back("%l"); types.push_back("f32");

    // One key j: P = exp(S - mx), O += P*V, l += P in the lane holding j's
    // slot. Up to four keys are emitted per iteration (same order, same f32
    // ops per key) to give the scheduler independent loads to overlap.
    const auto p3_body = [&](const std::string &jv,
                             std::map<std::string, std::string> &iv) {
    const std::string slot = slot_of(jv);
    const std::string so1 =
        e.val("arith.muli " + slot + ", " + nhkv64 + " : i64");
    const std::string so2 = e.val("arith.addi " + so1 + ", " + hkv64 + " : i64");
    // Row stride: D elements for f32/f16, D + 4 bytes for q8 (D int8 values
    // then the row's f32 scale).
    const std::string so3 = e.val("arith.muli " + so2 + ", " +
                                  (KV8 ? C["lDQ"] : C["lD"]) + " : i64");
    const std::string base =
        e.val("arith.addi " + so3 + ", " + lane64 + " : i64");
    const auto at = [&](const std::string &ptr, int i) {
      const std::string oi = e.val("arith.constant " + s(i * 32) + " : i64");
      const std::string off = i == 0 ? base
                                     : e.val("arith.addi " + base + ", " + oi +
                                             " : i64");
      return e.val("llvm.getelementptr %" + ptr + "[" + off +
                   "] : (!llvm.ptr, i64) -> !llvm.ptr, " +
                   (KV8 ? "i8" : KV16 ? "f16" : "f32"));
    };
    // Load cache element i as f32: widen f16, or dequantize q8 (int8 times
    // the row's f32 scale, which sits at byte offset D of the row and is the
    // same for every element of it).
    const auto ld = [&](const std::string &ptr, int i) -> std::string {
      const std::string p = at(ptr, i);
      if (KV8) {
        const std::string soff =
            e.val("arith.addi " + so3 + ", " + C["lD"] + " : i64");
        const std::string spp =
            e.val("llvm.getelementptr %" + ptr + "[" + soff +
                  "] : (!llvm.ptr, i64) -> !llvm.ptr, i8");
        const std::string sv =
            e.val("llvm.load " + spp + " : !llvm.ptr -> f32");
        const std::string q8v =
            e.val("llvm.load " + p + " : !llvm.ptr -> i8");
        const std::string q32 = e.val("arith.extsi " + q8v + " : i8 to i32");
        const std::string qf =
            e.val("arith.sitofp " + q32 + " : i32 to f32");
        return e.val("arith.mulf " + qf + ", " + sv + " : f32");
      }
      if (!KV16) return e.val("llvm.load " + p + " : !llvm.ptr -> f32");
      const std::string h = e.val("llvm.load " + p + " : !llvm.ptr -> f16");
      return e.val("arith.extf " + h + " : f16 to f32");
    };
    const std::string psid0 = e.val("arith.subi " + jv + ", " + jlo_i +
                                    " : index");
    const std::string psid =
        e.val("arith.addi " + psid0 + ", " + smwarp_idx + " : index");
    const std::string psv = e.val("memref.load " + smemf + "[" + psid + "]" +
                                  smtype);
    const std::string p =
        e.val(std::string(EXP2 ? "math.exp2 " : "math.exp ") +
              e.val("arith.subf " + psv + ", " + mx + " : f32") + " : f32");
    // l: each lane sums its own keys and the warp tree-reduces (same reduction
    // shape as the hand-written kernel), rather than every lane serially
    // summing the whole chunk.
    const std::string jj = e.val("arith.subi " + jv + ", " + jlo_i +
                                 " : index");
    const std::string idx31 = e.val("arith.constant 31 : index");
    const std::string jj32 = e.val("arith.andi " + jj + ", " + idx31 +
                                   " : index");
    const std::string mine =
        e.val("arith.cmpi eq, " + jj32 + ", " + lane_idx + " : index");
    const std::string nlr = e.val("scf.if " + mine + " -> (f32) {");
    e.op("scf.yield " +
         e.val("arith.addf " + iv["%l"] + ", " + p + " : f32") + " : f32");
    e.op("} else {");
    e.op("scf.yield " + iv["%l"] + " : f32");
    e.op("}");
    iv["%l"] = nlr;
    for (int i = 0; i < K; ++i) {
      const std::string v = ld("vc", i);
      // Fused P*V accumulate: the reference kernel's `acc += p * v` is one
      // FFMA, so a separate mul+add would round differently.
      iv["%o" + s(i)] = e.val("llvm.intr.fma(" + p + ", " + v + ", " +
                              iv["%o" + s(i)] + ") : (f32, f32, f32) -> f32");
    }
    };
    // Emit a pass-3 loop over [start, end), `unroll` keys per iteration. The
    // one-key remainder loop carries the main loop's results, so each
    // accumulator still sees ascending-j f32 operations in the same order as
    // the pre-unroll kernel (bit-identical).
    int loop_tag = 0;
    const auto emit_p3_loop = [&](const std::string &start,
                                  const std::string &end,
                                  const std::string &step,
                                  const std::map<std::string, std::string> &in,
                                  int unroll)
        -> std::map<std::string, std::string> {
      const std::string tag = loop_tag++ ? "t" : "m";
      std::string ia = "iter_args(";
      std::string ty = " -> (";
      std::string loopres;
      for (size_t i = 0; i < names.size(); ++i) {
        ia += (i ? ", " : "") + names[i] + " = " + in.at(names[i]);
        ty += (i ? ", " : "") + types[i];
        loopres += (i ? ", " : "") + std::string("%r") + tag + s(int(i));
      }
      ia += ")";
      ty += ")";
      e.op(loopres + " = scf.for %j = " + start + " to " + end + " step " +
           step + " " + ia + ty + " {");
      std::map<std::string, std::string> iv;
      for (size_t i = 0; i < names.size(); ++i) iv[names[i]] = names[i];
      p3_body("%j", iv);
      for (int u = 1; u < unroll; ++u) {
        const std::string ju =
            e.val("arith.addi %j, " + e.val("arith.constant " + s(u) +
                                             " : index") + " : index");
        p3_body(ju, iv);
      }
      {
        std::string y = "scf.yield ";
        std::string t;
        for (size_t i = 0; i < names.size(); ++i) {
          y += (i ? ", " : "") + iv[names[i]];
          t += (i ? ", " : "") + types[i];
        }
        e.op(y + " : " + t);
      }
      e.op("}");
      std::map<std::string, std::string> res;
      for (size_t i = 0; i < names.size(); ++i)
        res[names[i]] = "%r" + tag + s(int(i));
      return res;
    };
    std::map<std::string, std::string> zero;
    for (size_t i = 0; i < names.size(); ++i) zero[names[i]] = C["cf0"];
    const std::string one_i = e.val("arith.constant 1 : index");
    const std::string un_i = e.val("arith.constant " + s(kKeyUnroll) +
                                   " : index");
    // An inactive block (this chunk holds no valid key) has jlo > jhi, which
    // the one-key loop handled by scf.for's unsigned IV test (zero-trip). The
    // step-N prologue divides the span, so clamp it: an unsigned underflow
    // would wrap the trip count and run the loop over invalid keys.
    const std::string raw_span =
        e.val("arith.subi " + jhi_i + ", " + jlo_i + " : index");
    const std::string span_pos =
        e.val("arith.cmpi sgt, " + jhi_i + ", " + jlo_i + " : index");
    const std::string span =
        e.val("arith.select " + span_pos + ", " + raw_span + ", " + C["x0"] +
              " : index");
    const std::string q4 =
        e.val("arith.divui " + span + ", " + un_i + " : index");
    const std::string m4 =
        e.val("arith.muli " + q4 + ", " + un_i + " : index");
    const std::string main_end =
        e.val("arith.addi " + jlo_i + ", " + m4 + " : index");
    std::map<std::string, std::string> out =
        emit_p3_loop(jlo_i, main_end, un_i, zero, kKeyUnroll);
    out = emit_p3_loop(main_end, jhi_i, one_i, out, 1);
    out["%m"] = mx;
    // Warp tree sum of the per-lane l partials; lane 0 ends with the total,
    // which is the only copy stored (same reduction as the own kernel).
    std::string lt = out["%l"];
    for (int d = 16; d > 0; d >>= 1) {
      const std::string c = e.val("arith.constant " + s(d) + " : i32");
      const std::string sh =
          e.val2("gpu.shuffle down " + lt + ", " + c + ", " + C["c32"] +
                 " : f32").first;
      lt = e.val("arith.addf " + lt + ", " + sh + " : f32");
    }
    out["%l"] = lt;
    // Partial store below uses `cur`.
    cur = out;
  }

  // Partial slot: (chunk, head) -> [head_dim + 2] f32; O stays unnormalized.
  const std::string pid1 = e.val("arith.muli " + bx64 + ", " + nhq64 + " : i64");
  const std::string pid2 = e.val("arith.addi " + pid1 + ", " + hq64 + " : i64");
  const std::string pid = e.val("arith.muli " + pid2 + ", " + C["ldp"] + " : i64");
  for (int i = 0; i < K; ++i) {
    const std::string oi = e.val("arith.constant " + s(i * 32) + " : i64");
    const std::string t = e.val("arith.addi " + pid + ", " + oi + " : i64");
    const std::string off = e.val("arith.addi " + t + ", " + lane64 + " : i64");
    const std::string pp = e.val("llvm.getelementptr %part[" + off +
                                 "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
    e.op("llvm.store " + cur["%o" + s(i)] + ", " + pp + " : f32, !llvm.ptr");
  }
  e.op("scf.if " + is0 + " {");
  const std::string moff = e.val("arith.addi " + pid + ", " + C["lD"] + " : i64");
  const std::string mp = e.val("llvm.getelementptr %part[" + moff +
                               "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  e.op("llvm.store " + cur["%m"] + ", " + mp + " : f32, !llvm.ptr");
  const std::string loff = e.val("arith.addi " + moff + ", " + C["l1"] + " : i64");
  const std::string lp = e.val("llvm.getelementptr %part[" + loff +
                               "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  e.op("llvm.store " + cur["%l"] + ", " + lp + " : f32, !llvm.ptr");
  e.op("}");
  e.op("gpu.return");
  e.op("}");

  // ---- combine: one block per head, head_dim threads ----------------------
  Emitter f;
  std::map<std::string, std::string> C2;
  const auto d32 = [&](const char *n, int v) {
    C2[n] = f.val("arith.constant " + s(v) + " : i32");
  };
  const auto d64 = [&](const char *n, int v) {
    C2[n] = f.val("arith.constant " + s(v) + " : i64");
  };
  const auto df = [&](const char *n, const char *v) {
    C2[n] = f.val(std::string("arith.constant ") + v + " : f32");
  };
  const auto di = [&](const char *n, int v) {
    C2[n] = f.val("arith.constant " + s(v) + " : index");
  };
  f.op("gpu.func @fa_combine(%part: !llvm.ptr, %out: !llvm.ptr, "
       "%nhq: i32, %nchunks: i32) kernel {");
  d32("c0", 0); d32("c1", 1); d32("c16", 16); d32("c31", 31); d32("c32", 32);
  d64("l0", 0); d64("l1", 1); d64("ldp", D + 2); d64("lD", D);
  df("cf0", "0.0"); df("cneg", "-1.0e+30"); df("cone", "1.0");
  di("x0", 0); di("x1", 1);
  const std::string ct = f.val("gpu.thread_id x");
  const std::string bh = f.val("gpu.block_id x");
  const std::string ct_i = f.val("arith.index_cast " + ct + " : index to i32");
  const std::string bh_i = f.val("arith.index_cast " + bh + " : index to i32");
  const std::string ct64 = f.val("arith.extsi " + ct_i + " : i32 to i64");
  const std::string bh64 = f.val("arith.extsi " + bh_i + " : i32 to i64");
  const std::string cnq = f.val("arith.extui %nhq : i32 to i64");
  const std::string sn = f.val("arith.index_cast %nchunks : i32 to index");
  // Pass 1: chunk maximum over chunks whose l > 0.
  const std::string mr =
      f.val("scf.for %s = " + C2["x0"] + " to " + sn + " step " + C2["x1"] +
            " iter_args(%mm = " + C2["cneg"] + ") -> (f32) {");
  const std::string s64 = f.val("arith.index_cast %s : index to i64");
  const std::string q1 = f.val("arith.muli " + s64 + ", " + cnq + " : i64");
  const std::string q2 = f.val("arith.addi " + q1 + ", " + bh64 + " : i64");
  const std::string q3 = f.val("arith.muli " + q2 + ", " + C2["ldp"] + " : i64");
  // Partial layout: O at [0, D), m at D, l at D+1. Chunks with l == 0 are
  // empty (beyond the key window) and must not contribute -1e30 to the max.
  const std::string lm = f.val("arith.addi " + q3 + ", " + C2["lD"] + " : i64");
  const std::string lmi = f.val("arith.addi " + lm + ", " + C2["l1"] + " : i64");
  const std::string lmp = f.val("llvm.getelementptr %part[" + lmi +
                                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  const std::string lv = f.val("llvm.load " + lmp + " : !llvm.ptr -> f32");
  const std::string lok = f.val("arith.cmpf ogt, " + lv + ", " + C2["cf0"] +
                                " : f32");
  const std::string lmp2 = f.val("llvm.getelementptr %part[" + lm +
                                 "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  const std::string mv = f.val("llvm.load " + lmp2 + " : !llvm.ptr -> f32");
  const std::string mv2 = f.val("arith.select " + lok + ", " + mv + ", " +
                                C2["cneg"] + " : f32");
  const std::string nm = f.val("arith.maximumf %mm, " + mv2 + " : f32");
  f.op("scf.yield " + nm + " : f32");
  f.op("}");
  const std::string &mmax = mr;
  // Pass 2: ascending-chunk weighted sum.
  f.op("%ca, %cw = scf.for %s = " + C2["x0"] + " to " + sn + " step " +
       C2["x1"] + " iter_args(%a = " + C2["cf0"] + ", %w = " + C2["cf0"] +
       ") -> (f32, f32) {");
  const std::string t64 = f.val("arith.index_cast %s : index to i64");
  const std::string w1 = f.val("arith.muli " + t64 + ", " + cnq + " : i64");
  const std::string w2 = f.val("arith.addi " + w1 + ", " + bh64 + " : i64");
  const std::string w3 = f.val("arith.muli " + w2 + ", " + C2["ldp"] + " : i64");
  const std::string wl = f.val("arith.addi " + w3 + ", " + C2["lD"] + " : i64");
  const std::string wl1 = f.val("arith.addi " + wl + ", " + C2["l1"] + " : i64");
  const std::string wlp = f.val("llvm.getelementptr %part[" + wl1 +
                                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  const std::string lv2 = f.val("llvm.load " + wlp + " : !llvm.ptr -> f32");
  const std::string wok = f.val("arith.cmpf ogt, " + lv2 + ", " + C2["cf0"] +
                                " : f32");
  const std::string wmp = f.val("llvm.getelementptr %part[" + wl +
                                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  const std::string mv3 = f.val("llvm.load " + wmp + " : !llvm.ptr -> f32");
  // The partial m is in the same units as the decode kernel's exp: log2 when
  // the exp2 arm generated them, natural otherwise.
  const std::string ex0 =
      f.val(std::string(EXP2 ? "math.exp2 " : "math.exp ") +
            f.val("arith.subf " + mv3 + ", " + mmax + " : f32") + " : f32");
  // O is stored unnormalized, so the numerator rescales it by exp(m - mmax)
  // only; the chunk's l contributes to the denominator weight alone.
  const std::string ex =
      f.val("arith.select " + wok + ", " + ex0 + ", " + C2["cf0"] + " : f32");
  const std::string oo = f.val("arith.addi " + w3 + ", " + ct64 + " : i64");
  const std::string op = f.val("llvm.getelementptr %part[" + oo +
                               "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  const std::string ov = f.val("llvm.load " + op + " : !llvm.ptr -> f32");
  // The reference merge accumulates `l += w * l_c` and `acc += w * o_c` as
  // fused multiply-adds and divides once at the end, so use the same rounding.
  // Empty chunks (l == 0, written as neutral by fa_decode) contribute
  // fma(0, 0, x) == x, exactly as skipping them would.
  const std::string na = f.val("llvm.intr.fma(" + ex + ", " + ov + ", %a" +
                               ") : (f32, f32, f32) -> f32");
  const std::string nw = f.val("llvm.intr.fma(" + ex + ", " + lv2 + ", %w" +
                               ") : (f32, f32, f32) -> f32");
  f.op("scf.yield " + na + ", " + nw + " : f32, f32");
  f.op("}");
  const std::string cacc = "%ca";
  const std::string csumw = "%cw";
  const std::string den = f.val("arith.cmpf ogt, " + csumw + ", " + C2["cf0"] +
                                " : f32");
  const std::string yv = f.val("arith.select " + den + ", " +
                               f.val("arith.divf " + cacc + ", " + csumw +
                                     " : f32") + ", " + C2["cf0"] + " : f32");
  const std::string ob = f.val("arith.muli " + bh64 + ", " + C2["lD"] + " : i64");
  const std::string oe = f.val("arith.addi " + ob + ", " + ct64 + " : i64");
  const std::string op2 = f.val("llvm.getelementptr %out[" + oe +
                                "] : (!llvm.ptr, i64) -> !llvm.ptr, f32");
  f.op("llvm.store " + yv + ", " + op2 + " : f32, !llvm.ptr");
  f.op("gpu.return");
  f.op("}");

  std::string text = "module attributes {gpu.container_module} {\n";
  text += "  gpu.module @fa [#nvvm.target<chip = \"sm_" + s(sm_arch) +
          "\", features = \"" + ptx_feature_for_sm(sm_arch) + "\">] {\n";
  text += e.body;
  text += f.body;
  text += "  }\n}\n";
  return text;
}

} // namespace

bool attention_shape_supported(const AttentionShape &shape) {
  // 16-row sub-tiles and 8/16-wide mma tiles fix the granularity. Each warp
  // owns head_dim/dps output columns — 8-wide fragments, so that slice, not
  // head_dim, is what bounds the register budget: dc/2 f32 registers per lane
  // for the accumulator, up to dc = 256 (128 registers, the largest slice that
  // still leaves room for the Q fragments; see the dc check below). The
  // staging is Q + K + V plus the f32 partial-S buffer when head_dim is split.
  if (shape.head_dim <= 0 || shape.gqa <= 0) return false;
  // The cp.async pipeline has synchronous depth 0 (off) or 2/3 stages.
  if (shape.async_stages != 0 && shape.async_stages != 2 &&
      shape.async_stages != 3)
    return false;
  if (shape.decode) {
    // One warp per head/chunk: each lane holds head_dim/32 output floats.
    return shape.head_dim % 32 == 0 && shape.head_dim / 32 <= 16 &&
           shape.head_dim <= 1024;
  }
  // Full attention is a mask kind, not a different warp layout: it requires
  // the warp-head variant (S and P stay in registers) and there is no cache to
  // read, so an f16 cache and a window are both ruled out. A causal or
  // windowed shape never reaches this kernel.
  if (shape.full_attn &&
      (shape.decode || !shape.warp_head || shape.window_mask || shape.kv_f16 ||
       shape.kv_q8))
    return false;
  if (shape.warp_head) {
    // One warp per (query head, 16-row chunk), whole head_dim per warp: the
    // lane's f32 output accumulator is head_dim/2 registers (at most 128), the
    // Q fragments head_dim/2 f16 pairs. A block is gqa*(br/16) warps (the
    // head's br/16 chunks per query head of the KV head), so at most 16 warps;
    // br is a multiple of 16 and there is no d split.
    if (shape.br < 16 || shape.br % 16 != 0 || shape.dps != 1) return false;
    if (shape.bc < 16 || shape.bc > 64 || shape.bc % 16 != 0) return false;
    if (shape.gqa > 8) return false;
    if (shape.gqa * (shape.br / 16) > 16) return false;
    if (shape.head_dim % 16 != 0 || shape.head_dim / 8 > 32) return false;
    return attention_shared_bytes(shape) <= 96 * 1024;
  }
  if (shape.br < 16 || shape.br > 64 || shape.br % 16 != 0) return false;
  if (shape.bc < 16 || shape.bc > 64 || shape.bc % 16 != 0) return false;
  // GQA packing: whole query-head groups only (one KV head per block).
  if (shape.gqa_pack < 1 || shape.gqa_pack > shape.gqa ||
      shape.gqa % shape.gqa_pack != 0)
    return false;
  const int dps = shape.dps;
  if (dps != 1 && dps != 2 && dps != 4 && dps != 8) return false;
  if (shape.head_dim % dps != 0) return false;
  const int dc = shape.head_dim / dps;
  // The f32 output accumulator is dc/2 registers per lane (NT = dc/8
  // fragments of 4). dc = 256 costs 128 of them and leaves room for the
  // dps = 1 Q fragments (kt = dc/16 fragments of 4); the pre-split limit of
  // 128 columns was a register-budget rule, not a structural one.
  if (dc < 16 || dc % 16 != 0 || dc / 8 > 32) return false;
  if ((shape.br / 16) * dps * shape.gqa_pack > 32) return false;
  // Up to 96 KiB of dynamic shared memory; the loader raises the per-function
  // limit above 48 KiB.
  return attention_shared_bytes(shape) <= 96 * 1024;
}

int attention_block_threads(const AttentionShape &shape) {
  // One warp per query head of the KV group: the block's warps read the same
  // K/V chunk and share the cache lines through L1.
  if (shape.decode) return shape.gqa * 32;
  if (shape.warp_head)
    return shape.gqa * (shape.br / 16) * 32;  // one warp per row chunk
  return (shape.br / 16) * shape.dps * shape.gqa_pack * 32;
}

int attention_shared_bytes(const AttentionShape &shape) {
  // Decode: one fixed score slot per warp (one per query head of the group).
  if (shape.decode) return 4 * kAttentionDecodeMaxChunk * shape.gqa;
  const int qrows = shape.warp_head ? shape.gqa * shape.br
                                    : shape.gqa_pack * shape.br;
  // Every f16 tile row carries the 8-element bank-conflict pad (see
  // attention_region_text).
  const int q = 2 * qrows * (shape.head_dim + 8);
  const int k = 2 * shape.head_dim * (shape.bc + 8);
  const int v = 2 * shape.bc * (shape.head_dim + 8);
  // Partial-S exchange buffer (one f32 per row x key per d-slice). The
  // warp-head variant has none: S stays in the warp that produced it.
  const int sp = !shape.warp_head && shape.dps > 1
                     ? 4 * shape.dps * qrows * shape.bc
                     : 0;
  // cp.async prefetch buffers: async_stages-1 buffers of one K|V f32 tile,
  // reusing the Q tile's bytes when they fit (Q is in registers by then). The
  // partial-S buffer reuses those same bytes when cp.async does not. The stage
  // buffers are f32 even for an f16 KV cache: only the f32 batch tile can be
  // copied asynchronously (see attention_region_text).
  const int ab = shape.async_stages >= 2
                     ? (shape.async_stages - 1) * 2 * shape.bc *
                           shape.head_dim * 4
                     : 0;
  // Both aliases need the Q tile to be dead after the fragment loads, which
  // q_in_reg = false rules out (it reloads Q from the tile every key tile).
  const bool abOverlap = ab > 0 && ab <= q && shape.q_in_reg;
  const bool sOverlap = !abOverlap && sp > 0 && sp <= q && shape.q_in_reg;
  return q + k + v + (sOverlap ? 0 : sp) + (abOverlap ? 0 : ab);
}

std::optional<std::string> generate_attention_ptx(const AttentionShape &shape,
                                                  int sm_arch) {
  if (!attention_shape_supported(shape)) return std::nullopt;
  const std::string text = shape.decode
      ? attention_decode_region_text(shape, sm_arch)
      : attention_region_text(shape, sm_arch);
  // The softmax exp is libdevice's __nv_expf (math.exp -> nvvm); the opt-in
  // exp2 arm uses __nv_exp2f instead.
  return lower_gpu_module_to_ptx(text, /*link_libdevice=*/true, "attention");
}

std::string attention_codegen_version() {
  // attn9: the generated prefill kernel's per-row softmax sum uses the
  // hand-written tiled kernel's left-to-right association (and the l update
  // is fused like the reference's `l*rs + sum`), so the d64 prefill output is
  // bit-identical to the hand-written kernel.
  // attn8: the generated decode pair matches the hand-written split-KV pair
  // bit-for-bit (fma chains for q·k / P·V / combine, __shfl_down reduction
  // trees, final division); attn7: conditional online-softmax rescale (skip
  // the O rescale when the running max did not grow) and the opt-in exp2
  // softmax arm; attn6:
  // 8-element row padding on the Q/K/V shared tiles (conflict-free LDSM
  // wavefronts); attn5: cp.async K/V staging pipeline (f32 prefetch buffers
  // converted to the f16 mma tiles in shared memory); attn4: warp-head
  // variant (S and P stay in registers; br fixed at 16).
  // attn10: GQA packing (gqa_pack query heads per block, bit-identical: each
  // head keeps its own warp roles and arithmetic) and the partial-S buffer
  // aliased into the dead Q staging bytes. attn11: Q-fragment reload arm
  // (q_in_reg = false) and the head-fast grid order (head_fast). attn12: the
  // cp.async pipeline with an f16 KV cache — the batch half of a K/V tile is
  // copied into the f32 stage buffers asynchronously and the cache half is
  // read (already f16) by the conversion step, so the tile values are the
  // synchronous path's.
  // attn13: full-attention mask kind (non-causal, no window, no cache) and
  // the warp-head layout generalized to br = 16*w (w warps of one query head
  // per block, each owning distinct query rows and the whole head_dim). A
  // causal or windowed shape is unaffected: its generated text and region
  // identity are the ones attn12 produced.
  // attn14: the decode partial kernel's block covers one (chunk, KV head) with
  // one warp per query head, so the gqa warps share the chunk's K/V reads
  // instead of each (head, chunk) block re-reading them (long-context decode is
  // DRAM-bound on that gqa-fold duplication). Per-warp arithmetic is unchanged,
  // so the output stays bit-identical.
  // attn16: q8 KV cache variant (the cache row is int8 + an f32 scale).
  // attn17: the decode score/accumulate loops compute each key's cache slot
  // from its position instead of carrying it as a loop-carried value, so the
  // iterations no longer serialize on the predecessor's slot arithmetic (the
  // per-key arithmetic and its order are unchanged, so output is identical).
  // attn18: both decode key loops are unrolled four keys per iteration (main
  // step-4 loop + one-key remainder carrying the accumulators), so the
  // scheduler can overlap independent key loads; keys still execute in
  // ascending j with the same per-key f32 ops, so output is unchanged.
  // attn19: the unroll prologue clamps (jhi - jlo) at zero. An inactive block
  // (jlo > jhi) used to be zero-trip through scf.for's unsigned IV test, but
  // the step-4 trip count divides the span and wrapped on underflow. attn18
  // never shipped; its cache entries are invalid.
  // attn20 (never shipped): unroll factor eight, measured 0.7% slower than
  // four at depth 16K; attn21 restores four. attn22 is the experiment arm with
  // no unroll (kKeyUnroll = 1).
  // attn23: explicit PTX ISA version pinned per target SM (`features`).
  return std::string("llvm-") + LLVM_VERSION_STRING + "-attn23";
}

} // namespace sonicboom::compiler
