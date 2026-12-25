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

#pragma once

// The emitter: a recipe (model/recipe.h) written as Boom IR for one phase.
//
// Internal to the model layer: the IR it returns is an MLIR module, which does
// not cross into the public headers.

#include <sonicboom/model/plan.h>
#include <sonicboom/model/recipe.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <memory>

namespace sonicboom::model {

// The emitter defines and returns MLIR objects (a context and module). It is
// internal to the model layer and hidden from libsonicboom.so's dynamic symbol
// table so that a test linking sonicboom_compiler builds and consumes the IR
// with one MLIRContext/TypeID identity instead of crossing the library's
// hidden static MLIR copy. The library links the same archive member itself.
#if defined(__GNUC__) || defined(__clang__)
#define SONICBOOM_EMIT_HIDDEN __attribute__((visibility("hidden")))
#else
#define SONICBOOM_EMIT_HIDDEN
#endif

// An emitted module with the context that owns it. The context is declared
// first so it is destroyed last.
struct GraphIr {
  std::unique_ptr<mlir::MLIRContext> context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};

// One decode step over `spec.rows` query positions (more than one row is the
// verify step: the same graph dealt position-major, each node marked
// `verify`). The graph ends at the model's logits and declares `spec.consumer`
// as what reads them; which graph that consumer needs is the compiler's
// derivation (compiler/BoomPasses.h resolveConsumer), not the emitter's.
SONICBOOM_EMIT_HIDDEN GraphIr emit_decode_ir(const Recipe& recipe, const DecodeGraphSpec& spec);

// The list capacity a decode graph for `spec` carries: the grammar gather's
// cap when it reads a runtime list, 0 otherwise. The graph's consumer_list
// declaration and the program's reader take it from here, so the two cannot
// disagree.
SONICBOOM_EMIT_HIDDEN int64_t decode_list_capacity(const DecodeGraphSpec& spec);

// One prefill segment of `n` positions; over a dynamic extent when
// `dynamic_extent`, with `n` the extent the graph is built at. The graph ends
// at the residual stream and appends every owned cache's K and V after the
// last block.
//
// `steer_layer` >= 0 adds the graph's `steer` input to the residual after that
// block (style steering); `stop_layer` >= 0 ends the graph at that block's
// output instead of after the last one, which is the residual capture. Both -1
// is the plain prefill graph.
SONICBOOM_EMIT_HIDDEN GraphIr emit_prefill_ir(const Recipe& recipe, uint64_t n,
                        bool dynamic_extent = false, int64_t steer_layer = -1,
                        int64_t stop_layer = -1,
                        bool capture_hidden = false);

// One block of a layer-major prefill (round 20, 2e): the `layer` block alone,
// over `n` positions, with the same cache append and recurrent scan it has
// inside a whole-model segment. Block 0 starts from the token embedding; every
// later block reads the residual stream the previous block's graph left as
// its `residual` input ([n, width] f32) and returns that block's output. A
// sweep of these graphs, one block at a time, computes exactly the stream the
// chunk-major segments compute.
SONICBOOM_EMIT_HIDDEN GraphIr emit_prefill_layer_ir(const Recipe& recipe, uint64_t n,
                              bool dynamic_extent, uint32_t layer);

// One MTP draft step: the token's embedding through the MTP prelude (conjoint
// with the pending hidden state), one `mtp` block, capture of the block's
// residual into the MTP hidden buffer (hin), and the shared LM head reduced to
// its argmax. Inputs are `token_id` and `pos` (int64 scalars); the graph reads
// the MTP layer's cache and QSA state and ends at the drafted token index.
SONICBOOM_EMIT_HIDDEN GraphIr emit_mtp_draft_ir(const Recipe& recipe);

// The MTP batch pass: `n` positions (dynamic extent when `dynamic_extent`) of
// token embeddings through the MTP prelude into the MTP block over the MTP
// layer's cache and QSA state; outputs the block residual ([n, streams*width]).
// The consumer is the effectful side (cache/state append); this is the pass
// that advances MTP KV/QSA for the accepted tokens.
SONICBOOM_EMIT_HIDDEN GraphIr emit_mtp_batch_ir(const Recipe& recipe, uint64_t n,
                          bool dynamic_extent);

// Whether a decode or verify matmul can take the mmq lowering in this process:
// the q8_1 dispatcher and the mmq kernel are both available. Which projections
// do is the per-shape family measured at load.
SONICBOOM_EMIT_HIDDEN bool decode_mmq_available();

} // namespace sonicboom::model
