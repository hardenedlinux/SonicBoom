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

// Static-offset activation arena over Boom IR (BoomArena.h).

#include "sonicboom/compiler/BoomArena.h"

#include "BoomUnit.h"
#include "sonicboom/compiler/BoomDemand.h"
#include "sonicboom/compiler/BoomTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::compiler {
namespace {

std::optional<uint64_t> alignUp(uint64_t v, uint64_t align) {
  if (align <= 1) return v;
  const uint64_t rem = v % align;
  if (rem == 0) return v;
  const uint64_t add = align - rem;
  if (v > std::numeric_limits<uint64_t>::max() - add) return std::nullopt;
  return v + add;
}

bool overlaps(const ArenaInterval &a, const ArenaInterval &b) {
  return a.live_begin <= b.live_end && b.live_begin <= a.live_end;
}

std::optional<int64_t> nodeAttrInt(mlir::Operation *node,
                                   llvm::StringRef name) {
  if (auto attrs = node->getAttrOfType<mlir::ArrayAttr>("node_attrs"))
    for (mlir::Attribute entry : attrs) {
      auto attr = mlir::dyn_cast<boom::NodeAttr>(entry);
      if (!attr || attr.getName() != name) continue;
      if (auto value = mlir::dyn_cast<mlir::IntegerAttr>(attr.getValue()))
        return value.getInt();
      return std::nullopt;
    }
  return std::nullopt;
}

void replaceNodeAttr(mlir::Operation *node, mlir::MLIRContext *ctx,
                     llvm::StringRef name, int64_t value, mlir::Builder &b) {
  llvm::SmallVector<mlir::Attribute> entries;
  const mlir::Attribute replacement =
      boom::NodeAttr::get(ctx, name, b.getI64IntegerAttr(value));
  bool replaced = false;
  if (auto attrs = node->getAttrOfType<mlir::ArrayAttr>("node_attrs"))
    for (mlir::Attribute entry : attrs) {
      auto attr = mlir::dyn_cast<boom::NodeAttr>(entry);
      if (attr && attr.getName() == name) {
        if (!replaced) entries.push_back(replacement);
        replaced = true;
        continue;
      }
      entries.push_back(entry);
    }
  if (!replaced) entries.push_back(replacement);
  node->setAttr("node_attrs", mlir::ArrayAttr::get(ctx, entries));
}

std::string resultAttrName(const char *base, std::size_t r) {
  if (r == 0) return std::string(base);
  return std::string(base) + "_" + std::to_string(r);
}

} // namespace

ArenaPacking packArenaIntervals(llvm::ArrayRef<ArenaInterval> intervals,
                                uint64_t alignment) {
  ArenaPacking out;
  if (alignment == 0) alignment = 1;

  std::vector<ArenaInterval> order(intervals.begin(), intervals.end());
  std::sort(order.begin(), order.end(),
            [](const ArenaInterval &a, const ArenaInterval &b) {
              if (a.live_begin != b.live_begin)
                return a.live_begin < b.live_begin;
              return a.key < b.key;
            });

  struct Placed {
    ArenaInterval interval;
    uint64_t offset = 0;
  };
  std::vector<Placed> placed;
  placed.reserve(order.size());
  uint64_t total = 0;

  for (const ArenaInterval &iv : order) {
    if (iv.bytes == 0) {
      out.offsets[iv.key] = 0;
      continue;
    }
    std::vector<uint64_t> candidates;
    candidates.push_back(0);
    for (const Placed &p : placed) {
      auto end = alignUp(p.offset + p.interval.bytes, alignment);
      if (!end) {
        out.ok = false;
        return out;
      }
      candidates.push_back(*end);
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());

    std::optional<uint64_t> chosen;
    for (uint64_t cand : candidates) {
      if (cand > std::numeric_limits<uint64_t>::max() - iv.bytes) continue;
      bool conflict = false;
      for (const Placed &p : placed) {
        if (!overlaps(iv, p.interval)) continue;
        const uint64_t pend = p.offset + p.interval.bytes;
        if (cand < pend && p.offset < cand + iv.bytes) {
          conflict = true;
          break;
        }
      }
      if (conflict) continue;
      chosen = cand;
      break;
    }
    if (!chosen) {
      out.ok = false;
      return out;
    }
    placed.push_back(Placed{iv, *chosen});
    out.offsets[iv.key] = *chosen;
    total = std::max(total, *chosen + iv.bytes);
  }
  out.total_bytes = total;
  return out;
}

ArenaPlan analyzeArena(mlir::Operation *unitOp, uint64_t alignment) {
  ArenaPlan plan;
  plan.alignment = alignment;
  const unit::Unit unit = unit::Unit::from(unitOp);
  if (!unit) return plan;

  const LivenessFacts live = analyzeLiveness(unitOp);
  if (!live.ok) return plan;

  llvm::DenseMap<int64_t, uint64_t> descBytes;
  for (mlir::Attribute entry : unit.tensors()) {
    auto desc = mlir::dyn_cast<boom::TensorDescAttr>(entry);
    if (desc) descBytes[desc.getId()] = desc.getByteSize();
  }

  std::map<int64_t, ArenaClass> classes;
  int64_t pos = 0;
  for (mlir::Operation &node : unit.body()) {
    auto resultIds = node.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    for (std::size_t r = 0; r < node.getNumResults(); ++r) {
      const std::string classAttr = resultAttrName("buf", r);
      auto cls = nodeAttrInt(&node, classAttr);
      if (!cls) continue;
      uint64_t bytes = 0;
      if (resultIds && static_cast<int64_t>(r) < resultIds.size()) {
        auto it = descBytes.find(resultIds[r]);
        if (it != descBytes.end()) bytes = it->second;
      }
      const LiveInterval interval = live.of(node.getResult(unsigned(r)));
      const int64_t begin = interval.producer >= 0 ? interval.producer : pos;
      const int64_t end = interval.last_consumer >= 0
                              ? interval.last_consumer
                              : begin;
      auto [it, inserted] = classes.try_emplace(*cls);
      ArenaClass &c = it->second;
      if (inserted) {
        c.buffer_class = *cls;
        c.live_begin = begin;
        c.live_end = end;
      } else {
        c.live_begin = std::min(c.live_begin, begin);
        c.live_end = std::max(c.live_end, end);
      }
      c.bytes = std::max(c.bytes, bytes);
    }
    ++pos;
  }

  if (classes.empty()) {
    plan.ok = true;
    return plan;
  }

  llvm::SmallVector<ArenaInterval, 8> intervals;
  intervals.reserve(classes.size());
  for (const auto &[id, c] : classes) {
    ArenaInterval iv;
    iv.key = id;
    iv.bytes = c.bytes;
    iv.live_begin = c.live_begin;
    iv.live_end = c.live_end;
    intervals.push_back(iv);
  }
  const ArenaPacking packing = packArenaIntervals(intervals, alignment);
  if (!packing.ok) return plan;

  plan.ok = true;
  plan.total_bytes = packing.total_bytes;
  plan.classes.reserve(classes.size());
  for (const auto &[id, c] : classes) {
    ArenaClass placed = c;
    placed.offset = packing.offsets.lookup(id);
    plan.classes[id] = placed;
  }
  return plan;
}

bool recordArenaPlan(mlir::Operation *unitOp, const ArenaPlan &plan) {
  const unit::Unit unit = unit::Unit::from(unitOp);
  if (!unit || !plan.ok) return false;
  mlir::MLIRContext *ctx = unitOp->getContext();
  mlir::Builder builder(ctx);

  for (mlir::Operation &node : unit.body()) {
    auto resultIds = node.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    (void)resultIds;
    for (std::size_t r = 0; r < node.getNumResults(); ++r) {
      auto cls = nodeAttrInt(&node, resultAttrName("buf", r));
      if (!cls) continue;
      auto it = plan.classes.find(*cls);
      if (it == plan.classes.end()) continue;
      const std::string offsetAttr = resultAttrName("buf_offset", r);
      replaceNodeAttr(&node, ctx, offsetAttr,
                      static_cast<int64_t>(it->second.offset), builder);
    }
  }
  unitOp->setAttr("arena_bytes",
                  builder.getI64IntegerAttr(static_cast<int64_t>(
                      std::min<uint64_t>(
                          plan.total_bytes,
                          static_cast<uint64_t>(
                              std::numeric_limits<int64_t>::max())))));
  return true;
}

LoopedArenaPlan planLoopedArena(int64_t prelude, int64_t recurrent, int64_t coda,
                                int64_t passes, uint64_t weight_slot_bytes,
                                uint64_t state_slot_bytes, uint64_t alignment) {
  LoopedArenaPlan plan;
  plan.alignment = alignment == 0 ? 1 : alignment;
  plan.prelude = prelude;
  plan.recurrent = recurrent;
  plan.coda = coda;
  plan.passes = passes;
  plan.weight_slot_bytes = weight_slot_bytes;
  plan.state_slot_bytes = state_slot_bytes;
  // Same geometry contract as #boom.loop_spec.
  if (prelude < 0 || recurrent < 1 || coda < 0 || passes < 1 || passes > 3)
    return plan;

  const int64_t physical = prelude + recurrent + coda;
  const int64_t logical = prelude + passes * recurrent + coda;
  if (physical > (1 << 20) || logical > (1 << 21)) return plan;

  const int64_t kLiveForever = std::numeric_limits<int64_t>::max();
  llvm::SmallVector<ArenaInterval, 8> weight_iv;
  weight_iv.reserve(static_cast<std::size_t>(physical));
  for (int64_t s = 0; s < physical; ++s)
    weight_iv.push_back(ArenaInterval{s, weight_slot_bytes, 0, kLiveForever});
  llvm::SmallVector<ArenaInterval, 8> state_iv;
  state_iv.reserve(static_cast<std::size_t>(logical));
  for (int64_t s = 0; s < logical; ++s)
    state_iv.push_back(ArenaInterval{s, state_slot_bytes, 0, kLiveForever});

  const ArenaPacking wp = packArenaIntervals(weight_iv, plan.alignment);
  const ArenaPacking sp = packArenaIntervals(state_iv, plan.alignment);
  if (!wp.ok || !sp.ok) return plan;
  const auto state_start = alignUp(wp.total_bytes, plan.alignment);
  if (!state_start || *state_start > std::numeric_limits<uint64_t>::max() - sp.total_bytes)
    return plan;

  plan.physical_weight_slots = physical;
  plan.logical_state_slots = logical;
  plan.weight_region_bytes = wp.total_bytes;
  plan.state_region_bytes = sp.total_bytes;
  plan.total_bytes = *state_start + sp.total_bytes;
  plan.weight_offsets.reserve(static_cast<std::size_t>(physical));
  for (int64_t s = 0; s < physical; ++s)
    plan.weight_offsets.push_back(wp.offsets.lookup(s));
  plan.state_offsets.reserve(static_cast<std::size_t>(logical));
  for (int64_t s = 0; s < logical; ++s)
    plan.state_offsets.push_back(*state_start + sp.offsets.lookup(s));
  plan.ok = true;
  return plan;
}

} // namespace sonicboom::compiler
