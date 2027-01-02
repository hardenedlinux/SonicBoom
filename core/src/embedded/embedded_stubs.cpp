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

// Embedded runtime (SONICBOOM_EMBEDDED_RUNTIME=ON) entry points for the
// translation units that lower through Boom IR / MLIR and are therefore not
// compiled into an embedded build (mobile/Android cross builds without the
// host MLIR compiler). Every C ABI symbol keeps its slot: the compiler and
// CUDA-only model paths report a clean unsupported/failure result, while the
// Vulkan runtime dispatches its embedded pre-compiled GLSL->SPIR-V shaders.
// Desktop builds never compile this file.

// The public headers below are MLIR-free and implementation-free by contract.

#include <sonicboom/device/graph.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/sx/exec.h>

#include <atomic>
#include <cstdlib>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::sx {

struct Executable::Impl {};

Executable::Executable() = default;
Executable::~Executable() = default;
Executable::Executable(Executable&&) noexcept = default;
Executable& Executable::operator=(Executable&&) noexcept = default;

std::expected<std::unique_ptr<Executable>, ExecError> Executable::compile(
    const Document&, const std::unordered_map<std::string, Bytes>&) {
  return std::unexpected(ExecError{
      ExecErrorKind::Compile,
      "CPU S-Expr compilation is unavailable in this embedded runtime build "
      "(SONICBOOM_EMBEDDED_RUNTIME=ON)"});
}

const TensorType& Executable::input_type() const {
  static const TensorType t{DType::Float32, {}};
  return t;
}

const TensorType& Executable::output_type() const {
  static const TensorType t{DType::Float32, {}};
  return t;
}

const std::vector<TensorType>& Executable::input_types() const {
  static const std::vector<TensorType> v;
  return v;
}

const std::vector<TensorType>& Executable::output_types() const {
  static const std::vector<TensorType> v;
  return v;
}

std::size_t Executable::parameter_count() const { return 0; }

const Executable::ParameterInfo* Executable::parameter(std::size_t) const {
  return nullptr;
}

std::expected<void, ExecError> Executable::bind_parameter(
    const std::string&, const std::byte*, std::size_t) {
  return std::unexpected(ExecError{
      ExecErrorKind::Binding,
      "this embedded runtime build has no compiled CPU executable to bind"});
}

bool Executable::bindings_complete() const { return false; }

std::expected<void, ExecError> Executable::run(
    const std::vector<Bytes>&, std::vector<Bytes>&) const {
  return std::unexpected(ExecError{
      ExecErrorKind::Runtime,
      "CPU execution is unavailable in this embedded runtime build "
      "(SONICBOOM_EMBEDDED_RUNTIME=ON)"});
}

std::expected<void, ExecError> Executable::run(const Bytes&, Bytes&) const {
  return std::unexpected(ExecError{
      ExecErrorKind::Runtime,
      "CPU execution is unavailable in this embedded runtime build "
      "(SONICBOOM_EMBEDDED_RUNTIME=ON)"});
}

std::expected<std::unordered_map<std::string, Bytes>, ExecError>
load_external_weights(const Document&, const std::string&) {
  return std::unexpected(ExecError{
      ExecErrorKind::Compile,
      "external weight loading is unavailable in this embedded runtime build "
      "(SONICBOOM_EMBEDDED_RUNTIME=ON)"});
}

}  // namespace sonicboom::sx

namespace sonicboom::device {

struct DeviceGraph::Impl {};

DeviceGraph::DeviceGraph() = default;
DeviceGraph::~DeviceGraph() = default;
DeviceGraph::DeviceGraph(DeviceGraph&&) noexcept = default;
DeviceGraph& DeviceGraph::operator=(DeviceGraph&&) noexcept = default;

std::expected<std::unique_ptr<DeviceGraph>, std::string>
DeviceGraph::compile(const sx::Document&, Mode, Precision,
                     std::shared_ptr<ActivationArena>) {
  return std::unexpected(std::string(
      "device graph compilation is unavailable in this embedded runtime build "
      "(SONICBOOM_EMBEDDED_RUNTIME=ON)"));
}

DeviceGraph::Mode DeviceGraph::mode() const noexcept { return Mode::Training; }

const std::vector<DeviceTensorInfo>& DeviceGraph::inputs() const noexcept {
  static const std::vector<DeviceTensorInfo> v;
  return v;
}

const std::vector<DeviceTensorInfo>& DeviceGraph::outputs() const noexcept {
  static const std::vector<DeviceTensorInfo> v;
  return v;
}

const std::vector<DeviceWeightInfo>& DeviceGraph::weights() const noexcept {
  static const std::vector<DeviceWeightInfo> v;
  return v;
}

bool DeviceGraph::bind_weight(std::size_t, std::uint64_t, std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

bool DeviceGraph::weights_bound() const noexcept { return false; }

bool DeviceGraph::run(const std::byte* const*, const std::size_t*,
                      std::vector<std::vector<std::byte>>*, std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

bool DeviceGraph::input_is_resident(std::size_t) const noexcept { return false; }

bool DeviceGraph::pin_input(std::size_t, std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

bool DeviceGraph::input_is_pinned(std::size_t) const noexcept { return false; }

bool DeviceGraph::bind_input(std::size_t, std::uint64_t, std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

bool DeviceGraph::bind_input(std::size_t, std::uint64_t, sx::DType,
                             std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

bool DeviceGraph::input_supports_storage_bf16(std::size_t) const noexcept {
  return false;
}

bool DeviceGraph::input_is_bound(std::size_t) const noexcept { return false; }

bool DeviceGraph::run_resident(const std::byte* const*, const std::size_t*,
                               const std::size_t*, std::size_t,
                               std::vector<std::vector<std::byte>>*,
                               std::string* error) {
  if (error)
    *error =
        "no device graph in this embedded runtime build "
        "(SONICBOOM_EMBEDDED_RUNTIME=ON)";
  return false;
}

void DeviceGraph::set_capture(bool) noexcept {}

bool DeviceGraph::capture_enabled() const noexcept { return false; }

DeviceGraph::MemoryStats DeviceGraph::memory_stats() const noexcept {
  return MemoryStats{};
}

}  // namespace sonicboom::device

namespace sonicboom::model {

struct SampledState {};

namespace {

std::recursive_mutex g_exec_mutex;
std::atomic<bool> g_repro_continue_replay{false};

}  // namespace

std::recursive_mutex& execution_mutex() { return g_exec_mutex; }

bool repro_continue_replay() {
  if (g_repro_continue_replay.load(std::memory_order_relaxed)) return true;
  const char* e = std::getenv("SONICBOOM_REPRO_CONTINUE");
  return e != nullptr && std::string_view(e) == "replay";
}

void set_repro_continue_replay(bool on) {
  if (on) g_repro_continue_replay.store(true, std::memory_order_relaxed);
}

uint64_t generate_spine(const Gemma4Model&, uint64_t, uint64_t,
                        std::span<int64_t>, uint64_t,
                        std::span<const uint8_t>,
                        const nn::SamplingParams*, const planner::KvGcConfig*,
                        CpuSpineReport*) {
  return 0;  // embedded runtime: no MLIR-planned CPU spine
}

uint64_t generate_prefill_spine(const Gemma4Model&,
                                std::span<const uint64_t>, uint64_t,
                                std::span<int64_t>, uint64_t, bool,
                                std::span<const uint8_t>,
                                const nn::SamplingParams*,
                                const planner::KvGcConfig*, CpuSpineReport*) {
  return 0;  // embedded runtime: no MLIR-planned CPU spine
}

uint64_t generate_spine_cuda(const Gemma4Model&, uint64_t, uint64_t,
                             std::span<int64_t>, uint64_t,
                             std::span<const uint8_t>,
                             planner::KvCacheSession*, const EmitHook*) {
  return 0;  // built without CUDA: no device spine is available
}

uint64_t generate_prefill_spine_cuda(const Gemma4Model&,
                                     std::span<const uint64_t>, uint64_t,
                                     std::span<int64_t>, uint64_t, bool) {
  return 0;  // built without CUDA: no device prefill is available
}

uint64_t generate_prefill_spine_cuda_prefix(
    const Gemma4Model&, std::span<const uint64_t>, uint64_t,
    std::span<int64_t>, planner::KvCacheSession&, bool, uint64_t* n_reused_out,
    std::span<const uint8_t>, std::span<float>) {
  if (n_reused_out) *n_reused_out = 0;
  return 0;  // built without CUDA: no device prefill is available
}

bool warmup_spine_cuda(const Gemma4Model&, uint64_t,
                       planner::KvCacheSession*) {
  return false;  // built without CUDA: there is no runtime to build
}

bool ensure_device_ready(const Gemma4Model&) {
  // The Vulkan runtime brings its own context up per session and the embedded
  // build has no host-side CUDA upload; model load needs no device prep here.
  return true;
}

bool kv_session_allocate(const Gemma4Model&, planner::KvCacheSession&,
                         uint64_t) {
  return false;  // built without CUDA: no device cache to allocate
}

bool kv_session_allocate_capacity(const Gemma4Model&,
                                  planner::KvCacheSession&, uint64_t, uint64_t,
                                  bool) {
  return false;  // built without CUDA: no device cache to allocate
}

void release_session_runtimes(const Gemma4Model&, uint64_t, uint64_t) {}

bool verify_step_forced_cuda(const Gemma4Model&, std::span<const uint64_t>,
                             uint64_t, planner::KvCacheSession&,
                             std::span<int64_t>) {
  return false;  // built without CUDA: no device spine to run
}

SampledState* sampled_state_new() { return nullptr; }

void sampled_state_free(SampledState*) {}

bool sampled_state_store_logits(SampledState&, std::span<const float>) {
  return false;
}

int64_t sampled_first_token_cuda(const Gemma4Model&, SampledState&,
                                 planner::KvCacheSession&, uint64_t,
                                 const nn::SamplingParams&,
                                 std::span<const int64_t>,
                                 std::span<const uint8_t>) {
  return -1;
}

int64_t sampled_step_cuda(const Gemma4Model&, uint64_t, uint64_t,
                          planner::KvCacheSession&,
                          const nn::SamplingParams&,
                          std::span<const int64_t>,
                          std::span<const uint8_t>) {
  return -1;  // built without CUDA: no device decode is available
}

void spec_session_decay(planner::KvCacheSession&) {}

bool spec_reckless_unsupported() {
  return false;  // built without CUDA: no reckless verify path
}

std::string memory_plan_text(const Gemma4Model&, uint64_t, bool, uint64_t) {
  return {};  // embedded runtime: no device memory planner
}

bool capture_residual_spine_cuda(const Gemma4Model&, std::span<const uint64_t>,
                                 int64_t, std::span<float>) {
  return false;  // built without CUDA: no device prefill to read
}

SessionRuntimeOwner::SessionRuntimeOwner(const Gemma4Model& m,
                                         uint64_t cache_id) noexcept
    : model(&m), cache_id(cache_id) {}

SessionRuntimeOwner::~SessionRuntimeOwner() {
  if (model && cache_id != 0) release_session_runtimes(*model, 0, cache_id);
}

}  // namespace sonicboom::model
