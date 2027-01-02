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

// SonicBoom stable C ABI (Layer 3).
//
// The long-term binary-compatibility boundary consumed by language bindings
// (first Guile) and other C callers. It is a thin facade over the SonicBoom
// core: S-Expr v0.1 text → parse → compile → bind → execute → retrieve, with
// opaque handles and explicit status/error returns. This header is pure C (no
// C++ classes/templates/STL, no MLIR/LLVM/ATen/c10 types, no exceptions across
// the boundary). ABI stability is the contract here, unlike the C++ Layer 2
// headers which are source-level only.

#ifndef SONICBOOM_CAPI_H
#define SONICBOOM_CAPI_H

#include <stddef.h>
#include <stdint.h>

/* Version of this ABI surface, reported by boom_api_version(). It changes only
 * when an existing declaration changes meaning; additive symbols (new
 * functions, new structs) do not bump it. */
#define BOOM_API_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles. Contents are private to the implementation. */
typedef struct boom_document boom_document;      /* a parsed S-Expr v0.1 document  */
typedef struct boom_executable boom_executable;  /* a compiled, runnable graph     */
typedef struct boom_error boom_error;            /* a failure detail               */
typedef struct boom_tensor boom_tensor;          /* a float32 tensor (autograd)     */
typedef struct boom_tape boom_tape;              /* a differentiable-op tape        */
typedef struct boom_param boom_param;            /* a trainable param + AdamW state */
typedef struct boom_storage boom_storage;        /* a borrowed, read-only view     */
typedef struct boom_weights boom_weights;        /* a safetensors/GGUF weight store */

/* Status codes. 0 == success; every non-zero value is a failure. */
typedef enum boom_status {
  BOOM_OK = 0,
  BOOM_ERR_PARSE = 1,    /* the S-Expr text was malformed or unsupported        */
  BOOM_ERR_WEIGHT = 2,   /* a weight sidecar could not be read/resolved         */
  BOOM_ERR_COMPILE = 3,  /* lowering / pass pipeline / JIT compilation failed   */
  BOOM_ERR_BINDING = 4,  /* input/output buffer size or type mismatch           */
  BOOM_ERR_RUNTIME = 5,  /* the JITted function failed or was unavailable       */
  BOOM_ERR_INTERNAL = 6, /* invalid argument to the C API, or unexpected error  */
  BOOM_ERR_UNSUPPORTED = 7, /* a requested feature this build/backend lacks     */
  BOOM_ERR_CANCELLED = 8, /* the caller's progress callback asked to stop      */
} boom_status;

/* Error categories (the `message` carries the human-readable detail). */
typedef enum boom_error_kind {
  BOOM_ERRKIND_NONE = 0,
  BOOM_ERRKIND_PARSE_LEXICAL = 1,
  BOOM_ERRKIND_PARSE_SYNTAX = 2,
  BOOM_ERRKIND_PARSE_SEMANTIC = 3,
  BOOM_ERRKIND_PARSE_UNSUPPORTED = 4,
  BOOM_ERRKIND_WEIGHT = 5,
  BOOM_ERRKIND_COMPILE = 6,
  BOOM_ERRKIND_BINDING = 7,
  BOOM_ERRKIND_RUNTIME = 8,
  BOOM_ERRKIND_INTERNAL = 9,
  BOOM_ERRKIND_CANCELLED = 10,
} boom_error_kind;

/* The frozen v0 dtype set. */
typedef enum boom_dtype {
  BOOM_DTYPE_FLOAT32 = 0,
  BOOM_DTYPE_FLOAT16 = 1,
  BOOM_DTYPE_BFLOAT16 = 2,
  BOOM_DTYPE_FLOAT64 = 3,
  BOOM_DTYPE_INT8 = 4,
  BOOM_DTYPE_UINT8 = 5,
  BOOM_DTYPE_INT16 = 6,
  BOOM_DTYPE_INT32 = 7,
  BOOM_DTYPE_INT64 = 8,
  BOOM_DTYPE_BOOL = 9,
} boom_dtype;

/* Physical element layout of a tensor. Only BOOM_QUANT_NONE is produced today;
 * the values are reserved so a later quantized view keeps this enum stable. */
typedef enum boom_quant_format {
  BOOM_QUANT_NONE = 0,
  BOOM_QUANT_Q8_1 = 1,
  BOOM_QUANT_Q5_0 = 2,
  BOOM_QUANT_Q8_0 = 3,
  BOOM_QUANT_Q3_K = 4,
  BOOM_QUANT_Q4_K = 5,
  BOOM_QUANT_Q5_K = 6,
  BOOM_QUANT_Q6_K = 7,
} boom_quant_format;

typedef enum boom_tensor_flags {
  BOOM_TF_NONE = 0,
  BOOM_TF_READ_ONLY = 1u << 0,
  BOOM_TF_DEVICE = 1u << 1,
  BOOM_TF_QUANTIZED = 1u << 2,
  BOOM_TF_EXTERNAL = 1u << 3,
} boom_tensor_flags;

/* A plain-C tensor description, versioned by struct_size (set it to
 * sizeof(boom_tensor_desc) before the call). `dims` and `name` are borrowed from
 * the owner and are valid only while the owner is alive: the executable handle
 * for boom_executable_parameter_desc, the view for boom_storage_desc. A library
 * writes the fields it knows and then stores sizeof(boom_tensor_desc) back into
 * struct_size, so a caller compiled against a later, larger header can tell
 * which fields it may read. dtype is the logical dtype; num_bytes is the
 * physical byte count (equal to numel * element size for dense tensors). */
typedef struct boom_tensor_desc {
  size_t struct_size;
  boom_dtype dtype;
  int64_t rank;
  const int64_t *dims;
  uint64_t num_bytes;
  uint32_t flags;        /* boom_tensor_flags */
  boom_quant_format quant;
  uint32_t quant_block;  /* elements per block; 0 when dense */
  const char *name;      /* may be NULL */
} boom_tensor_desc;

/* --- Error inspection ------------------------------------------------------ */

/* Error handles are owned by the caller. On failure, a status-returning call
 * writes a fresh error handle to *err_out *only if* err_out is non-NULL; the
 * caller must release it with boom_error_free. Ownership discipline: if the same
 * error-slot variable is reused across calls without freeing the previous
 * handle in between, the implementation frees the previous handle before
 * writing a new one, so reuse never leaks. A slot that has never held an error
 * (or was NULLed after a free) is simply overwritten; the implementation never
 * dereferences or frees an uninitialized or caller-owned pointer. The caller
 * must still free the last handle written to a slot.
 *
 * Exception containment: no C++ exception escapes any exported boom_* function.
 * Every status-returning function is wrapped so that an expected failure (the
 * normal error kinds above) and any unexpected exception (including bad_alloc)
 * are both mapped to a status code plus, when err_out is non-NULL, an error
 * handle. Unexpected exceptions surface as BOOM_ERR_INTERNAL.
 *
 * Limitation: handling is not fully reliable if error-object construction
 * itself fails. When allocation of the error handle or its message fails under
 * memory pressure, the slot is left NULL and the failure is still reported by
 * the returned status code, but there is no diagnostic message to retrieve. */

/* NUL-terminated message; valid until boom_error_free(). Never NULL ("" if the
 * handle is NULL). */
const char *boom_error_message(const boom_error *err);
boom_error_kind boom_error_get_kind(const boom_error *err);
void boom_error_free(boom_error *err);

/* --- Build info ------------------------------------------------------------ */

/* A JSON object describing how this libsonicboom.so was built. Returns a static
 * string, valid for the lifetime of the process; never NULL and never an error.
 *
 * It exists so that a benchmark result or a bug report can name the exact
 * binary it came from: which commit, how it was configured, which CUDA
 * architectures the binary really contains (CMake's CMAKE_CUDA_ARCHITECTURES
 * may be the token `native`, which is resolved at build time), and which
 * LLVM/MLIR is linked in. The field set may grow — parse by name, not by
 * position.
 *
 * {"git_commit":"84bb114","git_tag":"v0.3-12-g84bb114",
 *  "build_type":"Release",
 *  "cuda":{"enabled":true,"archs":["86"],"toolkit":"12.0"},
 *  "llvm":{"version":"23.1.2","major":23,"origin":"external"},
 *  "platform":"x86_64"}
 *
 * `git_commit` is "<rev>[-dirty]" at configure time, or "unknown" outside a git
 * checkout. `git_tag` is `git describe --tags --always --dirty` at configure
 * time: the release name of that revision. `cuda` is {"enabled":false,"archs":[],"toolkit":""} in a CPU-only
 * build. `llvm.origin` is "bundled" for the install tools/mlir/build-mlir.sh
 * produces inside the source tree and "external" for any other LLVM/MLIR.
 * (MLIR is a required dependency, so `llvm` is always a real version/origin;
 * boom_build_info still reports none/"none" only in a build with no MLIR, which
 * configure now rejects.)
 * `platform` is the target CPU the library was compiled for, not the builder's. */
const char *boom_build_info(void);

/* A digest of the tuning tables this process reads: the 16 lowercase hex digits
 * of an FNV-1a 64 over every table file (the tuner's per-op `<op>.json` files,
 * the reduction-acceptance verdicts and the JIT candidate cache) in a fixed
 * order. Returns a static string, valid for the lifetime of the process
 * ("unavailable" only if the digest could not be allocated).
 *
 * It exists so that a reproducibility fingerprint can name the tuning scope
 * without knowing the cache layout. The digest covers tables, not bookkeeping:
 * appending to the runtime logs (`decisions.jsonl`, `fattn-reports.jsonl`) or
 * writing compiled-kernel artifacts does not change it. A table written after
 * the first call is not reflected — take the digest before the reply it will
 * describe, as the serving layer does at its first reply. A process with no
 * tables still has a digest (of their absence). */
const char *boom_tune_digest(void);

/* --- Parse ----------------------------------------------------------------- */

/* Parse an S-Expr v0.1 document. `text` need not be NUL-terminated; `len` is
 * its byte length. On success *doc_out receives a new handle (release with
 * boom_document_free). On failure *doc_out is set to NULL and, if `err_out` is
 * non-NULL, *err_out receives a new error handle (release with boom_error_free). */
boom_status boom_parse(const char *text, size_t len, boom_document **doc_out,
                   boom_error **err_out);

/* --- Compile --------------------------------------------------------------- */

/* Compile a parsed document for CPU execution. `base_dir` resolves relative
 * weight-sidecar paths (pass "" to resolve against the process working
 * directory). On success *exe_out receives a new handle (release with
 * boom_executable_free). */
boom_status boom_compile(const boom_document *doc, const char *base_dir,
                     boom_executable **exe_out, boom_error **err_out);

/* Compile a parsed document as a device training graph. The document is the
 * forward+backward+step graph a traced training function produced: it is
 * lowered Blade -> Boom IR, run through the Boom IR Training pass phase, and
 * executed node by node on the GPU (CUDA). The graph is bound by name — the
 * tracer names every tensor argument — through boom_input_name_at /
 * boom_output_name_at, and a step runs through boom_run_multi. Parameters must be
 * inline (`data :values`); external weight sidecars are not supported. On a
 * build without CUDA this fails with BOOM_ERR_COMPILE and a message saying so;
 * the graph is still lowered and verified first, so a bad graph is reported as
 * such on either build. Release with boom_executable_free. */
boom_status boom_compile_device(const boom_document *doc, boom_executable **exe_out,
                            boom_error **err_out);

/* Compile a parsed document as a device graph in either mode. `inference` = 0
 * is exactly boom_compile_device (training); `inference` = 1 compiles a
 * forward-only graph (the TTS forward mode): it runs the Boom IR Forward pass
 * phase (dead-node elimination and buffer reuse), takes CUDA-graph capture on
 * by default, and holds its weights externally. An inference graph declares
 * each weight as a `(data :bound "<name>")` constant parameter; compile records
 * the name, dtype and shape and uploads nothing. Every weight is bound from a
 * weight store with boom_executable_bind_weights before the first run, and a
 * run with one unbound fails with BOOM_ERR_BINDING naming it. */
boom_status boom_compile_device_ex(const boom_document *doc, int inference,
                              boom_executable **exe_out, boom_error **err_out);

/* Compile a training graph under an explicit arithmetic profile. `precision`
 * 0 is the strict reference (identical to boom_compile_device); 1 is the
 * opt-in fast profile: eligible GEMMs run on the TF32 tensor-core kernel (with
 * a single-use transpose operand folded into the trans flag) and the matmul
 * VJP takes the tiled kernels. The profile is for throughput, not for a
 * golden; it has no effect on an inference graph. Any other value fails with
 * BOOM_ERR_INTERNAL. */
boom_status boom_compile_device_prec(const boom_document *doc, int inference,
                                     int precision, boom_executable **exe_out,
                                     boom_error **err_out);

/* A device allocation shared by the training graphs of one model. Graphs run
 * one at a time, so each addresses its activation and workspace slots from
 * offset 0 and the resident cost is the largest graph's need, not the sum.
 * A graph's inputs and outputs keep their own buffers (parameters, gradients,
 * moments, logits survive from run to run). The arena grows when a later
 * graph needs more; its base address moves only then, and every executable
 * refreshes its slot addresses at the start of its next run. Compile and run
 * the graphs sequentially (the training driver does). Release with
 * boom_activation_arena_free; executables keep it alive while they use it. */
typedef struct boom_activation_arena boom_activation_arena;

boom_status boom_activation_arena_create(boom_activation_arena **arena_out,
                                         boom_error **err_out);
void boom_activation_arena_free(boom_activation_arena *arena);
/* CAPACITY_OUT is the allocated size, PEAK_NEED_OUT the largest graph plan
 * asked for (0 when no graph has been compiled into the arena yet). */
boom_status boom_activation_arena_info(const boom_activation_arena *arena,
                                       uint64_t *capacity_out,
                                       uint64_t *peak_need_out,
                                       boom_error **err_out);

/* boom_compile_device_prec into ARENA. A null arena fails with
 * BOOM_ERR_BINDING. An inference graph ignores the arena. */
boom_status boom_compile_device_arena(const boom_document *doc, int inference,
                                      int precision,
                                      boom_activation_arena *arena,
                                      boom_executable **exe_out,
                                      boom_error **err_out);

/* The device's free and total memory in bytes, for a driver sizing a
 * training plan (SONICBOOM_TRAIN_MEM_MB). Fails with BOOM_ERR_UNSUPPORTED on
 * a build without CUDA. */
boom_status boom_device_memory_info(uint64_t *free_out, uint64_t *total_out,
                                    boom_error **err_out);

/* How many trailing blocks a training run may keep their forward activations
 * for the backward. The budget is `override_bytes` when `override_known`
 * (SONICBOOM_TRAIN_MEM_MB), else 95% of `free_bytes` when `free_known`,
 * else no budget at all: *ALL_OUT = 1 and every block is recomputed. The
 * arithmetic is the planner's (planner::plan_train_memory), so the kept-block
 * decision is identical to the one the driver logs. `n_layers` bounds
 * *KEEP_OUT; *BUDGET_OUT (optional, may be NULL) is the budget in bytes as a
 * double, the figure the decision line prints. */
boom_status boom_train_kept_blocks(int free_known, uint64_t free_bytes,
                                   int override_known, uint64_t override_bytes,
                                   uint64_t weights_bytes,
                                   uint64_t persistent_bytes,
                                   uint64_t boundaries_bytes,
                                   uint64_t per_block_bytes, uint32_t n_layers,
                                   uint32_t *keep_out, int *all_out,
                                   double *budget_out, boom_error **err_out);

/* Pin input INDEX of a training executable: its bytes are uploaded by the
 * first successful run and the device copy is then held for the executable's
 * lifetime. The caller promises the value never changes (the LoRA base
 * weights). Later runs may pass a null data pointer for that input (the size
 * check still applies). Pinning must happen before the first run. A resident
 * input (one the graph updates in place) cannot be pinned. Out-of-range or
 * late pins fail with BOOM_ERR_INTERNAL. */
boom_status boom_executable_pin_input(boom_executable *exe, size_t index,
                                      boom_error **err_out);

/* Bind training input INDEX to the device buffer of weight NAME in WEIGHTS:
 * the store uploads it once, the graph reads it in place, and the per-graph
 * copy it planned at compile is released. A weight the graph reads only where
 * a bfloat16 buffer can be widened in the kernel (a matmul/gemm B operand or a
 * gathered table) stays bf16 when the store holds it bf16: the widened value
 * is exactly the float32 form, so the arithmetic is unchanged at half the
 * weight memory. Every other weight is converted to the float32 the graph
 * declares. This is the frozen-base contract of a training run:
 * every graph of a model — the micro-step, the validation forward, an export
 * check — binds the same store entry, so the model holds one resident copy of
 * each base weight instead of one per graph. The executable keeps the store
 * alive, and binding must happen before the first run. An out-of-range index,
 * a resident or already-run input, a missing weight, a stored type the graph
 * cannot read, or a shape mismatch is BOOM_ERR_BINDING (both shapes are
 * named). A GPU-less executable fails with BOOM_ERR_UNSUPPORTED. */
boom_status boom_executable_bind_input_weight(boom_executable *exe, size_t index,
                                              boom_weights *weights,
                                              const char *name,
                                              boom_error **err_out);

/* --- Training state store -------------------------------------------------- */

/* A training state store: named float32 device buffers shared by every graph
 * of one training run. A traced step would otherwise upload its parameter
 * leaves, gradient accumulators and optimizer moments every call and
 * download them again; bound to a state store, those values stay on the
 * device between the micro-step, the validation forward and the optimizer
 * update, and the host reads them back only for a checkpoint or an export.
 * The store owns its buffers; executables bound to it keep it alive.
 * Graphs of one store run one at a time (a training driver is sequential).
 * Release with boom_state_store_free. */

typedef struct boom_state_store boom_state_store;

boom_status boom_state_store_create(boom_state_store **store_out,
                                    boom_error **err_out);
void boom_state_store_free(boom_state_store *store);

/* Add NAME as a float32 buffer of SHAPE (RANK entries): allocated and zeroed
 * on the device. A duplicate name, a non-positive extent, or a build without
 * CUDA fails with BOOM_ERR_BINDING. */
boom_status boom_state_store_add(boom_state_store *store, const char *name,
                                 const int64_t *shape, size_t rank,
                                 boom_error **err_out);

/* Write NAME's initial values from the host and wait for the upload to
 * complete, so a later graph run observes them. BYTES must be the entry's
 * exact size (4 bytes per element). */
boom_status boom_state_store_write(boom_state_store *store, const char *name,
                                   const void *data, size_t bytes,
                                   boom_error **err_out);

/* Read NAME's current values back into the host (a checkpoint, an export, a
 * resumed run). BYTES is the caller's capacity; the entry's size is written
 * to BYTES_OUT when it fits. The last graph run has already synchronized. */
boom_status boom_state_store_read(boom_state_store *store, const char *name,
                                  void *data, size_t bytes, size_t *bytes_out,
                                  boom_error **err_out);

/* The store's resident size in bytes (its entries only). */
boom_status boom_state_store_device_bytes(const boom_state_store *store,
                                          uint64_t *bytes_out,
                                          boom_error **err_out);

/* Lay every entry named PREFIX.<k> out in one contiguous device buffer, in
 * numeric k order, and point the entries into it. The optimizer then reads a
 * whole parameter class as one packed array and covers it with one kernel
 * pass instead of one launch per parameter. Pack before any executable binds
 * an entry: the entries move. An unknown PREFIX, a repeated pack of the same
 * group, or an allocation failure is BOOM_ERR_BINDING. */
boom_status boom_state_store_pack(boom_state_store *store, const char *prefix,
                                  boom_error **err_out);

/* One packed AdamW update over four groups of the same layout: PARAMS,
 * GRADS (the step's accumulated gradients), M1 and M2 (first and second
 * moments). INV is the reciprocal labelled-token count of the macro-batch, so
 * GRADS * INV is the mean gradient. The gradient norm, the clip decision and
 * the elementwise update run on the device in one pass; the accumulator is
 * zeroed in the same pass. When GRAD_NORM_OUT is non-null the call
 * synchronizes and writes the pre-clip gradient norm there. Pack all four
 * groups with boom_state_store_pack first; a missing or mismatched group is
 * BOOM_ERR_BINDING. */
boom_status boom_state_store_adamw_packed(boom_state_store *store,
                                          const char *params,
                                          const char *grads, const char *m1s,
                                          const char *m2s, int32_t step,
                                          float lr, float beta1, float beta2,
                                          float eps, float weight_decay,
                                          float inv, float max_norm,
                                          float *grad_norm_out,
                                          boom_error **err_out);

/* Bind training input INDEX to the device buffer of state NAME in STORE: the
 * graph reads and writes it in place and uploads nothing, and the per-graph
 * copy it allocated at compile is released. Every graph of the run (a
 * micro-step, the optimizer update, a validation forward) binds its
 * parameter, accumulator and moment operands to the same entries, so the
 * state lives in one place for the whole run. Unlike a weight binding, a
 * resident input (one the graph updates in place) may be bound: the graph
 * writes its next value into the store buffer. The executable keeps the
 * store alive, and binding must happen before the first run. An out-of-range
 * index, an already-run input, a missing entry, a non-float32 input or a
 * shape mismatch is BOOM_ERR_BINDING. A GPU-less executable fails with
 * BOOM_ERR_UNSUPPORTED. */
boom_status boom_executable_bind_input_state(boom_executable *exe, size_t index,
                                             boom_state_store *store,
                                             const char *name,
                                             boom_error **err_out);

/* Bind output INDEX to the device buffer of state NAME in STORE: after each
 * successful run the output's float32 bytes are copied into that buffer on the
 * device, so a graph can keep its updated states resident between steps
 * without a host round-trip. The executable keeps the store alive, and binding
 * happens before the first run. An out-of-range index, a missing entry, a
 * non-float32 output or a shape mismatch is BOOM_ERR_BINDING. A CPU executable
 * (boom_compile) fails with BOOM_ERR_UNSUPPORTED. */
boom_status boom_executable_bind_output_state(boom_executable *exe, size_t index,
                                              boom_state_store *store,
                                              const char *name,
                                              boom_error **err_out);

/* --- Weight store (inference) ---------------------------------------------- */

/* File format of a weight store. AUTO detects GGUF from its magic and reads
 * anything else as safetensors; an explicit format that the file is not is an
 * error. */
typedef enum boom_weight_format {
  BOOM_WEIGHT_FORMAT_AUTO = 0,
  BOOM_WEIGHT_FORMAT_SAFETENSORS = 1,
  BOOM_WEIGHT_FORMAT_GGUF = 2,
} boom_weight_format;

/* Open a weight store: a safetensors or GGUF file mapped once, whose named
 * tensors are uploaded to the device as float32 on first use and shared by
 * every executable bound to the store. `convert_to_f32` converts f16, bf16 and
 * f64 entries on the host at upload; f32 entries are used as stored, and a
 * quantized GGUF entry (which the f32 graph cannot read) is reported by name
 * and type when it is requested. On success *weights_out receives a new handle
 * (release with boom_weights_free). */
boom_status boom_weights_open(const char *path, boom_weight_format format,
                              int convert_to_f32, boom_weights **weights_out,
                              boom_error **err_out);

/* Release a store handle. An executable bound to the store keeps the store
 * itself — and therefore the device buffers it bound — alive regardless of the
 * order of the two frees. NULL is safe. */
void boom_weights_free(boom_weights *weights);

/* A borrowed host copy of one stored weight as float32: the file's own bytes
 * when it is f32, a conversion cached in the store otherwise (so it honors the
 * store's convert_to_f32). The pointer stays valid until the store is freed —
 * it is the same bytes a device bind uploads. This is how a CPU fallback feeds
 * one file's weights to the interpreter. An absent name or a stored type the
 * float32 form cannot represent is BOOM_ERR_WEIGHT. */
/* The device bytes the store holds (each named tensor's one resident copy,
 * converted to float32 where the file stores f16/bf16/f64). */
boom_status boom_weights_resident_bytes(const boom_weights *weights,
                                        uint64_t *bytes_out,
                                        boom_error **err_out);

boom_status boom_weights_data_f32(boom_weights *weights, const char *name,
                                  const void **data_out, uint64_t *bytes_out,
                                  boom_error **err_out);

/* The stored dtype name, shape and byte count of one entry, before any
 * conversion: DTYPE_NAME_OUT receives the file's own name ("F32", "F16",
 * "BF16", "F64", or a GGUF type such as "Q4_K") and DIMS_OUT a borrowed
 * dimension array. Valid until the store is freed. This is what a caller
 * checks a graph's declared weight against before binding it, so a shape or
 * type mismatch is reported with the store's own words (the device bind names
 * both shapes) rather than as a byte-count difference. An absent name is
 * BOOM_ERR_WEIGHT. Any output pointer may be NULL if that field is not
 * needed. */
boom_status boom_weights_tensor_info(const boom_weights *weights, const char *name,
                                     const char **dtype_name_out, int64_t *rank_out,
                                     const int64_t **dims_out,
                                     uint64_t *num_bytes_out, boom_error **err_out);

/* Bind every external weight of an inference executable from `weights`, by
 * name, uploading each on first use. The executable keeps the store alive
 * (see above), and binding again rebinds. A weight the store lacks, whose
 * shape differs (both shapes are named), or whose stored type cannot be
 * supplied is BOOM_ERR_BINDING. A training graph has no external weights and
 * binds vacuously. */
boom_status boom_executable_bind_weights(boom_executable *exe,
                                         boom_weights *weights,
                                         boom_error **err_out);

/* Turn CUDA-graph capture of the node launches on (1) or off (0). Inference
 * graphs default it on; training graphs default from SONICBOOM_TRAIN_GRAPH.
 * Turning capture off releases a captured graph; turning it on lets the next
 * run capture. The captured launch sequence is invalidated by rebinding a
 * weight. A CPU executable has no node launches and fails with
 * BOOM_ERR_UNSUPPORTED. */
boom_status boom_executable_set_capture(boom_executable *exe, int on,
                                        boom_error **err_out);

/* Device memory an executable holds, in bytes, by what it is for. */
typedef struct boom_memory_stats {
  uint64_t activation_bytes; /* activation slots (the buffer-reuse assignment) */
  uint64_t weight_bytes;     /* bound external weights (owned by the store)   */
  uint64_t scratch_bytes;    /* compile-time scratch                          */
  uint64_t total_bytes;      /* their sum                                     */
} boom_memory_stats;

/* Fill `*stats_out` for a device executable (training or inference). A CPU
 * executable (boom_compile) reports zero for every field. */
boom_status boom_executable_memory_stats(const boom_executable *exe,
                                         boom_memory_stats *stats_out,
                                         boom_error **err_out);

/* --- I/O introspection (bind) ---------------------------------------------- */

/* Query the single input/output tensor. `dims_out`, if non-NULL, is set to a
 * borrowed pointer to the dimension array (valid until the executable is
 * freed). Any output pointer may be NULL if that field is not needed.
 * v0 execution scope is exactly one input and one output tensor. */
boom_status boom_input_info(const boom_executable *exe, boom_dtype *dtype_out,
                        int64_t *rank_out, const int64_t **dims_out,
                        uint64_t *num_bytes_out);
boom_status boom_output_info(const boom_executable *exe, boom_dtype *dtype_out,
                         int64_t *rank_out, const int64_t **dims_out,
                         uint64_t *num_bytes_out);

/* Graph arity and per-index introspection. A graph may have several inputs and
 * several outputs (a training graph typically returns one gradient per
 * parameter). boom_input_info/boom_output_info describe index 0; the *_info_at
 * forms describe any index in [0, count). An index out of range is
 * BOOM_ERR_INTERNAL (invalid argument). */
boom_status boom_input_count(const boom_executable *exe, size_t *count_out);
boom_status boom_output_count(const boom_executable *exe, size_t *count_out);
boom_status boom_input_info_at(const boom_executable *exe, size_t index,
                           boom_dtype *dtype_out, int64_t *rank_out,
                           const int64_t **dims_out, uint64_t *num_bytes_out);
boom_status boom_output_info_at(const boom_executable *exe, size_t index,
                            boom_dtype *dtype_out, int64_t *rank_out,
                            const int64_t **dims_out,
                            uint64_t *num_bytes_out);

/* Tensor names in binding order. `*name_out` is a borrowed NUL-terminated
 * string valid until the executable is freed, or NULL when the compiled form
 * does not retain names (the CPU interpreter compiled by boom_compile). A
 * device training graph always names its tensors: the tracer's names. */
boom_status boom_input_name_at(const boom_executable *exe, size_t index,
                           const char **name_out);
boom_status boom_output_name_at(const boom_executable *exe, size_t index,
                            const char **name_out);

/* --- Execute / retrieve ---------------------------------------------------- */

/* Bind the input tensor buffer. `data` is copied, so the caller may free it
 * immediately after this returns. `len` must equal the input's num_bytes. */
boom_status boom_bind_input(boom_executable *exe, const void *data, size_t len,
                        boom_error **err_out);

/* Run the bound graph. The output is retained internally until the next
 * boom_execute or until the executable is freed. */
boom_status boom_execute(boom_executable *exe, boom_error **err_out);

/* Copy the retained output into `out` (capacity `cap` bytes). On success
 * `*written_out` is the output byte count (== the output num_bytes). */
boom_status boom_retrieve_output(boom_executable *exe, void *out, size_t cap,
                             size_t *written_out, boom_error **err_out);

/* Run the graph over N inputs and M outputs in one call — the general form
 * behind boom_bind_input/boom_execute/boom_retrieve_output (the 1-in/1-out wrapper).
 * `num_inputs` must equal boom_input_count and `num_outputs` must equal
 * boom_output_count. Every input is copied, so the caller may free it as soon as
 * this returns; `input_lens[i]` must equal that input's num_bytes.
 * `output_data[i]` must have capacity at least the i-th output's num_bytes and
 * `output_caps[i]` carries that capacity; capacities are checked before the
 * graph runs. On success each result is copied into `output_data[i]` and, when
 * `output_lens` is non-NULL, `output_lens[i]` receives the byte count written.
 * On failure no result buffer is modified. */
boom_status boom_run_multi(boom_executable *exe, const void *const *input_data,
                       const size_t *input_lens, size_t num_inputs,
                       void *const *output_data, const size_t *output_caps,
                       size_t num_outputs, size_t *output_lens,
                       boom_error **err_out);

/* Resident training step. A device training graph keeps the parameters and
 * optimizer state the optimizer updates in their device buffers across steps
 * (see boom_input_is_resident). The first successful run — boom_run_multi or
 * boom_run_resident — uploads them; afterwards `input_data[i]` for a resident
 * input may be NULL, meaning "keep the device copy". A non-NULL pointer is
 * uploaded like any other input and overwrites that device copy, so a caller
 * that restores or rebuilds its state can hand it to the same executable.
 * Every other input is uploaded on every call, and `input_lens[i]` is still
 * validated for all of them.
 *
 * Only the outputs named by `output_indices[0..num_outputs)` are copied back,
 * in that order: a step that keeps its state on the device downloads the loss,
 * not the parameters. `num_outputs` is therefore independent of
 * boom_output_count. On failure no result buffer is modified. */
boom_status boom_run_resident(boom_executable *exe, const void *const *input_data,
                          const size_t *input_lens, size_t num_inputs,
                          const size_t *output_indices, size_t num_outputs,
                          void *const *output_data, const size_t *output_caps,
                          size_t *output_lens, boom_error **err_out);

/* 1 when input `index` is resident in the sense above (the graph writes its
 * next value back into the same device buffer), 0 otherwise. Fails with
 * BOOM_ERR_BINDING for a non-device executable or an index out of range. */
boom_status boom_input_is_resident(const boom_executable *exe, size_t index,
                               int *resident_out, boom_error **err_out);

/* --- Parameters and read-only storage views -------------------------------- */
/* A compiled CPU graph materializes every parameter (a graph constant: inline
 * `:values` data or an `:external` sidecar) into its own buffers at compile
 * time. A run never writes those buffers, so they may be borrowed read-only.
 * A view is an opaque boom_storage handle that pins the executable
 * implementation independently of the public boom_executable handle:
 *
 *   - the view stays valid after boom_executable_free (and after a cache
 *     eviction that frees the handle);
 *   - several views may pin the same executable independently;
 *   - boom_storage_release drops this view's reference; the memory is freed when
 *     the last handle (executable or view) is gone. Releasing NULL is safe;
 *     release each non-NULL view exactly once.
 *
 * Device training graphs (boom_compile_device) have no host parameter block:
 * their parameter queries fail with BOOM_ERR_UNSUPPORTED, and no raw device
 * pointer ever crosses this ABI. */

/* The ABI version implemented by this library (BOOM_API_VERSION of the header it
 * was built from). */
uint32_t boom_api_version(void);

/* Number of parameters (graph constants) in `exe`, in graph tensor order. The
 * same parameter name used by several constants appears once per constant. */
boom_status boom_executable_parameter_count(const boom_executable *exe,
                                        size_t *count_out,
                                        boom_error **err_out);

/* Parameter `index` in [0, count): its name (a borrowed NUL-terminated string)
 * or its descriptor. Both are borrowed from the executable and valid until
 * boom_executable_free. An index out of range is BOOM_ERR_INTERNAL. */
boom_status boom_executable_parameter_name_at(const boom_executable *exe,
                                          size_t index,
                                          const char **name_out,
                                          boom_error **err_out);
boom_status boom_executable_parameter_desc(const boom_executable *exe, size_t index,
                                       boom_tensor_desc *desc_out,
                                       boom_error **err_out);

/* Acquire a read-only host view of parameter `index`. On success *view_out
 * receives a new handle (release with boom_storage_release). The view keeps the
 * executable implementation alive: the memory stays valid after
 * boom_executable_free. View flags include BOOM_TF_READ_ONLY, and the byte count
 * is the parameter's num_bytes. */
boom_status boom_executable_parameter_view(const boom_executable *exe, size_t index,
                                       boom_storage **view_out,
                                       boom_error **err_out);

/* Host address and byte count of a view. `data_out` and `bytes_out` may each be
 * NULL. The address is borrowed: the view pins it, so it stays valid until the
 * view is released, and must not be written. */
boom_status boom_storage_data(const boom_storage *view, const void **data_out,
                          uint64_t *bytes_out, boom_error **err_out);

/* Descriptor of a view's tensor, as boom_executable_parameter_desc. dims/name
 * stay valid while the view is alive. */
boom_status boom_storage_desc(const boom_storage *view, boom_tensor_desc *desc_out,
                          boom_error **err_out);

/* Drop a view's ownership reference. NULL is safe. */
void boom_storage_release(boom_storage *view);

/* --- Bound parameters ------------------------------------------------------ */

/* A graph parameter may be declared `(data :bound "<name>")` instead of
 * carrying inline `:values` bytes or an `:external` sidecar. Compile allocates
 * the constant's slot and records its byte count, but loads nothing: the caller
 * must fill every bound parameter with boom_bind_parameter before the first run.
 * Until then boom_execute, boom_run_multi and boom_run_resident fail with
 * BOOM_ERR_BINDING. Binding copies `len` bytes (the caller may free `data` on
 * return, and later writes through it are not observed); `len` must equal the
 * parameter's num_bytes. A parameter may be rebound before the first
 * successful run, replacing the copied bytes; afterwards binding fails with
 * BOOM_ERR_BINDING. An unknown name or wrong size is BOOM_ERR_BINDING; a NULL
 * argument is BOOM_ERR_INTERNAL. Device training graphs (boom_compile_device)
 * have no bound parameters and fail with BOOM_ERR_UNSUPPORTED. */
boom_status boom_bind_parameter(boom_executable *exe, const char *name,
                            const void *data, size_t len, boom_error **err_out);

/* 1 when every `(data :bound ...)` parameter of `exe` has been filled, 0
 * otherwise. A graph without bound parameters (and a device training graph,
 * which has no host parameter block) is complete. */
boom_status boom_bindings_complete(const boom_executable *exe, int *complete_out,
                               boom_error **err_out);

/* --- Release --------------------------------------------------------------- */

void boom_document_free(boom_document *doc);
void boom_executable_free(boom_executable *exe);

/* --- Training (minimal autograd) ------------------------------------------- */
/* A float32-only reverse-mode autograd surface for a small MLP: linear/relu/
 * mse forward ops recorded on a tape, backward (VJP replay), and an in-place
 * SGD step. Guile (or another binding) drives the training loop; all numeric
 * work happens in native C++ behind these handles. No tensor is exposed as a
 * raw pointer; data crosses the boundary only as little-endian byte buffers. */

/* Create a float32 tensor of the given shape (dims[0..rank)) from little-endian
 * bytes. `len` must equal numel * 4. The handle owns the native tensor. */
boom_status boom_tensor_from_f32(const int64_t *dims, int64_t rank, const void *data,
                             size_t len, boom_tensor **out, boom_error **err_out);

/* Copy a tensor's little-endian float32 bytes into `out` (capacity `cap`). On
 * success *written_out is the byte count (== numel * 4). */
boom_status boom_tensor_bytes(const boom_tensor *t, void *out, size_t cap,
                          size_t *written_out, boom_error **err_out);

void boom_tensor_free(boom_tensor *t);

/* --- Training: parameter + fused AdamW -------------------------------------- */
/* A trainable float32 parameter owns its values, its gradient, and AdamW's two
 * moment buffers. When a CUDA device is present the four buffers stay in device
 * memory across steps and the update is one fused kernel launch; otherwise they
 * are host buffers and the host reference runs. The handle hides which.
 *
 * `dims[0..rank)` (row-major) only determine the element count; `len` must
 * equal numel * 4 and supplies the initial values. The gradient and both moment
 * buffers start at zero. */

boom_status boom_param_create(const int64_t *dims, int64_t rank, const void *init,
                          size_t len, boom_param **out, boom_error **err_out);

/* Element count, and whether the buffers are device-resident (1) or host
 * (0). Both are always available once the handle exists. */
boom_status boom_param_numel(const boom_param *p, size_t *numel_out);
int boom_param_on_device(const boom_param *p);

/* Updates applied so far (0 before the first successful boom_param_step). */
uint64_t boom_param_step_count(const boom_param *p);

/* Zero the gradient, replace it with `grad` (len == numel * 4), and apply one
 * AdamW update. `boom_param_read` copies the current parameter values out. */
boom_status boom_param_zero_grad(boom_param *p, boom_error **err_out);
boom_status boom_param_set_grad(boom_param *p, const void *grad, size_t len,
                            boom_error **err_out);
boom_status boom_param_step(boom_param *p, float lr, float beta1, float beta2,
                        float eps, float weight_decay, boom_error **err_out);

/* The lr-input form: the learning rate is read from a one-element float32
 * tensor (an boom_tensor handle, which is how a traced schedule carries the
 * rate). The parameter's own buffers stay device-resident; only the single
 * rate is read on the host. The handle's numel must be 1 and its dtype
 * float32. */
boom_status boom_param_step_lr(boom_param *p, const boom_tensor *lr, float beta1,
                           float beta2, float eps, float weight_decay,
                           boom_error **err_out);
boom_status boom_param_read(const boom_param *p, void *out, size_t cap,
                        size_t *written_out, boom_error **err_out);

void boom_param_free(boom_param *p);

/* Create an empty tape (no recorded ops, no gradients). */
boom_status boom_tape_new(boom_tape **out, boom_error **err_out);

void boom_tape_free(boom_tape *tape);

/* Clear the tape's recorded ops and accumulated gradients. */
void boom_tape_zero_grad(boom_tape *tape);

/* Forward ops: each returns a new tensor handle and records a node on `tape`.
 * linear: y = x @ Wᵀ + b (x [N,in], W [out,in], b [out] → [N,out]). */
boom_status boom_linear(const boom_tensor *x, const boom_tensor *w, const boom_tensor *b,
                    boom_tape *tape, boom_tensor **out, boom_error **err_out);

/* relu: y = max(x, 0), elementwise. */
boom_status boom_relu(const boom_tensor *x, boom_tape *tape, boom_tensor **out,
                  boom_error **err_out);

/* mse_loss: scalar = mean((pred - target)²); returns a 0-dim tensor. */
boom_status boom_mse_loss(const boom_tensor *pred, const boom_tensor *target,
                      boom_tape *tape, boom_tensor **out, boom_error **err_out);

/* Reverse-mode backprop from `loss` (seeds dL/dL = 1), accumulating gradients
 * into `tape`. */
boom_status boom_backward(const boom_tensor *loss, boom_tape *tape, boom_error **err_out);

/* In-place SGD update param <- param - lr * grad, using `param`'s accumulated
 * gradient in `tape`. The parameter keeps its identity across calls. */
boom_status boom_sgd_step(boom_tape *tape, boom_tensor *param, double lr,
                      boom_error **err_out);

/* Read `param`'s accumulated gradient as a new tensor handle. Returns
 * BOOM_ERR_RUNTIME if no gradient has been accumulated for `param`. */
boom_status boom_grad(const boom_tape *tape, const boom_tensor *param, boom_tensor **out,
                  boom_error **err_out);

/* Clip a set of gradient tensors by their global L2 norm, in place. GRADS is
 * COUNT float32 CPU tensors (the gradients read back with boom_grad, or any
 * other gradient buffers); the norm is accumulated in double over every
 * element of every tensor. When it exceeds MAX_NORM each tensor is scaled by
 * MAX_NORM / (norm + 1e-6); otherwise the tensors are left byte-for-byte
 * unchanged. *NORM_OUT, when non-NULL, receives the pre-clip global norm. */
boom_status boom_clip_grad_norm(boom_tensor *const *grads, int count, float max_norm,
                            float *norm_out, boom_error **err_out);

/* --- Export ----------------------------------------------------------------- */

/* Persist a trained model as a self-contained artifact directory (`dir`):
 *
 *   <dir>/model.sx    — the S-Expr v0.1 graph text; parameters whose name is in
 *                       `names` are rewritten to :external references into
 *                       weights.bin
 *   <dir>/weights.bin — concatenated little-endian float32 bytes of those
 *                       parameters, in graph parameter-declaration order
 *
 * `sx_text`/`sx_len` is the graph (the same text the nn composition emits).
 * `names[i]` names the parameter; `params[i]` is its trained float32 tensor,
 * whose byte count must equal the declared shape (BOOM_ERR_INTERNAL otherwise).
 * Parameters not listed keep their existing inline/external data. `dir` is
 * created if needed. The artifact is loadable later with boom_compile using
 * `dir` as base_dir, with no Guile or Python at load time. */
boom_status boom_export_model(const char *sx_text, size_t sx_len,
                          const char *const *names, const boom_tensor *const *params,
                          size_t count, const char *dir, boom_error **err_out);

/* --- Checkpoints ------------------------------------------------------------- */

/* Named float32 tensors persisted in one self-describing binary file:
 *
 *   "SBCKPT1\n"                    8-byte magic
 *   u64                            entry count
 *   per entry:
 *     u32 name_len, name bytes     UTF-8, not NUL-terminated
 *     u8 dtype                     boom_dtype (float32 in this version)
 *     u32 rank
 *     i64 dims[rank]               row-major shape
 *     u64 byte_count               == numel * 4
 *     byte_count data bytes        little-endian float32, row-major
 *
 * All integers are little-endian. Entries are matched by name, so the order in
 * which a caller saves and loads them need not agree.
 *
 * boom_save_params writes `count` named tensors to `path` (overwriting it).
 * Names must be non-empty and unique; tensors must be float32. boom_load_params
 * copies the stored values into the caller's existing tensors, matched by
 * name: each target must be float32 with exactly the stored shape. The file is
 * fully parsed and validated before any target is written, so on any failure
 * every target is left untouched. The file may hold entries the caller does
 * not load (a checkpoint can carry more state than one call needs), and one
 * call may load a subset of its targets from several checkpoints.
 *
 * Errors: a missing, unreadable, truncated or malformed checkpoint is
 * BOOM_ERR_WEIGHT; a name/shape/dtype mismatch between file and caller is
 * BOOM_ERR_BINDING (also on save for duplicate names or a non-float32 tensor);
 * an invalid argument is BOOM_ERR_INTERNAL. */
boom_status boom_save_params(const char *path, const char *const *names,
                         const boom_tensor *const *params, size_t count,
                         boom_error **err_out);
boom_status boom_load_params(const char *path, const char *const *names,
                         boom_tensor *const *params, size_t count,
                         boom_error **err_out);

/* --- Numerics profile ------------------------------------------------------ */

/* The two numerics profiles (see core/include/sonicboom/numerics.h):
 *
 *   BOOM_NUMERICS_STRICT   -- the v0/v1 reference semantics. Every reduction is
 *                           identical to the historical binary; the KV cache
 *                           keeps f32; no TF32/DF32 substitutions.
 *   BOOM_NUMERICS_STANDARD -- the performance profile. Bit-identical to strict
 *                           unless a substitution is enabled for it; today
 *                           that is f16 KV storage (exact for the values the
 *                           cache holds) and the profile's other candidates.
 *
 * The profile is process-wide and latched: the first inference or explicit
 * set wins, because it is part of the plan, autotune and codegen cache keys.
 * Until it is set the process uses the SONICBOOM_NUMERICS environment variable
 * ("strict" or "standard"), then BOOM_NUMERICS_STANDARD.
 *
 * boom_get_numerics_profile returns the effective profile (the latched value, or
 * the environment/default value before the first latch). */
typedef enum boom_numerics_profile {
  BOOM_NUMERICS_STRICT = 0,
  BOOM_NUMERICS_STANDARD = 1,
} boom_numerics_profile;

/* Request a profile for this process. Returns BOOM_ERR_UNSUPPORTED (with a
 * message naming both profiles) if a different profile is already latched;
 * setting the already-effective profile is a no-op success. Call before the
 * first model load or inference for the setting to apply everywhere. */
boom_status boom_set_numerics_profile(boom_numerics_profile profile,
                                  boom_error **err_out);
boom_status boom_get_numerics_profile(boom_numerics_profile *profile_out,
                                  boom_error **err_out);

/* --- Inference (minimal LLM surface, boom_llm_*) ----------------------------- */
/* A thin facade over the Layer 2 model loader + planner spine, exposing the
 * smallest inference set the first binding (Guile) needs: model load/free,
 * session new/free, tokenize/detokenize, prefill, and decode with a per-token
 * callback. The scope is intentionally minimal (v1 wrap-up):
 *  - on the device path, after boom_llm_prefill decode continues from the
 *    session's persistent KV cache: each call emits up to max_tokens from where
 *    the previous one stopped, so a max_tokens=1 call is a per-token step. (The
 *    CPU fallback re-runs from the prompt on every call and does not carry
 *    generated tokens across calls.) A single-token prompt is a seed and
 *    decodes directly;
 *  - temperature 0 is greedy (the historical path); temperature > 0 samples
 *    deterministically from boom_llm_sampling's seed, and the sampled draw state
 *    persists across calls on the same session;
 *  - tokenize/detokenize use the model's GGUF built-in vocabulary (SPM-style
 *    BPE for Gemma 4, byte-level BPE for Qwen2), matching llama-tokenize;
 *  - the architectures SonicBoom models load (Gemma 4, Qwen2); anything else
 *    returns BOOM_ERR_UNSUPPORTED. Which one loaded is readable with
 *    boom_llm_model_arch, and the model's own stop tokens with boom_llm_model_eos —
 *    a caller that formats prompts per family takes both from the model rather
 *    than assuming.
 * These gaps are recorded in the post-v1 list. */

typedef struct boom_llm_model boom_llm_model;
typedef struct boom_llm_session boom_llm_session;
typedef int32_t boom_token;   /* a vocabulary index */

/* Sampling parameters for one decode call.
 *
 * temperature 0 is the greedy argmax path, bit-identical to the historical
 * decode. temperature > 0 enables seeded sampling: the application order is
 *   1. repetition / presence / frequency penalties over the last
 *      repeat_last_n tokens of the history (prompt + tokens generated so far);
 *   2. the grammar mask (constrained decoding);
 *   3. the top 256 adjusted logits (ties toward the lower id) are kept:
 *      sampling draws only from those 256 candidates;
 *   4. a 30-logit candidate window;
 *   5. top_k truncation (top_k 0 disables it);
 *   6. min_p truncation (min_p 0 disables it);
 *   7. nucleus truncation when 0 < top_p < 1 (top_p 1 disables it);
 *   8. a seeded Gumbel-max draw keyed by (seed, absolute token position).
 * The 256-candidate limit is exact whenever top_k <= 256 or the nucleus lies
 * inside the top 256; the remaining tail is never selected. The same seed,
 * position and history therefore always produce the same token, independently
 * of KV-cache capacity or prefix reuse.
 *
 * max_tokens caps the output length.
 *
 * Fields appended after max_tokens are read only when struct_size covers them;
 * a caller built against an older struct_size gets the neutral defaults below.
 *   min_p              neutral 0    (keep every candidate above the window)
 *   repeat_penalty     neutral 1    (no repetition penalty; 0 = off, < 0 is
 *                                    BOOM_ERR_BINDING)
 *   repeat_last_n      neutral 64   (penalty window, tokens; 0 disables every
 *                                    penalty; on the CUDA path a value above
 *                                    1024 is BOOM_ERR_BINDING, the device
 *                                    penalty window's cap)
 *   presence_penalty   neutral 0    (subtracted once per repeated token)
 *   frequency_penalty  neutral 0    (subtracted per occurrence)
 * Zero means "off" throughout: a zero-initialized boom_llm_sampling whose only
 * fields are struct_size = sizeof(boom_llm_sampling) and max_tokens is plain
 * greedy (temperature 0, no truncation, no penalties).
 * For a token t appearing c times in the window: if repeat_penalty != 1,
 * l[t] = l[t] / repeat_penalty when l[t] > 0 else l[t] * repeat_penalty; then
 * l[t] -= frequency_penalty * c + presence_penalty. */
typedef struct boom_llm_sampling {
  size_t struct_size;
  float temperature;
  float top_p;
  uint32_t top_k;
  uint64_t seed;
  uint32_t max_tokens;
  float min_p;
  float repeat_penalty;
  uint32_t repeat_last_n;
  float presence_penalty;
  float frequency_penalty;
} boom_llm_sampling;

/* Per-token callback: called synchronously on the calling thread, once per
 * produced token, in generation order. Return 0 to continue, non-zero to stop
 * the decode early. `user` is passed through untouched. */
typedef int (*boom_llm_token_cb)(void *user, boom_token token);

/* Load a GGUF model for inference. The model owns its backing buffer; a
 * session keeps the model alive after boom_llm_model_free. */
boom_status boom_llm_model_load(const char *gguf_path, boom_llm_model **model_out,
                            boom_error **err_out);

/* boom_llm_model_load_ex flags.
 *
 * BOOM_LLM_LOAD_CANONICAL selects canonical numerics for the process: every
 * tuner whose pick changes arithmetic takes its documented reference default
 * and neither reads nor writes a tune record, so the same model and prompt
 * produce the same tokens on an empty and on a populated tune directory.
 * Numerics-neutral picks (tile grids, timing tables) keep tuning. It is the
 * programmatic form of SONICBOOM_TUNE=canonical and is sticky for the
 * process, like the numerics profile.
 *
 * BOOM_LLM_LOAD_CONTINUE_REPLAY makes a session with recurrent state continue
 * under the replay rule (resume only at a state checkpoint) instead of the
 * default live rule (continue the whole recorded session from its live state).
 * It is the programmatic form of SONICBOOM_REPRO_CONTINUE=replay and is sticky
 * for the process.
 *
 * Any other bit is BOOM_ERR_BINDING. */
#define BOOM_LLM_LOAD_CANONICAL 1u
#define BOOM_LLM_LOAD_CONTINUE_REPLAY 2u
boom_status boom_llm_model_load_ex(const char *gguf_path, uint32_t flags,
                               boom_llm_model **model_out, boom_error **err_out);

/* Release a model handle. Idempotent: a NULL handle and a handle already
 * released are no-ops. A session holds its own reference to the model, so its
 * weights stay until the last session is freed. A call through a released
 * handle fails with BOOM_ERR_INTERNAL ("model is freed") instead of touching
 * freed memory.
 *
 * This is the path for a garbage-collected binding, which cannot order its
 * finalizers against sessions. A caller that owns the lifecycle (a server
 * switching models per task) wants boom_llm_model_unload below, whose
 * completion is observable. */
void boom_llm_model_free(boom_llm_model *model);

/* Unload a model handle, returning its memory to the OS/driver synchronously.
 *
 * On BOOM_OK, before the call returns: the handle is released, its GGUF buffer
 * and host pins are gone, and its device weights, session runtimes and pool
 * blocks are back with the driver (when this was the last loaded model, the
 * process-lifetime caches go too). This is boom_llm_model_free plus the
 * guarantee a per-task lifecycle needs.
 *
 * A live session keeps the model alive, so unloading a model that still has
 * one would report success while the memory stayed resident. That case is
 * refused with BOOM_ERR_RUNTIME and the handle stays valid: free the sessions
 * first. NULL and an already-unloaded handle both answer BOOM_OK, so an exit
 * path can call it unconditionally. After BOOM_OK the handle is dead; another
 * call through it fails with BOOM_ERR_INTERNAL ("model is freed"). */
boom_status boom_llm_model_unload(boom_llm_model *model, boom_error **err_out);

/* Return every device buffer the runtime is holding for reuse to the driver.
 *
 * A model's own memory goes back to the driver by itself when the model is
 * freed (boom_llm_model_free / boom_image_model_free, after its last session).
 * This call is for the leftovers: the free-list buffers a released session
 * left behind, which keep VRAM resident so that the next session on the same
 * model does not have to allocate again. Live buffers (a loaded model's
 * weights, a session's KV cache) are untouched, so a model can keep serving
 * across the call; it simply allocates on demand afterwards. A no-op without
 * a CUDA device. Cheap and safe to call repeatedly. */
void boom_device_trim(void);

/* The loaded model's architecture, exactly as its GGUF declares it in
 * `general.architecture` ("gemma4", "qwen2", ...). A caller that must format
 * prompts, pick turn markers or otherwise behave differently per family reads
 * this from the model instead of guessing from the file name. Two-call sizing
 * like the other string out-params; *len_out excludes the NUL. */
boom_status boom_llm_model_arch(const boom_llm_model *model, char *out, size_t cap,
                            size_t *len_out, boom_error **err_out);

/* The model's end-of-sequence token id(s) as its GGUF declares them
 * (`tokenizer.ggml.eos_token_id`, plus `tokenizer.ggml.eos_token_ids` when the
 * model lists several). *n_out receives the count; none declared gives 0.
 * Two-call sizing: pass out NULL or cap too small for the count. */
boom_status boom_llm_model_eos(const boom_llm_model *model, boom_token *out, size_t cap,
                           size_t *n_out, boom_error **err_out);

/* A JSON description of the loaded model, for introspection (a capability or
 * compatibility check, a status page, a benchmark record). The document is one
 * object:
 *
 *   arch              string  general.architecture ("gemma4", "qwen2", ...)
 *   params            number  weights: the summed element count of every
 *                             tensor, norms and tables included
 *   context_length    number  <arch>.context_length as the file declares it
 *                             (0 when the file declares none)
 *   vocab_size        number  entries in the loaded tokenizer vocabulary
 *   has_vision        bool    the file carries vision components (the
 *                             clip.has_vision_encoder flag, or a vision
 *                             tower's tensors)
 *   has_tool_template bool    tokenizer.chat_template mentions tools
 *   tensors           number  entries in the tensor directory
 *   quant             array   one object per tensor type, sorted by name:
 *                             {"type", "tensors", "weights", "bytes"} — how
 *                             the file's weight bytes are distributed over
 *                             quantizations (F32, Q4_K, IQ2_XXS, ...), so a
 *                             caller can tell what mixture a GGUF really is
 *
 * Two-call sizing: *len_out always receives the needed byte count including
 * the NUL; a NULL or short buffer answers BOOM_ERR_BINDING. */
boom_status boom_llm_model_info(const boom_llm_model *model, char *out, size_t cap,
                            size_t *len_out, boom_error **err_out);

/* The memory plan for this model serving `n_ctx` tokens, as the planner will
 * produce it at load and at request boundaries: one `[mem-plan]` line per
 * budget tier (non-expert weights + margin, KV for n_ctx, prefill chunk
 * workspace, expert pool / residency). `free_bytes_known` != 0 supplies a
 * hypothetical free-VRAM figure; 0 asks the device for the live figure.
 * `n_ctx` 0 means the file's context_length. Returns BOOM_ERR_UNSUPPORTED
 * when the live figure is asked for and no device memory is readable. Two-call sizing
 * like boom_llm_model_info: *len_out always receives the byte count including
 * the NUL; a NULL or short buffer answers BOOM_ERR_BINDING. */
boom_status boom_llm_model_memory_plan(const boom_llm_model *model,
                                   uint64_t n_ctx, int free_bytes_known,
                                   uint64_t free_bytes, char *out, size_t cap,
                                   size_t *len_out, boom_error **err_out);

/* The model's residual-stream width (top-level embedding length). The length
 * boom_llm_session_set_steering requires of its vector, and the row width of a
 * boom_llm_residual_capture result. */
boom_status boom_llm_model_embedding(const boom_llm_model *model,
                                 uint64_t *width_out, boom_error **err_out);

/* Tokenize/detokenize with the model's GGUF built-in vocabulary (SPM-style BPE
 * for Gemma 4). tokenize encodes `text` (UTF-8, `len` bytes) into token ids
 * with <bos> prepended (llama-tokenize add_special); detokenize renders `tokens`
 * back to UTF-8 (NUL-terminated), stripping control tokens and undoing ▁/byte
 * escapes. Both use two-call sizing: pass `out` NULL or `cap` too small to get
 * the needed count in *n_out / *len_out (and BOOM_ERR_BINDING). */
boom_status boom_llm_tokenize(const boom_llm_model *model, const char *text, size_t len,
                          boom_token *out, size_t cap, size_t *n_out, boom_error **err_out);

/* boom_llm_tokenize_ex flags. BOOM_TOKENIZE_ADD_SPECIAL (prepend <bos>) is what
 * boom_llm_tokenize does; a caller that tokenizes a prompt piece by piece turns
 * it on for the first piece only, so <bos> is added exactly once. */
#define BOOM_TOKENIZE_PARSE_SPECIAL 1
#define BOOM_TOKENIZE_ADD_SPECIAL 2

/* boom_llm_tokenize with flags. With BOOM_TOKENIZE_PARSE_SPECIAL, a CONTROL /
 * USER_DEFINED piece of the vocabulary (e.g. Gemma 4's "<|turn>", "<turn|>")
 * occurring verbatim in `text` becomes that one token instead of being encoded
 * as text. This turns text into control structure, so it must only be used on
 * text the caller itself generated (a chat template's turn markers): a user
 * message containing "<turn|>" would otherwise become a real turn boundary
 * (prompt injection). boom_llm_tokenize is this with BOOM_TOKENIZE_ADD_SPECIAL
 * alone, byte for byte. */
boom_status boom_llm_tokenize_ex(const boom_llm_model *model, const char *text, size_t len,
                             int flags, boom_token *out, size_t cap,
                             size_t *n_out, boom_error **err_out);
boom_status boom_llm_detokenize(const boom_llm_model *model, const boom_token *tokens,
                            size_t n, char *out, size_t cap, size_t *len_out,
                            boom_error **err_out);

/* The bytes one token contributes to boom_llm_detokenize's output, before its
 * cross-token passes: empty for a control/unknown/unused token, one decoded
 * byte for a byte token, the ▁-unescaped or byte-level-decoded text otherwise.
 * A caller that renders tokens incrementally concatenates the pieces and applies
 * the passes itself (see boom_llm_vocab_flags); for any token list the result
 * is byte for byte boom_llm_detokenize's. Two-call sizing; *len_out excludes
 * the NUL. */
boom_status boom_llm_token_piece(const boom_llm_model *model, boom_token token,
                             char *out, size_t cap, size_t *len_out,
                             boom_error **err_out);

/* boom_llm_vocab_flags bits: the two passes boom_llm_detokenize applies over
 * the pieces a token list assembles.
 *
 * BOOM_VOCAB_CLEAN_SPACES: apply clean_up_tokenization_spaces (strip a space
 * before ?!., the space around a lone apostrophe, and the space in front of
 * contractions like 's/'re/'ve).
 * BOOM_VOCAB_ADD_SPACE_PREFIX: the first piece emitted loses one leading
 * space (remove_space). Control/unknown/unused tokens do not use it up. */
#define BOOM_VOCAB_CLEAN_SPACES 1
#define BOOM_VOCAB_ADD_SPACE_PREFIX 2
boom_status boom_llm_vocab_flags(const boom_llm_model *model, int *flags_out,
                             boom_error **err_out);

/* Create a session (a prompt/token history + n_ctx). The session holds a
 * reference to the model, so the model handle may be freed first.
 *
 * Calls on the same session from several threads are serialized; a session is
 * not a unit of parallelism. Use one session per concurrent conversation. A
 * call through a handle that has already been freed fails with BOOM_ERR_INTERNAL
 * ("session is freed") instead of touching freed memory. */
boom_status boom_llm_session_new(boom_llm_model *model, uint64_t n_ctx,
                             boom_llm_session **session_out, boom_error **err_out);
void boom_llm_session_free(boom_llm_session *session);

/* Set the session's prompt to tokens[0..n). *n_reused_out receives the length
 * of leading tokens reused from the previous prompt's KV state. The last prompt
 * token is always processed — its activation is what produces the next-token
 * logits — so the count is at most n-1, even when the whole prompt is already
 * resident. (The CPU decode path re-prefills rather than reusing KV slots; KV
 * reuse is the CUDA prefix-cache path.) */
boom_status boom_llm_prefill(boom_llm_session *session, const boom_token *tokens, size_t n,
                         uint64_t *n_reused_out, boom_error **err_out);

/* Decode up to sampling->max_tokens tokens from the session's prompt, invoking
 * cb for each (abort on a non-zero return). *n_out receives the count produced.
 * Requires a non-empty prompt (boom_llm_prefill first).
 *
 * With a batched callback installed on the session (see
 * boom_llm_session_set_token_batch_callback), cb must be NULL and the tokens
 * are delivered through the batch callback instead. */
boom_status boom_llm_decode(boom_llm_session *session, const boom_llm_sampling *sampling,
                        boom_llm_token_cb cb, void *user, uint32_t *n_out,
                        boom_error **err_out);

/* Batched per-token callback: called synchronously on the decode thread with
 * the tokens one decode step produced, in generation order (n is at least 1;
 * with speculative decoding a step emits its accepted run). Return the number
 * of leading tokens consumed; a return below n stops the decode after that
 * prefix, and the token at the return and those after it are not part of the
 * reply. `user` is passed through untouched.
 *
 * The callback sees the step's tokens before the session commits them, so it
 * must not call back into the session. */
typedef size_t (*boom_llm_token_batch_cb)(void *user, const boom_token *tokens,
                                          size_t n);

/* Install CB (with `user`) as the session's batched token callback, or clear
 * it when CB is NULL. While one is installed, boom_llm_decode delivers every
 * token through it — one callback per decode step instead of one per token —
 * and requires its per-call cb argument to be NULL (otherwise
 * BOOM_ERR_BINDING). The registration belongs to the session and persists
 * until cleared; a sampled or constrained decode sees batches of one.
 * Appended; nothing about existing calls changes. */
boom_status boom_llm_session_set_token_batch_callback(
    boom_llm_session *session, boom_llm_token_batch_cb cb, void *user,
    boom_error **err_out);

/* --- Constrained decoding (session grammar) --------------------------------
 *
 * A session may carry a byte-level grammar that every sampled token must keep
 * acceptable. `gbnf` is a GBNF document (the llama.cpp dialect: rule ::=
 * alternation, "literals" with the usual escapes, [byte classes], . * + ? and
 * {m,n}, # comments; the first rule is the start rule). The grammar consumes
 * the same bytes boom_llm_detokenize would emit for a token, so it constrains the
 * text the model produces, not token ids. The model's EOS ids (see
 * boom_llm_model_eos) are the grammar's stop tokens: they are not text, may be
 * sampled only where the grammar can end, and end the constrained output
 * without being emitted.
 *
 * boom_llm_session_set_json_schema compiles a JSON Schema (one JSON document) to
 * GBNF first; the supported subset is documented in
 * core/include/sonicboom/vocab/grammar.h, and an unsupported keyword is
 * rejected by name rather than silently ignored.
 *
 * A grammar starts at every boom_llm_prefill (a new turn) and applies to the
 * first token sampled by that prefill and to every boom_llm_decode step. Once a
 * stop token finishes it, boom_llm_decode produces no further tokens.
 *
 * boom_llm_session_constraint_state reports whether a grammar is installed
 * (*active_out) and whether the text accepted so far is already a complete
 * value of it (*complete_out). */
/* boom_llm_json_schema_to_gbnf is the compiler alone, as text: it lets a caller
 * compose a schema into a larger grammar instead of installing the schema as
 * the whole reply. PREFIX and SUFFIX (may be NULL) are literal UTF-8 text the
 * value must appear between; the root matches exactly that text, so a complete
 * value can only be continued by a stop token.
 * Two-call sizing like boom_llm_model_arch: *len_out always receives the length
 * (without NUL), and a capacity that cannot hold the text plus its NUL returns
 * BOOM_ERR_BINDING with nothing written. */
boom_status boom_llm_json_schema_to_gbnf(const char *schema_json,
                                     const char *prefix, const char *suffix,
                                     char *out, size_t cap, size_t *len_out,
                                     boom_error **err_out);
boom_status boom_llm_session_set_grammar(boom_llm_session *session, const char *gbnf,
                                     boom_error **err_out);
boom_status boom_llm_session_set_json_schema(boom_llm_session *session,
                                         const char *schema_json,
                                         boom_error **err_out);
void boom_llm_session_clear_grammar(boom_llm_session *session);
boom_status boom_llm_session_constraint_state(const boom_llm_session *session,
                                          int *active_out, int *complete_out,
                                          boom_error **err_out);

/* The seed of the session's most recent boom_llm_decode: the value from that
 * call's boom_llm_sampling. A caller that shows a reply together with
 * "seed N" reads it here instead of carrying the request's seed alongside the
 * session. Note that the field is the request's seed, not its sampling mode:
 * greedy is temperature 0, so a greedy call returns whatever seed it passed
 * (commonly 0). The caller knows its own temperature and says "greedy" for it;
 * this value is only meaningful for its sampled calls. 0 also before the first
 * decode. Appended; nothing about existing calls changes. */
boom_status boom_llm_session_last_seed(const boom_llm_session *session,
                                   uint64_t *seed_out, boom_error **err_out);

/* --- Style steering --------------------------------------------------------
 *
 * A session may add a fixed [embedding_length] f32 vector to the residual
 * stream right after block `layer` (0-based, over the model's transformer
 * blocks), for the rest of its life. The vector is an engine-level feature:
 * this surface only injects it; how a caller derives it (e.g. the mean residual
 * difference between two text sets) is the caller's business, and
 * boom_llm_residual_capture below is the read side of that recipe.
 *
 * `n` must equal the model's embedding length, `layer` must name an existing
 * block. The vector is copied. Setting the same layer and vector the session
 * already holds is a no-op, so its prompt prefix stays valid. Any other
 * steering change invalidates the session's prompt prefix (its KV rows were
 * written without — or with another — vector), so the next boom_llm_prefill
 * re-prefills from position 0; the token history is cleared, and
 * boom_llm_decode before a new prefill fails as it does for a fresh session.
 *
 * Generation is deterministic for a given (prompt, seed, steering vector), and
 * identical whether or not speculative decoding is enabled: speculative verify
 * has no steered graph, so a session with a vector takes strict decode steps.
 * Clearing restores the plain graph.
 */
boom_status boom_llm_session_set_steering(boom_llm_session *session, int32_t layer,
                                      const float *vector, size_t n,
                                      boom_error **err_out);
void boom_llm_session_clear_steering(boom_llm_session *session);

/* --- Generational KV cache GC (gkvgc) --------------------------------------
 *
 * An opt-in, compacting mark-sweep for the session's KV cache (see
 * core/include/sonicboom/planner/kv_gc.h for the policy). Logical RoPE
 * positions stay monotonic; physical slots are densely packed and bounded by
 * `budget`. When the cache fills, a minor GC keeps the attention sinks, the
 * highest-scoring old slots by recent-query attention mass, and the young
 * generation, and compacts the survivors.
 *
 * The session default is strict mode: gkvgc disabled, no extra device memory,
 * no extra launches — byte-for-byte the same numbers as a build without the
 * feature. `boom_llm_session_set_kv_gc` opts one session in (or out) with its
 * own config; a session that never calls it follows the SONICBOOM_KV_GC*
 * environment exactly, so a process that sets neither stays strict.
 *
 * Fields follow the policy's defaults and clamps:
 *   enabled         0/1; 1 selects the compacting cache for this session.
 *   budget          max physical KV length before a GC cycle (>= n_sink +
 *                   n_young + 16; 0 keeps the policy default 1024).
 *   n_sink          attention-sink slots kept at the front (default 4).
 *   n_young         young-generation slots kept at the tail (default 256).
 *   obs_window      recent-query rows used to score old slots [1, 4096].
 *   keep_old_ratio  fraction of old-gen slots kept [0.1, 0.9].
 *
 * A change invalidates the session's prompt prefix (the KV rows were written
 * without — or under another — GC config), so the next boom_llm_prefill
 * re-prefills from position 0; boom_llm_decode before a new prefill fails as it
 * does for a fresh session. Setting the exact config the session already holds
 * is a no-op. Requires a device-backed build; the CPU path answers
 * BOOM_ERR_UNSUPPORTED. */
typedef struct boom_kv_gc_config {
  int enabled;              /* 0 (strict, default) or 1 */
  uint64_t budget;          /* 0 = policy default */
  uint64_t n_sink;          /* attention sinks */
  uint64_t n_young;         /* young generation */
  uint32_t obs_window;      /* scoring window [1, 4096] */
  float keep_old_ratio;     /* old-gen keep fraction [0.1, 0.9] */
} boom_kv_gc_config;

/* Live gkvgc counters for the session's cache, as of the last prefill/decode
 * step (the backend publishes them at each request boundary). All zero under
 * strict mode. */
typedef struct boom_kv_gc_stats {
  uint64_t gc_cycles;       /* GC cycles run */
  uint64_t evicted_tokens;  /* tokens evicted by compaction */
  uint64_t current_kv_len;  /* physical KV length now */
  uint64_t logical_pos;     /* logical position the cache has reached */
} boom_kv_gc_stats;

boom_status boom_llm_session_set_kv_gc(boom_llm_session *session,
                                   const boom_kv_gc_config *cfg,
                                   boom_error **err_out);
boom_status boom_llm_session_kv_gc_stats(const boom_llm_session *session,
                                     boom_kv_gc_stats *stats_out,
                                     boom_error **err_out);

/* The residual stream after block `layer`, for every position of `tokens`, as
 * one prefill pass on a throwaway KV cache (this is measurement/tooling, not a
 * serving path; it does not touch any session). `out` receives n (tokens) *
 * embedding_length floats, position-major, f32. Two-call sizing: with out NULL
 * or cap smaller than that count, *n_out receives the count and the call
 * answers BOOM_ERR_BINDING. `layer` may be the last block (the final hidden
 * state the lm head reads) or any earlier one. Requires a device-backed build
 * and a prompt that fits one prefill segment (the sliding-window ring where the
 * model has one). */
boom_status boom_llm_residual_capture(const boom_llm_model *model,
                                  const boom_token *tokens, size_t n, int32_t layer,
                                  float *out, size_t cap, size_t *n_out,
                                  boom_error **err_out);

/* --- Image generation ------------------------------------------------------
 *
 * MOSS-Image text-to-image through the same stable ABI: an opaque model (the
 * pipeline with its text encoder), one request struct, a batch of RGB images
 * and a minimal PNG writer. The model directory is the MOSS-Image root
 * (text_encoder/, transformer/, vae/, tokenizer/); a directory the pipeline
 * rejects is BOOM_ERR_UNSUPPORTED.
 *
 * The model handle is also the resident generation session: it owns the loaded
 * text encoder, the quantized DiT host mirror and the VAE, so consecutive
 * boom_image_generate calls (T2I or I2I) on the same handle reuse the loaded
 * pipeline instead of rereading weights from disk or rebuilding its device
 * state.
 *
 * Determinism: image i starts from the same seeded noise sb-moss's `sample
 * --seed` draws (seed + i), and images in a batch are denoised one at a time,
 * so image i of a batch is bit-identical to generating it alone.
 */

typedef struct boom_image_model boom_image_model;

/* One generation request. Fields beyond `struct_size` take their defaults, so
 * a caller built against an older header keeps working. prompt is required
 * (NUL-terminated UTF-8, wrapped in the pipeline's chat template);
 * negative_prompt NULL is the empty prompt (used when guidance_scale != 1).
 * width and height are multiples of 16 (and >= 16); batch >= 1; steps >= 1;
 * guidance_scale is used as given (0 is unconditional-only; the reference
 * pipeline's default is 3.0), so a caller sets the guidance it wants. */
/* Image-to-image and inpainting fields were appended for R37; a caller built
 * against the old header (struct_size 56) sees neutral defaults: no init
 * image, no mask, strength 0.75. init_image_rgb non-NULL selects SDEdit
 * image-to-image: it holds init_image_width x init_image_height RGB pixels
 * (HWC, 8 bits each) and is bilinearly resized to width x height. strength
 * must be in (0, 1] (clamped start step round(steps * (1 - strength))); 1.0
 * is plain text-to-image. mask_rgb, when non-NULL, requires init_image_rgb:
 * it holds mask_width x mask_height RGB/gray pixels (white >= 128 regenerates,
 * black < 128 is kept) and is averaged into the latent grid mask. */
typedef struct boom_image_request {
  size_t struct_size;
  const char *prompt;
  const char *negative_prompt;
  uint32_t width;
  uint32_t height;
  uint32_t steps;
  float guidance_scale;
  uint64_t seed;
  uint32_t batch;
  const uint8_t *init_image_rgb;
  uint32_t init_image_width;
  uint32_t init_image_height;
  const uint8_t *mask_rgb;
  uint32_t mask_width;
  uint32_t mask_height;
  float strength;
} boom_image_request;

/* Called after each denoising step with the image's index in the batch, the
 * steps completed (1-based) and the total. A non-zero return cancels: the
 * generation stops after the current step and boom_image_generate returns
 * BOOM_ERR_CANCELLED. */
typedef int (*boom_image_progress_cb)(void *user, uint32_t image_index,
                                    uint32_t step, uint32_t total_steps);

/* Load the MOSS-Image pipeline and its text encoder from `dir`. */
boom_status boom_image_model_load(const char *dir, boom_image_model **out,
                              boom_error **err_out);

/* Load the MOSS-Image pipeline with `lora_count` LoRA adapters stacked in
 * argument order over the BF16 DiT weights. lora_paths[i] is a safetensors
 * file (Kohya or diffusers/PEFT keys) and lora_scales[i] its user scale
 * (default 1.0; 0 disables that adapter). lora_count must be >= 1, every
 * path non-empty, every scale finite. Unmatched targets, rank/shape
 * mismatches and malformed adapters fail with BOOM_ERR_BINDING and a
 * diagnostic naming the offending key or tensor. A scale of 0 for every
 * adapter leaves the model byte-identical to boom_image_model_load. */
boom_status boom_image_model_load_loras(const char *dir,
                                        const char *const *lora_paths,
                                        const float *lora_scales,
                                        size_t lora_count,
                                        boom_image_model **out,
                                        boom_error **err_out);

/* Release an image-model handle. Idempotent: NULL and an already-released
 * handle are no-ops. A generation in flight holds the model, so the pipeline
 * is destroyed only after it returns; a call through a released handle fails
 * with BOOM_ERR_INTERNAL ("image model is freed") instead of touching freed
 * memory. Unlike the LLM surface there is no session to free first. */
void boom_image_model_free(boom_image_model *model);

/* The architecture name ("moss-image"), two-call sizing like the other string
 * outputs: a short cap returns BOOM_ERR_BINDING and the needed byte count. */
boom_status boom_image_model_arch(const boom_image_model *model, char *out,
                              size_t cap, size_t *len_out,
                              boom_error **err_out);

/* A JSON description of the loaded image model, the same shape as
 * boom_llm_model_info:
 *
 *   arch              string  "moss-image"
 *   params            number  weights across text_encoder, transformer and vae
 *   context_length    number  the text encoder's max_position_embeddings
 *   vocab_size        number  the tokenizer's vocabulary size
 *   has_vision        bool    true: the pipeline carries image components (the
 *                             VAE decoder; for an LLM the flag means it accepts
 *                             images as input)
 *   has_tool_template bool    false: the image pipeline has no chat tool use
 *   tensors           number  entries in the three component directories
 *   quant             array   tensor count, weight count and bytes per dtype
 *                             ("BF16", "F32", ...), sorted by name
 *   components        object  per component (text_encoder, transformer, vae):
 *                             the same tensors/weights/bytes counts
 *
 * Two-call sizing: *len_out always receives the needed byte count including
 * the NUL; a NULL or short buffer answers BOOM_ERR_BINDING. */
boom_status boom_image_model_info(const boom_image_model *model, char *out,
                              size_t cap, size_t *len_out,
                              boom_error **err_out);

/* Generate `req->batch` images. rgb_out receives batch x height x width x 3
 * bytes, uint8 HWC, row-major, top row first, converted from the pipeline's
 * [-1, 1] CHW floats with clamp and lrintf. Two-call sizing: pass rgb_out NULL
 * (or a cap too small) to get the needed byte count in *bytes_out and
 * BOOM_ERR_BINDING. cb may be NULL. */
boom_status boom_image_generate(boom_image_model *model, const boom_image_request *req,
                            boom_image_progress_cb cb, void *user,
                            uint8_t *rgb_out, size_t cap, size_t *bytes_out,
                            boom_error **err_out);

/* Write `rgb` (height rows of width*3 bytes, RGB) as a PNG: 8-bit RGB, one
 * IDAT of stored (uncompressed) deflate blocks, no external dependency. */
boom_status boom_image_write_png(const char *path, const uint8_t *rgb,
                             uint32_t width, uint32_t height,
                             boom_error **err_out);

/* Write `rgba` (height rows of width*4 bytes, straight RGBA) as an 8-bit
 * RGBA PNG (colour type 6), one IDAT of stored deflate blocks. */
boom_status boom_image_write_png_rgba(const char *path, const uint8_t *rgba,
                                      uint32_t width, uint32_t height,
                                      boom_error **err_out);

/* Read an image file as 8-bit RGB HWC pixels, top row first. The format is
 * detected from the file's magic bytes: PNG (8/16-bit gray/gray+alpha/RGB/RGBA,
 * any standard deflate/filter; alpha is dropped), JPEG (baseline and
 * progressive), WebP (lossy and lossless), or binary PPM P6/PGM P5. A gray
 * image is expanded to RGB. Two-call sizing: pass rgb NULL (or a cap smaller
 * than width*height*3) to receive the dimensions and *bytes_out and
 * BOOM_ERR_BINDING. */
boom_status boom_image_read_file(const char *path, uint8_t *rgb, size_t cap,
                                 uint32_t *width, uint32_t *height,
                                 size_t *bytes_out, boom_error **err_out);

/* --- Video generation (Wan2.2-TI2V-5B) -------------------------------------
 *
 * Wan2.2-TI2V-5B text-to-video and image-to-video through the same stable
 * ABI: an opaque model (the staged DiT/UMT5/VAE pipeline), one request struct,
 * RGB frame output and generation statistics. The model directory is the
 * Wan2.2-TI2V-5B root (config.json, diffusion_pytorch_model.safetensors.index.json,
 * models_t5_umt5-xxl-enc-bf16.pth, Wan2.2_VAE.pth and
 * google/umt5-xxl/tokenizer.json); a directory the pipeline rejects is
 * BOOM_ERR_UNSUPPORTED.
 *
 * Determinism: the same request (prompt, negative prompt, image, geometry,
 * seed and weight quantization) produces byte-identical frames.
 */

typedef struct boom_video_model boom_video_model;

/* One generation request. Fields beyond `struct_size` take their defaults, so
 * a caller built against an older header keeps working. prompt is required
 * (NUL-terminated UTF-8); negative_prompt NULL or empty selects the reference
 * pipeline's default negative prompt. image_rgb non-NULL selects image-to-
 * video: it holds image_width x image_height RGB pixels (HWC, 8 bits each),
 * and width*height is the maximum output pixel area (the reference
 * best_output_size picks multiples of 32 keeping the input aspect ratio).
 * With image_rgb NULL the request is text-to-video and width/height are the
 * output size, both multiples of 32. frames must be >= 1 and 1 mod 4 (e.g.
 * 17, 33, 49); steps >= 1; guide_scale, shift finite (shift > 0, reference
 * default 5.0).
 *
 * refine_rgb non-NULL selects video refinement: it holds
 * refine_frames x refine_height x refine_width RGB pixels (HWC, 8 bits each,
 * frame-major), refine_frames must equal frames, and width/height are the
 * output size. The input frames are upscaled in pixel space with separable
 * Lanczos-3 to width x height and VAE-encoded at that resolution (not
 * interpolated in latent space), noised at `strength` (default 0.45, range
 * (0, 1], recommended 0.40-0.60 to suppress ghosting) along a partial
 * FlowMatch schedule starting at that sigma, denoised with `steps` solver
 * steps, and decoded. refine_rgb and image_rgb are mutually exclusive. Fields
 * beyond struct_size take defaults, keeping older callers working. */
typedef struct boom_video_request {
  size_t struct_size;
  const char *prompt;
  const char *negative_prompt;
  const uint8_t *image_rgb;
  uint32_t image_width;
  uint32_t image_height;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t steps;
  float guide_scale;
  float shift;
  uint64_t seed;
  const uint8_t *refine_rgb;
  uint32_t refine_width;
  uint32_t refine_height;
  uint32_t refine_frames;
  float strength;
} boom_video_request;

/* Called after each denoising step with the steps completed (1-based) and the
 * total. A non-zero return cancels: the generation stops after the current
 * step and boom_video_generate returns BOOM_ERR_CANCELLED. */
typedef int (*boom_video_progress_cb)(void *user, uint32_t step,
                                      uint32_t total_steps);

/* Generation statistics written by boom_video_generate when stats is
 * non-NULL. The caller sets struct_size to sizeof(boom_video_stats) before
 * the call; a smaller struct_size is BOOM_ERR_BINDING. */
typedef struct boom_video_stats {
  size_t struct_size;
  int64_t forwards;
  int64_t node_dispatches;
  int64_t vae_tile_count;
  int64_t vae_peak_device_bytes;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t clo;
  double text_seconds;
  double sample_seconds;
  double decode_seconds;
} boom_video_stats;

/* Load the Wan2.2-TI2V-5B pipeline from `dir`. */
boom_status boom_video_model_load(const char *dir, boom_video_model **out,
                                  boom_error **err_out);

/* Load the pipeline with a safetensors LoRA adapter. For Wan2.2-TI2V-5B the
 * adapter is merged into the DiT F32 weights on the host before quantization:
 * W += lora_scale * (alpha/rank) * (up @ down), so generation has no LoRA
 * overhead. For Wan2.2-T2V-A14B (quantized GGUF) the adapter is applied at
 * runtime with low-rank factor GEMMs (y += scale * ((x @ down^T) @ up^T),
 * FP16 factors on device): a single lora_path is used for both experts, or
 * lora_path may name a directory containing one high-noise and one low-noise
 * .safetensors file (auto-paired). lora_path must not be empty;
 * lora_scale must be finite. */
boom_status boom_video_model_load_lora(const char *dir, const char *lora_path,
                                       float lora_scale,
                                       boom_video_model **out,
                                       boom_error **err_out);

/* Load the pipeline with separate high-noise and low-noise LoRA adapters
 * (Wan2.2-T2V-A14B). Both paths must be non-empty .safetensors files and
 * lora_scale must be finite. The active expert's factors are applied at
 * runtime to the quantized weights; the inactive expert's factors are
 * released on expert switch and reloaded from its path when needed. */
boom_status boom_video_model_load_loras(const char *dir,
                                        const char *lora_high_path,
                                        const char *lora_low_path,
                                        float lora_scale,
                                        boom_video_model **out,
                                        boom_error **err_out);

/* Load a Wan2.2-A14B model in low-noise-only mode for video latent
 * refinement: only the low-noise expert GGUF is opened and HighNoise is
 * never loaded or dispatched. lora_path may be NULL or empty (no adapter), a
 * low-noise .safetensors file, or a directory containing a high/low pair
 * whose low-noise adapter is selected. lora_scale must be finite. */
boom_status boom_video_model_load_refine(const char *dir,
                                         const char *lora_path,
                                         float lora_scale,
                                         boom_video_model **out,
                                         boom_error **err_out);

/* Release a video-model handle. Idempotent: NULL and an already-released
 * handle are no-ops. A generation in flight holds the model, so the pipeline
 * is destroyed only after it returns; a call through a released handle fails
 * with BOOM_ERR_INTERNAL ("video model is freed"). */
void boom_video_model_free(boom_video_model *model);

/* The architecture name ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b" or "wan2.2-i2v-a14b"), two-call sizing like the other
 * string outputs: a short cap returns BOOM_ERR_BINDING and the needed byte
 * count (excluding the NUL). */
boom_status boom_video_model_arch(const boom_video_model *model, char *out,
                                  size_t cap, size_t *len_out,
                                  boom_error **err_out);

/* Generate a video. rgb_out receives out_frames x out_height x out_width x 3
 * bytes, uint8 RGB HWC, frame-major, top row first, converted from the
 * pipeline's [-1, 1] CHW floats with clamp and lrintf. Two-call sizing: pass
 * rgb_out NULL (or a cap too small) to get the needed byte count in
 * *bytes_out and the resolved output geometry in *out_width, *out_height and
 * *out_frames, and BOOM_ERR_BINDING. cb and stats may be NULL. */
boom_status boom_video_generate(boom_video_model *model,
                                const boom_video_request *req,
                                boom_video_progress_cb cb, void *user,
                                uint8_t *rgb_out, size_t cap, size_t *bytes_out,
                                uint32_t *out_width, uint32_t *out_height,
                                uint32_t *out_frames,
                                boom_video_stats *stats,
                                boom_error **err_out);

/* --- Decision registry (diagnostics) ---------------------------------------
 *
 * The runtime resolves every automatic choice -- reduction mode, spec probe,
 * MMQ/attention implementation and tiles, dense path, async prefetch, the
 * training switches -- once per device or static shape class, and records it
 * with its inputs, the candidates considered, the reason, the numerics class
 * and its declared resource costs (VRAM bytes, first-run tuning ms). These two
 * calls dump that registry for the current device (the per-device persisted
 * records plus what this process has resolved), as the same human table
 * tools/sb-explain prints or as a JSON document. No C++ type crosses the
 * boundary. Two-call sizing: pass buf NULL or cap too small to get the needed
 * byte count (including the NUL) in *len_out and BOOM_ERR_BINDING. */
boom_status boom_explain_table(char *buf, size_t cap, size_t *len_out,
                           boom_error **err_out);
boom_status boom_explain_json(char *buf, size_t cap, size_t *len_out,
                          boom_error **err_out);

/* --- Language-neutral model definitions (.def) -----------------------------
 *
 * The `.def` reader documented in docs/model-definitions.md. It is part of the
 * core and behaves identically in CPU-only and CUDA builds; no CUDA,
 * native-torch or Guile type crosses this boundary. */

/* Expand a `.def` text into a standard S-Expr v0.1 document: define-op bodies
 * are inlined, repeat loops unrolled, parameters substituted, and weight forms
 * become `(data :bound "<state-dict name>")` parameters. The returned handle is
 * owned by the caller (boom_document_free). `weights_map_text` may be NULL when
 * `map_len` is 0; `param_overrides` is NULL or a NUL-terminated `.def` list
 * `((name value) ...)` used to select a bucket. On failure *doc_out is NULL. */
boom_status boom_model_def_expand(const char *def_text, size_t def_len,
                              const char *weights_map_text, size_t map_len,
                              const char *param_overrides,
                              boom_document **doc_out, boom_error **err_out);

/* Validate a `.def` text completely and write its canonical text (two-space
 * indentation, single spaces, shortest exact float32 literals, fixed header
 * order, LF endings, one trailing LF). Two-call sizing as in
 * boom_llm_detokenize: *len_out receives the byte count excluding the NUL
 * terminator; a NULL or too-small buffer answers BOOM_ERR_BINDING. */
boom_status boom_model_def_canonicalize(const char *def_text, size_t def_len,
                                    char *out, size_t cap, size_t *len_out,
                                    boom_error **err_out);

/* Round `count` float32 values in `in` to bfloat16 in `out` (IEEE
 * round-to-nearest, ties to even). Both buffers are caller-owned and must not
 * overlap; `out` holds `count` uint16 bit patterns. The conversion is
 * element-wise and deterministic. */
boom_status boom_f32_to_bf16(const float *in, uint16_t *out, size_t count,
                             boom_error **err_out);

/* --- Model quantization (safetensors -> GGUF) -----------------------------
 *
 * Quantize a float32/f16/bf16 safetensors checkpoint into a GGUF file. The
 * template GGUF supplies the metadata, tensor names, dimensions and alignment;
 * `quant_type` is q8_0, q4_0, q4_k_m or q5_k_m. The conversion is
 * deterministic and CPU-only; no CUDA, native-torch or Guile type crosses this
 * boundary and the output is a complete, loadable GGUF v3 file. */
boom_status boom_gguf_quantize(const char *safetensors_path,
                               const char *template_gguf,
                               const char *quant_type,
                               const char *out_gguf,
                               boom_error **err_out);

/* boom_gguf_quantize for a checkpoint whose vocabulary was pruned (as
 * written by `boom prune`). `vocab_remap_json` is the pruned directory's
 * vocab_remap.json: its new_to_old table selects and renumbers the template's
 * tokenizer tables (tokens, token_type, merges, scores and the special ids),
 * rewrites a *.vocab_size metadata value, and patches the vocabulary
 * dimension of token_embd.weight and output.weight before quantization. */
boom_status boom_gguf_quantize_remap(const char *safetensors_path,
                                     const char *template_gguf,
                                     const char *quant_type,
                                     const char *out_gguf,
                                     const char *vocab_remap_json,
                                     boom_error **err_out);

/* Export a merged XLM-R multi-head classifier directory as a quantized GGUF
 * directory without a template. `classifier_dir` holds config.json,
 * labels.scm and model.safetensors; `quant_type` is q4_k_m or q5_k_m;
 * `quant_embed` (nonzero = true) quantizes the word embedding table (when
 * zero it stays F32); `out_dir` receives model.gguf and the companion files.
 * Deterministic: the same inputs produce the same model.gguf bytes. */
boom_status boom_gguf_quantize_classifier(const char *classifier_dir,
                                          const char *quant_type,
                                          int quant_embed,
                                          const char *out_dir,
                                          boom_error **err_out);


/* --- Text-to-speech (CosyVoice3) -------------------------------------------
 *
 * Synthesize 24 kHz mono speech from text with a CosyVoice3 model directory.
 * The directory is recognized from its authoritative metadata: configuration.json
 * declaring "task": "text-to-speech", the flow/hift/llm weight stores
 * (safetensors) and the CosyVoice-BlankEN tokenizer directory. The model
 * definitions (Flow DiT, HiFT vocoder, speech-token LM), the flow weights map,
 * the tokenizer special-token list and the builtin voice are compiled into the
 * library; nothing outside the model directory is read.
 *
 * Synthesis uses the builtin voice (builtin-zh-01) and the official CosyVoice3
 * sampler (RAS: top_p 0.8, top_k 25, win 10, tau_r 0.1) driven by a
 * deterministic PRNG seeded from `seed`. The flow starting noise and the HiFT
 * excitation noise are drawn from the same stream, so the same seed and inputs
 * produce a byte-identical WAV. The stages run as `.def` device graphs and
 * require a CUDA build (a CPU-only build answers BOOM_ERR_UNSUPPORTED). */
typedef struct boom_tts_model boom_tts_model;

/* Load a text-to-speech model directory. On success *model_out receives a new
 * handle (release with boom_tts_model_free). A directory whose
 * configuration.json does not declare task "text-to-speech", or that lacks a
 * required weight store or tokenizer file, is refused by name. */
boom_status boom_tts_model_load(const char *model_dir,
                                boom_tts_model **model_out,
                                boom_error **err_out);

/* Release a TTS model handle. NULL is safe. */
void boom_tts_model_free(boom_tts_model *model);

/* Synthesize `text` with the builtin voice and write a 24 kHz mono 16-bit PCM
 * WAV to `wav_path`. `seed` seeds every random draw (sampling, flow noise,
 * HiFT excitation noise). On success *samples_out (when non-NULL) receives the
 * number of audio samples written. */
boom_status boom_tts_synthesize_wav(boom_tts_model *model, const char *text,
                                    int64_t seed, const char *wav_path,
                                    size_t *samples_out, boom_error **err_out);

/* Extended synthesis options. Fields beyond `struct_size` take their defaults,
 * so a caller built against an older header keeps working. NULL or an empty
 * string keeps the builtin behaviour below.
 *
 * instruct   CosyVoice3 instruction-style control. When non-NULL and not
 *            empty, the text is wrapped in the official instruct2 form
 *            ("You are a helpful assistant. " + body + "<|endofprompt|>",
 *            with an existing prefix/suffix stripped first) and tokenized
 *            with special-token parsing as the LM prompt text. As in the
 *            reference instruct2 frontend, the LM prompt speech tokens are
 *            omitted (the Flow stage still uses the speaker's prompt tokens,
 *            prompt mel and speaker embedding).
 * prompt_dir Speaker reference asset directory: prompt_speech_tokens.i32 (or
 *            prompt_tokens.i32), prompt_speech_feat.f32 (or prompt_feat.f32,
 *            174x80 float32) and spk_embedding.f32 (192 float32). An optional
 *            prompt_text.i32 (int32 token ids) or prompt_text.txt (UTF-8,
 *            tokenized with special tokens) supplies the LM prompt text when
 *            instruct is not given; without either, synthesis with this
 *            directory requires instruct. Missing files or dimension
 *            mismatches fail with BOOM_ERR_BINDING. NULL or empty uses the
 *            builtin voice. */
typedef struct boom_tts_options {
  size_t struct_size;
  const char *instruct;
  const char *prompt_dir;
  /* Built-in speaker name for model families that select a voice by name
   * (Qwen3-TTS CustomVoice, e.g. "aiden"); NULL or "" uses the backend
   * default. Ignored by CosyVoice3 (which uses prompt_dir/builtin voice). */
  const char *speaker;
  /* Language name for Qwen3-TTS (e.g. "english", "chinese", "auto"); NULL or
   * "" uses the backend default. */
  const char *language;
  /* Optional reference WAV path for model families that clone/condition on a
   * prompt audio (Ming-3.0-TTS). NULL or "" uses the built-in voice. */
  const char *prompt_wav;
} boom_tts_options;

/* Extended synthesis: like boom_tts_synthesize_wav with optional voice and
 * instruction controls. `options` may be NULL for the builtin defaults. A
 * non-NULL options struct must have struct_size >= sizeof(size_t). The output
 * remains deterministic for the same text, seed and options. */
boom_status boom_tts_synthesize_wav_ex(boom_tts_model *model, const char *text,
                                       int64_t seed, const char *wav_path,
                                       const boom_tts_options *options,
                                       size_t *samples_out,
                                       boom_error **err_out);

/* Native sample rate of the loaded TTS model (24000 for CosyVoice3 and
 * Qwen3-TTS; 44100 for Ming-3.0-TTS). Returns 0 for a NULL handle. */
int boom_tts_model_sample_rate(const boom_tts_model *model);

/* Synthesize a JSON-encoded segment script into one WAV file. The JSON is
 * either an array of segments or an object with a "segments" array. A segment
 * is either a string (the text) or an object:
 *   {"text": "...",
 *    "instruct": "...", "speaker": "...", "language": "...",
 *    "prompt_wav": "...", "seed": 123, "pause_ms": 250}
 * Every field except "text" is optional and overrides the corresponding
 * boom_tts_options/seed value for that segment. Segments are synthesized in
 * order and their mono PCM is concatenated; pause_ms inserts that much silence
 * between segments (ignored after the last segment). Deterministic for a fixed
 * seed, options and script. */
boom_status boom_tts_synthesize_segments_wav(
    boom_tts_model *model, const char *segments_json, int64_t seed,
    const char *wav_path, const boom_tts_options *options,
    size_t *samples_out, boom_error **err_out);

/* --- Background removal / matting (BiRefNet_lite) --------------------------
 *
 * Produce a foreground alpha matte from an RGB image with a native BiRefNet
 * port (no Python, no ONNX Runtime). The model directory holds model.safetensors
 * and config.json for ZhengPeng7/BiRefNet_lite. The matte runs on CUDA when the
 * library was built with CUDA and a device is available, otherwise on the
 * native CPU reference path. The output is straight RGBA (original RGB with the
 * predicted alpha).
 */
typedef struct boom_matte_model boom_matte_model;

/* Load a BiRefNet_lite model directory. On success *model_out receives a new
 * handle (release with boom_matte_model_free). A missing or incompatible
 * checkpoint fails with BOOM_ERR_UNSUPPORTED. */
boom_status boom_matte_model_load(const char *dir, boom_matte_model **model_out,
                                  boom_error **err_out);

/* Release a matte model handle. NULL is safe. */
void boom_matte_model_free(boom_matte_model *model);

/* Compute a matte for `rgb` (height rows of width*3 bytes, RGB HWC, top row
 * first) and write straight RGBA to `rgba_out` (height rows of width*4 bytes).
 * `threshold` in [0, 1) rescales the soft alpha above t:
 * a' = clamp((a - t) / (1 - t), 0, 1); 0 keeps the model output. Two-call
 * sizing: pass rgba_out NULL (or a cap smaller than width*height*4) to receive
 * the required byte count in *bytes_out and BOOM_ERR_BINDING. */
boom_status boom_matte_process(boom_matte_model *model, const uint8_t *rgb,
                               uint32_t width, uint32_t height, float threshold,
                               uint8_t *rgba_out, size_t cap, size_t *bytes_out,
                               boom_error **err_out);


/* --- Foley sound synthesis (MMAudio) ---------------------------------------
 *
 * Native video-to-audio (V2A) and text-to-audio (T2A) Foley synthesis with an
 * MMAudio medium_44k model directory (clip/, ext_weights/, weights/,
 * vocoder/): CLIP text/video conditioning, Synchformer visual sync features,
 * the flow-matching DiT, the 44.1 kHz VAE decoder and the BigVGAN v2 vocoder.
 * Synthesis is deterministic for a fixed seed, prompt, negative prompt,
 * duration and video: the initial latent noise comes from a splitmix64 stream
 * seeded from `seed`. It runs on CUDA and requires a CUDA build (a CPU-only
 * build answers BOOM_ERR_UNSUPPORTED).
 */
typedef struct boom_foley_model boom_foley_model;

/* Load an MMAudio model directory. On success *model_out receives a new handle
 * (release with boom_foley_model_free). A missing or incomplete model
 * directory fails with BOOM_ERR_UNSUPPORTED. */
boom_status boom_foley_model_load(const char *dir,
                                  boom_foley_model **model_out,
                                  boom_error **err_out);

/* Release a Foley model handle. NULL is safe. */
void boom_foley_model_free(boom_foley_model *model);

/* Native sample rate of the loaded Foley model (44100). Returns 0 for a NULL
 * handle. */
int boom_foley_model_sample_rate(const boom_foley_model *model);

/* Generation options. Fields beyond `struct_size` take their defaults, so a
 * caller built against an older header keeps working. NULL selects all the
 * defaults.
 *
 * prompt           text prompt; NULL or "" uses the model's empty-string
 *                  feature (video-only conditioning for V2A).
 * negative_prompt  classifier-free-guidance negative text prompt. NULL selects
 *                  the default "speech, talking, vocals, singing, music"; an
 *                  empty string disables negative conditioning (empty-string
 *                  feature).
 * duration         requested duration in seconds. <= 0 uses 8.0 s for T2A and
 *                  the full video duration (upstream truncation rules) for
 *                  V2A.
 * seed             deterministic noise seed (default 42).
 * num_steps        Euler steps in [1, 256] (default 25).
 * cfg_strength     classifier-free guidance scale (default 4.5). */
typedef struct boom_foley_options {
  size_t struct_size;
  const char *prompt;
  const char *negative_prompt;
  double duration;
  int64_t seed;
  int num_steps;
  float cfg_strength;
} boom_foley_options;

/* Optional decoded video for V2A. `rgb` holds num_frames consecutive frames of
 * width*height*3 bytes (RGB HWC, top row first); `frame_times` holds one
 * presentation timestamp in seconds per frame (non-decreasing). NULL
 * frame_times treats frame i as i/25 seconds. A NULL video pointer selects
 * text-to-audio. Fields beyond `struct_size` take their defaults. */
typedef struct boom_foley_video {
  size_t struct_size;
  const uint8_t *rgb;
  uint32_t width;
  uint32_t height;
  uint32_t num_frames;
  const double *frame_times;
} boom_foley_video;

/* Generation statistics written by boom_foley_generate_wav when stats is
 * non-NULL. The caller sets struct_size to sizeof(boom_foley_stats) before the
 * call; a smaller struct_size is BOOM_ERR_BINDING. */
typedef struct boom_foley_stats {
  size_t struct_size;
  double seconds;
  size_t peak_device_bytes;
  uint32_t sample_rate;
  uint32_t cuda;
  uint64_t samples;
} boom_foley_stats;

/* Synthesize mono 44.1 kHz Foley audio and write a 16-bit PCM WAV to
 * `wav_path`. `video` may be NULL for text-to-audio; `options` may be NULL for
 * defaults. The same inputs and seed produce a byte-identical WAV. */
boom_status boom_foley_generate_wav(boom_foley_model *model,
                                    const boom_foley_video *video,
                                    const boom_foley_options *options,
                                    const char *wav_path,
                                    boom_foley_stats *stats,
                                    boom_error **err_out);

/* Multi-head XLM-R classification LoRA training. Trains rank-r LoRA adapters
 * on the encoder q/k/v/o projections and one linear head per labels.scm head,
 * calibrates a per-head temperature on the held-out split, merges the LoRA
 * deltas into the base weights, and writes a self-contained model directory
 * (model.safetensors, config.json, tokenizer files, labels.scm). Zero
 * numeric fields select the documented defaults:
 *   lora_rank 8, lora_alpha 16.0, epochs 3, batch_size 4, grad_accum 4,
 *   lr 2e-4, weight_decay 0.01, grad_clip 1.0, seed 42, max_tokens 0
 *   (labels.scm value). `calib_data` NULL/empty calibrates on train_data.
 * `labels_path` NULL/empty selects <model_dir>/labels.scm.
 * `use_cuda` non-zero selects the CUDA path. */
typedef struct boom_classify_train_config {
  size_t struct_size;
  const char *model_dir;
  const char *labels_path;
  const char *train_data;
  const char *calib_data;
  const char *out_dir;
  int64_t lora_rank;
  double lora_alpha;
  int64_t epochs;
  int64_t batch_size;
  int64_t grad_accum;
  double lr;
  double weight_decay;
  double grad_clip;
  int64_t seed;
  int64_t max_tokens;
  int32_t use_cuda;
  int32_t reserved;
} boom_classify_train_config;

/* Training statistics written when stats is non-NULL; the caller sets
 * struct_size = sizeof(boom_classify_train_stats). */
typedef struct boom_classify_train_stats {
  size_t struct_size;
  int64_t steps;
  int64_t micro_steps;
  double first_loss;
  double final_loss;
  double seconds;
  int64_t peak_device_bytes;
  int32_t cuda;
  int32_t reserved;
} boom_classify_train_stats;

/* Run one classification training job. Progress and per-head calibration
 * lines are written to stdout. Returns BOOM_OK on success; BOOM_ERR_UNSUPPORTED
 * when use_cuda is set in a library built without CUDA; BOOM_ERR_BINDING for
 * invalid or incomplete requests; BOOM_ERR_WEIGHT or BOOM_ERR_RUNTIME for
 * data/model failures (see err_out). */
boom_status boom_classify_train_run(const boom_classify_train_config *config,
                                    boom_classify_train_stats *stats,
                                    boom_error **err_out);

/* Generic multi-head XLM-R classification inference. A model directory is the
 * self-contained output of `boom train --task classify` / the offline merge:
 * config.json, tokenizer.json, labels.scm, model.safetensors with the encoder
 * and one `classifier.<head>.weight`/`.bias` pair per labels.scm head. */
typedef struct boom_classify_model boom_classify_model;

/* Query the free CUDA device memory in bytes without loading a model. Returns
 * BOOM_ERR_UNSUPPORTED when the library was built without CUDA and
 * BOOM_ERR_RUNTIME when no usable CUDA device is present. The CLI uses this
 * before model load to enforce --min-free-vram (exit code 75, EX_TEMPFAIL). */
boom_status boom_classify_free_vram(int64_t *free_bytes,
                                    boom_error **err_out);

/* Load a classifier model directory. `labels_path` NULL/empty selects
 * <model_dir>/labels.scm. `use_cuda` non-zero selects the CUDA XLM-R backend.
 * Release the handle with boom_classify_model_free. */
boom_status boom_classify_model_load(const char *model_dir,
                                     const char *labels_path,
                                     int use_cuda,
                                     boom_classify_model **model_out,
                                     boom_error **err_out);

void boom_classify_model_free(boom_classify_model *model);

/* Options for boom_classify_run. Zero numeric fields select the defaults:
 * batch_size 32, top_k 1, max_tokens 0 (labels.scm value). Fields beyond
 * `struct_size` take their defaults. */
typedef struct boom_classify_options {
  size_t struct_size;
  int64_t batch_size;
  int64_t top_k;
  int64_t max_tokens;
  int64_t reserved;
} boom_classify_options;

/* Inference statistics written when stats is non-NULL; the caller sets
 * struct_size = sizeof(boom_classify_stats). */
typedef struct boom_classify_stats {
  size_t struct_size;
  int64_t items;
  int64_t peak_device_bytes;
  double seconds;
  int32_t cuda;
  int32_t reserved;
} boom_classify_stats;

/* Classify the JSONL records in `input_path` and write one S-expression line
 * per record in input order to `output_path`:
 *   (item "id" (model NAME SCHEMA "BUILD") (head LABEL P 0.91) ...)
 * with probabilities rounded to two decimals and up to top_k - 1
 * `(alt LABEL P)` entries per head when top_k > 1. When `embed_path` is
 * non-NULL and non-empty, the pooled embeddings are also written as raw
 * little-endian float32, one consecutive hidden_size (1024 for bge-m3) vector
 * per input record. The same inputs produce byte-identical files. */
boom_status boom_classify_run(boom_classify_model *model,
                              const char *input_path,
                              const char *output_path,
                              const char *embed_path,
                              const boom_classify_options *options,
                              boom_classify_stats *stats,
                              boom_error **err_out);

/* QLoRA fine-tuning of a quantized GGUF base model (Gemma 4 / Qwen2). The
 * frozen base projections stay packed in their GGUF quant format (in VRAM on
 * CUDA); only the low-rank LoRA factors, gradients and AdamW states are
 * float32. Per-block recomputation bounds activation memory.
 *
 * `backend` selects the training backend: 0 = legacy (`use_cuda` nonzero picks
 * CUDA, zero picks CPU, and SONICBOOM_BACKEND overrides it), 1 = auto (CUDA if
 * available, else Vulkan if available, else CPU), 2 = CPU, 3 = CUDA, 4 = Vulkan.
 * An explicit non-auto backend wins over SONICBOOM_BACKEND. `use_cuda` remains
 * the legacy CUDA/CPU selector for `backend` 0. `checkpoint_mode` accepts
 * "auto" or "all" (NULL/empty selects "auto");
 * "none" is rejected because backward always recomputes blocks. Zero numeric
 * fields select defaults: lora_rank 8, lora_alpha 16, epochs 3, grad_accum 8,
 * lr 2e-4, min_lr 1e-5, warmup_fraction 0.05, weight_decay 0.01,
 * grad_clip 1.0, seed 20261209, save_path "boom-final.ckpt", max_steps and
 * save_every_steps 0 (disabled). Fields beyond `struct_size` take defaults.
 * Training log lines are written to stdout; `export_adapter` writes a PEFT
 * adapter directory and `export_merged` writes that adapter plus a note (the
 * packed GGUF base cannot be merged in place without re-quantization). */
typedef struct boom_qlora_train_config {
  size_t struct_size;
  const char *model_path;
  const char *shards_dir;
  const char *save_path;
  const char *save_every_epoch;
  const char *resume_path;
  const char *export_merged;
  const char *export_adapter;
  const char *checkpoint_mode;
  int64_t lora_rank;
  double lora_alpha;
  int64_t epochs;
  int64_t max_steps;
  int64_t grad_accum;
  double lr;
  double min_lr;
  double warmup_fraction;
  double weight_decay;
  double grad_clip;
  int64_t seed;
  int64_t save_every_steps;
  int32_t use_cuda;
  int32_t backend; /* 0 legacy, 1 auto, 2 cpu, 3 cuda, 4 vulkan */
} boom_qlora_train_config;

/* Training statistics written when stats is non-NULL; the caller sets
 * struct_size = sizeof(boom_qlora_train_stats). `steps` is the number of
 * macro-steps executed in this invocation; `peak_device_bytes` is the peak
 * device allocation (packed base weights + scratch + LoRA state), with
 * `total_device_bytes` the device total. `cuda` is 1 when CUDA ran;
 * `backend` reports the resolved backend (0 cpu, 1 cuda, 2 vulkan). */
typedef struct boom_qlora_train_stats {
  size_t struct_size;
  int64_t steps;
  int64_t micro_steps;
  int64_t labelled_tokens;
  double first_loss;
  double final_loss;
  double seconds;
  int64_t peak_device_bytes;
  int64_t total_device_bytes;
  int64_t final_step;
  int32_t cuda;
  int32_t backend;
} boom_qlora_train_stats;

boom_status boom_qlora_train_run(const boom_qlora_train_config *config,
                                 boom_qlora_train_stats *stats,
                                 boom_error **err_out);

/* --- Music generation (Looped Transformer + Flow-Matching DiT) -------------
 *
 * Declarative music generation: the three ACE-Music-V1-Flash stages are the
 * embedded models_def/ace-music-v1-flash graphs (lm.def, dit.def, decoder.def
 * plus weights.map), compiled at runtime through the generic model_def
 * compile path with no model-specific C++ forward code: Stage A Looped
 * Transformer music-token planner (8 + 8xR + 8, R in {1,2,3}), Stage B
 * Flow-Matching DiT over the 128-channel 25 Hz latent (Euler or midpoint ODE,
 * 768-frame windows with 256-frame overlap conditioning) and Stage C 48 kHz
 * stereo decoder with timeline overlap-add streaming. The stages run staged
 * (LM, then DiT, then decoder), freeing device memory between them.
 * Weights come from an external runtime model directory holding
 * lm.safetensors, dit.safetensors, decoder.safetensors, lm/tokenizer.json
 * and dit/tokenizer.json, or from deterministic synthetic smoke graphs
 * (synthetic_smoke nonzero, CPU) used for tests. No model weights are
 * embedded.
 */

typedef struct boom_music_session boom_music_session_t;

/* Session creation options. Fields beyond `struct_size` take their defaults;
 * the caller sets struct_size = sizeof(boom_music_config_t).
 *   model_dir        runtime model directory when synthetic_smoke is 0
 *                    (lm.safetensors, dit.safetensors, decoder.safetensors,
 *                    lm/tokenizer.json, dit/tokenizer.json); required
 *                    (non-empty) in that mode.
 *   synthetic_seed   deterministic synthetic-weight seed (0 selects the
 *                    built-in default seed).
 *   backend          0 = CPU, 1 = CUDA (requires a CUDA build and device),
 *                    2 = Vulkan (requires a Vulkan build and device).
 *                    A requested backend this build lacks is
 *                    BOOM_ERR_UNSUPPORTED.
 *   synthetic_smoke  nonzero runs the deterministic CPU smoke .def graphs
 *                    with synthetic weights (no model directory needed).
 *   passes           loop passes R in {1, 2, 3}; 0 and values > 3 are
 *                    BOOM_ERR_BINDING. When the field is outside struct_size
 *                    the default is 2.
 *   steps            default DiT ODE steps (1..256); 0 selects 16.
 *   cfg_strength     default classifier-free guidance scale; <= 0 selects 1.0
 *                    (guidance disabled).
 *   solver           0 = Euler, 1 = Midpoint.
 *   real_shape       accepted for ABI compatibility; model_def graphs derive
 *                    all shapes from the definitions and their params.
 */
typedef struct boom_music_config_t {
  size_t struct_size;
  const char *model_dir;
  uint64_t synthetic_seed;
  int32_t backend;
  int32_t synthetic_smoke;
  int32_t passes;
  int32_t steps;
  float cfg_strength;
  int32_t solver;
  int32_t real_shape;
  int32_t reserved;
} boom_music_config_t;

/* Generation request. Fields beyond `struct_size` take defaults.
 *   prompt, lyrics, abc, negative_prompt  conditioning text (NULL/empty ok).
 *   duration_sec     requested audio duration in seconds (25 Hz frames);
 *                    <= 0 or absent selects 30.72 s. Must be <= 600 s.
 *   seed             deterministic latent-noise seed (default 42 when absent).
 *   steps            0 selects the session default; otherwise 1..256.
 *   cfg_strength     <= 0 selects the session default; otherwise >= 0.
 *   solver           0 selects the session default, 1 = Euler, 2 = Midpoint. */
typedef struct boom_music_request_t {
  size_t struct_size;
  const char *prompt;
  const char *lyrics;
  const char *abc;
  const char *negative_prompt;
  double duration_sec;
  int64_t seed;
  int32_t steps;
  float cfg_strength;
  int32_t solver;
  int32_t reserved;
} boom_music_request_t;

/* Streaming PCM callback: stereo-interleaved float32 chunks at 48 kHz. */
typedef void (*boom_music_pcm_cb_t)(const float *stereo_interleaved,
                                    size_t sample_frames, void *user_data);

/* Generation statistics. The caller sets struct_size = sizeof(boom_music_stats_t)
 * before calling boom_music_get_stats; a smaller struct_size is
 * BOOM_ERR_BINDING. `backend` reports the resolved backend (0 cpu, 1 cuda,
 * 2 vulkan). `wav_sha256` is the lowercase hex SHA-256 of the last WAV written
 * by boom_music_generate_wav (empty after a stream generation). */
typedef struct boom_music_stats_t {
  size_t struct_size;
  double ttfa_ms;
  double total_ms;
  double audio_duration_s;
  double rtf;
  uint64_t peak_vram_bytes;
  uint64_t sample_frames;
  uint32_t loop_passes;
  uint32_t effective_layers;
  uint32_t physical_layers;
  uint32_t sample_rate;
  uint32_t channels;
  int32_t backend;
  char wav_sha256[65];
  uint8_t reserved[7];
} boom_music_stats_t;

/* Create a music generation session. Invalid configuration (including
 * passes outside {1,2,3}, a missing model_dir without synthetic_smoke, or an
 * invalid backend selector) is BOOM_ERR_BINDING; a missing/corrupt model
 * directory or tokenizer is BOOM_ERR_WEIGHT; a backend this build cannot run
 * (or a real session without the CUDA backend) is BOOM_ERR_UNSUPPORTED.
 * Release with boom_music_destroy. */
boom_status boom_music_create(const boom_music_config_t *config,
                              boom_music_session_t **session_out,
                              boom_error **err_out);

/* Release a music session. NULL is safe. */
void boom_music_destroy(boom_music_session_t *session);

/* Generate and write a 48 kHz stereo 16-bit PCM WAV to out_wav_path. The same
 * inputs and seed produce a byte-identical WAV on the same device. */
boom_status boom_music_generate_wav(boom_music_session_t *session,
                                    const boom_music_request_t *request,
                                    const char *out_wav_path,
                                    boom_error **err_out);

/* Generate and deliver stereo-interleaved float32 PCM chunks to cb. cb may be
 * NULL to run the pipeline without consuming audio. */
boom_status boom_music_generate_stream(boom_music_session_t *session,
                                       const boom_music_request_t *request,
                                       boom_music_pcm_cb_t cb,
                                       void *user_data,
                                       boom_error **err_out);

/* Copy the statistics of the most recent generation in this session. */
boom_status boom_music_get_stats(const boom_music_session_t *session,
                                 boom_music_stats_t *stats,
                                 boom_error **err_out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SONICBOOM_CAPI_H */
