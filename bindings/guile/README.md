# SonicBoom — Guile binding

The official Guile binding for SonicBoom, the optimized AI compiler. It is the
first-class language binding and sits at Layer 3:

```
Guile → SonicBoom C API (capi/) → SonicBoom Core → native-torch → CPU / CUDA
```

Every numeric operation is dispatched across the C API into
`libsonicboom.so`; the binding never reaches into `core/layer1/` or
`third_party/native-torch/`, and no ATen/c10 type crosses the C ABI. What
Scheme does is build graphs, hold handles, and drive loops. Per-element
arithmetic is not written in Scheme.

Guile 3.0.9 or later, plus
[guile-json](https://github.com/aconchillo/guile-json) 4.7.3 for its `(json)`
module: [`(sonicboom ffi)`](scheme/sonicboom/ffi.scm) decodes `boom_build_info()`
with it, and [`(sonicboom serve)`](scheme/sonicboom/serve) uses it for chat
templates and the OpenAI-compatible API.

Guile itself is packaged as `guile-3.0` on Debian/Ubuntu. guile-json is built
from its upstream source into a prefix of your choice:

```sh
git clone --depth 1 --branch 4.7.3 https://github.com/aconchillo/guile-json.git
cd guile-json && autoreconf -i && ./configure --prefix="$PWD/../guile-json-install"
make && make install
export GUILE_LOAD_PATH="$PWD/../guile-json-install/share/guile/site/3.0:$GUILE_LOAD_PATH"
export GUILE_LOAD_COMPILED_PATH="$PWD/../guile-json-install/lib/guile/3.0/site-ccache:$GUILE_LOAD_COMPILED_PATH"
```

The CTest configure step probes for `(json)` with the same `GUILE_LOAD_PATH`, so
`ctest -R guile-serve-units` runs once those variables are set. The quality gate
installs guile-json the same way (`.github/workflows/quality.yml`).

## Running

```sh
# from the repository root, after cmake --build build
LD_LIBRARY_PATH=build/core guile --no-auto-compile \
    -L bindings/guile/scheme bindings/guile/tests/test-nn.scm
```

`build/core` holds `libsonicboom.so`. `GUILE_AUTO_COMPILE=0` keeps the test
output free of `.go` cache notes. The CTest target is `ctest -R guile`.

## Modules

| module | what it is |
|---|---|
| `(sonicboom tensor)` | Guile-side tensors: shape/dtype/data, constructors, element access, parameters |
| `(sonicboom nn)` | layers and models, and the S-Expr text they emit |
| `(sonicboom model)` | a trainable model: layer structure + one native tensor per parameter |
| `(sonicboom train)` | the native autograd tape: forward ops, backward, SGD |
| `(sonicboom executable)` | compile an S-Expr graph once, run it many times |
| `(sonicboom compile)` | a weight store, compiled forward graphs against it, and `.def` export |
| `(sonicboom ffi)` | the C ABI entry points themselves; the other modules build on it |
| `(sonicboom inference)` | a GGUF LLM: load, session, prefill, generate, stream |
| `(sonicboom trace symbolic)` | the tracer's operator vocabulary |
| `(sonicboom trace tracer)` | `trace-function`: trace a procedure, replay it |
| `(sonicboom trace macro)` | `define-traced`: the macro that records a procedure into a graph |
| `(sonicboom trace graph)` | the traced graph as data, and its S-Expr form |
| `(sonicboom trace lower)` | lower a traced graph onto the runtime's op set and run it |
| `(sonicboom trace interp)` | the pure-Guile reference interpreter for S-Expr documents |
| `(sonicboom trace layers)` | traced layer builders (linear, rms-norm, softmax, ...) |
| `(sonicboom trace autodiff)` | `grad`, `value-and-grad` for the tracer |
| `(sonicboom trace optim)` | `sgd-update`, `adam-init`, `adam-update` for the tracer |
| `(sonicboom trace fused)` | fused training ops: softmax, rms-norm, cross-entropy, AdamW, clip-grad-norm |
| `(sonicboom trace device)` | `device-executor`: replay a traced graph as one compiled device segment |
| `(sonicboom serve ...)` | an OpenAI-compatible HTTP server on GNU Artanis (see below) |

## (sonicboom tensor)

Guile-side tensors. These are the layer parameters and the data the tracer
works on; the C ABI has its own native tensor handles (see `(sonicboom train)`
and `(sonicboom model)`).

- `make-tensor data shape #:dtype #:requires-grad` — a tensor from a flat list
- `%make-tensor`, `bytevector->tensor`, `tensor->bytevector` — the raw constructors and the byte view
- `tensor-dtype`, `tensor-shape`, `tensor-data`, `tensor-numel` — accessors
- `tensor-ref t i`, `tensor-set! t i v` — element access by flat index
- `tensor->list`, `list->tensor data shape`, `tensor-copy` — conversion and copy
- `zeros shape`, `ones shape`, `randn shape`, `rand` — constructors
- `rand` takes no arguments and is not a tensor constructor; `randn` is the normal initializer
- `parameter data #:shape #:dtype`, `parameter?` — a tensor that carries a gradient
- `tensor-requires-grad?`, `tensor-grad`, `set-tensor-grad!`, `parameter-grad`, `parameter-grad-set!` — gradient access
- `dtype-size`, `valid-dtype?`, `valid-shape?` — introspection

```scheme
(use-modules (sonicboom tensor))

(define x (list->tensor '(1 2 3 4 5 6) '(2 3)))
(tensor-shape x)      ; => (2 3)
(tensor-ref x 4)      ; => 5.0
(tensor-set! x 0 9.0)
(tensor->list x)      ; => (9.0 2.0 3.0 4.0 5.0 6.0)
```

## (sonicboom nn)

Layers compose into a model; a model emits the S-Expr text the runtime
executes.

- `linear in out #:bias #:init #:name` — an affine layer; the weight is laid out `[out, in]` and `#:init` is `'randn` or `'zeros`
- `relu #:name` — a rectifier
- `sequential layer ...` — a model from layers, applied in order
- `layer?`, `layer-kind`, `layer-name`, `layer-parameters`, `layer-parameter-ref` — layer introspection
- `model?`, `model-layers`, `model-parameters`, `model-parameter-ref` — model introspection; a parameter name is `"<layer>.<key>"`, e.g. `"l1.weight"`
- `model-graph-text model input-dims` — the model's graph as S-Expr v0.1 text; parameters are declared `(data :bound "<name>")`, so compile the text and bind the model's parameters (see below) before running it
- `model-forward model x` — run the emitted text through the runtime; returns a Guile tensor
- `model-trace model input-dims` — trace the same layers to an S-Expr document datum
- `model-trace-forward model x` — run that traced graph through the runtime

```scheme
(use-modules (sonicboom nn))

(define m (sequential (linear 4 8 #:name 'l1)
                      (relu #:name 'act)
                      (linear 8 3 #:init 'zeros #:name 'l2)))
(define x (list->tensor '(0.5 -1.25 2.0 0.75) '(1 4)))

(display (model-graph-text m '(1 4)))   ; the S-Expr text
(tensor->list (model-forward m x))
(tensor->list (model-trace-forward m x))  ; the same numbers, traced and lowered
```

`model-forward` and `model-trace-forward` are two routes over the same
parameters: the first runs the text `apply` emits, the second traces the
layers and lowers the result. Both are checked to agree in
`tests/test-nn-trace.scm`. `model-forward` emits `(data :bound "<name>")`
parameters and keeps one compiled, bound executable per model and input shape,
so the weight values are captured at the first forward for that shape and two
models never share parameter state; edits to the parameter tensors afterwards
are not observed. With `executable-cache-enabled` off, each call recompiles and
rebinds from the current tensors instead. Concurrent first forwards are safe:
one thread compiles an entry and the others wait for and share it; see
`tests/test-model-binding.scm` and `tests/test-model-concurrency.scm`.

A `<model>` has no public destruction procedure. It owns no native handle
itself; dropping the last reference lets the executable guardian release its
compiled executables on the next `reap-executables!` call.

## (sonicboom model)

A trainable model: the `(sonicboom nn)` structure plus one native tensor per
parameter, which is the authoritative store. Training mutates those tensors
in place through the native autograd; export writes them out.

- `make-model input-dims structure #:init-values` — native parameters from the structure; `#:init-values` is an alist of `("layer.key" . flat-list)` for a deterministic start
- `nn-model?`, `nn-model-structure`, `nn-model-params`, `nn-model-input-dims` — accessors
- `model-param model name` — the native tensor for `"layer.key"`
- `model-forward-native model x tape` — a forward pass on `tape`; `x` is left untouched
- `model-train! model x tgt #:epochs #:lr` — plain SGD over the whole dataset; returns initial and final loss
- `model-export! model dir` — write `model.sx` + `weights.bin`, loadable in C++ with no Guile

```scheme
(use-modules (sonicboom nn) (sonicboom model) (sonicboom train))

(define x   (tensor-from-list '(4 2) '(0 0 0 1 1 0 1 1)))
(define tgt (tensor-from-list '(4 1) '(0 1 1 0)))
(define m (make-model '(4 2)
                      (sequential (linear 2 4 #:name 'fc1)
                                  (relu #:name 'act1)
                                  (linear 4 1 #:name 'fc2))))

(call-with-values (lambda () (model-train! m x tgt #:epochs 3000 #:lr 0.5))
  (lambda (first last) (format #t "loss ~a -> ~a~%" first last)))
(model-export! m "/tmp/xor-model")
```

## (sonicboom train)

The native autograd surface. Tensors cross the C ABI as little-endian float32
bytevectors or as opaque native handles.

- `tensor-from-list shape list`, `tensor->list t` — native tensor handle from/to a flat list
- `list->f32-bv`, `f32-bv->list` — the same conversion at the bytevector level
- `tensor-free!` — release a native tensor handle
- `make-tape`, `tape-free!`, `tape-zero-grad!` — the autograd tape
- `autograd-linear x w b tape` — `x @ w^T + b`, recording onto the tape
- `autograd-relu x tape`, `autograd-mse pred target tape` — the other recorded ops
- `autograd-backward loss tape` — backpropagate from the loss
- `autograd-grad tape param` — the gradient accumulated for a parameter
- `autograd-sgd-step! tape param lr` — one SGD update of a parameter
- `train-xor #:epochs #:lr` — the self-contained XOR demo; returns the before/after loss

Note `tensor->list` here is the native-handle reader; `(sonicboom tensor)`
exports the same name for Guile tensors.

```scheme
(use-modules (sonicboom train))

(call-with-values (lambda () (train-xor #:epochs 3000 #:lr 0.5))
  (lambda (first last) (format #t "~a -> ~a~%" first last)))
```

## (sonicboom executable)

An S-Expr graph parsed and compiled once, then run many times.

- `compile-s-expr text` — `boom_parse` + `boom_compile` once; returns an executable
- `executable-run exe input-bv` — one run; returns `(values output-bv #f)`, or `(values #f message)` on failure
- `executable-graph-text`, `executable-input-nbytes`, `executable-output-nbytes` — what it was compiled from
- `executable?`, `executable-freed?`, `free-executable!` — lifetime; freeing is idempotent
- `executable-bind-parameter! exe name data-bv` — fill a `(data :bound "<name>")` parameter; the bytes are copied, and the parameter may be rebound until the first successful run (after that, binding raises)
- `executable-bindings-complete? exe` — whether every `:bound` parameter has been filled
- `run-s-expr/cached text input` — compile-once wrapper over `(sonicboom ffi)`'s `run-s-expr`; only for text that fully determines the executable (`:values`). A `:bound` graph is compiled per call, never cached, and released after the run, because its bound bytes are not part of the text key. An `:external` graph is likewise compiled per call and released after the run, because its sidecar is resolved from the working directory at compile and the same text can denote different bytes. The cache is ownerless by contract; `<model>` never uses it, because a model owns one executable per input shape
- `cached-executable text` — the cache entry for a graph text; for a `:bound` or `:external` graph it returns an uncached, caller-owned executable (free it with `free-executable!`)
- `executable-cache-enabled` — a parameter (default `#t`) turning the cache off
- `clear-executable-cache!` — drop every cached entry; a handle a caller still holds stays valid and runnable until the caller releases it (the guardian then frees it)
- `reap-executables!` — release the handles the guardian has collected

```scheme
(use-modules (sonicboom executable) (sonicboom nn))

(define text (model-graph-text m '(1 4)))
(define exe  (compile-s-expr text))            ; parsed and compiled once
;; The text carries parameter names, not values: bind this model's tensors.
(for-each (lambda (pair)
            (executable-bind-parameter!
             exe (symbol->string (car pair)) (tensor->bytevector (cdr pair))))
          (model-parameters m))
(call-with-values (lambda () (executable-run exe input-bytes))
  (lambda (out msg) (if out (use out) (display msg))))
(free-executable! exe)
```

Lifetime: an executable owns a native handle. Guile 3.0.9 has no
`set-finalizer!`, so executables are registered with a guardian and released by
`reap-executables!` after the GC collects them.

Binding is a compile-time initialization, not a weight-update mechanism: an
executable keeps its own copy of the bound bytes, so editing the source tensor
or bytevector afterwards changes nothing, and the first successful run freezes
the binding (a later `executable-bind-parameter!` raises). To run with new
weights, compile a fresh executable and bind it — which is what `model-forward`
does on every call when `executable-cache-enabled` is `#f`.
Runs of one executable are serialized (it owns a single set of buffers);
different executables run in parallel.

## (sonicboom compile)

A **weight store** maps one safetensors or GGUF file once and supplies its
named tensors to compiled forwards, so several graphs share one upload. A
**compiled forward** is a traced procedure compiled against that store, for
the CPU interpreter or the device graph. The full guide is
`docs/model-definitions.md`; the training side, which uses the same store for
frozen base weights, is `docs/training.md`.

- `load-model path #:format 'auto #:convert-to-f32? #f`, `weights?`, `weights-path`, `free-weights!`, `reap-weights!` — open a store; `auto` reads GGUF by its magic and safetensors otherwise, and f16/bf16/f64 entries are converted on the host only with `#:convert-to-f32? #t`
- `weight-tensor model name` — one stored weight as a float32 ctensor **over the store's host bytes**, without a copy; the store must stay open while the ctensor is used. It is how a training graph receives a frozen base weight without the weight becoming a trained leaf
- `compile-forward model inputs proc #:backend 'auto #:capture #t` — call `proc` once on symbolic tensors: one per `inputs` entry, then the `(w NAME DTYPE SHAPE)` weight accessor. `'device` requires a CUDA build, `'cpu` is the interpreter, `'auto` picks device when the loaded library has CUDA; `#:capture` captures the device launch sequence as a CUDA graph per compiled shape (default on). The result takes one ctensor per input and returns the output, or the list of outputs in return order
- `compiled-forward?`, `compiled-forward-backend`, `compiled-forward-memory-stats` — the compiled object, its backend, and the device memory it holds (activation slots, bound weights, scratch, sum)
- `free-compiled-forward!`, `reap-compiled-forwards!` — lifetime, with the same guardian discipline as executables
- `export-model-def inputs proc #:name "forward"` — trace the same way and return canonical `.def` text: the graph with its weights named, not embedded, loadable by any binding through `boom_model_def_expand`

```scheme
(use-modules (sonicboom compile) (sonicboom trace symbolic))

(define store (load-model "flow.safetensors"))
(define fwd (compile-forward store
                             '((x float32 (2 64)))
                             (lambda (x w)
                               (relu (matmul x (w "blocks.0.attn.to_q.weight"
                                                 'float32 '(64 64)))))
                             #:backend 'auto))
(fwd (make-ctensor 'float32 '(2 64) (make-list 128 0.5)))
```

Runs of one compiled forward are serialized; different compiled forwards may
run concurrently.

## (sonicboom ffi)

The C ABI entry points and their plumbing. Modules above use this; a caller
rarely needs it directly.

- `proc name` — the C function for a symbol in `libsonicboom.so`
- `run-s-expr text input-bv` — parse, execute and retrieve in one call
- `build-info` — how the loaded `libsonicboom.so` was built (see below)
- `libsonicboom-available?` — whether the library loaded at all
- `sb-status-ok?`, `sb-status->message`, `BOOM_ERR_BINDING` — status handling
- `make-slot`, `slot-ptr`, `slot-ref`, `capture-error` — out-parameter helpers

### `(build-info)`

```scheme
(use-modules (sonicboom ffi))
(assq-ref (build-info) 'git-commit)                  ;=> "84bb114"
(assq-ref (assq-ref (build-info) 'cuda) 'archs)      ;=> ("86")
```

Returns how the loaded `libsonicboom.so` was built, as a symbol-keyed alist —
so a benchmark result or a bug report can name the exact binary behind it:

| key | value |
| --- | --- |
| `git-commit` | commit at configure time, with a `-dirty` suffix for a modified tree, or `"unknown"` outside a git checkout |
| `build-type` | CMake `CMAKE_BUILD_TYPE` (`Release`, `Debug`, …) |
| `cuda` | alist: `enabled` (boolean), `archs` (list, e.g. `("86")` — the SM archs nvcc really compiled, resolved from `native`/`all` at build time), `toolkit` (e.g. `"12.0"`) |
| `llvm` | alist: `version` and `major` of the LLVM/MLIR linked in, `origin` (`"bundled"` for the install `tools/mlir/build-mlir.sh` produces in-tree, `"external"` for any other — MLIR is required, so these are always real values) |
| `platform` | target CPU the library was compiled for (`"x86_64"`), not the caller's machine |

The underlying `boom_build_info()` C function (capi.h) returns the same thing as
a JSON object; the field set may grow, so read by name rather than by position.

## (sonicboom trace ...) — the tracer

The tracer records a *procedure* into a graph. Use `(sonicboom trace macro)`
for `define-traced`, which rewrites the procedure's control flow so branches
become graph `where` nodes; `(sonicboom trace symbolic)` is the operator
vocabulary the body is written in (or the modules provide through
`trace-opaque`).

Documented endpoints:

- `trace-function proc` — wrap a procedure so calling it traces once and replays (segments, branches, guards) afterwards
- `traced-function?`, `trace-stats`, `trace-segments`, `trace-tree`, `trace-warnings`, `trace-strict-warnings` — what the wrapper recorded
- `trace->sexpr proc arg ...` — trace once and return the S-Expr v0.1 text
- `define-traced (name arg ...) body ...` — define a traced procedure; see `tests/trace/test-trace-forms.scm`
- `interpret-sexpr doc inputs`, `interpret-sexpr-text text inputs` — the pure-Guile reference interpreter; `inputs` is an alist `(name . ctensor)`
- `sgd-update`, `adam-init`, `adam-update`, `grad`, `value-and-grad` — optimizer and autodiff steps usable inside a traced body
- `backward!`, `zero-grad!` — reverse-mode autodiff over a traced recording; `backward!` appends each op's adjoint to the same graph, and skips a frozen (non-leaf) operand's gradient
- `(sonicboom trace fused)`: `fused-softmax`, `fused-rms-norm`, `fused-cross-entropy`, `fused-clip-grad-norm`, `adamw-step!` — fused training ops; with the device executor, forward, backward and the optimizer update replay as one graph (see `docs/training.md`)
- `(sonicboom trace layers)`: `linear`, `lora-linear`, `softmax`, `log-softmax`, `layer-norm`, `rms-norm`, `cross-entropy`, `embedding`, `causal-mask`

## (sonicboom trace lower) — traced graphs on the runtime

Lowers a traced forward graph onto the op set the runtime's CPU path accepts
(`relu add reshape conv max_pool reduce_mean gemm`,
`core/src/exec/cpu_executor.cpp`) and executes it through `libsonicboom.so`.

- `trace-graph proc arg ...` — trace `proc` and return the document datum
- `traced->s-expr graph` — the lowered document *text*; raises an error naming the op for any node with no lowering
- `run-traced graph inputs` — lower and run; returns the output ctensor

```scheme
(use-modules (sonicboom trace tensor) (sonicboom trace symbolic)
             (sonicboom trace tracer) (sonicboom trace lower))

(define x (make-ctensor 'float32 '(2 2) '(1.0 -2.0 3.0 -4.0)))
(define graph (trace-graph (lambda (i) (relu i)) x))

;; the input's name comes from the document's inputs section
(define (input-name doc) (cadr (car (cdr (assq 'inputs (cdr (caddr doc)))))))

(display (traced->s-expr graph))               ; the S-Expr text, '(relu) nodes
(ctensor->list (run-traced graph (list (cons (input-name graph) x))))
```

A `linear` (matmul + rank-1 bias add) is fused into one `gemm` node when the
matmul's output has exactly one consumer; nothing else is fused.

## (sonicboom inference)

A GGUF language model through the minimal LLM C ABI: the built-in tokenizer,
a session, prefill with prefix reuse, and decode (greedy by default, seeded
sampling with `#:temperature` > 0). Handles are foreign pointers and are freed
explicitly.

Nothing here is tied to one model family. The GGUF's architecture string
selects the plan, the vocabulary decides which pieces are control tokens, and
the model's own metadata supplies the turn-marker ids and the end-of-turn
tokens — so a Gemma 4 and a Qwen2 GGUF both run through this same interface.

- `load-model path`, `free-model! model` — load a GGUF
- `unload-model! model` — release the model and return its memory (GGUF buffer, host pins, device weights) before returning, for a caller that loads and unloads per task. It refuses while a session is live (`&sonicboom-error`, kind `runtime`): free the sessions first, then unload. `free-model!` is the garbage-collected path — it drops the handle, and the weights go when the last session is freed
- `model-arch model` — the GGUF's `general.architecture` (`"gemma4"`, `"qwen2"`, …): the string the loader and planner dispatch on
- `model-eos model` — the model's end-of-turn token ids from its metadata (`tokenizer.ggml.eos_token_id`, plus the `tokenizer.ggml.eos_token_ids` array when a model lists more than one). Stop on these, not on a hard-coded token.
- `make-session model n-ctx`, `free-session! session` — a session holds a token history and a context window
- `prefill! session tokens` — set the session's prompt; returns how many leading tokens were reused from the previous prompt (at most `length - 1`: the last token is always re-processed, its activation being what produces the next-token logits)
- `tokenize model text #:special?` — UTF-8 text to token ids (the vocabulary's BOS is prepended when it asks for one); `#:special? #t` also matches the vocabulary's control pieces (`<|turn>`, `<turn|>` for Gemma; `<|im_start|>`, `<|im_end|>` for Qwen2) verbatim, one token each
- `tokenize-segments model segments` — a rendered chat prompt as `(kind . text)` segments: `'special` segments are tokenized with `#:special? #t`, `'text` segments never are; BOS is added once, by the first segment
- `detokenize model tokens` — token ids back to text
- `generate model session prompt max-tokens` — tokenize, prefill, decode, detokenize
- `generate-tokens session prompt max-tokens #:prefill?` — the same, returning token ids; `#:prefill? #f` continues from what the session holds
- `generate-stream model session prompt max-tokens proc #:prefill?` — call `(proc token chunk)` once per produced token; chunks never split a UTF-8 character and concatenate to exactly what `generate` returns; returns the token ids

All three take the sampling keywords (`#:temperature`, `#:top-k`, `#:top-p`,
`#:min-p`, `#:seed`, `#:repeat-penalty`, `#:repeat-last-n`,
`#:presence-penalty`, `#:frequency-penalty`). Temperature 0 (the default) is
greedy and bit-identical to the historical argmax path; temperature > 0 samples
deterministically from `#:seed`, keyed by the token's absolute position, and is
unaffected by KV capacity or prefix reuse. `#:prefill? #f` with the same
parameters continues the session's sampled stream exactly as one longer call
would (the server's per-token decode relies on this). At temperature 0 the
other keywords are unused: the greedy path is a plain argmax, so `#:min-p`,
`#:top-p`, `#:top-k` and the penalties do not apply.

```scheme
(use-modules (sonicboom inference))

(define model   (load-model "models/gemma-4-E4B-it-Q5_K_M.gguf"))
(define session (make-session model 512))

(display (generate model session "Hello" 16))

(generate-stream model session (tokenize model "Hello") 16
                 (lambda (token chunk) (display chunk) (force-output)))
(free-session! session)
(unload-model! model)   ; or (free-model! model) if a finalizer will manage it
```

## The HTTP server (`(sonicboom serve ...)`)

A single-file GNU Artanis app over the same inference binding, with the
OpenAI chat-completions shape:

```sh
tools/run-api-server.scm            # or: PORT=8000 tools/run-api-server.scm
tools/test-api-server.sh            # curl smoke test against the real models
```

`/health`, `/v1/models`, `/v1/models/:id`, `/v1/chat/completions` (JSON and
SSE), `/v1/ws/chat` (WebSocket) and `/sonicboom/stats`.

The chat format comes from the loaded model's architecture, not from a flag:
`gemma4` renders Gemma's `<|turn>…` turns, `qwen2` renders ChatML, and a reply
ends on the model's own end-of-turn tokens. An architecture with no template is
refused at load time. `/v1/models` reports the family each model selected.

A request chooses how the reply is decoded; the same body with the same seed
repeats the reply exactly:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"gemma-4-E4B-it-Q5_K_M",
       "messages":[{"role":"user","content":"hi"}],
       "max_tokens":32,"temperature":0.8,"top_p":0.95,"seed":7}'
```

An omitted `temperature` is 0 (greedy, not OpenAI's 1.0), so a request that
says nothing repeats exactly. A sampling request that omits `seed` gets a fresh
one, reported back as the reply's top-level `seed` (`null` for greedy); a
sampled reply also has the `X-SonicBoom-Seed` header. Every reply carries a
`sonicboom` object — `fingerprint`, `replay_id`, `guarantee` — and
`--replay-store DIR` (off by default) makes stored replies replayable through
`POST /sonicboom/replay/:replay_id`, with `GET /sonicboom/history` listing
them. `top_k` is an extension; `presence_penalty`/`frequency_penalty` apply
only when `temperature` > 0 (the greedy path is a plain argmax). See
`docs/reproducible-api.md` for the fingerprint's scope and the replay store,
and `docs/serve-openai.md` §6 for the full request-field list.

`tools/test-api-server.sh` takes the GGUFs to test — defaulting to the Gemma and
Qwen files under `models/` when both are present — and runs the whole suite
once per model, so the binding is smoke-tested model-agnostically instead of
against a single file.

## Limitations

These are current facts, not policy; several are recorded as NEEDS-CORE work.

- **The C ABI binds exactly one input and returns exactly one output**
  (`capi.h:136`). A graph with several inputs — a training step, for
  instance — cannot be expressed as one executable.
- **The traced route lowers forward graphs only**, and only a subset of them:
  `matmul` (+ rank-1 `add`), `add`, `relu`, `reshape` and `reduce_mean` have a
  lowering. `sub`, `mul`, `div`, `exp`, `log`, `tanh`, `gelu`, `permute`,
  `bmm`, comparisons (`greater`/`less`/`equal`), `where`, gather/scatter,
  `concat`, `slice`, `expand` and `reduce_sum` raise. In particular a training
  step cannot be lowered: `where`/`greater` are the relu's backward mask.
- **A rank-0 result cannot be expressed** — a reduction over every axis
  lowers to `reduce_mean` + `reshape`, and the reshape of a 0-element target
  shape is rejected.
- **A graph output is always a copy the caller owns.** The C ABI frees the
  pointer the compiled entry returns (`core/src/sx/exec.cpp:389`), so an output
  that would bufferize as a *view* — a `reshape` of the input, of a parameter,
  or of a computed tensor — is copied into a fresh tensor before it is
  returned. Non-view outputs are returned as they are, with no extra copy.
- **The tracer names closed-over constants itself** (`c0`, `c2`, ...), so a
  traced graph does not carry the model's `"l1.weight"` names. Parameters are
  matched by shape and value, not by name.
- **Sampling is per token and seeded.** Temperature 0 is greedy; temperature
  > 0 samples from the C ABI's device-side candidate window (top-256, then the
  30-logit window, top-k, min-p, top-p in the order `capi.h` documents), keyed
  by `(seed, absolute position, history)`. The server's per-step decode gets the
  same stream as a one-shot decode. A backend that cannot sample (the
  `#:sampling? #f` default) still rejects an explicit sampling request with
  HTTP 400 rather than silently decoding greedily; both shipped backends sample.
- **Detokenization is not additive**: the tokenizer's space cleanup runs over
  the whole text and looks across token boundaries, so streaming must
  re-detokenize the prefix (which `generate-stream` does; that is O(tokens²)
  per call).
- **A prompt already resident in a session's KV cache is reused down to its last
  token.** `boom_llm_prefill` reuses at most `n - 1` tokens and re-prefills the
  final one, so the prefill suffix is never empty: an identical repeat of a
  prompt succeeds and reports `n_reused = n - 1`.
- **Control-token parsing is opt-in, and the server turns it on only for the
  template's own markers.** Gemma 4's turn markers are `<|turn>` and `<turn|>`
  (not the `<start_of_turn>`/`<end_of_turn>` spelling, which is not in this
  vocabulary); by default `tokenize` treats them as ordinary text, so a message
  that spells one out stays text and cannot forge a turn boundary. The chat
  template renders a *segment* list in which its own markers are `'special` and
  every message is `'text`; `tokenize-segments` parses the first and never the
  second, which is what makes the injection impossible while the markers become
  the vocabulary's single control tokens (`<|turn>` = 105, `<turn|>` = 106 —
  the same id as the model's eos). `boom_llm_tokenize` keeps its old text-only
  behaviour, byte for byte; the new flag lives in `boom_llm_tokenize_ex`.
- Python is not used anywhere in the binding.

## Tests

| test | what it covers |
|---|---|
| `tests/test-tensor.scm` | tensors, parameters, dtypes, shapes (no native library) |
| `tests/test-nn.scm` | layers, model composition, forward passes through the runtime |
| `tests/test-nn-trace.scm` | the emitted-text and traced routes agree on the same model |
| `tests/test-train.scm` | the native autograd tape and XOR training |
| `tests/test-executable.scm` | compile-once, reuse, lifetime, the cache |
| `tests/test-executable-lifetime.scm` | free racing every executable entry point; blocking, freed-state and double-release guarantees |
| `tests/test-compile.scm` | the weight store, compiled forwards, and `.def` export |
| `tests/test-trace-lower.scm` | lowering coverage, and the runtime matching the reference interpreter |
| `tests/trace/test-trace-forms.scm` | the tracer's forms and graph breaks |
| `tests/trace/test-trace-optim.scm` | DCE, constant folding and static-branch guarantees; results, cache and gradients unchanged |
| `tests/trace/test-trace-grad.scm` | every gradient rule against central finite differences, the LoRA adapter, and traced XOR convergence |
| `tests/test-inference.scm` | the LLM C ABI: golden decode, round-trips, prefix reuse, streaming, opt-in control-token parsing |
| `tests/test-e2e-export.scm` + `tests/run-e2e.sh` | train → export → an independent C++ loader |
| `tests/serve/*` | the HTTP server, over HTTP/SSE/WebSocket and as units |
