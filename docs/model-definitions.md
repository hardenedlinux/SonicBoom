# Model definitions (`.def`) and forward-mode device graphs

Status: implemented and tested. This page specifies the language-neutral model
definition format (`.def`), its canonical form, the loader that expands it into
the frozen S-Expr v0.1 IR, and the forward-mode device graphs a definition
compiles into. The conformance corpus lives in
`tests/data/def-conformance/`; `test_model_def` checks the C++ loader against
the independent reference reader `tools/def_parser.py`.

## Why a separate format

A traced Scheme function is the Guile path to a graph; it is not a file format.
A `.def` file is the same graph written as data: any language can produce or
read it without linking SonicBoom, Guile or Python, and its canonical text has
one byte sequence, so a SHA-256 identifies the model. The first real user is a
TTS flow model. A **second form** of the same idea describes a decoder: the
`llm-model` document in "LLM model definitions" below replaces the C++ model
*emitter*, not the runtime, and expands into the same recipe the architecture
code builds.

`.def` is deliberately **not Scheme**. It is a strict subset of S-expression
syntax that cannot express a program: no quote or quasiquote, no unquote, no
vectors, characters, block or datum comments, no `|sym|` escapes, no dotted
pairs, no non-ASCII outside strings. It is plain nested lists of atoms.

## Lexical layer

```abnf
def-file   = *ws form *ws
form       = list / atom
list       = "(" *ws [ form *( 1*ws form ) ] *ws ")"
atom       = string / keyword / boolean / number / symbol
string     = %x22 *( string-char / escape ) %x22
string-char= %x20-21 / %x23-5B / %x5D-10FFFF   ; any UTF-8 except " and \
escape     = "\" ( %x22 / "\" / "n" / "t" / "r" )
keyword    = ":" 1*symchar
boolean    = "#t" / "#f"
number     = [ sign ] 1*DIGIT [ "." 1*DIGIT ] [ ( "e" / "E" ) [ sign ] 1*DIGIT ]
sign       = "+" / "-"
symbol     = 1*symchar
symchar    = ALPHA / DIGIT / "_" / "-" / "." / "+" / "*" / "/"
           / "<" / ">" / "=" / "!" / "?"
ws         = *( SP / HTAB / LF / CR / FF / VT / comment )
comment    = ";" *( %x00-09 / %x0B-10FFFF ) [ LF ]
```

A number with a fraction or an exponent is a float32 literal; otherwise it is
an int64. A float literal is rounded to float32 at read time and must be
finite; an integer must fit int64. A number may not be immediately followed by
a symbol character (`1x` is not a number and not a symbol). The symbol `.` on
its own is rejected (that would be a dotted pair). Every other reader syntax is
rejected with a named error: `'`, backtick, `,`, `|`, `#(` , `#\`, `#|`, `#;`,
`[`, `]`, `{`, `}` and `\` outside a string. Raw control characters in strings
are rejected; the five escapes above are the only ones.

Input is UTF-8; invalid UTF-8, and any non-ASCII byte outside a string, is a
lexical error.

## Document schema

A file is exactly one `(model-def ...)` form:

```text
(model-def
  :version 1
  :name "<string>"
  [:params ((<symbol> <number>) ...)]
  :inputs  ((<name> <dtype> <dims>) ...)
  :outputs ((<name> <dtype> <dims>) ...)
  [:ops    ((define-op ...) ...)]
  :body    (<expr> ...))
```

- `:version` must be the integer 1.
- `:name` is a string.
- `:params` is an ordered list of unique symbols bound to integer or float
  values. A parameter may be overridden by the loader (a bucket selector); an
  integer parameter may appear wherever a shape dimension or repeat bound is
  expected.
- A dtype is one of the ten frozen names: `float32`, `float16`, `bfloat16`,
  `float64`, `int8`, `uint8`, `int16`, `int32`, `int64`, `bool`.
- A dimension is a non-negative integer literal or an integer parameter
  symbol. `(dims...)` is a list; the rank is its length.
- Input and output names are unique within their list; at least one output is
  required.
- Unknown and duplicate header keys are rejected. The header may be written in
  any order; the canonical form fixes it.

The body is a non-empty sequence of expressions. Each evaluates to a tensor or
a tuple of tensors; the last expression's value is the model result. Its number
of elements must equal the output declaration, and each element's dtype and
shape must match the declared output type. The final SSA values are renamed to
the declared output names.

## Expressions

An atom is a literal (string, number, boolean) or a symbol. A symbol resolves,
in order, to a `let`/`repeat` binding, a `define-op` parameter, a `:params`
entry, or a graph input. An attribute value may also be a list of homogeneous
literals (`(0 2 1 3)`) where parameters may stand for integers.

Special forms:

```text
(weight <name-expr> <dtype> (<dims...>))
```

Declares a weight parameter. The name must evaluate to a string; `{var}`
template substitution (below) applies to string literals. The weight becomes a
`(data :bound "<state-dict name>")` parameter in the S-Expr IR — the definition
never embeds weight bytes. The same logical weight used twice must have the
same dtype and shape; the parameter is emitted once. With a `weights.map`, the
logical name is translated to the state-dict name (see below).

```text
(prefix <string-expr>)          ; a string, for use with cat
(cat <string-or-int> ...)       ; concatenates strings and integers
```

```text
(let ((<name> <expr>) ...) <expr> ...)
```

Binds names sequentially in a new scope; the value is the last body expression.

```text
(repeat (<var> <start> <end>) (<acc> <init>) <expr> ...)
```

Unrolls `<var>` from `<start>` (inclusive) to `<end>` (exclusive), both integer
literals or integer parameters. Each iteration evaluates the body with `<var>`
bound to the iteration integer, then rebinds `<acc>` to the result. The value
of the whole form is the final `<acc>`. String literals in the iteration
undergo `{var}` substitution: `"blocks.{i}.weight"` becomes
`"blocks.0.weight"`, and `{{`/`}}` are literal braces. This is how a stack of
identical blocks is written once.

```text
(ref <tuple-expr> <index>)      ; selects one element of a tuple
(values <expr> ...)             ; packages tensors into a tuple
```

`chunk` returns a tuple; `ref` indexes it and `values` builds the output tuple.
A tuple cannot be a graph value.

`define-op` defines a reusable composite in `:ops`:

```text
(define-op <name> (<param> ...) <expr> ...)
```

A call evaluates its positional arguments (attribute keywords are not allowed),
binds them to the parameters in a new scope, and evaluates the body; the value
is the body's last expression. Composites are pure and non-recursive: a cycle
through `define-op` calls, or nesting deeper than 128, is an error. Names are
unique; calls are by value, so a composite can be used wherever an expression
is.

An operator call is `(<op> <positional-tensor> ... [:key value] ...)`:
positional tensor arguments first, then keyword attributes. An attribute value
is an atom (number, string, boolean or a parameter symbol) or a homogeneous
literal list. Attribute names are unique per call.

## Operator catalog

These are the operator names the definition loader knows and the shape rules it
enforces. A name here is accepted by the loader; whether the runtime lowers it
is a property of the lowering, and an operator the runtime does not implement
is reported at compile rather than silently miscompiled.

| Op | Inputs | Attributes | Result |
| --- | --- | --- | --- |
| `relu`, `sigmoid`, `silu`, `tanh`, `exp`, `sin`, `cos`, `sqrt`, `mish` | 1 float32 | — | same shape |
| `gelu` | 1 float32 | `approximate` = `"none"` (default) or `"tanh"` | same shape |
| `add`, `mul` | 2, same dtype | — | NumPy broadcast |
| `matmul` | 2 rank-2 | — | `[M,K]·[K,N] → [M,N]` |
| `bmm` | 2 rank-3 | — | `[B,M,K]·[B,K,N] → [B,M,N]` |
| `gemm` | 2 or 3 rank-2 | `transA`, `transB`; optional bias over N or M·N | `[M,N]` |
| `reshape` | 1 | `dims` (one `-1` allowed) | element count preserved |
| `permute` | 1 | `dims` permutation | permuted shape |
| `slice` | 1 | `starts`, `ends`, `axes` (default leading axes) | cropped shape |
| `concat` | ≥1 | `axis` (default 0) | summed along axis |
| `softmax` | 1 | `axis` (default -1) | same shape |
| `layer_norm` | 1–3 (`x`, scale, bias) | `axis` (default -1), `epsilon` | same shape |
| `rms_norm` | 1–2 (`x`, scale) | `axis`, `epsilon` | same shape |
| `embedding` | indices (int32/int64), table `[rows,dim]` | — | `indices.dims + [dim]` |
| `conv1d` | `[B,C,L]`, `[O,C/groups,k]`, optional bias `[O]` | `stride`, `padding`, `dilation`, `groups`, `compensated` | `[B,O,Lout]` |
| `conv2d` | `[B,C,H,W]`, `[O,C/groups,kH,kW]`, optional bias `[O]` | `stride`, `padding`, `dilation` (integer or `(H W)` pair), `groups` | `[B,O,Hout,Wout]` |
| `conv_transpose2d` | `[B,C,H,W]`, `[C,O/groups,kH,kW]`, optional bias `[O]` | `stride`, `padding`, `output_padding` (integer or `(H W)` pair), `groups` | `[B,O,Hout,Wout]` |
| `gdn_recurrence` | 7 float32: `qn`,`kn` `[T,hk·dk]`, `v` `[T,hv·dv]`, `beta_raw`,`a_raw` `[T,hv]`, `a_log`,`dt_bias` `[hv]` | `key_heads`, `value_heads`, `key_dim`, `value_dim` | `[T,hv·dv]` |
| `pad` | 1 | `pads` (2·rank non-negative), `value` | constant-padded shape |
| `repeat_interleave` | 1 | `repeats` (>0), `axis` (default 0) | axis × repeats |
| `chunk` | 1 | `chunks` (>0), `axis` (default 0) | tuple, ONNX split sizes |
| `l2_normalize` | 1 | `axis` (default -1), `epsilon` | same shape |
| `scale` | 1 | `factor` | same shape |
| `add_bias` | 2 (`x`, bias) | — | same shape as `x` |
| `elu` | 1 float32 | — | same shape (`x > 0 ? x : expm1(x)`) |
| `sub`, `div`, `greater`, `remainder` | 2, same dtype | — | NumPy broadcast; `greater` yields 0/1 and `remainder` follows `torch.remainder` |
| `clamp` | 1 float32 | `min`, `max` | same shape, NaN-propagating |
| `cumsum` | 1 float32 | `axis` (default -1) | same shape, inclusive prefix sum |
| `stft` | `x` `[B,L]`, basis `[n_fft+2, n_fft]` | `n_fft` (even), `hop` | `[B, n_fft+2, 1 + L/hop]`, centre reflect padding |
| `overlap_add` | frames `[B,TT,n]`, window `[n]` | `hop` | `[B,1,hop·(TT−1)]` |

`conv1d` computes `Lout = (L + 2·padding − dilation·(k−1) − 1) / stride + 1`.
`conv2d` is grouped NCHW cross-correlation:
`Hout = (H + 2·pH − dH·(kH−1) − 1) / sH + 1` (likewise `Wout`); a spatial
attribute given as one integer applies to both axes and `(H W)` gives the pair.
`conv_transpose2d` is the grouped NCHW transposed form (dilation 1) with weight
`[C, O/groups, kH, kW]` and
`Hout = (H−1)·sH − 2·pH + (kH−1) + oH + 1`, where `output_padding` `o` must be
smaller than `stride`; extra rows/cols carry the bias only. `gdn_recurrence`
runs the gated delta-rule recurrence over `T` positions, one state per
value head: `beta = sigmoid(beta_raw)`,
`decay = exp(−exp(a_log)·softplus(a_raw + dt_bias))`, with the output scaled by
`1/sqrt(key_dim)`; `value_heads` must be a multiple of `key_heads`.
`compensated` (default 0) runs the direct FP32 kernel with Kahan compensation:
one accumulator per output element in the same ascending `(channel, tap)`
order, never the TF32 tensor-core path. It is the escape hatch for a
convolution whose stored weights make plain FP32 summation miss the accuracy
its consumer needs (the HiFT F0 predictor's dilated convs).
`pad` lists a begin and an end for every axis, begins first (`(0 1 0 2)` pads a
rank-2 tensor by 1 at the start and 2 at the end of axis 1). `chunk` mirrors
ONNX `Split` with `chunks` outputs: the chunk size is `ceil(dim/chunks)` and
later chunks may be short.

## `weights.map`

Weight bytes live in a separate store (safetensors or GGUF). `weights.map`
translates between the logical names a definition uses and the state-dict names
the store contains:

```text
# state-dict name <TAB> logical name
model.flow.blocks.0.attn.to_q.weight<TAB>blocks.{i}.attn.to_q.weight
```

One mapping per line; `#` starts a comment. Blank lines are ignored. State-dict
names and logical names are each mapped once. A logical name with no entry is
used unchanged, so a definition whose names already match the state dict needs
no map. The map is applied when a `weight` form is expanded, before the bound
parameter is created.

## Canonical form

`model_def_canonicalize` (and `tools/def_parser.py --canonical`) validates the
definition completely — including expansion, so a model that cannot be built
has no canonical text — and emits:

- one `(model-def ...)` form with the fixed header order `:version`, `:name`,
  `:params`, `:inputs`, `:outputs`, `:ops`, `:body` (absent optional keys are
  omitted);
- two-space indentation and single spaces; a form is kept on one line when it
  fits in 76 columns and otherwise broken with its head symbol first and one
  item per line at the next indent;
- the shortest decimal float32 literal that reads back as the same float32,
  written in fixed notation when its decimal exponent is in [−4, 6) and in
  `m e±NN` scientific notation otherwise, with `0.0`/`-0.0` for zeros;
- `\n` line endings (a `\r\n` input is read, never emitted) and one trailing
  LF;
- no comments, and the header keys and atoms normalized by the rules above.

Two readers of the same model therefore produce byte-identical text. The C++
and Python readers are checked against each other and against the expected
corpus on every valid and invalid file.

## Loading a definition

The core entry point is `sonicboom/sx/model_def.h` (pure C++23; no CUDA,
Layer 1, Guile or MLIR header):

```cpp
std::expected<std::string, sx::Error>
model_def_parse_json(std::string_view def_text);
std::expected<std::string, sx::Error>
model_def_canonicalize(std::string_view def_text);
std::expected<sx::Document, sx::Error>
model_def_expand(std::string_view def_text,
                 std::string_view param_overrides,
                 std::string_view weights_map_text);
```

`param_overrides` is empty or a `.def` list `((name value) ...)` that replaces
or adds `:params` entries — for example `((T 448))` selects a bucket without
rewriting the file. The result is an ordinary S-Expr v0.1 document: compile it
with `boom_compile`/`boom_compile_device_ex`, bind weights by name, and run it
like any other document.

The C ABI additions are append-only:

- `boom_model_def_expand(def, def_len, weights_map, map_len, overrides, &doc, &err)`
  returns a `boom_document` handle; `boom_model_def_canonicalize(...)` writes
  canonical text with the same two-call sizing as `boom_llm_detokenize`.
- Both work identically in CPU-only and CUDA builds.

From Guile, `(sonicboom compile)` exposes `export-model-def`: it traces a
forward function and writes its `.def` text (a weights map is optional), so a
graph developed in Scheme can be saved, diffed and reloaded by any language.
`bindings/python/sonicboom_poc.py` is a proof of concept that loads a `.def`
through the C ABI; the official binding remains Guile.

## Forward-mode device graphs

A **forward-mode device graph** is one traced or loaded function compiled into
an acyclic inference graph and executed node by node on the GPU. It is the same
machinery as the training device graph (`DeviceGraph`), in the other mode:

- the graph is lowered Blade → Boom IR and run through the **Forward** pass
  phase (dead-node elimination, then buffer reuse) instead of the Training
  phase;
- its weights are not inlined: each is a `(data :bound "<name>")` constant
  parameter, recorded by name at compile and resolved from a **weight store**
  before the first run (a `.def` weight becomes exactly such a parameter);
- CUDA-graph capture of the node launches is **on by default** per compiled
  shape;
- the executable owns its device memory, and the weight store owns the weight
  buffers that every executable bound to it shares.

Nothing in this path changes the training mode: a training graph compiles and
runs exactly as before (its tests and goldens are the guard).

### The weight store

A weight store maps one file once and supplies its named tensors to compiled
graphs:

- **safetensors** (the PyTorch/TTS world) and **GGUF** (the LLM world). `auto`
  detects GGUF from its magic and reads anything else as safetensors; an
  explicit format that the file is not is an error.
- A graph reads **float32** weights. An f32 entry is supplied as stored; f16,
  bf16 and f64 entries are converted on the host when the store is opened with
  `convert-to-f32`. A quantized GGUF entry (`Q4_K`, `Q6_K`, …) cannot be
  supplied to a float32 graph and is reported by name and type when a graph
  asks for it.
- Each weight is uploaded to the device **on first use** and cached in the
  store, so several graphs bound to one store — a flow step, a vocoder chunk,
  a language-model head — upload the weights once and share them.
- The store may be freed before the executables: an executable keeps the store
  (and its device buffers) alive itself.

### The host compute surface

From C, a Forward-mode graph is compiled with `boom_compile_device_ex(doc,
1, ...)` and its weights bound with `boom_executable_bind_weights`. From
Guile, the traced path is:

```scheme
(use-modules (sonicboom compile)
             (sonicboom trace symbolic))

(define model (load-model "flow.safetensors"))

(define (dit-step x w)
  (let* ((h (matmul x (w "blocks.0.attn.to_q.weight" 'float32 '(64 64))))
         (h (matmul h (w "blocks.0.ff.down.weight" 'float32 '(128 64))))
         (b (w "blocks.0.ff.down.bias" 'float32 '(1 64))))
    (relu (add h b))))

(define fwd (compile-forward model
                             '((x float32 (2 64)))
                             dit-step
                             #:backend 'auto))
(fwd (make-ctensor 'float32 '(2 64) (make-list 128 0.5)))
```

`compile-forward` calls `dit-step` once, on symbolic tensors:

- one symbolic tensor per `inputs` entry, in order, then a **weight accessor**
  `w` last: `(w NAME DTYPE SHAPE)` returns the symbolic parameter for the
  weight `NAME` in the store, with the given dtype and shape. Ask for the same
  name again with the same shape and you get the same parameter; asking with
  another shape or dtype is an error, because one name denotes one stored
  tensor. Only float32 weights are supplied.
- The function must return a symbolic tensor or a list of them. It must not
  branch on a tensor value (`bool` on one): a data-dependent branch cannot be
  one forward graph, and is reported.

The result is an ordinary procedure taking one ctensor per input and returning
the output tensor, or the list of outputs in return order. Runs of one compiled
forward are serialized; different compiled forwards may run concurrently.

`#:backend` selects `'device` (requires a CUDA build), `'cpu` (the interpreter,
always available) or `'auto` (device when the loaded library has CUDA). Both
backends bind the **same** weights from the same file: the device uploads them,
the CPU interpreter copies them from the store's host bytes.

`compiled-forward-memory-stats` reports the device memory a compiled forward
holds — activation slots (the buffer-reuse assignment), bound weights (owned by
the store), scratch, and their sum — as an alist. A CPU forward reports zero.

The compiled forward owns its native executable: a GC guardian releases it when
the procedure is collected, `free-compiled-forward!` releases it explicitly
(idempotent; later runs raise), and `reap-compiled-forwards!` releases
collected ones. `load-model` has the matching `free-weights!` and
`reap-weights!`.

### Shapes and buckets

Shapes are static per executable. A variable-length input is handled by
**buckets** — the length rounded up to a compiled size — with the caller
passing the valid length explicitly, usually as a mask input the graph applies
(its meaning is the model's). Compiling one graph per bucket against one store
is the supported pattern; the mask is what makes the padding harmless, and the
test of a bucket is that the same input at two buckets gives bit-identical
valid regions, with capture on and off. A `.def` expresses this directly: its
shape parameters select the bucket through `param_overrides` (`((T 448))`),
and its mask input carries the valid length. If a model cannot express that
mask (its attention would read the padded keys), the bucket sizes are a
correctness choice, not a packing trick: compile only the sizes the model
supports.

### CosyVoice3 HiFT vocoder (`hift.def`)

`models_def/cosyvoice3/hift.def` is the CosyVoice3 HiFT vocoder as a forward
graph: the F0 predictor (dilated `conv1d` with `compensated`), SineGen2 (the
sine source plus its harmonic merge), three `repeat_interleave` + `conv1d`
upsampling stages, three Snake/leaky-ReLU residual blocks, and the iSTFT. It
loads, compiles and binds exactly like any other definition; its weight store
is produced offline by `models_def/cosyvoice3/convert_hift_pt.py`.

The noise is an **input**. SineGen2 multiplies a random unvoiced noise buffer
into its source; the definition takes that buffer as a tensor input `noise`
instead of drawing random numbers, so the `.def` path is deterministic by
construction and two runs of the same inputs are byte-identical. The
`rand_ini` initial-phase buffer does not affect the causal path. The constant
spectra the two transform ops consume (`hann16`, the real `stft` basis and its
inverse) and the Snake alphas are appended to the store by the converter as
ordinary weight tensors, so the definition contains no computed constants.

The two transforms are plain operators over those constants: `stft` is a
matrix product of each reflect-padded frame against the analysis basis, and
`overlap_add` is the windowed, frame-ascending sum divided by the squared
window envelope — one owner per output sample, no atomics. The vocoder is
usually run on the mel the Flow `.def` produces; feeding that mel through
`hift.def` reproduces the reference waveform within the waveform tolerance
(SNR ≥ 35 dB against PyTorch CUDA).

## LLM model definitions

A decoder `.def` replaces the model **emitter**, not the runtime. Today a C++
emitter builds the Boom IR program (decode, verify and prefill phases) from the
GGUF config; with a definition the loader expands it into the same **recipe**
(`model/recipe.h`) and the same emitter writes the same program. KV cache,
prefix reuse, chunked/layer-major prefill, speculative verify, capture, the
expert pool and every CLO pass are runtime and run unchanged on the result.

A decoder document is a separate, closed form — it is not the forward-graph
`model-def` above and shares only the S-expression lexical layer:

```text
(llm-model
  :version "1"
  :name "<string>"
  :config ((<name> <value>) ...)
  :schedule ((<name> <value>) ...)
  :blocks ((<kind> :<key> <weight-name> ...) ...))
```

`;` starts a line comment, as in every `.def`. Unknown header keys, config
names, schedule names, block kinds and block keys are rejected; each name may
appear once.

### Config block

The config block is the architecture's numbers, read from GGUF metadata. A
value is a literal integer, float or boolean, or one of:

| form | meaning |
| --- | --- |
| `(meta "key")` | the metadata value; an absent key is an error |
| `(meta "key" <literal>)` | the metadata value, or the default when absent |
| `(tensor-dim "name" <axis>)` | a GGUF tensor's dimension, GGUF order (axis 0 is fastest-moving) |
| `(inv-sqrt <config-name>)` | `1/sqrt(x)` computed in float32, for an attention temperature |

A config name declared later may not be referenced earlier. Float values are
rounded through float32, matching the C++ config fields; a recipe value that
the C++ side computes in float (the attention temperature) is computed the same
way, so the emitter's attributes are bit-identical.

| name (kind) | meaning |
| --- | --- |
| `width`, `vocab`, `context-length`, `block-count` (int, required) | residual width, vocabulary, context, trunk blocks |
| `scale-embedding`, `per-layer-input`, `final-logit-softcap`, `tied-head` | Gemma-style embedding scale, per-layer input width, logit softcap, tied head |
| `shared-kv-layers` (int, 0) | trailing blocks that read another block's KV cache |
| `heads-q`, `heads-kv`, `head-dim`, `window` (int, 0) | attention geometry; `window` 0 is full causal attention |
| `rotary-dims` (int, 0) | rotated values per head; 0 is the whole head |
| `qk-norm`, `v-norm`, `output-gate` (bool, false) | per-head Q/K norm, unit-weight V norm, gated attention output |
| `post-mixer-norm`, `post-ffn-norm` (bool, false) | a norm between a sub-layer and its residual |
| `score-scale` (float, 1.0) | multiplies the attention scores; the recipe multiplies it by the model's YaRN magnitude term |
| `activation` (`silu` \| `gelu-fp16`, silu) | the feed-forward gate |
| `feed-forward-length` (int, 0) | the dense feed-forward width |
| `gdn-heads-k`, `gdn-heads-v`, `gdn-head-dim`, `gdn-conv-kernel` (int, 0) | gated DeltaNet geometry |
| `experts`, `experts-used`, `expert-ff`, `shared-expert-ff` (int, 0) | mixture of experts; no shared expert when `shared-expert-ff` is 0 |
| `expert-weight-scale` (float, 1.0) | multiplies the router's weights |
| `gdn-output-gate` (`silu` \| `sigmoid`, silu) | the recurrent output gate's nonlinearity |
| `hc-mult`, `hc-low-rank` (int, 0) | hyper-connection residual streams and low-rank gate width |
| `ple-head-dim`, `ple-ngram`, `ple-heads-per-ngram`, `ple-conv-kernel`, `ple-eos-token` (int, 0) | per-layer token embedding geometry |
| `ple-layer-multipliers`, `ple-head-offsets`, `ple-head-vocab-sizes` (integer list) | PLE hash multipliers and per-head table ranges, from a metadata array |
| `indexer-heads`, `indexer-key-length`, `indexer-top-k`, `indexer-pool`, `indexer-rotary-dims` (int, 0) | QSA indexer geometry; `indexer-pool` is the key pooling ratio |

The block geometry follows from these numbers exactly as the architecture
recipes derive it: attention `q.out` is `heads-q*head-dim`, doubled when
`output-gate` is set, `k`/`v` are `heads-kv*head-dim` wide, the output
projection is `heads-q*head-dim` wide; gated DeltaNet has `heads-k*head-dim`
keys, `heads-v*head-dim` values, a `2*keys+values` QKV projection, `heads-v`
beta and alpha rows; a dense feed-forward is `width → feed-forward-length →
width`; experts are `width → expert-ff → width`.

### Layer-type schedule

`(interval n)` (the architecture's full-attention interval) and/or
`(recurrent-layers <flags>)`, where `<flags>` is `(meta "key")` — a GGUF
boolean or integer array — or a literal list of `#t`/`#f`. Every block is a
**recurrent** (gated DeltaNet) block unless it is a full-attention block. An
explicit array wins, and entries past `block-count` are ignored: a file whose
array covers its multi-token-prediction blocks still describes only the trunk.
Without an array, block `i` (1-based) is recurrent when `i % n != 0`; with
neither, every block attends. `(ple-layers <indices>)` names the blocks that run
the per-layer token embedding: either an integer metadata array or a literal
list of block indices (0-based).

### Block forms

Exactly one feed-forward form (`ffn-dense` or `ffn-moe`) and one `head` are
required. The `gdn` form is required when the schedule has recurrent blocks,
the `attention` form when it has attending blocks. Each key names a logical
weight the block reads; the logical name is resolved through `weights.map`.

| form | key → weight slot |
| --- | --- |
| `attention` | `:norm`→AttnNorm, `:q`→AttnQ, `:k`→AttnK, `:v`→AttnV, `:out`→AttnOutput, `:q-bias`→AttnQBias, `:k-bias`→AttnKBias, `:v-bias`→AttnVBias, `:q-norm`→AttnQNorm, `:k-norm`→AttnKNorm, `:indexer-q`→IndexerQProj, `:indexer-k`→IndexerKProj, `:indexer-q-norm`→IndexerQNorm, `:indexer-k-norm`→IndexerKNorm |
| `gdn` | `:norm`→AttnNorm, `:qkv`→GdnQkv, `:gate`→GdnGate, `:beta`→GdnBeta, `:alpha`→GdnAlpha, `:out`→GdnOut, `:conv`→GdnConv, `:dt`→GdnDt, `:decay`→GdnA, `:state-norm`→GdnNorm |
| `ffn-dense` | `:norm`→FfnNorm, `:gate`→FfnGate, `:up`→FfnUp, `:down`→FfnDown |
| `ffn-moe` | `:norm`→FfnNorm, `:router`→ExpertRouter, `:gate`/`:up`/`:down`→ExpertGate/Up/Down, `:shared-gate`/`:shared-up`/`:shared-down`→SharedGate/Up/Down, `:shared-gate-in`→SharedGateIn |
| `hc` | `:attn-norm`→HcAttnNorm, `:attn-down`→HcAttnDown, `:attn-inject`→HcAttnInject, `:attn-up`→HcAttnUp, `:ffn-norm`→HcFfnNorm, `:ffn-down`→HcFfnDown, `:ffn-inject`→HcFfnInject, `:ffn-up`→HcFfnUp (one shared form, applied to every block) |
| `ple` | `:key`→PleKey, `:value`→PleValue, `:norm-key`→PleNormKey, `:norm-query`→PleNormQuery, `:norm-conv`→PleNormConv, `:conv`→PleConv1d, `:table`→PleTable (model-level) |
| `head` | `:weight`→Output, or TokenEmbd when `tied-head` is set; optional `:hc-norm`→HeadHcNorm, `:hc-down`→HeadHcDown, `:hc-up`→HeadHcUp (all three together) |
| `mtp` | `:eh-proj`→MtpEhProj, `:enorm`→MtpEnorm, `:hnorm`→MtpHnorm, `:hc-head-norm`→MtpHeadHcNorm, `:hc-head-down`→MtpHeadHcDown, `:hc-head-up`→MtpHeadHcUp (all six) |

The `gdn` block's `:norm` is the block's pre-mixer norm; `:conv`, `:dt`,
`:decay` and `:state-norm` are the scan's f32 side inputs. A `qk-norm` config
needs `:q-norm` and `:k-norm`; a model with attention biases names
`:q-bias`, `:k-bias` and `:v-bias`, each an f32 vector as wide as its
projection's output; `shared-expert-ff > 0` needs the four shared
keys. In a mixture of experts the router and the routed experts are one weight
per block and one view per expert (the loader splits stacked tensors), so the
form names them once.

The `hc` form adds hyper-connections around every block: when it is present
the `:norm` keys of `gdn`, `attention`, `ffn-dense` and `ffn-moe` are optional
and absent (the block's pre-mixer norm is the hyper-connection norm instead).
The `attn-down-inject`-style split tensors are named twice in `weights.map`
(`:attn-down` and `:attn-inject` map to the same GGUF tensor; the loader slices
each slot by its width). The `indexer-*` keys must be given together, and
`gdn-output-gate` selects between `silu` and `sigmoid` for the recurrent
output gate. A `ple` form with `ple-layers` in the schedule needs the `hc`
form's residual streams; the table slot is the model-level `PleTable` (a
host-mapped view, never uploaded whole by the engine). The optional `mtp` form
describes a multi-token-prediction tower past the trunk: its block runs at
layer `block-count` through the `attention` (with indexer), `hc` and
feed-forward forms, owns the KV cache slot one past the trunk's, and feeds
per stream through `eh_proj` of `enorm(token embedding)` and `hnorm(hidden)`.
It requires an MTP tower in the file and the `hc` form.

### The output head and what stays outside

`head` names the lm-head weight: the untied `Output` projection, or the token
embedding when the model ties them (`tied-head`). In the tied case `:weight`'s
name is documentation only: the expander binds the head to the token embedding
and does not resolve the slot's tensor. The logits pass through the softcap
when `final-logit-softcap > 0`.

The tokenizer, chat template and generation defaults do **not** enter the
graph: they stay in the GGUF tokenizer metadata and the model's README, keyed
by the same model name. A definition starts at token ids and ends at logits.

### `weights.map` for a decoder

The syntax is the one above; `{i}` in a state-dict name is the block index.
Every logical name a block form uses must resolve (unchanged when unmapped) to
an existing GGUF tensor for every block that selects that form, and the tensor's
shape must match the geometry the config implies — quantized dims in GGUF order
or an f32 element count. A mismatch names the layer, the logical name, the
resolved tensor and both shapes.

### Loading

`models_def/<model>/model.def` is the conventional location, with its
`weights.map` beside it. The C++ path stays the default; a definition is opt-in:

```text
SONICBOOM_MODEL_DEF=<file.def>     a definition file
SONICBOOM_MODEL_DEF=<directory>    model.def inside it
SONICBOOM_MODEL_DEF=auto           models_def/<normalized general.name>/model.def,
                                   searching the working directory upward
```

The loader expands the document after the model's config and weights are
loaded, and stores the result as the model's recipe. An expansion failure fails
the load with the definition's line and the disagreement. The reference model
is `models_def/qwen3.6-35b-a3b/`, whose expansion is checked field for field
against the C++ recipe and whose plans, token streams, pool sizes, speculative
and prefix-reuse paths are checked identical to the C++ path.
`models_def/qwen2.5-0.5b-instruct/` covers a dense Qwen2 with bias on the Q/K/V
projections and the lm head tied to the token embedding. `models_def/qwen4-35b-a3b/` is the Qwen4 definition (`general.architecture =
qwen4exp`), selected automatically like Qwen3.5's. `models_def/qwen2.5-0.5b/`
is the engine-bridge definition for the same family: a merged fine-tune's GGUF
materializes the tied head as `output.weight`, and `SONICBOOM_MODEL_DEF`
pointing there lets the LLM engine serve it. `test_llm_def` checks both when
`SONICBOOM_QWEN05_GGUF` and `SONICBOOM_QWEN05B_GGUF` name a Qwen2.5-0.5B
checkpoint.

### Conformance corpus

`tests/data/def-conformance/llm/valid/` and `.../invalid/` hold decoder
documents checked by `test_llm_def` through `llm_def_check`: the top-level form,
the header, every config name and value form, the schedule forms, the block
kinds and keys, and the required-form rules — all without a model file. A full
expansion (metadata lookups, weight resolution, geometry) runs against a loaded
model, which the test does when `SONICBOOM_QWEN36_GGUF` or
`SONICBOOM_QWEN05_GGUF` is configured.

## Errors

A load reports, with the names involved:

- a lexical or syntax error at its line and column;
- an unknown or duplicate header key, a missing required key, an invalid dtype
  or version, a duplicate name, a shape dimension that is not a parameter;
- an unknown symbol or operator, a `define-op` called with the wrong arity or
  recursively, an unknown template variable, a repeat bound that is not an
  integer, a `weight` used with two types;
- a body result whose count, dtype or shape does not match `:outputs`.

A compile reports, with the names involved:

- a weight the store lacks (`weight '…' is not in '<file>'`);
- a stored shape that differs from the graph's, naming both shapes, and a
  stored type the float32 graph cannot read, naming the type;
- an f16/bf16/f64 store opened without `convert-to-f32`;
- an input name reused by a generated value, a duplicate input name, an
  undeclared value the graph reads, and a data-dependent branch.

## C ABI summary

The layer-2 API stays free of CUDA and Layer 1 implementation types; the additions are
new entries in `capi/include/sonicboom/capi.h`:

- `boom_model_def_expand`, `boom_model_def_canonicalize` — the `.def` loader
  and canonicalizer above.
- `boom_compile_device_ex(doc, inference, …)` — compile a device graph in either
  mode; `inference = 0` is exactly `boom_compile_device`.
- `boom_weights_open`, `boom_weights_free` — open/close a weight store.
- `boom_weights_data_f32`, `boom_weights_tensor_info` — a borrowed host f32
  view of a weight (how the CPU fallback binds) and the stored type/shape/bytes
  of an entry (how a caller checks a graph's weight before binding).
- `boom_executable_bind_weights` — bind every external weight of an inference
  executable by name.
- `boom_executable_set_capture` — turn CUDA-graph capture on or off (inference
  graphs default on).
- `boom_executable_memory_stats` — the per-executable memory breakdown above.

Weights are bound through the same `boom_run_multi` entry as any other
executable; an inference graph is bound by name through `boom_input_name_at` /
`boom_output_name_at`, exactly as a training graph is.
