# Model definitions (`models_def/`)

All new models in SonicBoom are defined declaratively: a
`models_def/<model>/` directory holds the model topology as `.def` documents
plus a `weights.map` from store tensor names to logical weight names. The
runtime compiles and runs those definitions through the generic device graph
(`core/src/device/graph.cpp`) and the model-def compiler; no model-specific
C++ forward or pipeline code is added under `core/src/model/`.

## Hard rule

Model-specific C++ forward/pipeline code in `core/src/model/` is **forbidden
for new models**. A new model must live entirely in
`models_def/<model>/*.def` + `weights.map` and be executed through the
generic `.def` compile path. See `docs/model-definitions.md` and the
reference example `models_def/cosyvoice3/` (and `models_def/ace-music-v1-flash/`).

## Declarative `models_def/` models

| directory | model |
| --- | --- |
| `cosyvoice3/` | CosyVoice3 TTS (flow, HiFT decoder, LM) |
| `qwen2.5-0.5b/` | Qwen2.5-0.5B |
| `qwen2.5-0.5b-instruct/` | Qwen2.5-0.5B-Instruct |
| `qwen3.5-9b/` | Qwen3.5-9B |
| `qwen3.6-35b-a3b/` | Qwen3.6-35B-A3B |
| `qwen4-35b-a3b/` | Qwen4-35B-A3B |
| `ace-music-v1-flash/` | ACE-Music-V1-Flash (looped LM planner `lm.def` + `lm_prefill.def`, flow-matching DiT `dit.def`, iSTFT decoder `decoder.def`) |

## Legacy models retained in `core/src/model/`

These predate the declarative `.def` path and are retained as-is; their
migration is deferred. Do not add new model-specific C++ forward/pipeline
code there.

- GGUF LLM fast paths (decode/prefill CUDA plans, `llm_def` emit)
- `MOSS-Image` (`moss_*.cpp`)
- `Wan2.2` video
- `MMAudio` (`mmaudio*.cpp`)
- `Qwen3-TTS`
- `Ming-TTS` (`ming_tts_*.cpp`)
- `Matte` (`matte*.cpp`)
- `XLM-R` (`xlmr.cpp`)
- `LiteCA` (`liteca.cpp`)
- `Classify` (`classify*.cpp`)

The legacy music C++ files replaced by `models_def/ace-music-v1-flash/`
(`music_pipeline.cpp`, `music_dit.cpp`, `music_dit_cuda.cpp`,
`music_audio_decoder.cpp`, `music_audio_cuda.cpp`, `looped_transformer.cpp`,
`looped_transformer_cuda.cpp`) are now comment-only stubs.
