# Chat templates (experimental C API)

`make chat` builds `libtoks_chat.a` and `chat_run`. Link the archive before `libtoks.a` and the
platform math and thread libraries. This is a source build, not part of the release bundles or wheels.
See [`toks_chat.h`](../include/toks_chat.h) for signatures, native format revisions and request fields.

## Choose the model contract

- Load the checkpoint's tokenizer with `toks_load`, as for ordinary text. The chat API does not select
  a format from the vocabulary: two checkpoints sharing a tokenizer can have different prompts.
- Compile the checkpoint's Jinja source with `toks_chat_compile` (select the appropriate named template
  before compiling), or use `toks_chat_native` for the Python-defined DeepSeek and Kimi formats.
  A tokenizer or image processor without a published chat format needs a caller-provided template.
- Pass a JSON object with `messages` and the template environment, including the actual special-token
  strings, generation flag, tools, documents and model-specific options. Omission is different from
  JSON null. Supply tool schemas, not Python functions. The library does not fetch media, load Python,
  choose a system prompt or normalize requests for a serving engine.
- `toks_chat_render` returns bytes, not a NUL-terminated string. `toks_chat_encode` returns ids with
  postprocessing disabled; pass the usual added-token flags. Kimi chooses added-token policy per
  segment, so do not re-encode the flattened string. Size tokenizer scratch for the **expanded** prompt.
  Both calls return the required length with a short buffer and write only the prefix that fits.
  Negative results are errors, not lengths. Use a fixed nonzero `now` for reproducible time-dependent
  prompts. Check for unsupported template features at compile **and** render time.

## Still images

Use `toks_img_geometry` or the geometry returned by `toks_img_encode_f32` / `toks_img_encode_bf16`.
Collect `geo.n_tokens` in the order the images appear in the rendered prompt. Do not substitute the
number of patches or the padded tensor capacity. For example, Gemma 3 uses `image_seq_length`
(default 256), not the 4,096 patches of an 896 by 896 image. Kimi can configure fixed output tokens.

For a Qwen template that already emits vision start/end around each pad marker:

```c
uint64_t counts[] = {first.n_tokens, second.n_tokens};  /* two toks_img_geo values */
toks_chat_images images = {"<|image_pad|>", NULL, "<|image_pad|>", NULL, counts, 2};
toks_chat_opts opts = {0, 0, &images};
int64_t n = toks_chat_encode(chat, ctx, request, len, &opts, 0, ids, cap, scratch, &err);
```

For GLM templates with the delimiters already present, use `<|image|>` as both marker and token.
If the template emits only a begin marker, supply the delimiters as part of the replacement:

| Processor | Marker | Prefix | Repeated token | Suffix |
|---|---|---|---|---|
| Gemma 3 | `<start_of_image>` | `\n\n<start_of_image>` | `<image_soft_token>` | `<end_of_image>\n\n` |
| Gemma 4 | `<\|image>` | `<\|image>` | `<\|image\|>` | `<image\|>` |

The strings are checkpoint data, **not** properties of the resize family. For example, a standalone
CLIP, SigLIP or ViT processor does not define a language model's image sentinel or projection. Use the
paired model's token count when it projects the grid differently. Escape literal markers in user text
before rendering: every non-overlapping occurrence consumes one count, and a mismatch is an error.
The replacement is not scanned again. With `images == NULL` there is no expansion.

For native Kimi set `marker = NULL`: the renderer consumes the generated strings as `image_prompts`,
keeping each image in its own special-enabled segment. Alternatively pass explicit `image_prompts`
in the request for custom per-image formatting, never both. The text library does not link the image
library; counts can also come from an external processor.

## Checks

`make test-chat` runs the offline suites. `make chat-asan` instruments the chat implementation.
`python3 tests/chat/encode_matrix.py` requires all the `tools/ci/fetch_tokenizers.py` pins and checks
all encode flag combinations against direct text encoding. For upstream render comparisons run
`make chat` then `uv run tools/bench/chat_models.py --fetch --bin build/<platform>/chat_run`.
The manifest tracks the default template at each tokenizer revision, not unrelated templates on other
branches. Omit `--fetch` to replay from the local cache. Native formats have separate reference tests
in `tools/bench/chat_native.py`, including `--fmt k31=<Kimi-K3.1 directory>`.
On image builds, run `build/<platform>/tests/test_chat_images "$TOKS_FIXTURES"/images/configs/*.json`
to exercise additional configs. This checks geometry-to-prompt mapping, not upstream pixel parity.
