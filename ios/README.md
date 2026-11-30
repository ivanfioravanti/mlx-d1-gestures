# d1 gestures on iPhone and iPad

The same decision as the Mac page, on the device: the front camera in, hand gesture and facial expression out, with
d1-2B on Core AI (the Neural Engine by default, or the GPU) or on MLX (the GPU). No Python and no server: the pixels,
the model and the readout are all Swift, and no frame leaves the device.

Requires iOS / iPadOS 27, Xcode 27 and [XcodeGen](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`),
and a real device: Core AI is not in the Simulator. The model is 3.1 GB, so a recent Pro iPhone or an M-series iPad.

```bash
cd ios/D1Gestures && xcodegen generate && open D1Gestures.xcodeproj
```

Pick your team under Signing & Capabilities and run it on the device, in landscape or portrait (in portrait d1 sees
the frame letterboxed into its 16:9 input, so hands and faces are smaller to it). The first launch downloads the
Neural Engine model from [Hugging Face](https://huggingface.co/ivanfioravanti/d1-2B-gestures-CoreAI) (3.3 GB, keep the
app open), and the first start on the Neural Engine compiles it (a few minutes on an iPhone or iPad); the compile is kept
in Application Support (`cachePolicy: .persistent`, not the purgeable Caches default), so later starts take seconds
until the next iOS update. The Neural Engine is the default; the GPU is one tap away and downloads its own model the first time.

The third backend, **MLX GPU**, runs the whole pass in [MLX Swift](https://github.com/ml-explore/mlx-swift) on the GPU:
the vision tower and projector (fp16) and all 24 text layers and the readout (8-bit), on
[LiquidAI/d1-2B-MLX-8bit](https://huggingface.co/LiquidAI/d1-2B-MLX-8bit)'s own `model.safetensors`, the weights
mlx-vlm runs on the Mac. No Core AI model is loaded with it. The first tap downloads that file (2.2 GB, once) into
Application Support; the token embeddings in it stay on disk (the prompt comes embedded), so about 1.9 GB goes to the
GPU. Nothing to compile: it starts in seconds. On an M5 Max (Release) a decision takes about 66 ms, against about 184 ms
for the Core AI Neural Engine pieces, with MLX's own answers to rounding (probabilities within 0.006, box edges within
0.001). Not measured on an iPhone or iPad yet.

The Neural Engine model comes in 4 pieces (`d1_ane_prompt_split_fp16/part0…3.aimodel`, run in order, the LM stream
passed from one to the next): iOS's Neural Engine compiler fails on the whole 3.1 GB function ("Could not retrieve data
from weight file") and Core AI then quietly runs it on the GPU. On the Mac the pieces run as fast as the whole (181 ms);
on an iPad Pro M5 they compile in about 4.5 minutes the first time and then decide in about 230 ms (GPU: about 205 ms); on an iPhone 18 Pro about 170 ms
while cool, slower as it warms up. Tap Hand or Face to hide its box and its decision.

The questions are not in the models: the app bundles their prompt inputs (`D1Kit/Sources/D1Kit/prompt/`, made by
`coreai/export_app.py` from `QUESTIONS`). To ask something else, edit `QUESTIONS` (decide.py and coreai/questions.py),
run `export_app.py`, update the labels in `D1GesturesApp.swift` and rebuild; the models stay the same as long as the
prompt fits (640 tokens, 16 answer slots, 1152 readout tokens).

## Teach d1 (on the device)

Open **Teach d1** under the answers to train a LoRA on the phone itself, as the Mac page's Teach d1 live does:

- **New thing**: type its name, hold it up to the camera, and capture frames with it (**+ With it**, **×8** for 8 frames in
  1.6 s while you vary angle and distance) and without it (**+ Without**: other things held up, the empty scene), at
  least 2 of each, up to 30.
  **Train LoRA**, and d1 answers a new yes/no for it, with its box labelled with the name you typed.
- **Sharpen a choice**: pick Hand or Face and one of its options, capture frames of it and of anything else, and train.

The **LoRA** button next to the engine picker then switches it on and off live. **Reset** goes back to the default
questions on Core AI alone.

How it works: the Neural Engine runs the first two of its four pieces (vision and text layers 0–12) and hands the
stream to MLX on the GPU, which runs layers 13–23 and the readout. Only those 11 layers learn: a rank 8 LoRA on their
projections, as decide.py trains it on the Mac (alpha 16, AdamW 2e-4 with warm-up and cosine decay, gradients over 4
frames, clipped at 1, 5 epochs). Each captured frame goes through the Neural Engine once, and training only touches
the layers above it. After training every decision takes the same route, the LoRA on or off. MLX runs the 8-bit layers
of [LiquidAI/d1-2B-MLX-8bit](https://huggingface.co/LiquidAI/d1-2B-MLX-8bit): opening Teach the first time downloads just
those tensors from that repo (0.7 GB, HTTP range requests, `TopWeights`), into Application Support.

A new thing is asked by the name you type, as the Mac asks it: "Is there a <name> visible in the image?" and "Where is
the <name>?". Base d1 finds its box where it can, and that box is what the LoRA learns; a frame where base d1 finds no
box teaches no box. The question set (`teach(name)` in coreai/questions.py: the default questions minus the hand box,
plus those two) fits the export, at most 612 of its 640 prompt tokens, so the models are the same. The app bundles
that set once per name length, 1 to 8 tokens, with a placeholder name (`prompt_teach1…8/`, `d1_teach1…8.json`, from
`export_app.py`), and splits the name with d1's own tokenizer (`Tokenizer` in `Name.swift`, from `tokenizer.bin`); the
name's token embeddings (8 KB each) come from the fp16 table in
[ivanfioravanti/d1-2B-gestures-CoreAI](https://huggingface.co/ivanfioravanti/d1-2B-gestures-CoreAI) with HTTP range
requests the first time a name is used, kept in Application Support, and take the placeholder's place: the prompt is
the one Python makes for that name, bit for bit. A name longer than 8 tokens is refused (a few words fit). Teach needs the
Neural Engine model or MLX; on the Core AI GPU model the panel offers to switch. On MLX the layers 0–12 run in MLX too
(the same stream, nothing more to download), and the training above them is the same; on an M5 Max 8 frames take 0.4 s
to read and 3.7 s to train, and a decision 63 ms with the LoRA off, 86 ms with it on.

On an M5 Max (Release): 8 frames train in about 4 s; a decision takes about 150 ms (Neural Engine to layer 12 about
113 ms, MLX layers 13–23 about 30 ms). Not measured on an iPhone or iPad yet.

- `D1Kit/`: the Swift package, for iOS and macOS. `Frame` turns a picture into the model's input exactly as the Qwen3-VL
  processor does (PIL's bicubic, ported bit-exact), `D1` runs the .aimodel (or its pieces) with the bundled prompt
  inputs, and `Layout.readout` is mlx-vlm's readout (choices, boxes, calibration) on the logits, driven by `d1.json`. `Top` is
  the text layers and the readout in MLX, `Vision` the vision tower and projector in MLX (with them, layers 0–12),
  `Teach` the training, `TopWeights` the top layers' download, `Name` a new thing's name in its questions.
- `D1Gestures/`: the SwiftUI app (`project.yml`; the Xcode project is generated, not committed).

The entitlements ask for the increased memory limit and extended virtual addressing, for the 3.1 GB of weights. A
personal (free) team may not be able to sign them.

## Tests (on the Mac)

```bash
cd coreai && .venv/bin/python export_app.py      # d1.json, and the fixtures: MLX's logits, pixels and answers
cd ../ios/D1Kit && swift test                     # readout and pixels against mlx-vlm, exact
D1_MODEL=../../coreai/out/d1_ane_prompt_split_fp16 D1_COMPUTE=neuralEngine swift test -c release -Xswiftc -enable-testing
```

The last one runs picture → Swift pixels → Core AI → Swift readout against MLX end to end, with parity.py's gate.

Teach's tests need MLX's Metal shaders, which `swift test` does not build, so they run with xcodebuild (the first run
downloads the top layers to `coreai/out/d1_top_8bit.safetensors`):

```bash
cd ios/D1Kit && TEST_RUNNER_D1_MODEL=$PWD/../../coreai/out/d1_ane_prompt_split_fp16 \
  TEST_RUNNER_D1_MLX=$(ls ~/.cache/huggingface/hub/models--LiquidAI--d1-2B-MLX-8bit/snapshots/*/model.safetensors) \
  xcodebuild test -scheme D1Kit -destination platform=macOS -configuration Release ENABLE_TESTABILITY=YES
```

`D1_MLX` (the whole MLX model.safetensors, `hf download LiquidAI/d1-2B-MLX-8bit`) adds the MLX backend: the parity
frames against MLX end to end (same choices, probabilities within 0.05, box edges within 0.03), and every Teach test
again with layers 0–12 in MLX.

They check that d1's tokenizer in Swift gives tokenizers' ids for 40 names, that a name put into its bundled set is
Python's own prompt for it bit for bit, that the Neural Engine + MLX route with no LoRA gives MLX's own answers (the
default questions, and the set named "robot" and "phone" on the teach frames), and that training learns: "robot" (base
d1 already says yes on the robot frames, 0.96–0.97, and 0.01–0.09 on the others, a phone held up included) becomes 0.99
there and 0.001 or less elsewhere, a held "phone" keeps its box (within 0.002 of base d1's), and a smiling face
sharpened as "surprised" reads surprised. The name's embeddings download on first use (8 KB a token). On an
M5 Max: GPU 5 / 5 frames at ~50 ms, Neural Engine (4 pieces) 4 / 5 at ~180 ms. The Neural Engine's miss is the uniform
gray frame, the same one as in the main README, marked as a known issue.

Debug switches (environment, e.g. `xcrun devicectl device process launch -e '{"D1_TIMING":"1"}' --console …`):
`D1_TIMING=1` prints a per-stage breakdown every 30 decisions (every decision on MLX), `D1_COMPUTE=gpu|mlx` starts on the Core AI GPU or MLX,
`D1_MODEL_FOLDER=<folder>` loads another export already in the app's models/.
