# FlyBrain on iPhone and Apple Watch

The byte-level FlyFormer of `scripts/device_export.py` (one male fly brain, 64 populations, 256-byte vocabulary),
trained on the device. The Android apps (`android/`) run it with ExecuTorch. Here it is plain Swift with
Accelerate instead:

- ExecuTorch's iOS package has no Swift training API, and it has no watchOS build.
- MLX Swift has no watchOS build either.

So `FlyBrainCore` writes the forward pass and the backward pass by hand. They are checked against PyTorch.

| size  | parameters | window    | device          |
|-------|-----------:|-----------|-----------------|
| watch | 1,226,641  | 128 bytes | Apple Watch     |
| phone | 6,704,921  | 256 bytes | iPhone          |
| tiny  |   191,945  | 24 bytes  | unit test only  |

## Brains the Swift core can run (2026-12-28)

The manifest names the model; `makeFlyModel` builds it and the apps only talk to `Brain`.

| fixture | model | parameters | Swift vs PyTorch, worst gradient error |
|---------|-------|-----------:|----------------------------------------|
| `tiny`, `watch`, `phone` | FlyFormer, one brain, 64 populations | 191,945 / 1,226,641 / 6,704,921 | 4.1e-6 / 4.0e-6 / 2.7e-6 |
| `tinym`, `watchm` | FlyFormer with 2 brains and a router, central-complex mixer, mushroom-body memory (`FlyBrainExtras.swift`) | 1,980,241 at watch size | 3.4e-6 / 4.0e-6 |
| `tinys`, `watchs`, `phones` | FlyFormer-S (`FlySliceModel.swift`): wiring-masked recurrent state, central-complex positions, dopamine head gains | 543,005 / 1,307,591 / 6,172,067 | 1.4e-6 / 1.8e-5 / 7.9e-5 |

- FlyFormer-S fixtures store float64 gradients with the state recurrence done step by step: PyTorch's float32 path sums
  it in log space and is itself off by 1e-3 (window 128) to 4e-3 (window 256).
- `FlyBrainStepper` / `FlySliceStepper` generate byte by byte and match the full forward to 4e-7. One byte on a server
  core (plain Swift, one thread): 0.95 ms FlyFormer watch, 2.8 ms with the multi-brain parts, 0.21 ms FlyFormer-S watch.
- The large small-device brain (FlyFormer-S, D 256, 8 layers, window 512, 8,207,321 parameters; fixture `bigs`, made with
  `--seq 512 --set "arch=flyslice;d_emb=256;layers=8;mlp_mult=2.5"`) also passes: worst gradient error 2.5e-4, stepper
  difference 5.4e-7, 1.42 ms per byte on a server core. `scripts/apple_pretrained.py --set ... --seq 512` turns a
  trained `watch.pt` / `phone.pt` of `scripts/duet.py` into the app's weights.
- Fixtures come from `scripts/apple_export.py --set "arch=flyslice;..."`; `tools/reference_slice.py` is the NumPy twin.
- Which brain is stronger, with seeds and controls: `docs/MULTI_SPEC.md`. FlyFormer-S is the one to ship; the
  multi-brain parts work but did not improve bits/byte.

## Layout

- `Package.swift`, `Sources/FlyBrainCore`: the model (`FlyBrainModel.swift`), AdamW, the self-test, the `Brain`
  (training, evaluation, generation, checkpoints), device stats and the CSV run log.
- `Tests/FlyBrainCoreTests`: compares the Swift model with PyTorch.
  - What it checks: the loss, every gradient (relative error under 1e-3) and the loss after each of 5 AdamW steps.
    It also checks that the model is causal, which lets generation run without padding.
  - Fixtures: `tiny` is in the repo. `watch` is in the folder but gitignored. `phone` (80 MB) is on the box in
    `runs_phone/apple`.
- `App/`: the SwiftUI apps. `project.yml` is an XcodeGen spec, `Shared/` holds code used by both apps, plus
  `iOS/` and `Watch/`. The watch app is independent, so it installs without the iPhone app.
- `tools/reference.py`: the same algorithm in NumPy. It was checked against PyTorch on the box (results below),
  so if `swift test` fails, the bug is in the Swift translation and not in the derivation.
- `make_assets.sh`: copies the exported brains and the byte corpus into `App/Resources` (gitignored).

## Steps on the Mac

You need a Mac with Xcode 15 or later (for iOS 17 and watchOS 10), and an Apple ID added in
Xcode > Settings > Accounts. A free Apple ID can sign apps for your own devices; they expire after 7 days.

1. **Get the files from the box.** Run this from the laptop, which has the box's ssh key; the address and port
   are in `CLAUDE.local.md`:
   ```sh
   scp -P <port> -r root@<box>:/workspace/Flymind/runs_phone/apple root@<box>:/workspace/Flymind/runs_phone/device .
   ```
   Then copy the two folders, `apple` (the exports) and `device` (`train.bin`, `valid.bin`), to the Mac next to
   this repository.
2. **Bundle them:**
   ```sh
   apple/make_assets.sh <path>/apple <path>/device
   ```
   This fills `App/Resources/{watch,phone}/brain`, and also `Tests/.../Fixtures` with watch and phone.
3. **Run the tests first:**
   ```sh
   cd apple && swift test -c release
   ```
   - `testTiny`, `testWatch` and `testPhone` should print `PASS` with a gradient error of about 1e-5.
   - Use `-c release`: unoptimised, the loops are very slow.
   - A size with no fixtures is skipped, not failed.
   - If a test fails, stop there and send the printed line: it names the tensor with the worst gradient.
4. **Generate the Xcode project:**
   ```sh
   brew install xcodegen
   cd apple/App && xcodegen generate && open FlyBrain.xcodeproj
   ```
5. **Signing.** For both targets, FlyBrain and FlyBrainWatch, open Signing & Capabilities, pick your team, and
   change the bundle ids if Xcode says they are taken (`ai.flymind.flybrain`, `ai.flymind.flybrain.watch`).
   You can also set `DEVELOPMENT_TEAM` in `project.yml` and generate again.
6. **iPhone:**
   - Connect it with a cable and turn on Developer Mode (Settings > Privacy & Security). Choose the FlyBrain
     scheme and the phone, then Run.
   - On the phone, trust the developer in Settings > General > VPN & Device Management.
7. **Apple Watch:**
   - Pair it with that iPhone and turn on Developer Mode on the watch.
   - Choose the FlyBrainWatch scheme and the watch as the destination (it appears through the iPhone), then Run.
     The first install to a watch can take several minutes.
8. **In each app:**
   - Press **Self-test** first. It must say `PASS`: that shows the device computes what PyTorch computes.
   - Then **Train**, and later **Eval** and **Generate**.
   - The CSV log and the checkpoint are in the app's Documents folder. On iPhone, use the Files app or
     "Share run log". From the watch, use Xcode > Devices > the app > Download Container.

## What the apps do (same as the Android app)

- **Training recipe:** AdamW (lr 3e-3 after a 100-step warm-up, clip 1, weight decay 0.01) on random windows of
  `train.bin`, which is FineWeb-Edu bytes. The watch bundles the first 4 MB of it.
- **Every 20 steps:** a CSV row with time, step, bytes, train and valid bits/byte, bytes/s, ms/step, thermal state,
  battery, charging, low-power mode and memory footprint.
- **Every 200 steps:** held-out bits/byte on 16 windows of `valid.bin`.
- **Every 500 steps, and on stop:** a checkpoint (weights plus AdamW state), resumed at the next launch. **Reset**
  goes back to the exported initial weights.
- **Heat:** training pauses for 30 s while the thermal state is *serious* or *critical*.
- **Generation:** samples 120 bytes at temperature 0.8 from the top 40 bytes, using the weights as they are now.

## Background limits (honest version)

- **iPhone:** iOS suspends apps in the background, so training runs only while the app is open. The app keeps the
  screen on while it trains, and when it goes to the background it stops and saves a checkpoint.
  `BGProcessingTask` would give only short, system-chosen slots, so it is not used.
- **Apple Watch:** by default the app trains only while it is on screen. Once the wrist goes down, watchOS
  suspends it. Two ways to keep it on screen longer:
  - Set Settings > General > Return to Clock to 1 hour for this app.
  - Turn on **Keep running (1 h session)**. This starts a `WKExtendedRuntimeSession` of the *mindfulness* type,
    which keeps the app running with the wrist down for up to about an hour. When the session expires, the app
    stops training and saves a checkpoint.

  The mindfulness session is acceptable for a personal experiment on your own watch; App Review would not accept
  it for training. Expect heat and fast battery drain. The thermal pause is the only safeguard.

## What was verified (box CPU, 2026-12-22)

`python apple/tools/reference.py runs_phone/apple/{tiny,watch,phone}.json` compares the NumPy twin of
`FlyBrainCore` with PyTorch (torch on the box, `src/flymind.py` as in `runs_phone/src`):

| size  | loss, NumPy vs PyTorch | worst gradient relative error | 5 AdamW steps, max relative drift |
|-------|------------------------|-------------------------------|-----------------------------------|
| tiny  | 5.628234 vs 5.628234   | 5.4e-6                        | 3.8e-7                            |
| watch | 5.630611 vs 5.630612   | 3.3e-6                        | 1.9e-7                            |
| phone | 5.688410 vs 5.688411   | 1.6e-6                        | 5.7e-7                            |

All three pass. The self-test weights fill every zero-initialised tensor with noise, so no gradient is trivially
zero: `zero_grads` is empty in each manifest.

## Not yet verified

- **Compiled and tested on Linux only** (Swift 6.0.3, 2026-12-28, `swift test -c release`: 17 tests, 0 failures with
  every fixture present). On Linux the BLAS calls fall back to plain Swift loops (`Buf.swift`), so the Accelerate path,
  the Darwin device stats and the SwiftUI apps have still not been built or run. Nothing has run on a watch or phone.
- **Accelerate's BLAS on watchOS.** `cblas_sgemm` is expected to be in the watchOS SDK; if it is not, the build
  fails at `Buf.swift`.
- **Memory.** Rough estimates, from the activations kept for backward: watch about 120 MB, phone about 550 MB.
  watchOS memory limits for apps are not documented and may be lower than the watch needs.
- **No speed, heat or battery numbers yet.** These come from the CSV logs once the apps run on the devices.
