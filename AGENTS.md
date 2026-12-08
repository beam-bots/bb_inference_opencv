<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Guidance for coding agents working on `bb_inference_opencv`.

## What this package is

One `BB.Inference.Runtime`, `BB.Inference.OpenCV`, over `evision`. It loads an artefact,
describes it, and runs it, and prepares image inputs in OpenCV
(`BB.Inference.OpenCV.Image`, behind `prepare_image/2`). `run/2` never
quantises or dequantises; an image input is quantised as it is prepared, and
outputs are dequantised by the model's codec. The contract and its reasons
are in `bb_inference`'s AGENTS.md.

## Design decisions worth not re-litigating

- **`describe/1` parses `Net.dump/1`.** OpenCV exposes no declared inputs:
  `getLayerShapes` raises on the arguments evision passes and only reports
  shapes you've supplied, and the layer list has no named input layer. The
  dump's `main_graph` lists inputs and outputs as
  `"name", // <Input> CV_32FC1 [1 x 3 x 416 x 416]` - note the comma between
  entries, which the spike's parser missed and so dropped every output but
  the last. Anything the parser can't read is `nil`, never guessed.
- **Quantisation and layout are always `nil`.** OpenCV exposes neither.
- **The empty-network check stays.** OpenCV can return a network with no
  layers for a file it half understood.
- **Image preparation came from `bb_estimator_object_detection`** unchanged,
  apart from taking its resize, padding and transform from
  `BB.Inference.Image.layout_frame/3`, which `BB.Inference.Image.Nx` shares.
  The parity test against `BB.Inference.Image.Nx` keeps the two in step.
- **Outputs move to `Nx.BinaryBackend`** so codecs don't need evision to read
  them; it costs about 0.03ms a megabyte.

## Testing notes

The tests need no downloaded artefact. `test/support` writes a tiny model at
test time - by hand-encoding the format's bytes - into a `tmp_dir`, and the
tests load and run it.

## Running things

```bash
BB_VERSION=local mix check --no-retry
```

## Licensing headers

Every source file carries an SPDX header. A new file credits the user you're
working for, from `git config user.name`, with the current year.
