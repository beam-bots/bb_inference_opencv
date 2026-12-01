<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# What OpenCV can report

A model's codec decides whether it fits an artefact by reading the runtime's
description of it: each input and output's name, element type, shape,
layout and quantisation. `BB.Inference.OpenCV` reports some of these and not
others, and it can't tell you whether an accelerator is doing the work. This
page explains where each answer comes from and why the gaps are there.
`can?/1` gives the same answers in code, so a codec can check before it
relies on a field.

## Names, types and shapes come from a debugging dump

OpenCV's DNN module has no API that lists a network's declared inputs.
`getLayerShapes` reports shapes only for inputs that have already been
supplied, and raises on the arguments evision passes. The layer list has no
named input layer to look for either.

The one place the declared inputs and outputs appear is the text that
`Evision.DNN.Net.dump/1` produces, where each looks like this:

```text
"images" // <Input> CV_32FC1 [1 x 3 x 416 x 416]
```

So `describe/1` parses that text. It reports every input and output's name,
element type and shape, in the order the graph declares them, and a
dimension the graph leaves dynamic as `nil`.

The dump is a debugging format, not an API, and OpenCV may change it between
versions. The parser has been tested against OpenCV 5.1 through evision 1.1.
If a later version prints something the parser can't read, `describe/1`
leaves those fields `nil` rather than guessing at them. A codec that needs a
missing field then refuses to fit, and the model stops with a
`BB.Error.Invalid.Inference.CodecMismatch` saying what the codec expected and
what it found. A wrong description would instead show up as wrong results
with no error at all.

## Quantisation and layout are always `nil`

- **Quantisation.** OpenCV's ONNX importer handles a quantised graph
  internally and exposes no scale or zero point, so there is nothing to
  report. `can?(:describe_quantisation)` is `false`.
- **Layout.** ONNX has no layout annotation. NCHW is a convention rather
  than something the file records, so a codec infers layout from the shape.
  `can?(:describe_layout)` is `false`.

## An accelerator can't be confirmed

The `:backend` and `:target` options ask OpenCV for a DNN backend and target,
such as CUDA or OpenCL. When the one asked for isn't available, OpenCV falls
back to the CPU without saying so; nothing evision can read reveals which
one is in use. OpenCV 5's new graph engine also ignores `:target`, printing a
warning on standard error rather than returning one.

A runtime that answered "yes" to `can?({:accelerator, _})` would be
reporting what it asked for, not what happened. `BB.Inference.OpenCV`
answers `false` for every accelerator. If you need to know, measure the
inference time with and without the option: the `BB.Inference.infer/4`
telemetry spans time the run on its own.
