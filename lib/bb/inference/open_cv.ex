# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.OpenCV do
  @moduledoc """
  A `BB.Inference.Runtime` that runs ONNX models through OpenCV's DNN module,
  via `evision`.

      model :detector do
        runtime BB.Inference.OpenCV
        source "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
        sha256 "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
        codec BB.Estimator.Yolo.YoloX
      end

  ## What `describe/1` can and can't report

  OpenCV has no API for a network's declared inputs. `getLayerShapes` only
  reports shapes for inputs you have already supplied, and raises on the
  arguments evision passes; the layer list has no named input layer. The one
  place the declared inputs and outputs appear is the text of
  `Evision.DNN.Net.dump/1`:

      "images" // <Input> CV_32FC1 [1 x 3 x 416 x 416]

  so `describe/1` parses it. That gives names, element types and shapes, in
  the order the graph declares them. It is a debugging format, not an API,
  and may change between OpenCV versions; if it does, `describe/1` returns
  tensors it couldn't read with `nil` fields rather than guessing, and a codec
  will refuse to fit.

  It can't report:

  - **quantisation** - always `nil`. OpenCV's ONNX importer handles quantised
    graphs internally and exposes no scale or zero point.
  - **layout** - always `nil`. ONNX has no layout annotation; NCHW is a
    convention, and codecs infer it from the shape.

  A dimension the graph leaves dynamic is `nil`. Tested against OpenCV 5.1
  through evision 1.1.

  ## Results

  Outputs come back from OpenCV on `Evision.Backend` and are moved to
  `Nx.BinaryBackend` before they are returned, which costs around 0.03ms for a
  megabyte, so that a codec can read them without evision.

  ## Images

  `prepare_image/2` prepares image inputs in OpenCV, while the image is still
  a matrix - see `BB.Inference.OpenCV.Image`.

  ## Options

  - `:backend` - an OpenCV DNN backend id, such as
    `Evision.Constant.cv_DNN_BACKEND_OPENCV/0`. Defaults to OpenCV's choice.
  - `:target` - an OpenCV DNN target id, such as
    `Evision.Constant.cv_DNN_TARGET_CPU/0`. Defaults to OpenCV's choice.
    OpenCV 5's new graph engine ignores it, with a warning on standard
    error.

  OpenCV falls back to the CPU without saying so when a backend or target
  isn't available, so `can?({:accelerator, _})` is always `false`.
  """

  @behaviour BB.Inference.Runtime

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias Evision.DNN.Net

  @types %{
    "8U" => {:u, 8},
    "8S" => {:s, 8},
    "16U" => {:u, 16},
    "16S" => {:s, 16},
    "32U" => {:u, 32},
    "32S" => {:s, 32},
    "64U" => {:u, 64},
    "64S" => {:s, 64},
    "16F" => {:f, 16},
    "16BF" => {:bf, 16},
    "32F" => {:f, 32},
    "64F" => {:f, 64},
    "Bool" => {:u, 8}
  }

  @impl true
  def load(path, opts) do
    with {:ok, net} <- read(path),
         :ok <- non_empty(net) do
      net = configure(net, opts)

      {:ok,
       %{
         net: net,
         description: parse_dump(Net.dump(net)),
         outputs: Net.getUnconnectedOutLayersNames(net)
       }}
    end
  end

  @impl true
  def describe(%{description: description}), do: description

  @impl true
  def run(%{net: net, outputs: outputs}, inputs) do
    Enum.each(inputs, fn {name, tensor} ->
      Net.setInput(net, Evision.Mat.from_nx(tensor), name: name)
    end)

    case Net.forward(net, outBlobNames: outputs) do
      {:error, message} ->
        {:error, {:opencv, message}}

      mats ->
        {:ok,
         outputs
         |> Enum.zip(List.wrap(mats))
         |> Map.new(fn {name, mat} -> {name, Evision.Mat.to_nx(mat, Nx.BinaryBackend)} end)}
    end
  end

  @impl true
  def can?(:describe_names), do: true
  def can?(:describe_shapes), do: true
  def can?(:describe_types), do: true
  def can?({:format, :onnx}), do: true
  def can?(_capability), do: false

  @impl true
  defdelegate prepare_image(frame, spec), to: BB.Inference.OpenCV.Image, as: :prepare

  @doc false
  @spec parse_dump(String.t()) :: Description.t()
  def parse_dump(dump) do
    graph = dump |> String.split("layers:", parts: 2) |> hd()
    %Description{inputs: tensors(graph, "Input"), outputs: tensors(graph, "Output")}
  end

  defp read(path) do
    case Evision.DNN.readNetFromONNX(path) do
      %Net{} = net -> {:ok, net}
      {:error, message} -> {:error, {:opencv, message}}
    end
  end

  # OpenCV can hand back a network with no layers rather than an error, for a
  # file it half understood.
  defp non_empty(net) do
    if Net.empty(net), do: {:error, :empty_network}, else: :ok
  end

  defp configure(net, opts) do
    net
    |> maybe(opts[:backend], &Net.setPreferableBackend/2)
    |> maybe(opts[:target], &Net.setPreferableTarget/2)
  end

  defp maybe(net, nil, _set), do: net
  defp maybe(net, value, set), do: set.(net, value)

  defp tensors(graph, kind) do
    ~r/"([^"]+)",? \/\/ <#{kind}> CV_(\w+?)C\d+ \[([^\]]*)\]/
    |> Regex.scan(graph, capture: :all_but_first)
    |> Enum.map(fn [name, depth, dims] ->
      %Tensor{name: name, type: Map.get(@types, depth), shape: shape(dims)}
    end)
  end

  defp shape(dims) do
    dims
    |> String.split(" x ", trim: true)
    |> Enum.map(&dimension/1)
    |> List.to_tuple()
  end

  defp dimension(dim) do
    case Integer.parse(dim) do
      {n, ""} -> n
      _dynamic -> nil
    end
  end
end
