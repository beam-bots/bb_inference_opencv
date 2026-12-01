# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.OpenCV.TinyOnnx do
  @moduledoc """
  Writes a two-node ONNX model, encoded by hand, so the tests need neither a
  downloaded artefact nor a Python toolchain.

  The graph takes one float input `x` of shape `{1, 3}` and gives two
  outputs, in this order: `doubled` (`x + x`) and `squared` (`x * x`).

  Only the handful of protobuf fields ONNX needs here are encoded. Field
  numbers are from `onnx.proto`.
  """

  @float 1

  @doc "Write the model to `path`."
  @spec write!(Path.t()) :: Path.t()
  def write!(path) do
    File.write!(path, model())
    path
  end

  defp model do
    [
      varint_field(1, 7),
      message(8, [string(1, ""), varint_field(2, 13)]),
      message(7, graph())
    ]
    |> IO.iodata_to_binary()
  end

  defp graph do
    [
      message(1, node("Add", ["x", "x"], "doubled")),
      message(1, node("Mul", ["x", "x"], "squared")),
      string(2, "tiny"),
      message(11, value_info("x")),
      message(12, value_info("doubled")),
      message(12, value_info("squared"))
    ]
  end

  defp node(op, inputs, output) do
    Enum.map(inputs, &string(1, &1)) ++ [string(2, output), string(3, output), string(4, op)]
  end

  defp value_info(name) do
    shape = [message(1, [varint_field(1, 1)]), message(1, [varint_field(1, 3)])]
    [string(1, name), message(2, [message(1, [varint_field(1, @float), message(2, shape)])])]
  end

  defp message(field, contents) do
    binary = IO.iodata_to_binary(contents)
    [key(field, 2), varint(byte_size(binary)), binary]
  end

  defp string(field, value), do: [key(field, 2), varint(byte_size(value)), value]

  defp varint_field(field, value), do: [key(field, 0), varint(value)]

  defp key(field, wire_type), do: varint(Bitwise.bsl(field, 3) + wire_type)

  defp varint(value) when value < 128, do: <<value>>

  defp varint(value),
    do: <<Bitwise.band(value, 127) + 128>> <> varint(Bitwise.bsr(value, 7))
end
