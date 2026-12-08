# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.OpenCV.ImageTest do
  use ExUnit.Case, async: true

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Image
  alias BB.Inference.Image.Transform
  alias BB.Inference.OpenCV
  alias BB.Inference.Quantisation

  @red {255, 0, 0}

  test "is the runtime's image preparation" do
    assert {:ok, spec} = spec(%Tensor{name: "image", shape: {1, 16, 16, 3}, type: {:u, 8}})
    assert spec.runtime == OpenCV
  end

  test "converts I420 to RGB, stretched to the input" do
    {:ok, spec} = spec(%Tensor{name: "image", shape: {1, 16, 16, 3}, type: {:u, 8}})

    assert {:ok, tensor, %Transform{scale_x: 2.0, scale_y: 1.5}} =
             Image.prepare(solid(32, 24, @red), spec)

    assert Nx.shape(tensor) == {1, 16, 16, 3}
    assert_colour(tensor[[0, 8, 8]], @red)
  end

  test "gives BGR, one plane per channel, when the model takes it" do
    {:ok, spec} =
      spec(%Tensor{name: "image", shape: {1, 3, 16, 16}, type: {:u, 8}}, colour: :bgr)

    {:ok, tensor, _transform} = Image.prepare(solid(32, 24, @red), spec)

    assert Nx.shape(tensor) == {1, 3, 16, 16}
    assert_colour(tensor[[0, .., 8, 8]], {0, 0, 255})
  end

  test "letterboxes, padding with grey" do
    {:ok, spec} =
      spec(%Tensor{name: "image", shape: {1, 16, 16, 3}, type: {:u, 8}},
        resize: :letterbox,
        letterbox_align: :centre,
        pad: 114
      )

    {:ok, tensor, %Transform{offset_y: 4}} = Image.prepare(solid(32, 16, @red), spec)

    assert Nx.to_flat_list(tensor[[0, 1, 8]]) == [114, 114, 114]
    assert_colour(tensor[[0, 8, 8]], @red)
  end

  test "quantises, saturating at the type's limits" do
    quantisation = %Quantisation{scale: 0.5, zero_point: -200}

    {:ok, spec} =
      spec(%Tensor{name: "image", shape: {1, 8, 8, 3}, type: {:s, 8}, quantisation: quantisation})

    {:ok, tensor, _transform} = Image.prepare(solid(16, 16, @red), spec)

    assert [127, -128, -128] = Nx.to_flat_list(tensor[[0, 4, 4]])
  end

  test "agrees with the Nx implementation" do
    {:ok, spec} =
      spec(%Tensor{name: "image", shape: {1, 24, 24, 3}, type: {:f, 32}},
        resize: :letterbox,
        letterbox_align: :centre,
        mean: 127.5,
        std: 127.5
      )

    frame = gradient(48, 32)

    {:ok, opencv, opencv_transform} = OpenCV.Image.prepare(frame, spec)
    {:ok, nx, nx_transform} = Image.Nx.prepare(frame, spec)

    assert opencv_transform == nx_transform
    assert Nx.shape(opencv) == Nx.shape(nx)

    # One grey level either way, after normalising to -1..1, is about 0.008;
    # the two resize slightly differently at the edges.
    difference = opencv |> Nx.subtract(nx) |> Nx.abs() |> Nx.mean() |> Nx.to_number()
    assert difference < 0.02
  end

  test "refuses a frame that isn't raw I420" do
    {:ok, spec} = spec(%Tensor{name: "image", shape: {1, 8, 8, 3}, type: {:u, 8}})

    assert {:error, {:unsupported_format, {:raw, :RGB}}} =
             OpenCV.Image.prepare(%{format: {:raw, :RGB}, width: 8, height: 8, data: <<>>}, spec)
  end

  defp spec(tensor, opts \\ []) do
    schema = Spark.Options.new!(Image.options_schema())
    Image.spec(%Description{runtime: OpenCV}, tensor, Spark.Options.validate!(opts, schema))
  end

  defp solid(width, height, {r, g, b}),
    do: i420(width, height, :binary.copy(<<b, g, r>>, width * height))

  defp gradient(width, height) do
    pixels =
      for y <- 0..(height - 1), x <- 0..(width - 1), into: <<>> do
        <<div(255 * x, width - 1), div(255 * y, height - 1), 128>>
      end

    i420(width, height, pixels)
  end

  defp i420(width, height, bgr) do
    data =
      bgr
      |> Evision.Mat.from_binary({:u, 8}, height, width, 3)
      |> Evision.cvtColor(Evision.Constant.cv_COLOR_BGR2YUV_I420())
      |> Evision.Mat.to_binary()

    %{format: {:raw, :I420}, width: width, height: height, data: data}
  end

  defp assert_colour(pixel, {r, g, b}) do
    [pr, pg, pb] = Nx.to_flat_list(pixel)
    assert_in_delta pr, r, 3
    assert_in_delta pg, g, 3
    assert_in_delta pb, b, 3
  end
end
