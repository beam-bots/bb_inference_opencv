# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.OpenCV.Image do
  @moduledoc """
  `BB.Inference.OpenCV`'s image preparation: every step of
  `BB.Inference.Image`'s conversion in OpenCV, while the image is still a
  matrix.

  The per-channel affine step that normalises and quantises is applied as
  OpenCV converts the element type, which rounds and saturates.
  """

  alias BB.Inference.Image
  alias BB.Inference.Image.Spec
  alias Evision.Constant

  @doc """
  Convert a `{:raw, :I420}` frame into the input tensor `spec` describes,
  with the transform back to the frame.
  """
  @spec prepare(Image.frame(), Spec.t()) ::
          {:ok, Nx.Tensor.t(), Image.Transform.t()} | {:error, term()}
  def prepare(%{format: {:raw, :I420}} = frame, %Spec{} = spec) do
    {transform, resized, {left, top}} = Image.layout_frame(frame.width, frame.height, spec)

    tensor =
      frame
      |> colour(spec.colour)
      |> Evision.resize(resized)
      |> pad(resized, {left, top}, spec)
      |> to_tensor(spec)

    {:ok, tensor, transform}
  end

  def prepare(%{format: format}, _spec), do: {:error, {:unsupported_format, format}}

  defp colour(%{width: width, height: height, data: data}, colour) do
    data
    |> Evision.Mat.from_binary({:u, 8}, div(height * 3, 2), width, 1)
    |> Evision.cvtColor(colour_code(colour))
  end

  defp colour_code(:bgr), do: Constant.cv_COLOR_YUV2BGR_I420()
  defp colour_code(:rgb), do: Constant.cv_COLOR_YUV2RGB_I420()

  defp pad(image, {width, height}, _offset, %Spec{width: width, height: height}), do: image

  defp pad(image, {resized_width, resized_height}, {left, top}, %Spec{pad: pad} = spec) do
    Evision.copyMakeBorder(
      image,
      top,
      spec.height - resized_height - top,
      left,
      spec.width - resized_width - left,
      Constant.cv_BORDER_CONSTANT(),
      value: {pad, pad, pad}
    )
  end

  defp to_tensor(image, %Spec{} = spec) do
    {a1, a2, a3} = spec.alpha
    {b1, b2, b3} = spec.beta
    depth = cv_depth(spec.type)

    channels =
      image
      |> Evision.split()
      |> Enum.zip([{a1, b1}, {a2, b2}, {a3, b3}])
      |> Enum.map(fn {channel, {alpha, beta}} ->
        Evision.addWeighted(channel, alpha, channel, 0.0, beta, dtype: depth)
      end)

    case spec.layout do
      :nchw ->
        channels
        |> Enum.map(&Evision.Mat.to_binary/1)
        |> IO.iodata_to_binary()
        |> Nx.from_binary(spec.type)
        |> Nx.reshape({1, 3, spec.height, spec.width})

      :nhwc ->
        channels
        |> Evision.merge()
        |> Evision.Mat.to_binary()
        |> Nx.from_binary(spec.type)
        |> Nx.reshape({1, spec.height, spec.width, 3})
    end
  end

  defp cv_depth({:u, 8}), do: Constant.cv_8U()
  defp cv_depth({:s, 8}), do: Constant.cv_8S()
  defp cv_depth({:f, 32}), do: Constant.cv_32F()
end
