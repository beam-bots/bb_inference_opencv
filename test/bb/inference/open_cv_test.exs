# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.OpenCVTest do
  use ExUnit.Case, async: true

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.OpenCV
  alias BB.Inference.OpenCV.TinyOnnx

  @moduletag :tmp_dir

  setup %{tmp_dir: tmp_dir} do
    %{path: TinyOnnx.write!(Path.join(tmp_dir, "tiny.onnx"))}
  end

  describe "describe/1" do
    test "reports names, shapes and types in the graph's order, and no quantisation", %{
      path: path
    } do
      {:ok, handle} = OpenCV.load(path, [])

      assert OpenCV.describe(handle) == %Description{
               inputs: [%Tensor{name: "x", shape: {1, 3}, type: {:f, 32}}],
               outputs: [
                 %Tensor{name: "doubled", shape: {1, 3}, type: {:f, 32}},
                 %Tensor{name: "squared", shape: {1, 3}, type: {:f, 32}}
               ]
             }
    end

    test "reads a dynamic dimension as nil and an unknown type as nil" do
      dump = """
      main_graph: {
         inputs: [
            "images" // <Input> CV_32FC1 [? x 3 x 416 x 416]
         ],
         outputs: [
            "boxes", // <Output> CV_32FC1 [1 x ? x 4]
            "count" // <Output> CV_42XC1 [1]
         ],
         layers: [
            "images" // <Input> CV_8UC1 [1]
      """

      assert OpenCV.parse_dump(dump) == %Description{
               inputs: [%Tensor{name: "images", shape: {nil, 3, 416, 416}, type: {:f, 32}}],
               outputs: [
                 %Tensor{name: "boxes", shape: {1, nil, 4}, type: {:f, 32}},
                 %Tensor{name: "count", shape: {1}, type: nil}
               ]
             }
    end
  end

  describe "run/2" do
    test "returns every output by name, on the binary backend", %{path: path} do
      {:ok, handle} = OpenCV.load(path, [])

      assert {:ok, %{"doubled" => doubled, "squared" => squared}} =
               OpenCV.run(handle, %{"x" => Nx.tensor([[1.0, 2.0, 3.0]])})

      assert Nx.to_flat_list(doubled) == [2.0, 4.0, 6.0]
      assert Nx.to_flat_list(squared) == [1.0, 4.0, 9.0]
      assert %Nx.BinaryBackend{} = doubled.data
    end

    test "can run the same handle again", %{path: path} do
      {:ok, handle} = OpenCV.load(path, [])
      {:ok, _} = OpenCV.run(handle, %{"x" => Nx.tensor([[1.0, 2.0, 3.0]])})

      assert {:ok, %{"doubled" => doubled}} =
               OpenCV.run(handle, %{"x" => Nx.tensor([[5.0, 6.0, 7.0]])})

      assert Nx.to_flat_list(doubled) == [10.0, 12.0, 14.0]
    end
  end

  describe "load/2" do
    test "refuses a file that isn't ONNX", %{tmp_dir: tmp_dir} do
      path = Path.join(tmp_dir, "garbage.onnx")
      File.write!(path, "not a model")

      assert {:error, {:opencv, message}} = OpenCV.load(path, [])
      assert message =~ "Failed to parse ONNX model"
    end

    test "refuses a file that doesn't exist", %{tmp_dir: tmp_dir} do
      assert {:error, {:opencv, message}} = OpenCV.load(Path.join(tmp_dir, "absent.onnx"), [])
      assert message =~ "Can't read ONNX file"
    end

    test "accepts a backend and target", %{path: path} do
      opts = [
        backend: Evision.Constant.cv_DNN_BACKEND_OPENCV(),
        target: Evision.Constant.cv_DNN_TARGET_CPU()
      ]

      assert {:ok, handle} = OpenCV.load(path, opts)
      assert {:ok, _outputs} = OpenCV.run(handle, %{"x" => Nx.tensor([[1.0, 2.0, 3.0]])})
    end
  end

  test "can?/1 says what describe/1 reports" do
    assert OpenCV.can?(:describe_names)
    assert OpenCV.can?(:describe_shapes)
    assert OpenCV.can?(:describe_types)
    refute OpenCV.can?(:describe_quantisation)
    refute OpenCV.can?(:describe_layout)
    assert OpenCV.can?({:format, :onnx})
    refute OpenCV.can?({:format, :tflite})
    refute OpenCV.can?({:accelerator, :cuda})
    refute OpenCV.can?(:unload)
  end
end
