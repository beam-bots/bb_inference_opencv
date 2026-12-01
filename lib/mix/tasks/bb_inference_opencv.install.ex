# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

if Code.ensure_loaded?(Igniter) do
  defmodule Mix.Tasks.BbInferenceOpencv.Install do
    @shortdoc "Installs the OpenCV runtime for BB.Inference"
    @moduledoc """
    #{@shortdoc}

    Runs `bb_inference.install`, then prints a model declaration using this
    runtime to paste into the robot.

    ## Example

    ```bash
    mix igniter.install bb_inference_opencv
    ```
    """

    use Igniter.Mix.Task

    @impl Igniter.Mix.Task
    def info(_argv, _parent) do
      %Igniter.Mix.Task.Info{
        composes: ["bb_inference.install"],
        schema: [robot: :string],
        aliases: [r: :robot]
      }
    end

    @impl Igniter.Mix.Task
    def igniter(igniter) do
      igniter
      |> Igniter.compose_task("bb_inference.install", igniter.args.argv)
      |> Igniter.add_notice(notice())
    end

    defp notice do
      """
      bb_inference_opencv: declare an ONNX model that runs on OpenCV, with the
      codec for its task:

          inference do
            model :my_model do
              runtime BB.Inference.OpenCV
              source "https://example.com/my_model.onnx"
              sha256 "..."
              codec MyCodec
            end
          end
      """
    end
  end
else
  defmodule Mix.Tasks.BbInferenceOpencv.Install do
    @shortdoc "Installs the OpenCV runtime for BB.Inference"
    @moduledoc false
    use Mix.Task

    def run(_argv) do
      Mix.shell().error("""
      The bb_inference_opencv.install task requires igniter.

          mix igniter.install bb_inference_opencv
      """)

      exit({:shutdown, 1})
    end
  end
end
