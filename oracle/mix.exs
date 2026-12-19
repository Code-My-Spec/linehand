defmodule Oracle.MixProject do
  use Mix.Project

  # The Alloy the scenarios run through: Code-My-Spec's fork of it, pinned to one commit.
  def project do
    [
      app: :oracle,
      version: "0.1.0",
      deps: [
        {:alloy,
         git: "https://github.com/Code-My-Spec/alloy.git",
         ref: "2d22241d674b45d15501b3733447129addbde49e"}
      ]
    ]
  end
end
