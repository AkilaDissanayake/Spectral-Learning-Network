"""Gradio demo: upload one I/Q frame, see the predicted modulation."""

from __future__ import annotations

from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sln.preprocessing import coerce_iq_shape
from sln.serving.predictor import Predictor


def _constellation(iq: np.ndarray) -> Any:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(iq[0], iq[1], s=16, color="#257de0")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    ax.spines[["top", "right"]].set_visible(False)
    plt.close(fig)  # Gradio renders the figure object; pyplot must not keep it alive
    return fig


def create_demo(predictor: Predictor) -> gr.Blocks:
    def classify(path: str | None, snr_db: float) -> tuple[dict[str, float], Any]:
        if path is None:
            raise gr.Error("Upload a .npy file first")
        try:
            iq = coerce_iq_shape(np.load(path, allow_pickle=False).astype(np.float32))
            result = predictor.predict([iq], np.array([snr_db]) if predictor.needs_snr else None)[0]
        except (ValueError, OSError, EOFError) as e:
            raise gr.Error(f"Could not read the frame: {e}") from e
        return result.probabilities, _constellation(iq)

    with gr.Blocks(title="Spectral Learning Network") as demo:
        gr.Markdown("# Modulation classifier\nUpload a `.npy` file with one 2x128 I/Q frame.")
        with gr.Row():
            with gr.Column():
                file = gr.File(label="I/Q frame", file_types=[".npy"], type="filepath")
                snr = gr.Slider(
                    -20, 18, value=10, step=1, label="SNR (dB)", visible=predictor.needs_snr
                )
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(label="Modulation", num_top_classes=5)
                plot = gr.Plot(label="Constellation")
        button.click(classify, [file, snr], [label, plot])
    return demo
