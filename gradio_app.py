"""Gradio UI for the Handwritten Math Equation Recognizer."""

import os
import sys
from typing import Any, Dict, List, Optional

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.inference import recognize_equation
from src.segmentation import to_numpy


def _format_symbols(symbols: List[Dict[str, Any]]) -> List[List[str]]:
    rows = []
    for sym in symbols:
        rows.append(
            [
                str(sym["index"] + 1),
                sym["char"],
                f"{sym['confidence'] * 100:.1f}%",
                str(tuple(sym["bbox"])),
            ]
        )
    return rows


def _extract_image(image_input: Any) -> Optional[np.ndarray]:
    if image_input is None:
        return None
    if isinstance(image_input, np.ndarray):
        return image_input
    if isinstance(image_input, dict):
        for key in ("composite", "image", "background"):
            if key in image_input and isinstance(image_input[key], np.ndarray):
                return image_input[key]
    return None


def _recognize(image_input: Any):
    image = _extract_image(image_input)
    if image is None:
        return None, None, "", "Please draw or upload an image.", []

    if not os.path.isfile(config.MODEL_SAVE_PATH):
        return (
            None,
            None,
            "",
            "Model file not found. Run: python -m src.data_pipeline && python -m src.train",
            [],
        )

    try:
        result = recognize_equation(image)
        original = to_numpy(image)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        segmented = cv2.cvtColor(result["segmented_image"], cv2.COLOR_BGR2RGB)

        equation = result["equation"] or "(no symbols detected)"
        answer = result["answer"]
        rows = _format_symbols(result["symbols"])
        return original, segmented, equation, answer, rows
    except Exception as exc:
        return None, None, "", f"Error: {exc}", []


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Handwritten Math Equation Recognizer") as demo:
        gr.Markdown("# Handwritten Math Equation Recognizer")
        gr.Markdown(
            "Classifies handwritten symbols with a CNN, reconstructs the equation, and solves it with SymPy."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Sketchpad(
                    label="Draw Equation (or paste/upload image)",
                    image_mode="L",
                    type="numpy",
                    height=260,
                )
                recognize_btn = gr.Button("Recognize Equation", variant="primary")

            with gr.Column(scale=1):
                equation_out = gr.Textbox(
                    label="Recognized Equation", interactive=False
                )
                answer_out = gr.Textbox(label="Computed Answer", interactive=False)

        with gr.Row():
            original_out = gr.Image(label="Original Input", type="numpy")
            segmented_out = gr.Image(label="Segmented Boxes", type="numpy")

        symbols_out = gr.Dataframe(
            headers=["#", "Char", "Confidence", "BBox"],
            datatype=["str", "str", "str", "str"],
            label="Per-Symbol Predictions",
            interactive=False,
        )

        recognize_btn.click(
            fn=_recognize,
            inputs=[image_input],
            outputs=[
                original_out,
                segmented_out,
                equation_out,
                answer_out,
                symbols_out,
            ],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
