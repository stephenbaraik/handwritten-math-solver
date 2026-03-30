"""Streamlit UI for handwritten math recognition with model analytics."""

import json
import os
import sys
from typing import Any, Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config


st.set_page_config(
    page_title="Handwritten Math Recognizer",
    page_icon="🧮",
    layout="wide",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

            :root {
                --bg-main: #f4f1e8;
                --bg-soft: #fff9ef;
                --ink-main: #1f2a37;
                --ink-sub: #5b6673;
                --accent: #0d9488;
                --accent-strong: #0f766e;
                --warn: #b45309;
                --error: #b91c1c;
            }

            .stApp {
                background:
                    radial-gradient(1200px 500px at 5% -10%, #c7f9f1 0%, transparent 60%),
                    radial-gradient(900px 400px at 95% 10%, #fde68a 0%, transparent 55%),
                    linear-gradient(180deg, var(--bg-soft) 0%, var(--bg-main) 100%);
                color: var(--ink-main);
                font-family: 'Space Grotesk', sans-serif;
            }

            .title-wrap {
                text-align: center;
                margin-bottom: 1rem;
            }

            .title-wrap h1 {
                margin: 0;
                font-size: 2.45rem;
                line-height: 1.1;
                letter-spacing: -0.02em;
                color: var(--ink-main);
            }

            .title-wrap p {
                margin-top: 0.45rem;
                color: var(--ink-sub);
                font-size: 1.02rem;
            }

            .chip-row {
                display: flex;
                gap: 0.6rem;
                justify-content: center;
                flex-wrap: wrap;
                margin-top: 0.8rem;
                margin-bottom: 1rem;
            }

            .chip {
                background: rgba(13, 148, 136, 0.12);
                border: 1px solid rgba(13, 148, 136, 0.25);
                color: #0f766e;
                border-radius: 999px;
                padding: 0.3rem 0.75rem;
                font-size: 0.82rem;
                font-weight: 600;
            }

            .panel {
                background: rgba(255, 255, 255, 0.66);
                border: 1px solid rgba(15, 23, 42, 0.08);
                border-radius: 14px;
                padding: 1rem 1rem;
                box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
                animation: riseIn 360ms ease;
            }

            .equation {
                font-family: 'IBM Plex Mono', monospace;
                font-size: 2rem;
                font-weight: 500;
                padding: 0.8rem;
                border-radius: 12px;
                text-align: center;
                background: #ffffff;
                border: 1px solid rgba(15, 23, 42, 0.1);
            }

            .answer {
                font-family: 'IBM Plex Mono', monospace;
                font-size: 2.2rem;
                font-weight: 600;
                padding: 0.8rem;
                border-radius: 12px;
                text-align: center;
                color: white;
                background: linear-gradient(135deg, var(--accent) 0%, var(--accent-strong) 100%);
            }

            .error {
                padding: 0.8rem;
                border-radius: 12px;
                text-align: center;
                border: 1px solid rgba(185, 28, 28, 0.2);
                background: rgba(254, 226, 226, 0.8);
                color: var(--error);
                font-weight: 500;
            }

            .metric-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.8rem;
                margin-top: 0.5rem;
            }

            .metric-card {
                background: white;
                border: 1px solid rgba(15, 23, 42, 0.08);
                border-radius: 12px;
                padding: 0.75rem;
            }

            .metric-label {
                color: var(--ink-sub);
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
            }

            .metric-value {
                font-size: 1.35rem;
                font-weight: 700;
                color: var(--ink-main);
            }

            @keyframes riseIn {
                from { transform: translateY(6px); opacity: 0; }
                to { transform: translateY(0); opacity: 1; }
            }

            @media (max-width: 900px) {
                .title-wrap h1 { font-size: 1.9rem; }
                .equation { font-size: 1.5rem; }
                .answer { font-size: 1.7rem; }
                .metric-grid { grid-template-columns: 1fr; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _default_model_path() -> str:
    env_path = os.getenv("MODEL_PATH")
    return env_path if env_path else config.MODEL_SAVE_PATH


def _find_metrics_file(model_path: str) -> str:
    model_dir = os.path.dirname(model_path)
    primary = os.path.join(model_dir, "metrics.json")
    fallback = os.path.join(config.MODEL_DIR, "metrics.json")
    return primary if os.path.isfile(primary) else fallback


def _find_report_file(model_path: str) -> str:
    model_dir = os.path.dirname(model_path)
    primary = os.path.join(model_dir, "classification_report.json")
    fallback = os.path.join(config.MODEL_DIR, "classification_report.json")
    return primary if os.path.isfile(primary) else fallback


def _find_history_file(model_path: str) -> str:
    model_dir = os.path.dirname(model_path)
    primary = os.path.join(model_dir, "training_history.json")
    fallback = config.HISTORY_PATH
    return primary if os.path.isfile(primary) else fallback


@st.cache_data(show_spinner=False)
def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _render_training_plot(history_path: str):
    history = _load_json(history_path)
    if not history:
        return None

    acc = history.get("accuracy") or []
    val_acc = history.get("val_accuracy") or []
    loss = history.get("loss") or []
    val_loss = history.get("val_loss") or []

    if not acc and not loss:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    epochs_acc = np.arange(1, len(acc) + 1)
    epochs_loss = np.arange(1, len(loss) + 1)

    if acc:
        ax1.plot(epochs_acc, acc, label="Train", linewidth=2)
    if val_acc:
        ax1.plot(epochs_acc, val_acc, label="Val", linewidth=2)
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.grid(alpha=0.25)
    ax1.legend()

    if loss:
        ax2.plot(epochs_loss, loss, label="Train", linewidth=2)
    if val_loss:
        ax2.plot(epochs_loss, val_loss, label="Val", linewidth=2)
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    return fig


def _render_metrics_panel(model_path: str) -> None:
    metrics = _load_json(_find_metrics_file(model_path))
    report = _load_json(_find_report_file(model_path))
    history_fig = _render_training_plot(_find_history_file(model_path))

    if not metrics and not report and history_fig is None:
        st.info(
            "No evaluation artifacts found yet. Train the model first to populate metrics."
        )
        return

    test_acc = metrics.get("test_accuracy") if metrics else None
    test_loss = metrics.get("test_loss") if metrics else None
    test_samples = metrics.get("num_test_samples") if metrics else None

    if report:
        weighted = report.get("weighted avg", {})
        macro = report.get("macro avg", {})
        f1_weighted = weighted.get("f1-score")
        f1_macro = macro.get("f1-score")
    else:
        f1_weighted = None
        f1_macro = None

    metric_cards = [
        (
            "Test Accuracy",
            f"{test_acc * 100:.2f}%" if isinstance(test_acc, (int, float)) else "-",
        ),
        (
            "Weighted F1",
            f"{f1_weighted:.3f}" if isinstance(f1_weighted, (int, float)) else "-",
        ),
        (
            "Test Loss",
            f"{test_loss:.4f}" if isinstance(test_loss, (int, float)) else "-",
        ),
        ("Macro F1", f"{f1_macro:.3f}" if isinstance(f1_macro, (int, float)) else "-"),
        (
            "Test Samples",
            f"{int(test_samples)}" if isinstance(test_samples, (int, float)) else "-",
        ),
        ("Classes", f"{config.NUM_CLASSES}"),
    ]

    html_cards = "".join(
        [
            (
                '<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                "</div>"
            )
            for label, value in metric_cards
        ]
    )
    st.markdown(f'<div class="metric-grid">{html_cards}</div>', unsafe_allow_html=True)

    if history_fig is not None:
        st.pyplot(history_fig, use_container_width=True)

    if report:
        class_rows = []
        for char in config.LABEL_MAP.values():
            row = report.get(char)
            if not isinstance(row, dict):
                continue
            class_rows.append(
                {
                    "class": char,
                    "precision": round(float(row.get("precision", 0.0)), 3),
                    "recall": round(float(row.get("recall", 0.0)), 3),
                    "f1-score": round(float(row.get("f1-score", 0.0)), 3),
                    "support": int(row.get("support", 0)),
                }
            )
        if class_rows:
            st.dataframe(class_rows, use_container_width=True, hide_index=True)


def check_model(path: str) -> bool:
    if os.path.isfile(path):
        return True
    st.error(
        "**No trained model found at selected path.**\n\n"
        "Train on Colab and place/copy the model locally, or set `MODEL_PATH`."
    )
    return False


def _to_rgb(image_like: np.ndarray) -> np.ndarray:
    if image_like.ndim == 2:
        return cv2.cvtColor(image_like, cv2.COLOR_GRAY2RGB)
    if image_like.shape[2] == 4:
        return cv2.cvtColor(image_like, cv2.COLOR_RGBA2RGB)
    if image_like.dtype == np.uint8 and image_like.shape[2] == 3:
        if (
            float(np.mean(image_like[:, :, 1]))
            > float(np.mean(image_like[:, :, 2])) + 5
        ):
            return cv2.cvtColor(image_like, cv2.COLOR_BGR2RGB)
        return image_like
    return image_like


def _main() -> None:
    _inject_styles()

    st.markdown(
        """
        <div class="title-wrap">
            <h1>Handwritten Math Equation Recognizer</h1>
            <p>Segment symbols, classify with CNN, parse expression, and solve instantly.</p>
            <div class="chip-row">
                <span class="chip">CNN Classification</span>
                <span class="chip">OpenCV ROI Segmentation</span>
                <span class="chip">SymPy Solver</span>
                <span class="chip">Model Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )

        model_path = st.text_input("Model Path", value=_default_model_path())
        if os.path.isfile(model_path):
            st.success("Model path is valid")
        else:
            st.warning("Model path not found")

        st.divider()
        st.caption(
            "Tip: if training on Colab, download model + metrics artifacts into `models/` "
            "or set this path directly."
        )

    tabs = st.tabs(["Recognition", "Model Performance"])

    with tabs[0]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        tab_draw, tab_upload = st.tabs(["Draw", "Upload"])
        input_image = None

        with tab_draw:
            st.caption("Draw white strokes on black background.")
            try:
                from streamlit_drawable_canvas import st_canvas

                col1, col2 = st.columns([5, 1])
                with col1:
                    brush_default = 10
                    canvas_result = st_canvas(
                        fill_color="rgba(255, 255, 255, 0)",
                        stroke_width=st.slider("Brush", 2, 24, brush_default),
                        stroke_color="#FFFFFF",
                        background_color="#000000",
                        width=900,
                        height=260,
                        drawing_mode="freedraw",
                        key="canvas",
                        display_toolbar=True,
                    )
                with col2:
                    st.write("")
                    st.write("")
                    use_canvas = st.button("Recognize Drawing", type="primary")

                if use_canvas and canvas_result.image_data is not None:
                    input_image = canvas_result.image_data
            except ImportError:
                st.warning("Install `streamlit-drawable-canvas` to use drawing mode.")

        with tab_upload:
            uploaded = st.file_uploader(
                "Upload handwritten equation image",
                type=["png", "jpg", "jpeg", "bmp", "tiff"],
            )
            if uploaded is not None:
                pil = Image.open(uploaded)
                st.image(pil, caption="Uploaded", use_container_width=True)
                if st.button("Recognize Uploaded Image", type="primary"):
                    input_image = np.array(pil)

        st.markdown("</div>", unsafe_allow_html=True)

        if input_image is not None and check_model(model_path):
            with st.spinner("Running segmentation + inference..."):
                from src.inference import recognize_equation, recognize_with_corrections

                result = recognize_equation(input_image, model_path=model_path)

            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.subheader("Segmented Symbols")
                st.image(
                    _to_rgb(result["segmented_image"]),
                    caption="Bounding boxes extracted by segmentation pipeline",
                    use_container_width=True,
                )

            with c2:
                st.subheader("Equation")
                if result["equation"]:
                    st.markdown(
                        f'<div class="equation">{result["equation"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="error">No equation detected</div>',
                        unsafe_allow_html=True,
                    )

                st.subheader("Answer")
                if result["valid"] and not str(result["answer"]).startswith("Error"):
                    st.markdown(
                        f'<div class="answer">= {result["answer"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="error">{result["answer"]}</div>',
                        unsafe_allow_html=True,
                    )

            if result["symbols"]:
                st.subheader("Per-Symbol Predictions")
                cards = []
                for sym in result["symbols"]:
                    conf = float(sym["confidence"])
                    conf_mark = (
                        "high"
                        if conf >= 0.9
                        else "med"
                        if conf >= confidence_threshold
                        else "low"
                    )
                    cards.append(
                        {
                            "index": sym["index"] + 1,
                            "char": sym["char"],
                            "confidence": f"{conf * 100:.1f}%",
                            "flag": conf_mark,
                            "bbox": str(tuple(sym["bbox"])),
                        }
                    )
                st.dataframe(cards, use_container_width=True, hide_index=True)

                with st.expander("Manual Symbol Correction"):
                    all_chars = list(config.LABEL_MAP.values())
                    corrections: Dict[str, str] = {}
                    cols = st.columns(min(len(result["symbols"]), 8))
                    for i, sym in enumerate(result["symbols"]):
                        with cols[i % len(cols)]:
                            idx = (
                                all_chars.index(sym["char"])
                                if sym["char"] in all_chars
                                else 0
                            )
                            new_char = st.selectbox(
                                f"S{i + 1}",
                                options=all_chars,
                                index=idx,
                                key=f"corr_{i}",
                            )
                            if new_char != sym["char"]:
                                corrections[str(i)] = new_char

                    if corrections and st.button("Re-evaluate", type="secondary"):
                        corrected = recognize_with_corrections(
                            input_image,
                            corrections=corrections,
                            model_path=model_path,
                        )
                        st.markdown(
                            f'<div class="equation">{corrected["equation"]}</div>',
                            unsafe_allow_html=True,
                        )
                        if corrected["valid"]:
                            st.markdown(
                                f'<div class="answer">= {corrected["answer"]}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="error">{corrected["answer"]}</div>',
                                unsafe_allow_html=True,
                            )

    with tabs[1]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Model Performance Analysis")
        _render_metrics_panel(model_path)

        # Confusion matrix heatmap
        cm_path = os.path.join(os.path.dirname(model_path), "confusion_matrix.npy")
        if not os.path.isfile(cm_path):
            cm_path = os.path.join(config.MODEL_DIR, "confusion_matrix.npy")
        if os.path.isfile(cm_path):
            st.subheader("Confusion Matrix")
            cm = np.load(cm_path)
            label_names = list(config.LABEL_MAP.values())

            fig_cm, ax_cm = plt.subplots(figsize=(10, 8))
            im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
            fig_cm.colorbar(im, ax=ax_cm)
            ticks = np.arange(len(label_names))
            ax_cm.set_xticks(ticks)
            ax_cm.set_xticklabels(label_names, rotation=45, ha="right")
            ax_cm.set_yticks(ticks)
            ax_cm.set_yticklabels(label_names)
            thresh = cm.max() / 2.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax_cm.text(
                        j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=7,
                    )
            ax_cm.set_ylabel("True Label")
            ax_cm.set_xlabel("Predicted Label")
            fig_cm.tight_layout()
            st.pyplot(fig_cm, use_container_width=True)

            # Per-class accuracy bar chart
            st.subheader("Per-Class Accuracy")
            per_class_acc = []
            for i in range(len(label_names)):
                total = cm[i].sum()
                correct = cm[i, i] if i < cm.shape[1] else 0
                acc = correct / total if total > 0 else 0
                per_class_acc.append({"class": label_names[i], "accuracy": round(acc, 3)})

            fig_bar, ax_bar = plt.subplots(figsize=(10, 4))
            classes = [d["class"] for d in per_class_acc]
            accs = [d["accuracy"] for d in per_class_acc]
            colors = ["#0d9488" if a >= 0.9 else "#f59e0b" if a >= 0.7 else "#ef4444"
                       for a in accs]
            ax_bar.bar(classes, accs, color=colors)
            ax_bar.set_ylim(0, 1.05)
            ax_bar.set_ylabel("Accuracy")
            ax_bar.set_title("Per-Class Accuracy")
            ax_bar.axhline(y=0.9, color="#0d9488", linestyle="--", alpha=0.5, label="90%")
            ax_bar.legend()
            for i, v in enumerate(accs):
                ax_bar.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
            fig_bar.tight_layout()
            st.pyplot(fig_bar, use_container_width=True)

        # Confusion matrix PNG if available
        cm_png = os.path.join(os.path.dirname(model_path), "confusion_matrix.png")
        if not os.path.isfile(cm_png):
            cm_png = os.path.join(config.MODEL_DIR, "confusion_matrix.png")

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    _main()
