"""
AI Face Swap Tool — Gradio Web UI with multi-face selection.
"""
import tempfile
import os
import gradio as gr
import cv2
import numpy as np
from face_swap import (
    detect_faces, draw_face_labels, swap_face,
    get_face_analyser, get_face_swapper,
)


print("Loading face analysis model (buffalo_l)... This may take a moment on first run.")
analyser = get_face_analyser()
print("Loading face swap model (inswapper_128)...")
swapper = get_face_swapper()
print("Models loaded! Ready to swap faces.")


def on_source_upload(source_image):
    """When user uploads source photo, detect faces and show numbered preview."""
    if source_image is None:
        return None, gr.update(choices=[], value=[]), gr.update(visible=False)

    source_bgr = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
    faces = detect_faces(source_bgr, analyser)

    if not faces:
        raise gr.Error("No faces detected in the source photo. Please upload a photo with visible faces.")

    annotated_bgr = draw_face_labels(source_bgr, faces)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    face_choices = [f"Face {i + 1}" for i in range(len(faces))]
    default_selection = face_choices  # select all by default

    return (
        annotated_rgb,
        gr.update(choices=face_choices, value=default_selection, visible=True),
        gr.update(visible=True),
    )


def process_swap(source_image, face_image, selected_faces):
    """Perform the face swap on selected faces."""
    if source_image is None:
        raise gr.Error("Please upload a source photo first.")
    if face_image is None:
        raise gr.Error("Please upload a face photo (the new face to use).")
    if not selected_faces:
        raise gr.Error("Please select at least one face to replace.")

    face_indices = [int(f.split(" ")[1]) - 1 for f in selected_faces]

    source_bgr = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
    face_bgr = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)

    try:
        result_bgr = swap_face(source_bgr, face_bgr, analyser=analyser, swapper=swapper, face_indices=face_indices)
    except ValueError as e:
        raise gr.Error(str(e))

    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

    tmp_path = os.path.join(tempfile.gettempdir(), "face_swap_result.png")
    cv2.imwrite(tmp_path, result_bgr)
    return result_rgb, tmp_path


css = """
.gradio-container {
    max-width: 1060px !important;
    margin: auto !important;
}
"""

with gr.Blocks(css=css, title="AI Face Swap") as demo:
    gr.Markdown("# 🎭 AI Face Swap")
    gr.Markdown(
        "**Step 1:** Upload a source photo → faces are auto-detected and numbered.\n\n"
        "**Step 2:** Choose which face(s) to replace, upload the new face, and hit swap!"
    )

    with gr.Row():
        with gr.Column():
            source_input = gr.Image(label="📸 Source Photo — upload to detect faces", type="numpy")
        with gr.Column():
            face_preview = gr.Image(label="🔍 Detected Faces", type="numpy", interactive=False)

    face_selector = gr.CheckboxGroup(
        label="Select face(s) to replace",
        choices=[],
        visible=False,
    )

    with gr.Row(visible=False) as swap_row:
        with gr.Column():
            face_input = gr.Image(label="🧑 Face Photo — the new face to use", type="numpy")
        with gr.Column():
            result_output = gr.Image(label="✨ Result", type="numpy")
            download_output = gr.File(label="📥 Download Result", visible=False)

    swap_btn = gr.Button("🔄 Swap Faces", variant="primary", visible=False)

    source_input.change(
        fn=on_source_upload,
        inputs=[source_input],
        outputs=[face_preview, face_selector, swap_row],
    )

    source_input.change(
        fn=lambda: gr.update(visible=True),
        inputs=[],
        outputs=[swap_btn],
    )

    def run_swap_and_show(source_image, face_image, selected_faces):
        result_img, file_path = process_swap(source_image, face_image, selected_faces)
        return result_img, gr.update(value=file_path, visible=True)

    swap_btn.click(
        fn=run_swap_and_show,
        inputs=[source_input, face_input, face_selector],
        outputs=[result_output, download_output],
    )

    gr.Markdown(
        "---\n"
        "**How it works:** Uses [InsightFace](https://github.com/deepinsight/insightface) for face detection "
        "and `inswapper_128` model for face replacement. Faces are numbered left-to-right."
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
