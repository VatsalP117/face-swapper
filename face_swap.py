"""
Core face swap logic using insightface and inswapper_128 model.
"""
import os
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "inswapper_128.onnx")


def get_face_analyser():
    """Initialize and return the face analysis model."""
    face_analyser = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    face_analyser.prepare(ctx_id=0, det_size=(640, 640))
    return face_analyser


def get_face_swapper():
    """Load and return the inswapper model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run 'python download_model.py' first to download it."
        )
    model = insightface.model_zoo.get_model(MODEL_PATH, providers=["CPUExecutionProvider"])
    return model


def get_largest_face(faces):
    """Pick the face with the largest bounding box area."""
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def sort_faces_left_to_right(faces):
    """Sort faces by their left x-coordinate (left to right in image)."""
    return sorted(faces, key=lambda f: f.bbox[0])


def detect_faces(img, analyser=None):
    """
    Detect all faces in an image and return them sorted left-to-right.

    Returns:
        List of detected face objects, sorted left-to-right.
    """
    if analyser is None:
        analyser = get_face_analyser()
    faces = analyser.get(img)
    if not faces:
        return []
    return sort_faces_left_to_right(faces)


def draw_face_labels(img, faces):
    """
    Draw numbered bounding boxes on each detected face.

    Returns:
        Annotated image copy (BGR) with numbered rectangles.
    """
    annotated = img.copy()
    colors = [
        (0, 120, 255),   # orange
        (255, 50, 50),    # blue
        (50, 200, 50),    # green
        (200, 50, 200),   # purple
        (0, 200, 200),    # yellow
        (200, 100, 50),   # teal
        (100, 50, 200),   # red-ish
        (50, 200, 200),   # cyan
    ]
    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        color = colors[idx % len(colors)]
        thickness = max(2, int(min(img.shape[:2]) / 200))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"Face {idx + 1}"
        font_scale = max(0.6, min(img.shape[:2]) / 1000)
        font_thickness = max(1, int(font_scale * 2))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        cv2.rectangle(annotated, (x1, y1 - th - 14), (x1 + tw + 10, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 5, y1 - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)

    return annotated


def swap_face(source_img, face_img, analyser=None, swapper=None, face_indices=None):
    """
    Swap faces in source_img with the face from face_img.

    Args:
        source_img:   The target image (BGR) — faces here get replaced.
        face_img:     The reference image (BGR) — this face is used as the replacement.
        analyser:     Pre-loaded FaceAnalysis instance.
        swapper:      Pre-loaded swapper model.
        face_indices: List of 0-based indices specifying which faces in source_img to replace.
                      If None, replaces only the largest face (legacy behavior).

    Returns:
        result_img: The resulting image with faces swapped (BGR).
    """
    if analyser is None:
        analyser = get_face_analyser()
    if swapper is None:
        swapper = get_face_swapper()

    source_faces = detect_faces(source_img, analyser)
    if not source_faces:
        raise ValueError("No face detected in the source photo. Please upload a clear photo with a visible face.")

    face_faces = analyser.get(face_img)
    if not face_faces:
        raise ValueError("No face detected in the face photo. Please upload a clear photo with a visible face.")

    replacement_face = get_largest_face(face_faces)

    if face_indices is None:
        faces_to_swap = [get_largest_face(source_faces)]
    else:
        faces_to_swap = []
        for i in face_indices:
            if 0 <= i < len(source_faces):
                faces_to_swap.append(source_faces[i])
        if not faces_to_swap:
            raise ValueError("No valid face indices selected.")

    result = source_img.copy()
    for face in faces_to_swap:
        result = swapper.get(result, face, replacement_face, paste_back=True)

    return result
