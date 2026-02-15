"""
Download the inswapper_128.onnx model for face swapping.
"""
import os
import urllib.request
import sys


MODEL_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "inswapper_128.onnx")


def download_model():
    if os.path.exists(MODEL_PATH):
        print(f"Model already exists at {MODEL_PATH}")
        return MODEL_PATH

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Downloading inswapper_128.onnx model...")
    print(f"From: {MODEL_URL}")
    print(f"To:   {MODEL_PATH}")
    print("This may take a few minutes (~500MB)...")

    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 / total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  {percent:5.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress_hook)
        print(f"\nModel downloaded successfully!")
        return MODEL_PATH
    except Exception as e:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        print(f"\nError downloading model: {e}")
        raise


if __name__ == "__main__":
    download_model()
