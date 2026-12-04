"""
Helpers for locating InsightFace ONNX models.

Models are resolved in this order:
1. A local file given in config.json (if it exists and is an .onnx file)
2. The InsightFace 'antelopev2' model pack in ~/.insightface/models
   (downloaded automatically on first use)
"""
import glob
import os

PACK_NAME = 'antelopev2'
CPU_PROVIDERS = ['CPUExecutionProvider']


def local_onnx(model_path):
    """Return model_path if it points to an existing .onnx file, else None."""
    if model_path and model_path.lower().endswith('.onnx') and os.path.isfile(model_path):
        return model_path
    return None


def find_pack_file(filename, download=True):
    """
    Find a model file inside the antelopev2 pack.

    The pack's zip contains a nested 'antelopev2' folder on some versions,
    so the pack directory is searched recursively.

    Args:
        filename: e.g. 'glintr100.onnx' or 'scrfd_10g_bnkps.onnx'
        download: Download the pack if it is not present

    Returns:
        Absolute path to the file, or None if it is not available
    """
    pack_dir = os.path.join(os.path.expanduser('~'), '.insightface', 'models', PACK_NAME)

    def search():
        matches = glob.glob(os.path.join(pack_dir, '**', filename), recursive=True)
        return matches[0] if matches else None

    found = search()
    if found or not download:
        return found

    from insightface.utils.storage import ensure_available
    print(f"Downloading InsightFace '{PACK_NAME}' model pack (first run only)...")
    ensure_available('models', PACK_NAME)
    return search()


def load_onnx_model(path):
    """Load an InsightFace ONNX model on CPU."""
    from insightface.model_zoo import model_zoo
    model = model_zoo.get_model(path, providers=CPU_PROVIDERS)
    if model is None:
        raise RuntimeError(f"InsightFace could not identify model: {path}")
    return model
