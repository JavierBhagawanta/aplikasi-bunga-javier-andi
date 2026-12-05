"""Inferensi model asli S3 dengan preprocessing yang sama seperti notebook."""
from __future__ import annotations

import hashlib
import io
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

LABELS = ["Daisy", "Dandelion", "Mawar", "Bunga matahari", "Tulip"]
FOLDERS = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
S3_SHA256 = "7433fbbc9c80ba6708f5df36bb1e80e2ac279153038096471011ebc8f45304f2"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


class InputError(ValueError):
    """Masukan gambar tidak memenuhi format yang didukung."""


class ModelError(ValueError):
    """Berkas model atau metadata tidak sesuai ekspor penelitian."""


@dataclass
class ModelBundle:
    model: Any
    metadata: dict


def read_metadata(path: Path) -> dict:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelError("Metadata model tidak dapat dibaca. Ekstrak ulang paket aplikasi.") from exc
    if not isinstance(metadata, dict):
        raise ModelError("Format metadata model tidak sesuai.")
    expected = {
        "skenario": "S3", "model": "MobileNetV2", "dipilih_dari": "validation",
        "input_shape": [224, 224, 3], "urutan_label": LABELS, "folder_label": FOLDERS,
        "input_dtype": "float32", "input_rentang": [0, 255], "warna": "RGB",
        "resize": "bilinear", "normalisasi_di_model": "x / 127.5 - 1",
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ModelError("Metadata tidak cocok dengan model S3 penelitian ini.")
    hashes = metadata.get("model_sha256")
    if not isinstance(hashes, dict) or hashes.get("S3") != S3_SHA256:
        raise ModelError("Identitas model S3 pada metadata tidak sesuai.")
    return metadata


def load_bundle(model_path: Path, metadata_path: Path) -> ModelBundle:
    metadata = read_metadata(metadata_path)
    try:
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ModelError("Berkas model tidak ditemukan. Ekstrak seluruh isi ZIP terlebih dahulu.") from exc
    if digest != S3_SHA256:
        raise ModelError("Berkas model berubah atau unduhannya belum lengkap. Ekstrak ulang paket asli.")
    import tensorflow as tf
    try:
        model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    except Exception as exc:
        raise ModelError("Model belum dapat dimuat. Gunakan lingkungan Python dan requirements.txt dari paket ini.") from exc
    if tuple(model.input_shape[1:]) != (224, 224, 3) or tuple(model.output_shape[1:]) != (5,):
        raise ModelError("Bentuk masukan atau keluaran model tidak sesuai.")
    scale = model.get_layer("skala_mobilenet")
    if not np.isclose(scale.scale, 1 / 127.5) or not np.isclose(scale.offset, -1):
        raise ModelError("Normalisasi di dalam model tidak sesuai metadata.")
    return ModelBundle(model, metadata)


def validate_image(data: bytes) -> tuple[int, int]:
    if not data:
        raise InputError("Pilih foto JPG atau PNG terlebih dahulu.")
    if len(data) > MAX_BYTES:
        raise InputError("Ukuran foto maksimal 10 MB. Gunakan foto yang lebih kecil.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise InputError("Format foto belum didukung. Gunakan berkas JPG atau PNG asli.")
                width, height = image.size
                if width < 1 or height < 1 or width * height > MAX_PIXELS:
                    raise InputError("Resolusi foto maksimal 20 megapiksel. Perkecil foto terlebih dahulu.")
                if getattr(image, "n_frames", 1) != 1:
                    raise InputError("Gunakan satu foto statis, bukan gambar animasi.")
                image.verify()
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise InputError("Berkas tidak dapat dibaca sebagai foto. Coba JPG atau PNG lain.") from exc
    return width, height


def prepare_image(data: bytes):
    """Jangan /255: Rescaling MobileNetV2 sudah tersimpan di model.keras."""
    validate_image(data)
    import tensorflow as tf
    try:
        # Urutan operasi ini sama persis dengan decode_and_resize pada Colab.
        rgb = tf.io.decode_image(data, channels=3, expand_animations=False)
        rgb.set_shape([None, None, 3])
        resized = tf.image.resize(rgb, [224, 224], method="bilinear")
        batch = tf.expand_dims(tf.cast(resized, tf.float32), axis=0)
    except (tf.errors.InvalidArgumentError, ValueError) as exc:
        raise InputError("Isi foto gagal diproses. Coba simpan ulang sebagai JPG atau PNG.") from exc
    return batch, rgb.numpy()


def predict_scores(bundle: ModelBundle, batch) -> np.ndarray:
    scores = np.asarray(bundle.model(batch, training=False).numpy(), dtype=np.float64)
    if (scores.shape != (1, 5) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()
            or not np.isclose(scores.sum(), 1, atol=1e-4)):
        raise ModelError("Keluaran prediksi tidak valid. Muat ulang aplikasi dan coba kembali.")
    return scores[0]
