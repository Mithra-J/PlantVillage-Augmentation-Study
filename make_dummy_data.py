"""Creates a tiny FAKE dataset so you can test the whole pipeline in VS Code
before downloading PlantVillage.  Run:  python make_dummy_data.py
Delete data/PlantVillage and cache/ afterwards, before using real data."""
import numpy as np
from PIL import Image

import config

rng = np.random.default_rng(0)
classes = ["Tomato___healthy", "Tomato___Late_blight", "Potato___Early_blight", "Pepper___Bacterial_spot"]
for ci, name in enumerate(classes):
    d = config.DATA_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    base = rng.integers(0, 255, 3)
    for i in range(60):
        arr = np.clip(base + rng.normal(0, 40, (96, 96, 3)), 0, 255).astype(np.uint8)
        arr[:, : 10 + ci * 15] = 255 - base   # class-specific stripe
        Image.fromarray(arr).save(d / f"img_{i:03d}.jpg")
print("Dummy dataset written to", config.DATA_DIR)
