import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

snapshot_download(
    "Meehai/dronescapes",
    repo_type="dataset",
    local_dir="/data/datasets/dronescapes_demo",
    allow_patterns=[
        "data/train_set/rgb/part0/atanasie_DJI_0652*",
        "data/train_set/depth_ufo/part0/atanasie_DJI_0652*",
    ],
    max_workers=8,
)
print("DL_DONE")
