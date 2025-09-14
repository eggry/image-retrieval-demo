# %%

# import os

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# os.environ["HF_HOME"] = "./.hf-home"

import numpy as np
import torch
from transformers import AutoModel
from pathlib import Path
import faiss
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt
from PIL import Image

# %%
# Load model
MODEL_NAME = "BAAI/BGE-VL-large"
DEVICE = "cuda:0"  # or "cpu"
DTYPE = torch.float32
model = AutoModel.from_pretrained(
    MODEL_NAME,
    device_map=DEVICE,
    torch_dtype=DTYPE,
    trust_remote_code=True,
)
model.set_processor(MODEL_NAME)
model.eval()
model.requires_grad_(False)

# %%
# Load existing image embeddings if available
EMBEDDING_PATH = Path("image_embeddings.pkl")
if EMBEDDING_PATH.exists():
    with open(EMBEDDING_PATH, "rb") as f:
        image_embeddings = pickle.load(f)
    print(f"Loaded {len(image_embeddings)} existing image embeddings")
else:
    image_embeddings = {}
    print(f"No existing image embeddings found at {EMBEDDING_PATH}")

# %%
# Update image embeddings

IMAGES_TO_UPDATE_DIR = (
    r""  # Path to your image folder. If empty, no update will be performed.
)

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".tiff",
    ".webp",
    ".jpeg",
]


def update_image_embeddings(image_embeddings):
    images_to_update = {
        str(p.resolve())
        for p in Path(IMAGES_TO_UPDATE_DIR).rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    if images_to_update := images_to_update - set(image_embeddings.keys()):
        print(f"Need to update {len(images_to_update)} images")

        # excluded_suffixes = {
        #     p.suffix
        #     for p in Path(update_image_dir).rglob("*")
        #     if p.suffix.lower() not in IMAGE_EXTENSIONS
        # }
        # print(f"excluded suffixes: {excluded_suffixes}")

        image_embeddings |= {
            img: model.encode(img).to(device="cpu", dtype=torch.float32).numpy()
            for img in tqdm(images_to_update)
        }

        with open(EMBEDDING_PATH, "wb") as f:
            pickle.dump(image_embeddings, f)
        print(f"Saved {len(image_embeddings)} image embeddings to {EMBEDDING_PATH}")
    else:
        print("All images are up to date")


if IMAGES_TO_UPDATE_DIR:
    update_image_embeddings(image_embeddings)
# %%
# Build FAISS index
if not image_embeddings:
    raise ValueError(
        "No image embeddings to retrieve. Please add some images to index."
    )

embeddings = np.concatenate(list(image_embeddings.values()), axis=0)
idx_to_path = dict(enumerate(image_embeddings.keys()))

index = faiss.index_factory(embeddings.shape[1], "Flat", faiss.METRIC_L2)
index.add(embeddings)

# %%


def show_image_grid(
    image_paths,
    image_titles=None,
    grid_title="",
    max_cols=5,
    col_width=1.5,
    row_height=1.5,
):
    num_images = len(image_paths)
    cols = min(max_cols, num_images)
    rows = (num_images + cols - 1) // cols
    figsize = (col_width * cols, row_height * rows)

    if image_titles is None:
        image_titles = []
    image_titles = list(image_titles) + [""] * (num_images - len(image_titles))

    _, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if num_images > 1 else [axes]

    for ax, path, title in zip(axes, image_paths, image_titles):
        try:
            img = Image.open(path)
            ax.imshow(img)
            ax.set_title(title, fontsize=6)
            ax.axis("off")
        except Exception as e:
            ax.text(0.5, 0.5, f"Error\n{e}", ha="center", va="center")
            ax.axis("off")

    for ax in axes[num_images:]:
        ax.axis("off")
    if grid_title:
        plt.suptitle(grid_title, fontsize=16)
    plt.tight_layout()
    plt.show()


# %%
# Text-to-Image Retrieval
query = "rainbow, color wheel, colorful, color circle"
k = 100

with torch.no_grad():
    query_vec = model.encode(
        text=query,
    ).to("cpu")

DD, II = index.search(query_vec, k=k)

dis = DD[0]
idxs = II[0]

paths = [idx_to_path[ind] for ind in idxs]
titles = [f"{i}: {p} ({d:.2f})" for i, (p, d) in enumerate(zip(idxs, dis), start=1)]

print(f"query text: {query}")
show_image_grid(paths, titles)
# %%
# Image+Text Retrieval
query_img_pth = idx_to_path[5385]
query_text = "Find a picture that also a color wheel"
k = 50

with torch.no_grad():
    query = model.encode(
        images=query_img_pth,
        text=query_text,
    ).to("cpu")

DD, II = index.search(query, k=k)

dis = DD[0]
idxs = II[0]

paths = [idx_to_path[ind] for ind in idxs]
titles = [f"{i}: {p} ({d:.2f})" for i, (p, d) in enumerate(zip(idxs, dis), start=1)]

print(f"query text: {query_text}")
show_image_grid([query_img_pth])
show_image_grid(paths, titles)
# %%
