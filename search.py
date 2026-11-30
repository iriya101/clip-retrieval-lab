"""Build a reusable local image index and search it with a text query."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

from encode import CLIPEncoder, MODEL_ID, MODEL_REV, device_for
from retrieval import RetrievalAdapters

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def build_index(args, encoder):
    files = sorted(path for path in args.images.rglob("*")
                   if path.is_file() and path.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f"No supported images in {args.images}")
    features = []
    for start in range(0, len(files), args.batch_size):
        images = []
        for path in files[start:start + args.batch_size]:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        features.append(encoder.images(images))
    args.index.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": MODEL_ID, "model_revision": MODEL_REV,
        "files": [str(path.relative_to(args.images)) for path in files],
        "images": torch.cat(features),
    }, args.index)
    print(f"Indexed {len(files)} images in {args.index}")


@torch.inference_mode()
def query_index(args, encoder):
    index = torch.load(args.index, map_location="cpu", weights_only=True)
    if (index["model"], index["model_revision"]) != (MODEL_ID, MODEL_REV):
        raise ValueError("Index was built with a different backbone")
    images = index["images"]
    text = encoder.texts([args.query])
    if args.adapters:
        checkpoint = torch.load(args.adapters, map_location="cpu", weights_only=True)
        if (checkpoint["model"], checkpoint["model_revision"], checkpoint["dim"]) != (
            MODEL_ID, MODEL_REV, encoder.dim,
        ):
            raise ValueError("Adapter checkpoint was built for a different backbone")
        adapters = RetrievalAdapters(checkpoint["dim"], checkpoint["rank"]).eval()
        adapters.load_state_dict(checkpoint["weights"])
        # The same frozen gallery can serve zero-shot or adapted search.
        images, text = adapters.image(images), adapters.text(text)
    scores, indices = (images @ text.squeeze(0)).topk(min(args.top_k, len(images)))
    results = [{"image": index["files"][int(row)], "similarity": round(float(score), 5)}
               for row, score in zip(indices, scores)]
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")
    build.add_argument("images", type=Path)
    build.add_argument("index", type=Path)
    build.add_argument("--batch-size", type=int, default=32)
    query = commands.add_parser("query")
    query.add_argument("index", type=Path)
    query.add_argument("query")
    query.add_argument("--adapters", type=Path)
    query.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or getattr(args, "batch_size", 1) < 1 or getattr(args, "top_k", 1) < 1:
        parser.error("threads, batch size and top-k must be positive")
    torch.set_num_threads(args.threads)
    encoder = CLIPEncoder(device_for(args.device))
    if args.command == "index":
        build_index(args, encoder)
    else:
        query_index(args, encoder)


if __name__ == "__main__":
    main()
