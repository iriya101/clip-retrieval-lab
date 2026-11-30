"""Download pinned Flickr8k shards and cache frozen TinyCLIP embeddings."""

import argparse
import hashlib
import io
import itertools
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.nn import functional as F
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

MODEL_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
MODEL_REV = "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c"
DATASET_ID = "jxie/flickr8k"
DATASET_REV = "56f58c967835f7c508d684f36bd7897cca9d7634"
CAPTIONS = tuple(f"caption_{index}" for index in range(5))
FILES = {
    "train": (
        "train-00000-of-00002-2f8f6bfa852eac4b.parquet",
        "train-00001-of-00002-2173151d8cd6c7fb.parquet",
    ),
    "validation": ("validation-00000-of-00001-7025a2b596f14b7b.parquet",),
    "test": ("test-00000-of-00001-42a2661d12c73e48.parquet",),
}


def device_for(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return requested


class CLIPEncoder:
    def __init__(self, device, local_files_only=False):
        self.device = device
        source = {"revision": MODEL_REV, "local_files_only": local_files_only}
        self.model = CLIPModel.from_pretrained(
            MODEL_ID, use_safetensors=True, **source,
        ).eval().requires_grad_(False).to(device)
        self.processor = CLIPImageProcessor.from_pretrained(MODEL_ID, **source)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_ID, **source)
        self.dim = self.model.config.projection_dim

    @torch.inference_mode()
    def images(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        features = self.model.get_image_features(**inputs)
        return F.normalize(features.float(), dim=-1).cpu()

    @torch.inference_mode()
    def texts(self, captions):
        inputs = self.tokenizer(
            captions, padding=True, truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.device)
        features = self.model.get_text_features(**inputs)
        return F.normalize(features.float(), dim=-1).cpu()


def batches(split, limit, batch_size):
    import pyarrow.parquet as pq

    remaining = limit
    for filename in FILES[split]:
        path = hf_hub_download(
            DATASET_ID, filename=f"data/{filename}", repo_type="dataset",
            revision=DATASET_REV,
        )
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", *CAPTIONS]):
            rows = batch.to_pylist()
            if limit:
                rows = rows[:remaining]
                remaining -= len(rows)
            yield rows
            if limit and remaining == 0:
                return


def encode_split(encoder, split, limit, batch_size, output):
    image_features, text_features, hashes = [], [], []
    for batch_idx, rows in enumerate(batches(split, limit, batch_size), 1):
        images, captions = [], []
        for row in rows:
            raw = row["image"]["bytes"]
            hashes.append(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as image:
                images.append(image.convert("RGB"))
            captions.append(tuple(row[key].strip() for key in CAPTIONS))
        image_features.append(encoder.images(images))
        flat_captions = list(itertools.chain.from_iterable(captions))
        texts = torch.cat([encoder.texts(flat_captions[start:start + 128])
                           for start in range(0, len(flat_captions), 128)])
        text_features.append(texts.reshape(len(rows), len(CAPTIONS), encoder.dim))
        if batch_idx % 10 == 0:
            print(f"{split}: encoded {len(hashes)} images", flush=True)

    cache = {
        "dataset": DATASET_ID, "dataset_revision": DATASET_REV,
        "model": MODEL_ID, "model_revision": MODEL_REV, "split": split,
        "images": torch.cat(image_features), "captions": torch.cat(text_features),
        "image_hashes": hashes, "limit": limit,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".tmp")
    torch.save(cache, staged)
    os.replace(staged, output)
    print(f"{split}: saved {len(hashes)} images to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/features"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-limit", type=int, default=3000, help="0 encodes the full split")
    parser.add_argument("--eval-limit", type=int, default=0, help="0 encodes both full splits")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1 or min(args.train_limit, args.eval_limit) < 0:
        parser.error("batch size and threads must be positive, and limits nonnegative")
    torch.set_num_threads(args.threads)
    limits = {"train": args.train_limit, "validation": args.eval_limit, "test": args.eval_limit}
    pending = []
    for split, limit in limits.items():
        path = args.cache / f"{split}.pt"
        if path.exists():
            cached = torch.load(path, map_location="cpu", weights_only=True)
            key = (cached["model_revision"], cached["dataset_revision"], cached["limit"])
            if key == (MODEL_REV, DATASET_REV, limit):
                print(f"{split}: using {path}", flush=True)
                continue
        pending.append((split, limit, path))
    if pending:
        encoder = CLIPEncoder(device_for(args.device))
        for split, limit, path in pending:
            encode_split(encoder, split, limit, args.batch_size, path)


if __name__ == "__main__":
    main()
