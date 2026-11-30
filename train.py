"""Fit adapters and evaluate zero-shot, contrastive and hard-negative variants."""

import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from encode import DATASET_ID, DATASET_REV, MODEL_ID, MODEL_REV, device_for
from retrieval import RetrievalAdapters, bootstrap_delta, evaluate, training_loss


def read_feature_splits(cache, device):
    metadata, splits, hashes = {}, {}, {}
    for split in ("train", "validation", "test"):
        path = cache / f"{split}.pt"
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["split"], data["model_revision"], data["dataset_revision"]) != (
            split, MODEL_REV, DATASET_REV,
        ):
            raise ValueError(f"Feature cache does not match the pinned data and model: {path}")
        images, captions = data["images"], data["captions"]
        image_hashes = data["image_hashes"]
        if len(image_hashes) != len(images) or captions.shape != (len(images), 5, images.shape[-1]):
            raise ValueError(f"Misaligned features in {path}")
        seen = set()
        unique = []
        for index, digest in enumerate(image_hashes):
            if digest not in seen:
                unique.append(index)
                seen.add(digest)
        discarded = len(images) - len(unique)
        if discarded:
            if split != "train":
                raise ValueError(f"Duplicate images in the evaluation split: {split}")
            images, captions = images[unique], captions[unique]
            print(f"train: discarded {discarded} exact duplicate image(s)", flush=True)
        metadata[split] = {
            "images": len(images), "captions": len(images) * captions.shape[1],
            "discarded_duplicates": discarded,
        }
        splits[split] = images.to(device), captions.to(device)
        hashes[split] = set(image_hashes)
    for a, b in itertools.combinations(hashes, 2):
        if hashes[a] & hashes[b]:
            raise ValueError(f"Exact duplicate image bytes across splits: {a}, {b}")
    return splits, metadata


def fit(args, train, validation, hard_weight, device):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    images, captions = train
    model = RetrievalAdapters(images.shape[-1], args.rank).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_recall, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(images), generator=rng).split(args.batch_size):
            indices = indices.to(device)
            raw_images, raw_captions = images[indices], captions[indices]
            image_features, text_features = model.image(raw_images), model.text(raw_captions)
            loss = training_loss(image_features, text_features, hard_weight)
            # Discourage small-data adaptation from erasing the pretrained geometry.
            anchor = (raw_images * image_features).sum(dim=-1).mean()
            anchor += (raw_captions * text_features).sum(dim=-1).mean()
            loss = loss + args.anchor_weight * (2 - anchor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(indices)

        model.eval()
        validation_scores, _ = evaluate(*validation, model)
        history.append({"epoch": epoch, "train_loss": total_loss / len(images),
                        "validation": validation_scores})
        if validation_scores["mean_recall"] > best_recall:
            best_recall = validation_scores["mean_recall"]
            best_epoch = epoch
            best_weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
        print(f"hard={hard_weight:g} epoch={epoch:02} "
              f"val mean recall={validation_scores['mean_recall']:.2%}", flush=True)
    model.load_state_dict(best_weights)
    return model, {
        "best_epoch": best_epoch,
        "best_validation_mean_recall": best_recall,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/features"))
    parser.add_argument("--output", type=Path, default=Path("runs/reference"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--anchor-weight", type=float, default=0.5)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.rank, args.threads) < 1 or args.batch_size < 2:
        parser.error("use positive epochs, rank and threads, and a batch size of at least two")
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    splits, counts = read_feature_splits(args.cache, device)
    baseline_val, _ = evaluate(*splits["validation"])
    baseline, reference_hits = evaluate(*splits["test"])
    reports = {"zero_shot": {"test": baseline, "validation": baseline_val}}
    candidates = {}
    for name, hard_weight in (("contrastive", 0.0), ("contrastive_hard", args.hard_weight)):
        model, report = fit(args, splits["train"], splits["validation"], hard_weight, device)
        report["test"], test_hits = evaluate(*splits["test"], model)
        report["test_r1_delta_vs_zero_shot"] = bootstrap_delta(reference_hits, test_hits, args.seed)
        reports[name] = report
        candidates[name] = model
    chosen = max(candidates, key=lambda name: reports[name]["best_validation_mean_recall"])
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": MODEL_ID, "model_revision": MODEL_REV, "rank": args.rank,
        "dim": splits["train"][0].shape[-1], "variant": chosen,
        "weights": {name: weight.cpu() for name, weight in candidates[chosen].state_dict().items()},
    }, args.output / "adapters.pt")
    metrics = {
        "dataset": DATASET_ID, "dataset_revision": DATASET_REV,
        "model": MODEL_ID, "model_revision": MODEL_REV, "pytorch": str(torch.__version__),
        "device": device, "counts": counts, "selected_variant": chosen,
        "config": {key: value for key, value in vars(args).items() if not isinstance(value, Path)},
        "fit_and_eval_seconds": round(time.perf_counter() - start, 2), "models": reports,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for name, report in reports.items():
        print(name, json.dumps(report["test"]))


if __name__ == "__main__":
    main()
