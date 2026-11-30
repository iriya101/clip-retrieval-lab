"""Low-rank residual adapters, contrastive training loss and exact retrieval metrics."""

import torch
from torch import nn
from torch.nn import functional as F

RANKS = (1, 5, 10)


class ResidualAdapter(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, features):
        update = self.up(F.gelu(self.down(features)))
        return F.normalize(features + update, dim=-1)


class RetrievalAdapters(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.image = ResidualAdapter(dim, rank)
        self.text = ResidualAdapter(dim, rank)


def training_loss(images, captions, hard_weight, temperature=0.07):
    """Every caption belonging to an image is a positive in the same batch."""
    n, captions_per_image, dim = captions.shape
    owners = torch.arange(n, device=images.device).repeat_interleave(captions_per_image)
    positives = torch.arange(n, device=images.device)[:, None].eq(owners[None, :])
    logits = images @ captions.reshape(-1, dim).T
    scaled = logits / temperature
    image_loss = -(scaled.log_softmax(dim=1)[positives]).mean()
    text_loss = F.cross_entropy(scaled.T, owners)
    loss = (image_loss + text_loss) * 0.5
    if hard_weight and n > 1:
        positive_score = logits[positives].reshape(n, captions_per_image).mean(dim=1)
        image_negative = logits.masked_fill(positives, -torch.inf).amax(dim=1)
        text_negative = logits.masked_fill(positives, -torch.inf).amax(dim=0)
        hardest_image = F.relu(0.1 + image_negative - positive_score).mean()
        hardest_text = F.relu(0.1 + text_negative - logits[positives]).mean()
        loss = loss + hard_weight * (hardest_image + hardest_text) * 0.5
    return loss


@torch.inference_mode()
def recall_hits(queries, gallery, query_owners, gallery_owners, chunk_size=256):
    """Return per-query hit masks for an exact cosine-similarity search."""
    top_k = min(max(RANKS), len(gallery))
    hits = []
    for start in range(0, len(queries), chunk_size):
        stop = start + chunk_size
        ids = (queries[start:stop] @ gallery.T).topk(top_k, dim=1).indices
        match = gallery_owners[ids].eq(query_owners[start:stop, None])
        hits.append(torch.stack([match[:, :k].any(dim=1) for k in RANKS], dim=1))
    return torch.cat(hits)


@torch.inference_mode()
def evaluate(images, captions, adapters=None):
    n, captions_per_image, dim = captions.shape
    if adapters is not None:
        images = adapters.image(images)
        captions = adapters.text(captions)
    captions = captions.reshape(-1, dim)
    image_owners = torch.arange(n, device=images.device)
    caption_owners = image_owners.repeat_interleave(captions_per_image)
    i2t = recall_hits(images, captions, image_owners, caption_owners)
    t2i = recall_hits(captions, images, caption_owners, image_owners)
    scores = {
        "image_to_text": dict(zip(map(str, RANKS), i2t.float().mean(dim=0).tolist())),
        "text_to_image": dict(zip(map(str, RANKS), t2i.float().mean(dim=0).tolist())),
        "mean_recall": torch.cat([i2t.float().mean(dim=0), t2i.float().mean(dim=0)]).mean().item(),
    }
    # Both directions are grouped by image for a paired cluster bootstrap.
    grouped_t2i = t2i[:, 0].reshape(n, captions_per_image).float().mean(dim=1)
    return scores, torch.stack([i2t[:, 0], grouped_t2i], dim=1).cpu()


def bootstrap_delta(reference, observed, seed, draws=2000):
    delta = observed - reference
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(delta), (draws, len(delta)), generator=rng)
    interval = torch.quantile(delta[indices].mean(dim=1), torch.tensor([0.025, 0.975]), dim=0)
    return {direction: {"delta": delta[:, index].mean().item(),
                        "ci95": interval[:, index].tolist()}
            for index, direction in enumerate(("image_to_text", "text_to_image"))}
