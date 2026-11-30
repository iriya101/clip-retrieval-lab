# Photo Recall

Find photos by what you remember seeing. Point Photo Recall at a folder of camera files, screenshots or scanned receipts and type a description such as `a receipt on a desk` or `a dog in the water`. Preview the closest matches, copy the full file path, or download the original.

## Run the app

Use Python 3.10 or later on the computer that holds your photos.

```sh
python -m pip install -r requirements-app.txt
python photo_app.py
```

The app opens at `http://127.0.0.1:8765`. Click **Browse** to choose a folder, or paste the folder path if the native picker is unavailable. Click **Index folder**, then search with a short English phrase. To start with a specific folder, run `python photo_app.py --folder "/path/to/photos"`.

- JPG, JPEG, PNG and WebP files are indexed recursively. **Refresh index** adds new photos, updates changed files and removes missing files from results. Unchanged photos reuse their cached features.
- The first scan downloads the public TinyCLIP checkpoint if it is missing. After it is cached, indexing and search work offline. The app runs on loopback and keeps originals in place. It stores thumbnails and embeddings in `.cache/photo-recall/`.
- Results are ranked by visual similarity. The ranking can miss objects or mix up similar scenes, especially in small text-heavy images. Keep the original filenames for exact filename lookup in your file manager.

## Model and evaluation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iriya101/clip-retrieval-lab/blob/main/retrieval_lab.ipynb)

The app uses the text-to-image direction of the PyTorch experiment below. Both training variants use real Flickr8k image–caption pairs and are compared with the unchanged TinyCLIP checkpoint.

## Method

1. Encode each photo once with TinyCLIP's vision tower. Encode all five captions with its text tower. Cache normalized features by official split, with image hashes and pinned model and dataset revisions.
2. Train a rank-64 residual adapter on each tower's output. The adapters start as identity mappings. All five captions are positives for their image, and every other image in the minibatch provides negatives. A cosine anchoring term discourages large changes to the pretrained embeddings.
3. Compare the contrastive objective with a variant that also penalizes each query's highest-scoring negative in the batch. Select checkpoints by mean Recall@K on the validation split.
4. Benchmark exact cosine retrieval in both directions. Report Recall@1, @5 and @10 and use paired image-level bootstrap intervals for the change in Recall@1.

## Reference experiment

The CPU reference run uses the first 3,000 rows in the official training split and the full 1,000-photo validation and test splits. One exact duplicate training photo was dropped, leaving 2,999 photos and 14,995 training captions. Each photo has five captions. The code checks for exact image overlap between splits. No dataset media is committed.

| Model | I→T R@1 | I→T R@5 | I→T R@10 | T→I R@1 | T→I R@5 | T→I R@10 | Mean recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot TinyCLIP | 58.70% | 84.10% | 90.80% | 40.98% | 69.26% | 80.36% | 70.70% |
| Contrastive adapters | 54.90% | 82.20% | 90.00% | 42.68% | 73.80% | 83.96% | 71.26% |
| Adapters + hard negatives | 55.20% | 82.50% | 90.00% | 42.96% | 73.72% | 84.12% | 71.42% |

The validation-selected hard-negative variant trains 131,072 parameters. On test, text-to-image R@1 rose by **1.98 percentage points** versus zero-shot TinyCLIP (95% paired bootstrap interval **+0.14 to +3.66 pp**). Image-to-text R@1 fell by **3.50 pp** (95% interval **−6.60 to −0.60 pp**). The small mean-recall gain hides this trade-off, and the incremental gain from hard negatives over the plain adapter is small in this single-seed run.

[Raw metrics and epoch logs](metrics.json) · [Validation-selected weights](adapters.pt)

![Validation recall by epoch for zero-shot TinyCLIP and both adapter variants](validation-curves.png)

For image-to-text retrieval, a hit means that any of the image's five captions appears in the top K of the 5,000-caption test gallery. For text-to-image, each caption has one correct photo among 1,000. Mean recall averages the six directional recall scores.

## Reproduce

```sh
python -m pip install -r requirements.txt
python encode.py --device auto
python train.py --device auto
python -m unittest -v test_retrieval
```

The extract step downloads the pinned backbone and dataset shards and caches embeddings locally. Use `--train-limit 0` to encode all 6,000 training photos. The same commands run in the Colab notebook. Training exports the selected adapter weights and per-epoch metrics to `runs/reference/`.

## Search your own images

```sh
python search.py index ./photos ./runs/gallery.pt
python search.py query ./runs/gallery.pt "a dog running on a beach" --adapters adapters.pt --top-k 3
```

Remove the `--adapters` argument to query with zero-shot TinyCLIP against the same index. The returned scores are cosine similarities.

## Limits and sources

The adapters train on cached embeddings. The original CLIP towers remain frozen. This experiment measures retrieval on Flickr8k and does not cover caption generation or out-of-domain retrieval. The base model's pretraining corpus may overlap with Flickr8k. The split check detects exact duplicates within the downstream split structure only.

- [Flickr8k distribution used in this project](https://huggingface.co/datasets/jxie/flickr8k/tree/56f58c967835f7c508d684f36bd7897cca9d7634) and [Flickr8k paper](https://jair.org/index.php/jair/article/view/10833).
- [TinyCLIP weights used in this project](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c) and [TinyCLIP paper](https://openaccess.thecvf.com/content/ICCV2023/html/Wu_TinyCLIP_CLIP_Distillation_via_Affinity_Mimicking_and_Weight_Inheritance_ICCV_2023_paper.html).
