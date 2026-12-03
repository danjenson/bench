"""Online frozen-feature ADE20K probing following the pinned DINOv3 recipe."""

import hashlib
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from itertools import batched, product
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from .api import ImageBatch
from .features import adapter_mode, extract, save_tensors
from .geometry import logits_on_canvas
from .images import resize_short_size, window_boxes
from .probes import miou, read_selection, segmentation_counts
from .progress import progress_bar
from .storage import contained_path, digest, file_digest, remove, write_json
from .tasks.segmentation import read_mask


def photometric(pixels, rng):
    # uint8 clipping between operations matches the reference augmentation.
    if rng.integers(2):
        pixels = (pixels.float() + rng.uniform(-32, 32)).clamp(0, 255).to(torch.uint8)
    contrast_first = bool(rng.integers(2))

    def contrast(value):
        return (value.float() * rng.uniform(0.5, 1.5)).clamp(0, 255).to(torch.uint8) if rng.integers(2) else value

    if contrast_first:
        pixels = contrast(pixels)
    if rng.integers(2):
        pixels = TF.adjust_saturation(pixels, float(rng.uniform(0.5, 1.5)))
    if rng.integers(2):
        pixels = TF.adjust_hue(pixels, float(rng.uniform(-0.5, 0.5)))
    return pixels if contrast_first else contrast(pixels)


def training_view(image, mask, task, rng):
    side = task["canvas"]
    width, height = resize_short_size(image.size, int(side * rng.uniform(*task["augmentation"]["scale_range"])))
    pixels = torch.from_numpy(np.array(image.resize((width, height), Image.Resampling.BILINEAR))).permute(2, 0, 1)
    # Tensor nearest interpolation follows the reference's mask backend.
    target = F.interpolate(torch.from_numpy(mask)[None, None].float(), size=(height, width), mode="nearest")[0, 0].long()
    for attempt in range(task["augmentation"]["crop_attempts"]):
        top = int(rng.integers(max(height - side, 0) + 1))
        left = int(rng.integers(max(width - side, 0) + 1))
        crop = target[top:top + side, left:left + side]
        counts = torch.bincount(crop[crop != 255], minlength=task["classes"])
        if attempt == task["augmentation"]["crop_attempts"] - 1 or ((counts > 0).sum() > 1 and counts.max() < task["augmentation"]["category_max_ratio"] * counts.sum()):
            break
    pixels = pixels[:, top:top + side, left:left + side]
    flipped = rng.random() < task["augmentation"]["flip_probability"]
    if flipped:
        pixels, crop = pixels.flip(-1), crop.flip(-1)
    pixels = photometric(pixels, rng).float() / 255
    crop_height, crop_width = crop.shape
    padded = pixels.new_tensor(task["augmentation"]["padding_rgb"])[..., None, None].expand(3, side, side).clone()
    padded[:, :crop_height, :crop_width] = pixels
    valid = torch.zeros((1, side, side), dtype=torch.bool)
    valid[:, :crop_height, :crop_width] = True
    labels = F.pad(crop, (0, side - crop_width, 0, side - crop_height), value=255)
    transform = torch.tensor([[(-side if flipped else side) / width, 0, (left + crop_width if flipped else left) / width],
                              [0, side / height, top / height], [0, 0, 1]], dtype=torch.float32)
    return padded, valid, transform, labels


class TrainingImages(Dataset):
    def __init__(self, root, rows, task, seed):
        self.root, self.rows, self.task, self.seed = root, rows, task, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, draw = item
        row = self.rows[index]
        with Image.open(contained_path(self.root, row["image"])) as stream:
            image = stream.convert("RGB")
        mask = read_mask(contained_path(self.root, row["mask"]), self.task)
        return (*training_view(image, mask, self.task, np.random.default_rng([self.seed, draw])), row["id"])


def training_batches(count, recipe, seed):
    generator = torch.Generator().manual_seed(seed)
    batch_size, draw, updates = recipe["batch_size"], 0, 0
    if count < batch_size:
        raise ValueError("ADE20K training needs at least one complete probe batch")
    while updates < recipe["updates"]:
        order = torch.randperm(count, generator=generator).tolist()
        for start in range(0, count - batch_size + 1, batch_size):
            yield [(index, draw + offset) for offset, index in enumerate(order[start:start + batch_size])]
            draw += batch_size
            updates += 1
            if updates == recipe["updates"]:
                return


class LinearHead(nn.Module):
    def __init__(self, width, classes, dropout, device):
        super().__init__()
        self.dropout = nn.Dropout2d(dropout)
        # A single process sees the whole effective batch, matching SyncBatchNorm.
        self.norm = nn.BatchNorm2d(width, device=device, dtype=torch.float32)
        self.linear = nn.Conv2d(width, classes, 1, device=device, dtype=torch.float32)
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, values):
        return self.linear(self.norm(self.dropout(values)))


class Encoder:
    def __init__(self, model, execution):
        self.model, self.execution = model, execution
        self.examples, self.reused, self.seconds, self.costs = 0, 0, 0.0, {}
        self.shape, self.dtype = None, None

    def __call__(self, images, valid, transforms, ids):
        device = self.execution.device
        batch = ImageBatch(images.to(device), valid.to(device), transforms.to(device), tuple(ids))
        started = time.monotonic()
        values = extract(self.model, batch, "spatial", self.execution, output_device=device)
        self.seconds += time.monotonic() - started
        self.examples += len(ids)
        shape = list(values["values"].shape[1:])
        if self.shape is not None and shape != self.shape:
            raise ValueError("ADE20K requires a fixed spatial grid shape for its fixed-size crops")
        self.shape, self.dtype = shape, str(values["values"].dtype)
        for name, costs in values["costs"].items():
            for cost in costs.tolist():
                item = self.costs.setdefault(name, {"count": 0, "sum": 0.0, "min": cost, "max": cost})
                item.update(count=item["count"] + 1, sum=item["sum"] + cost, min=min(item["min"], cost), max=max(item["max"], cost))
        return values

    def report(self):
        return {"extracted_examples": self.examples, "reused_examples": self.reused, "total_seconds": self.seconds,
                "cost_unit": "encoder-input-view", "costs": {name: {**item, "mean": item["sum"] / item["count"]} for name, item in self.costs.items()}}


def evaluation_image(root, row, task):
    with Image.open(contained_path(root, row["image"])) as stream:
        image = stream.convert("RGB")
    pixels = torch.from_numpy(np.array(image.resize(resize_short_size(image.size, task["canvas"]), Image.Resampling.BILINEAR)))
    return pixels.permute(2, 0, 1).float() / 255


def window_input(pixels, box):
    top, bottom, left, right = box
    height, width = pixels.shape[-2:]
    crop = pixels[:, top:bottom, left:right]
    transform = torch.tensor([[(right - left) / width, 0, left / width], [0, (bottom - top) / height, top / height], [0, 0, 1]], dtype=torch.float32)
    return crop[None], torch.ones((1, 1, *crop.shape[-2:]), dtype=torch.bool), transform[None]


def encoded_windows(encoder, pixels, sample_id, task, batch_size):
    height, width = pixels.shape[-2:]
    boxes = window_boxes(height, width, task["canvas"], task["evaluation_stride"])
    windows = []
    for group in batched(boxes, batch_size):
        crops, masks, transforms = zip(*(window_input(pixels, box) for box in group))
        transforms = torch.cat(transforms)
        features = encoder(torch.cat(crops), torch.cat(masks), transforms, [sample_id] * len(group))
        values = features["values"].float()
        windows.append((group, values, features["grid_to_original"], transforms.to(values.device)))
    return windows


def merged_logits(head, windows, size, original_shape, classes):
    """Yield consecutive FP32 class blocks; a panorama need not fit all 150 maps on the GPU."""
    head.eval()
    counts = windows[0][1].new_zeros(size)
    predictions = []
    for boxes, values, grids, transforms in windows:
        for box, coarse, grid, transform in zip(boxes, head(values), grids, transforms, strict=True):
            top, bottom, left, right = box
            counts[top:bottom, left:right] += 1
            predictions.append((box, coarse, grid, transform))

    # Bound each full-image or original-resolution allocation to 128 MiB (or one class).
    block_size = max(1, (128 << 20) // (4 * max(math.prod(size), math.prod(original_shape))))
    for start in range(0, classes, block_size):
        stop = min(start + block_size, classes)
        logits = counts.new_zeros((stop - start, *size))
        for (top, bottom, left, right), coarse, grid, transform in predictions:
            dense = logits_on_canvas(coarse[start:stop], grid, transform, (bottom - top, right - left))
            logits[:, top:bottom, left:right] += dense
        logits /= counts
        yield start, F.interpolate(logits[None], size=original_shape, mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def predict(encoder, head, pixels, original_shape, sample_id, task):
    windows = encoded_windows(encoder, pixels, sample_id, task, 1)
    return torch.cat([block.cpu() for _, block in merged_logits(head, windows, pixels.shape[-2:], original_shape, task["classes"])])


def winning_classes(head, windows, size, original_shape, classes):
    best, prediction = None, None
    for start, logits in merged_logits(head, windows, size, original_shape, classes):
        value, index = logits.max(0)
        if best is None:
            best, prediction = value, index
        else:
            # argmax chooses the first class on ties, including across blocks.
            prediction = torch.where(value > best, start + index, prediction)
            best = torch.maximum(best, value)
    return prediction.cpu()


@torch.no_grad()
def score_heads(encoder, heads, rows, root, task, seed, *, progress=None, keep_records=False):
    classes = task["classes"]
    intersections = torch.zeros(len(heads), classes, dtype=torch.int64)
    unions = torch.zeros_like(intersections)
    records, eligible_count = [], 0
    with progress_bar(rows, total=len(rows), desc=f"{task['id']} sliding evaluation", unit="image", enabled=progress) as bar:
        for row in bar:
            target = torch.from_numpy(read_mask(contained_path(root, row["mask"]), task))
            pixels = evaluation_image(root, row, task)
            windows = encoded_windows(encoder, pixels, row["id"], task, encoder.execution.batch_size)
            encoder.reused += (len(heads) - 1) * sum(len(group) for group, *_ in windows)
            for i, head in enumerate(heads):
                prediction = winning_classes(head, windows, pixels.shape[-2:], target.shape, classes)
                intersection, union, eligible = segmentation_counts(prediction, target, classes)
                intersections[i] += intersection
                unions[i] += union
                if keep_records:
                    records.append({"id": row["id"], "seed": seed, "intersection": intersection.tolist(), "union": union.tolist(),
                                    "eligible_pixels": eligible, "prediction_sha256": hashlib.sha256(prediction.numpy().astype(np.uint8).tobytes()).hexdigest()})
            eligible_count += eligible
    return [{"seed": seed, "score": miou(i, u), "sample_count": len(rows), "eligible_count": eligible_count}
            for i, u in zip(intersections, unions)], records


def score(encoder, head, rows, root, task, seed, *, progress=None):
    (result,), records = score_heads(encoder, [head], rows, root, task, seed, progress=progress, keep_records=True)
    return result, records


def learning_rate_scale(update, recipe):
    # The reference scheduler is first advanced after the second optimizer step.
    step = max(update - 1, 0)
    if step < recipe["warmup_updates"]:
        return (recipe["warmup_ratio"] + (1 - recipe["warmup_ratio"]) * step / recipe["warmup_updates"]) * (1 - step / recipe["updates"])
    return (1 + math.cos(math.pi * (step + 1) / recipe["updates"])) / 2


def backward_pixels(coarse, transforms, labels, canvas_transforms):
    # Backpropagate dense logits one image at a time, then through the shared BN
    # graph once. This preserves full-batch statistics without a B×150×512² graph.
    detached = coarse.detach().requires_grad_()
    total = 0.0
    for index, target in enumerate(labels):
        logits = logits_on_canvas(detached[index], transforms[index], canvas_transforms[index], target.shape)
        # Reference CE zeros ignored pixels but averages over ALL canvas pixels.
        loss = F.cross_entropy(logits[None], target[None], ignore_index=255, reduction="sum") / labels.numel()
        loss.backward()
        total += float(loss.detach())
    coarse.backward(detached.grad)
    return total


@dataclass
class Candidate:
    rate: float
    decay: float
    destination: Path
    head: LinearHead
    optimizer: torch.optim.AdamW
    loss: float = 0.
    best: dict | None = None


def train_candidates(encoder, training, development, root, task, width, settings, storage):
    recipe, execution = task["probe"], encoder.execution
    seed, device = recipe["seeds"][0], torch.device(execution.device)
    with adapter_mode(encoder.model):
        torch.manual_seed(seed)
        initial = LinearHead(width, task["classes"], recipe["dropout"], device)
        candidates = []
        for rate, decay, destination in settings:
            head = deepcopy(initial)
            optimizer = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=decay, betas=tuple(recipe["betas"]), eps=recipe["epsilon"], foreach=False, fused=False)
            candidates.append(Candidate(rate, decay, destination, head, optimizer))
        heads = [candidate.head for candidate in candidates]
        rng = torch.default_generator if device.type == "cpu" else torch.cuda.default_generators[
            torch.cuda.current_device() if device.index is None else device.index]
        loader = DataLoader(TrainingImages(root, training, task, seed), batch_sampler=training_batches(len(training), recipe, seed),
                            num_workers=execution.workers, generator=torch.Generator().manual_seed(seed))
        with progress_bar(loader, total=recipe["updates"], desc=f"{task['id']} fit {len(heads)} heads", unit="update", enabled=execution.progress) as bar:
            for step, (images, valid, transforms, labels, ids) in enumerate(bar):
                features = []
                for offset in range(0, len(ids), execution.batch_size):
                    end = offset + execution.batch_size
                    features.append(encoder(images[offset:end], valid[offset:end], transforms[offset:end], ids[offset:end]))
                encoder.reused += (len(heads) - 1) * len(ids)
                values = torch.cat([item["values"] for item in features]).float()
                geometry = torch.cat([item["grid_to_original"] for item in features])
                labels, transforms = labels.to(device), transforms.to(device)
                # Every serial candidate starts with the same seed. Replay its dropout draw.
                dropout_state = rng.get_state()
                for i, candidate in enumerate(candidates):
                    if i:
                        rng.set_state(dropout_state)
                    candidate.head.train()
                    for group in candidate.optimizer.param_groups:
                        group["lr"] = candidate.rate * learning_rate_scale(step, recipe)
                    candidate.optimizer.zero_grad(set_to_none=True)
                    candidate.loss = backward_pixels(candidate.head(values), geometry, labels, transforms)
                    candidate.optimizer.step()
                if (step + 1) % recipe["evaluation_interval"] == 0 or step + 1 == recipe["updates"]:
                    measured, _ = score_heads(encoder, heads, development, root, task, seed, progress=execution.progress)
                    for candidate, result in zip(candidates, measured, strict=True):
                        if candidate.best is None or result["score"] > candidate.best["development_score"]:
                            candidate.best = {"seed": seed, "updates": step + 1, "learning_rate": candidate.rate, "weight_decay": candidate.decay,
                                      "development_score": result["score"], "training_loss": candidate.loss,
                                      "probe_parameters": sum(p.numel() for p in candidate.head.parameters()), "head_file": candidate.destination.name}
                            save_tensors(candidate.destination, {k: v.detach().cpu() for k, v in candidate.head.state_dict().items()}, storage=storage)
        for candidate in candidates:
            candidate.best["head_sha256"] = file_digest(candidate.destination)
        return [candidate.best for candidate in candidates]


def train_candidate(encoder, training, development, root, task, width, rate, decay, destination, storage):
    return train_candidates(encoder, training, development, root, task, width, [(rate, decay, destination)], storage)[0]


def preflight(model, execution, root, row, task):
    encoder = Encoder(model, execution)
    pixels = evaluation_image(root, row, task)
    box = next(window_boxes(*pixels.shape[-2:], task["canvas"], task["evaluation_stride"]))
    images, valid, transform = window_input(pixels, box)
    encoder(images, valid, transform, [row["id"]])
    return encoder


def run_probe(model, execution, root, training, development, scoring, task, directory, storage, evaluation, encoder):
    started = time.monotonic()
    selection = read_selection(directory)
    reused = selection is not None
    if selection is None:
        for path in directory.glob("*.pt"):
            remove(path, storage=storage)
        grid = product(task["probe"]["learning_rates"], task["probe"]["weight_decays"])
        settings = [(r, d, directory / f"candidate-{i}.pt") for i, (r, d) in enumerate(grid)]
        candidates = train_candidates(encoder, training, development, root, task, encoder.shape[0], settings, storage)
        winner = min(candidates, key=lambda c: (-c["development_score"], c["updates"]))
        for candidate in candidates:
            if candidate is not winner:
                remove(directory / candidate["head_file"], storage=storage)
        selection = {"identity": directory.name, "shape": encoder.shape, "dtype": encoder.dtype,
                     "normalization_sha256": None, "normalization": "trained-batchnorm-in-head",
                     "seeds": [winner], "candidates": candidates}
        selection["digest"] = digest(selection)
        write_json(directory / "selection.json", selection, storage=storage)
    selection_seconds = time.monotonic() - started
    fitting_usage = encoder.report()
    encoder = Encoder(model, execution)
    seed = selection["seeds"][0]
    with adapter_mode(model):
        head = LinearHead(selection["shape"][0], task["classes"], task["probe"]["dropout"], execution.device)
        head.load_state_dict(torch.load(directory / seed["head_file"], weights_only=True, map_location=execution.device))
        measured, records = score(encoder, head, scoring, root, task, seed["seed"], progress=execution.progress)
    scoring_usage = encoder.report()
    details = {"probe_status": "reused" if reused else "regenerated" if evaluation == "final" else "fitted",
               "probe_fitting_seconds": 0.0 if reused else selection_seconds, "selection_seconds": selection_seconds,
               "selection": {**{key: value for key, value in selection.items() if key not in ("seeds", "candidates")},
                             **{key: [{k: v for k, v in item.items() if k != "head_file"} for item in selection[key]] for key in ("seeds", "candidates")}},
               "seed_results": [measured], "sample_count": len(scoring), "feature_shape": selection["shape"], "feature_dtype": selection["dtype"],
               "diagnostics": {"status": "not_computed", "reason": "online augmented features; no fixed training bank"},
               "extraction_costs": scoring_usage["costs"], "extraction_seconds": fitting_usage["total_seconds"] + scoring_usage["total_seconds"],
               "extraction_usage": {"extracted_examples": fitting_usage["extracted_examples"] + scoring_usage["extracted_examples"], "reused_examples": fitting_usage["reused_examples"]},
               "extraction_work": [{"scope": "preflight-and-selection", **fitting_usage}, {"scope": "scoring", **scoring_usage}]}
    return {"miou": measured["score"]}, records, details
