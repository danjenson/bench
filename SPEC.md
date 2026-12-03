# Minimal vision benchmark package specification

Status: v1 interface and protocol contract. [The API contract](docs/api.md) records the supported Python surface. [Acceptance](docs/acceptance.md) records measured evidence, numerical restrictions and the scope of runtime claims. Package, task and result-schema versions remain independent.

## Purpose and scope

Build a small PyTorch package that evaluates newly trained visual representations through a stable model interface. A researcher should write one adapter for a new model, then reuse the same datasets, probe training, metrics, and result format across checkpoints.

The first release evaluates frozen global and spatial image representations, using established, publicly released model checkpoints as reference models. A model-specific adapter exposes separate calls for a single classification vector and a spatial grid of tokens, and owns the procedure that produces each. The benchmark measures recognition, scene parsing, correspondence, counting, and distance information separately, without combining them into an overall model score. Scores describe information accessible through the specified readout, not all information a representation might contain.

The implementation should reuse established dataset definitions and evaluation algorithms while owning a small, explicit protocol. It should not import several complete training frameworks into one environment. Runtime optimization must preserve the declared experiment.

Aggressively prune derived state. Retain source datasets, compact deterministic preparation recipes, sample manifests, and evaluation results; regenerate task inputs and model-specific features when needed. Only preparation independent of the evaluated model and reusable across all models under the same task protocol may persist as shared prepared data. Model-specific working state must not become an archive of training checkpoints.

Out of scope for the first release: SSL pretraining, backbone fine-tuning, detection training, language evaluation, video, model-specific acquisition or policy engines, distributed scheduling, compilation support, custom task overrides, a dashboard, and a general plugin system. NYUv2 and Something-Something-v2 are possible later extensions.

## Benchmark selection

Callers select an explicit list of named benchmarks. Each name resolves to one fixed, versioned task recipe.

| Name | Task identifier | Dataset | Readout and primary metric |
| --- | --- | --- | --- |
| `imagenet-100` | `imagenet100-full-linear-v1` | ImageNet-100 | All training images; official validation top-1 accuracy |
| `pascal` | `voc2012-linear-v1` | PASCAL VOC2012 | Frozen spatial features, linear pixel classifier; mIoU |
| `imagenet-1k` | `imagenet1k-reimagenet-full-linear-v1` | ImageNet-1K | All training images; ReImageNet selection/reporting top-1 and original-label top-1 |
| `ade20k` | `ade20k-dinov3-linear-v1` | ADE20K scene parsing challenge | Frozen spatial features, linear pixel classifier; mIoU |
| `spair71k` | `spair71k-match-v1` | SPair-71k | Cosine feature matching; PCK@0.1 |
| `clevr-count` | `clevr-count-v1` | CLEVR | Frozen global features, linear classifier; accuracy |
| `clevr-distance` | `clevr-distance-v1` | CLEVR | Frozen global features, linear classifier; accuracy |

Use the established CLEVR Count and Distance target definitions from VISSL/VTAB, including their bins. Distance classifies the closest object's distance, not distances between objects. This is image probing, not the full CLEVR question-answering task or a direct test of relational binding. Pin the source revision and record the target-generation rules in the task manifest before releasing these identifiers.

The `imagenet-100` and `pascal` recipes are intended for frequent monitoring: fixed, bounded sample banks, one probe seed, and a short, fixed probe budget without a hyperparameter sweep. Pin the ImageNet-100 class list and all sample IDs by checksum. Exact sample counts and update budgets require calibration before release; the names alone do not guarantee a runtime. These scores retain their own identities and are not substitutes for ImageNet-1K or ADE20K results. Tiny artificial fixtures belong in tests, not in the scientific benchmarks.

Callers can run `['imagenet-100', 'pascal']` each epoch and select a broader list every 25 epochs and at completion. Adding a benchmark to the list never changes the recipes of the other selected benchmarks. A different budget for the same dataset requires a distinct recipe identity, not an implicit mode switch.

For SPair, fit each complete image into a 448 square and pad. Retain per-category and viewpoint/scale/occlusion breakdowns as supporting metrics. Define PCK distance using 0.1 times the maximum side of the target object's bounding box in the original image. Bilinearly sample each source-keypoint feature, normalize vectors, and match to the valid target feature location with highest cosine similarity, without a learned matching head. Break ties by raster order. Headline PCK is correct eligible correspondences divided by all eligible correspondences. Object boxes are used only for scoring. Record interpolation and eligibility rules in the protocol; do not silently substitute a more powerful matching algorithm.

Report the grid-limited PCK ceiling: the fraction of eligible target keypoints whose nearest valid target feature location falls within the same PCK threshold. This diagnostic uses evaluation keypoints only after extraction and bounds the score attainable by the declared discrete matching rule. It is not a replacement for measured PCK. Probe3D averages category scores in its headline result; this task pools correspondences. Reference checks must distinguish matching-rule parity from aggregation and preprocessing differences.

## Public Python API

Expose one runner, `bench.run`, a PyTorch adapter base, and the small data types used by that interface. Internal dataset loaders, probes, caches, and framework-specific code are not public APIs.

```python
from pathlib import Path
import bench
from my_model.benchmark import EncoderAdapter

model = EncoderAdapter.from_checkpoint("outputs/run/checkpoints/best.pt")
model = model.to("cuda")

result = bench.run(
    model,
    names=["imagenet-100", "pascal"],
    evaluation="development",
    data_root=Path.home() / "datasets",
    output_dir=Path("outputs/bench/run-best"),
    execution=bench.Execution(device="cuda", batch_size=64),
)

print(result.metrics)
```

`EncoderAdapter` above belongs to the model's repository. `bench` must not require importing its training loop, optimizer, or experiment tracker to evaluate it.

Runner signature:

```python
def run(
    model: VisionModel,
    *,
    names: list[str],
    evaluation: Literal["development", "final"] = "development",
    data_root: Path,
    output_dir: Path,
    execution: Execution | None = None,
) -> RunResult:
    ...
```

`names` is a nonempty list of published short names or exact versioned task identifiers. Short names resolve to the documented identifiers above; record both the requested names and resolved identities in results. Published aliases never silently retarget a different recipe. Unknown names, duplicate resolved tasks, unsupported outputs, or incompatible input shapes fail preflight with an actionable message. Callers select compatible tasks explicitly; the runner never silently drops tasks. Preflight checks required datasets, split manifests, and writable artifact/workspace paths before extraction. Missing or incomplete data produces the expected layout and a matching `bench prepare` command with the requested names and data root; `run` does not automatically download datasets.

`evaluation="development"` fits probes on training data and reports selection scores. `evaluation="final"` reports the selected probes. For both ImageNet tasks these roles use the same official validation images; for other tasks they use separate development and final partitions. Every result identifies its evaluation role and split rule. Evaluation role and benchmark selection are independent choices.

`Execution` has the fields `device`, `batch_size`, `workers`, `work_dir`, and `numerics`. Their defaults are CUDA, 64 extraction samples, 8 workers, no shared workspace, and `fp32-v1`. The October 28 calibration-driven default revision follows seven failing classification BF16 parity comparisons; it does not qualify BF16 for those cases. With `work_dir=None`, use `output_dir/.work` and remove it on successful completion. An explicit `work_dir` is a temporary training workspace shared across evaluations, with the bounded lifetime defined below. It is not a persistent feature-cache directory. Verified interrupted work resumes automatically; there is no resume toggle. The alternative `bf16-v1` numerical profile is explicit, recorded separately, and requires qualified model/task parity for reference comparisons. `RunResult.metrics` is `dict[str, dict[str, float]]`; richer metric metadata belongs in the versioned result artifact.

The stable model seam is:

```python
from dataclasses import dataclass
from typing import Literal
from torch import Tensor, nn

@dataclass(frozen=True)
class ModelInfo:
    name: str
    revision: str
    readouts: dict[Literal["global", "spatial"], str]
    recipe: dict[str, object]

@dataclass(frozen=True)
class ImageBatch:
    images: Tensor
    valid_pixels: Tensor
    image_to_original: Tensor
    sample_ids: tuple[str, ...]

@dataclass(frozen=True)
class SpatialFeatures:
    values: Tensor
    grid_to_original: Tensor
    extent_in_original: Tensor

@dataclass(frozen=True)
class Extraction:
    features: Tensor | SpatialFeatures
    costs: dict[str, Tensor] | None = None

class VisionModel(nn.Module):
    info: ModelInfo

    def encode_global(self, batch: ImageBatch) -> Extraction:
        """Return features as one [B, Dg] tensor for classification."""
        raise NotImplementedError

    def encode_spatial(self, batch: ImageBatch) -> Extraction:
        """Return SpatialFeatures with [B, Ds, Hf, Wf] grid values."""
        raise NotImplementedError
```

Each adapter declares one fixed extraction procedure and readout per supported output. `readouts` is a nonempty mapping whose keys declare capabilities and whose values identify the corresponding readouts, for example `{"global": "mean_scene_prediction", "spatial": "predicted_scene_grid"}`. Only declared methods must be implemented. Classification tasks call `encode_global`; segmentation and correspondence call `encode_spatial`. The runner validates the returned feature type and shape for that method. It does not call a generic model `forward`, choose pooling for classification, or manufacture a spatial grid from a global vector. The two methods may use different native model APIs, layers, feature widths, and extraction procedures. Any pooling, query construction, or grid assembly belongs to the adapter.

`revision` identifies the adapter source. `recipe` is a JSON-serializable record of the resolved configuration, including normalization, each method's layer selection and readout construction, any internal sampling, resource limits, and seeds. The runner records and hashes the readout mapping and entire recipe without interpreting model-specific extraction fields, and independently hashes all model parameters and buffers. All learned submodules used in either method must be registered on the adapter; other external state must be fingerprinted in the recipe. The first release must exercise this seam with established CNN and ViT reference models whose public checkpoint or model files and upstream validation are recorded before freezing the interface.

### Input and output contract

- `images` is `[B, 3, H, W]`, RGB floating-point values in `[0, 1]`, transformed according to the task recipe and placed on the execution device. Each entry is one static image example.
- `valid_pixels` is Boolean `[B, 1, H, W]` and identifies image content versus padding. It contains no semantic labels.
- `image_to_original` is `[B, 3, 3]`. Each homogeneous affine matrix maps normalized input-canvas coordinates to normalized original-image coordinates. Both frames use x rightward, y downward, origin at the upper left, and extent `[0, 1]`. Image sizes may differ before resizing.
- `sample_ids` provides stable, opaque identifiers for deterministic per-example sampling and result alignment. IDs must not expose labels or class directory names. No labels, target embeddings, keypoints, object boxes, or annotation-bearing paths reach the adapter.
- `encode_global` returns an `Extraction` whose `features` is a finite `[B, Dg]` tensor: one feature vector per image, not class logits or a sequence of observation vectors. `encode_spatial` returns an `Extraction` whose `features` is `SpatialFeatures`, containing finite `[B, Ds, Hf, Wf]` values and finite, invertible `[B, 3, 3]` `grid_to_original` affine matrices. `Dg` and `Ds` may differ. A feature cell at row i and column j has normalized grid coordinates `((j + 0.5) / Wf, (i + 0.5) / Hf)` before that mapping. The matrix must encode the actual stride and offset; grids are not assumed to span the image uniformly.
- `extent_in_original` is finite `[B, 4]`, with each row giving `(xmin, ymin, xmax, ymax)` in normalized original-image coordinates, with `xmin < xmax` and `ymin < ymax`. It declares the rectangular image domain represented by the spatial grid, including any predictions for unobserved regions. It is distinct from observed pixel coverage, receptive-field size, and the boundary inferred from feature-center spacing. For example, a 2×2 grid with centers at 30% and 70% of each image axis can represent the full image with extent `(0, 0, 1, 1)` while preserving its actual centers in `grid_to_original`.
- Spatial outputs must represent all supplied image content. Preflight checks that the declared extent covers it; adapter acceptance tests verify that the extent describes the actual readout. A cropped or incomplete grid is unsupported in v1. Task scoring eligibility depends on annotations and the supplied canvas, never on adapter coverage. Sample source-keypoint features and segmentation logits bilinearly with `align_corners=False` and border replication beyond the outer feature centers within the declared extent. Target matching locations are feature centers inside valid image content; padding is ineligible. Pin these rules and label interpolation in each spatial task manifest. Coarse grids remain coarse for matching and its grid-limited ceiling; interpolation does not create additional native token locations.
- The runner owns the task's supplied image canvas, padding, and label transforms. The adapter owns normalization and its declared internal extraction procedure. It may transform or selectively access the supplied canvas, but must not load additional image pixels or annotations. Changing the supplied canvas requires a different task protocol.
- `costs`, when supplied, maps unit-qualified names to nonnegative finite `[B]` tensors, one measurement per example. Record actual work, including all internal passes. The runner preserves these measurements with temporary features and retains summaries in results; absent measurements mean unknown, not zero. Wall time and memory are measured by the runner separately.
- The runner calls only the method needed by the task, including during cold preflight. An adapter declaring only `global` can run classification tasks; one declaring only `spatial` can run dense tasks. Unsupported task lists fail before extraction. Feature width and grid size are discovered per method and recorded, not forced to match across methods or architectures. Verified bank or fitted-probe metadata supplies this information on reuse without either extraction method being called. Each method must work independently of whether the other was called earlier.

An adapter may perform multiple internal steps and stop independently for each example. This control flow belongs to the adapter; the benchmark imposes no observation count, query scheme, or policy interface. Any access restrictions claimed by an experiment must be enforced and tested by its model integration. Sampling must be reproducible from the declared recipe and sample ID, independent of extraction batch size, order, or resumption. The adapter returns one final representation per example for the selected recipe.

The caller owns the model and places it on the requested device. Adapters must implement side-effect-free extraction: no mutation of parameters, buffers, gradients, or external state, and no consumption of caller-owned random generators. The runner temporarily uses evaluation mode and inference mode for adapter execution, restores individual module training flags and any runner-managed global RNG state in a `finally` path, and uses private generators for probe initialization and sampling. It does not snapshot and restore arbitrary adapter state. Adapter acceptance tests verify unchanged model state and caller RNG streams on success and failure. Materialize ordinary detached tensors outside inference mode before probe training; detachment alone does not remove inference-tensor restrictions. Concurrent evaluation and training of the same live module is unsupported; training jobs should submit an immutable checkpoint to a separate evaluation process.

## Protocols and comparability

Keep three kinds of version independent:

1. Package version governs Python API compatibility.
2. Task versions govern datasets, preprocessing, probe training, and scoring.
3. Result schema version governs artifact parsing.

Each published task is immutable after release. A changed split, sample bank, label mapping, supplied image transform, probe search, probe seed set, metric, or probe checkpoint-selection rule requires a new task protocol identifier. Task fixes that change scores invalidate affected results and require a new task version.

Model weights, internal extraction choices, adapter normalization, selected layer, pooling, and readout belong to extraction identity. Changing them creates a new representation to evaluate under the same task. Benchmark feature standardization and any benchmark-controlled search over readouts belong to the task protocol. An adapter bug fix changes extraction identity and invalidates affected cached representations, without renaming an otherwise unchanged task.

Use semantic versioning for the package. Freeze the documented interface at 1.0 after the supported public-reference CNN and ViT acceptance gate. Internal modules carry no compatibility promise. Within 1.x, add optional capabilities or fields without breaking existing calls; remove or rename public fields only in a major release. Result readers reject unsupported major schema versions and tolerate unknown additive fields.

A result records the readable task identifier, resolved task digest, extraction identity, and evaluation partition separately. Task-recipe overrides are rejected in v1; changing a recipe requires publishing a distinct task identifier. Comparisons must show the readout, extraction recipe, input access, and resource budget; sharing a task identifier alone does not establish a matched experiment.

Except for ADE20K, the recipes use fixed features, extracted once per example and extraction identity within active work and reused for all probe epochs. Regeneration repeats that extraction after pruning. They are not automatically equivalent to evaluations that repeatedly augment pixels during probe training. Use established implementations as references and compare baselines under the same recipe; do not attach published paper scores to a changed recipe.

### Supported reference models

A model enters the benchmark's supported reference set only through an established public upstream release with a checkpoint or model file, documented loading and preprocessing, and upstream evaluation or tests. A public file alone does not establish validation. Use maintained library implementations and official publisher artifacts; pin their URLs, versions and content hashes, model configuration, readouts, preprocessing, selection exposure and local adapter-acceptance evidence. The initial reference architectures are torchvision ResNet18 and ViT-B/16. The DINOv3 adapter uses official publicly released weights and requires local qualification of the exact checkpoint before it joins a released reference set.

Private training runs, one-off model prototypes and experimental composition studies are outside the supported benchmark and release requirements. No model-specific training run or unpublished checkpoint is a package prerequisite. Callers may implement the generic adapter contract for other models, but this does not make those models supported benchmark references. Seeded untrained instances of a released architecture may serve as internal negative controls; they are not public pretrained reference checkpoints or substitutes for one.

The supported-reference manifest records eligibility and qualification separately. A model's public release establishes its source eligibility; local tests and real-data acceptance establish the package adapter's correctness. Unsupported or unqualified combinations remain explicit. Changing the supported reference set is a declared scope revision and cannot turn missing measurements into passing gates. Existing recipe, numerical, precision, budget and resource tolerances continue to apply to the retained scope.

### Initial frozen probe recipes

The following define the initial grids and native budgets for `imagenet-1k`, `clevr-count`, and `clevr-distance`. ADE20K has its own DINOv3 protocol below. Each named benchmark owns its resolved recipe. The deterministic coordinate search and selected-setting budget checks below are part of that recipe; this table is not the complete search range.

| Setting | Global classification |
| --- | --- |
| Supplied image | ImageNet: shorter side 256, center crop 224. CLEVR: fit entire image into 224 square and pad. |
| Feature bank | One fixed representation per source image |
| Readout | Train-only per-channel standardization, then linear classifier |
| Loss | Unweighted cross-entropy, mean over examples in the effective batch |
| Optimizer | AdamW |
| Initial learning-rate grid | 0.001, 0.003, 0.01 |
| Initial weight-decay grid | 0, 0.1 |
| Native epoch budget | 50 epochs, probe batch 1024 |
| Schedule | 10% linear warmup, cosine decay to 0.001 times peak LR |
| Probe seeds | 0, 1, 2 |
| Selection metric | Development top-1 |


The controller first evaluates the declared initial Cartesian grid with seed
zero at the native epoch budget. It then sweeps observed learning-rate and
weight-decay coordinates. A winning upper decay extends one declared ladder
position; a winning learning-rate boundary tests every remaining declared rate
on that side. Testing the whole extension avoids stopping at a nonmonotone dip.
Repeat until no candidate is added and the selected candidate is unchanged.
This is a coordinate search rather than a full Cartesian sweep of both ladders.

| Full task | Learning-rate ladder | Weight-decay ladder |
| --- | --- | --- |
| `imagenet-1k` | 1e-05, 3e-05, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1 | 0, 0.1, 1, 10 |
| `clevr-count` | 1e-05, 3e-05, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1 | 0, 0.1, 1, 10 |
| `clevr-distance` | 1e-05, 3e-05, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1 | 0, 0.1, 1, 10 |

Only the selected setting receives budget checks. Compare the native budget to
twice that budget with seed zero; if the absolute development-score difference
exceeds 0.1 percentage points, continue through the declared multipliers
1, 2, 4, 8, 16, 32 and 64, retaining every comparison. The first passing adjacent
pair validates its smaller budget for reporting, regardless of which score is
higher. Seeds one and two use that same setting and reporting budget without
another hyperparameter search. Each fit independently selects its best
development epoch with the prescribed tie breaks. Persist adequacy and boundary
flags with the selection, including an inadequate final comparison or a winner
at a declared ladder limit. A boundary flag does not trigger an undeclared
runtime search beyond the immutable recipe.

Release qualification requires closed search boundaries and an adequate budget
for the declared pretrained CNN/ViT references and internal weak controls.
Those results do not assert that every caller-owned representation will have an
interior optimum or pass the finite budget checks. Caller comparisons retain
their own selected settings, budgets and flags.

For fixed-bank probes, use standardization statistics from the probe training partition only: over examples for global features and valid feature locations for spatial features. Pin weighting and the variance floor in the task manifest. Use FP32 for losses, statistics, and metric accumulation. PASCAL excludes padding and official ignore labels from its loss denominator and mIoU. ADE20K uses the reference loss reduction described below. Preserve full CLEVR scenes in the supplied image: cropping the task input would change counting targets. Recipes with a probe search select the best development checkpoint, breaking ties by earlier epoch then listed candidate order. Keep only the current candidate's best checkpoint and the search winner's checkpoint while searching; delete losing weights as soon as selection permits. Retain compact candidate scores and selection metadata. Do not save auxiliary last checkpoints or optimizer state for completed candidates.

The recipes in the table tune hyperparameters with seed 0 only and rerun the selected settings with seeds 1 and 2. Seeds measure probe variability, not independent pretraining variability. ImageNet and ADE20K use the same official validation set for selection and final reporting; the other tasks keep their reporting partition separate. Optimizer batch sizes belong to the protocol; `Execution.batch_size` controls feature extraction only. Memory-saving accumulation must preserve sample order, effective probe batch, update count, and loss normalization. For PASCAL segmentation, divide summed microbatch pixel losses by the valid-pixel count of the entire effective batch; averaging microbatch means is not equivalent. Pin shuffling, final partial-batch handling, and scoring cadence in the task manifest.

Every learned probe is initialized afresh for each model checkpoint using its prescribed seed, sample bank, and training budget. No classifier weights or optimizer state carry over from an earlier training epoch. A classifier updated alongside a changing encoder is an online probe with a different interpretation and is outside this package's frozen-representation protocol. Fitted-probe identity includes the extraction identity, training/development sample manifests, task digest, numerical profile, and probe seed; it excludes the reporting partition, requested benchmark list, and output directory. A verified completed selection includes the selected heads, training-only normalization statistics (or trained batch-normalization buffers for ADE20K), and candidate/checkpoint selection metadata. Final evaluation reuses that selection from the active workspace without fitting or searching again. If it has been pruned, rebuild it using the same training/development protocol before reading final data, and record that regeneration occurred. Retention policy must never change the selection protocol.

`imagenet-100` and `pascal` use fixed optimizer settings and seed 0, scoring the final probe update. Freeze sample counts, resolution, optimizer settings, and update counts in their task manifests. Calibrate sample counts and probe budgets using early, middle, late, and nearby checkpoints from supported public CNN and ViT model releases. Predeclare the checkpoint pairs and reserve checkpoints for acceptance after choosing the recipe. Measure setup, fresh feature extraction, probe fitting, and scoring separately, and report total latency with a new model-state digest and no reusable feature cache, plus contention when sharing a training GPU.


The current monitoring settings are fixed: ImageNet-100 uses all 126,689 training
images and the same 5,000 official validation images for selection and reporting,
a 224 center crop after resizing the short side to 256, 400 updates, learning rate 0.03, decay 1.0 and effective
batch 1024. PASCAL uses 1024 training, 256 development and 1449 final images, a 160
fit-and-pad canvas, 12800 updates, learning rate 0.1, decay 1.0 and effective batch 16.
Both use seed zero, final-update scoring and the same FP32 default at every
checkpoint. Their full optimizer, sampling, preparation and normalization
settings are recorded in the packaged task manifests. These monitoring scores
are separate from the full ImageNet-1K and ADE20K tasks.

The full-data ImageNet task IDs supersede the earlier held-out/sampled recipes.
Historical reference scores and monitoring acceptance below remain tied to those
earlier IDs; they do not qualify the new recipes' accuracy, latency or budgets.

The following are monitoring acceptance gates. Measured passes retain their exact source, adapter, numerical profile, hardware, data and cadence scope in the acceptance ledger. A gate is not a performance guarantee for an arbitrary adapter or training job. Pin reference GPU, CPU, memory, storage, numerical profile, adapter recipe, and evaluation cadence in the calibration manifest; a supported claim applies to that setup.

| Criterion | Measurement and gate |
| --- | --- |
| Feedback latency | The `imagenet-100` plus `pascal` list for one declared adapter recipe finishes within 120 seconds in each of at least three fresh-checkpoint trials, including model loading, hashing, extraction, probes, scoring, and cleanup. Measure end to end in the calling harness or CLI so loading before `bench.run` is counted. Report time to the first task result too. |
| Training overhead | At the advertised cadence, evaluation adds at most 5% wall time to a fixed training-step interval, measured with and without evaluation under the same allocation. Report separate evaluation GPU time when using another GPU. Results must arrive before the next scheduled evaluation. |
| Meaningful change | Start with delta = 2 percentage points top-1 for ImageNet-100 and 1 percentage point mIoU for VOC. These specify the changes the monitoring recipe aims to resolve. |
| Sampling uncertainty | Publish each predeclared pair's paired 95% confidence interval and half-width, including nonqualifying pairs and uncertain directions. There is no absolute interval-width acceptance cap. Resample source images, preserving class stratification for ImageNet and recomputing dataset mIoU for VOC; never treat pixels as independent samples. Confident direction detection is required by the agreement gate below. |
| Agreement with fuller probes | Detect the same direction with a paired interval excluding zero for at least 90% of predeclared pairs whose fuller-reference difference is at least delta and whose reference interval excludes zero. Predeclare at least three qualifying pairs spanning the supported CNN and ViT families, with at least one qualifying pair from each. Report every pair and its intervals, including reversals; an insufficient set of qualifying pairs cannot establish sensitivity. |
| Probe budget adequacy | Doubling probe updates changes scores by at most delta / 4 for at least 90% of acceptance checkpoints and introduces no statistically supported reversal of a qualifying pair. |

The fuller reference uses the same dataset, label space, preprocessing, and readout, with a larger probe-training bank and a development-validated training budget. Give calibration recipes their own identities. Correlation with ImageNet-1K or ADE20K is useful supporting evidence, but a different task is not the ground truth for an ImageNet-100 or VOC checkpoint difference. Paired intervals quantify evaluation-sample uncertainty; they do not establish variability across independent pretraining runs.

For fuller-reference convergence, extend a failing checkpoint's training duration
by doubling it, retaining completed fits and every failed comparison. A reference
pair may use different validated durations at its endpoints only when each has
its own passing base/doubled check under the unchanged delta/4 tolerance. The
training bank, readout, optimizer, rate, seed and development-selection procedure
must match; publish the endpoint budgets and their convergence evidence with the
pair. This calibration policy is recorded before accessing reserved checkpoints.
It does not permit checkpoint-specific monitoring recipes or relax the monitor's
90% budget-stability requirement.

Publish measured latency, overhead, precision, and pairwise agreement before recommending a cadence. If the targets conflict, record the failure and explicitly revise the proposed sample bank, probe budget, cadence, or detectable-change target, then repeat acceptance on reserved checkpoints. Once released, recipe changes require a new identifier; never silently shrink a published recipe to meet a deadline. Dataset acquisition and preparation are measured separately as one-time setup and must already be complete for monitoring timing.

A declared monitoring caller may choose a fixed numerical profile for each task,
using the same task-to-profile mapping for every checkpoint. Each ordinary
`bench.run` call still has one explicit `Execution.numerics` value and retains its
own correctly labelled result. If the mapping requires multiple calls, measure
the entire caller from model loading through the last call's cleanup and process
exit against the unchanged 120-second limit. Keep any caller index distinct from
ordinary benchmark result artifacts; report each task separately. Isolated task
timings cannot be substituted for this combined measurement.

The October 27, 2026 user-directed precision revision replaces the original
delta/2 absolute interval-width cap with publication of every interval and
validation of confident direction detection. The meaningful-change thresholds,
90% agreement, minimum qualifying-pair/family coverage, doubled-budget stability,
latency and measured-overhead gates remain requirements. Preserve the original
width failures as historical evidence; the revision itself establishes no
passing monitoring result. The archived policy and explicit instruction are in
`outputs/r2-acceptance-20261026/precision-policy-revision-20261027/`.

For ImageNet-1K and ImageNet-100, use all official training images for probe fitting and the official validation images for both selection and final reporting. Record `split_rule: official-train-validation`; `development` and `final` manifests contain identical validation records, disjoint from training. ImageNet-1K has 1,281,167 training and 50,000 validation images; ImageNet-100 has 126,689 and 5,000. ImageNet-1K uses ReImageNet accepted labels for selection and primary reporting, with original-label accuracy retained separately. Training uses original single labels. ImageNet-100 uses original labels throughout. Pin label-release hashes and eligibility counts.

For VOC and CLEVR, create a fixed development partition from the official training set and reserve official validation for final reporting. Persist exact manifests with deterministic source-image grouping. Do not refit on development data in v1. SPair uses its official train/validation/test partitions, with validation for monitoring and test for final reporting. For these tasks, final evaluation must not select the training checkpoint or change the recipe. All split choices and selection exposure must be visible in results.

The adapter recipe must record declared pretraining datasets/splits and data used for training-checkpoint or architecture selection, with explicit unknown entries when provenance is unavailable. Results distinguish pretraining image exposure from use of evaluation labels or scores for selection. `evaluation="final"` identifies a benchmark reporting partition; it cannot make previously used validation images untouched. If that partition influenced earlier model selection, report the exposure and do not describe its score as an untouched held-out result. New training integrations adopt the benchmark development split before selecting checkpoints; existing checkpoints retain their actual selection history.

Sample banks are ordered source-image IDs and targets, not copied image collections. Keep the preparation revision, seed, source checksums, and manifest digest so the same membership, labels, and transforms can be regenerated from shared source data. Rebuilding an evaluation set must reproduce its original manifest, not draw a fresh split. Do not duplicate source images, annotations, or prepared canvases per model or training checkpoint.

Before freezing recipes, calibrate on established public CNN and ViT representations with pretrained positive controls and internal weak controls from the same released model implementations. Check sensitivity to feature scaling, doubling the probe training budget, and optima at search-grid boundaries where a search is used. Resolve undertraining or inadequate search coverage on development data and record the evidence before assigning v1 identifiers.

For each task, the release manifest must pin: dataset edition and checksums, ordered sample IDs, split assignment, label mapping, transforms and interpolation, feature normalization, metric aggregation, probe settings, seed set, numerical profile, and reference implementation revision. The validation milestone must fill and review every field before a task is advertised as released.

### ADE20K DINOv3 linear probing

`ade20k` has one selectable recipe, `ade20k-dinov3-linear-v1`, replacing the former fixed-canvas protocol. The reference is pinned to `facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751`, particularly `eval/segmentation/{transforms.py,train.py,schedulers.py,loss.py,models/heads/linear_head.py}` and `configs/config-ade20k-linear-training.yaml`. The implementation is independent and uses the existing model adapter seam.

Use all 20,210 official training images and the 2,000 official validation images for both selection and reporting. There is no training holdout, and `final` is not a separately held-out test partition. Preparation retains identical development/final manifests. Historical `ade20k-linear-v1` evidence is not evidence for this task ID.

For each training draw, resize the short side to `int(512 × U[0.5, 2.0))`, preserving aspect ratio with nearest-integer long-side rounding. Use Pillow bilinear RGB resizing and tensor nearest-neighbour mask resizing. Take a random 512-square crop, trying an initial crop plus up to ten replacements to find at least two non-ignore classes with maximum class fraction below 0.75. Flip horizontally with probability 0.5, then apply the reference brightness, contrast, saturation and hue distortion. Pad small crops on the bottom/right with the ImageNet mean RGB and ignore-label masks, equivalent to zero padding after the reference normalization. Adapters receive RGB in [0,1], valid content and the crop/flip affine; normalization and the model's final-layer normalization remain adapter-owned. Use post-normalization final patch features for a DINOv3 comparison; no CLS token or intermediate-layer concatenation.

The encoder is frozen and evaluated in inference mode on each fresh crop. The head is dropout 0.1 → affine batch normalization → 1×1 convolution, with convolution weights sampled from N(0, 0.01²) and zero bias. Batch normalization sees the full effective batch of 16, equivalent to the reference synchronized batch normalization. The default `fp32-v1` profile uses FP32 throughout. The explicit `bf16-v1` profile uses CUDA BF16 autocast only for frozen encoder extraction, then converts features to FP32 for the head. Head parameters, batch-normalization statistics, loss, geometry, reductions and optimizer remain FP32. Numerical profiles retain separate result and probe identities; full-dataset BF16 score parity remains unassessed. The benchmark can chunk encoder calls independently without changing head batch statistics. Ignore labels have zero cross-entropy contribution, but the loss denominator includes all batch canvas pixels, matching the reference `avg_non_ignore=False`. Dense losses are differentiated one image at a time and propagated through the shared coarse-logit graph once.

Fit six independent candidates at seed 100: learning rates {0.0001, 0.0003, 0.001} × weight decays {0.0001, 0.001}. AdamW uses β=(0.9,0.999), ε=1e-8, and weight decay on all head parameters. All candidates consume the same seeded crop sequence and share its frozen features. Each candidate has independent trainable state and replays the dropout sequence of its standalone fit. Each candidate runs 40,000 updates with fresh shuffled full batches, 1,500 warmup updates, and the pinned `WarmupOneCycleLR` schedule (including its first-step offset and warmup ratio 1e-6). Evaluate every 5,000 updates and at the final update. Select maximum validation mIoU, breaking ties by earlier update then candidate order. There is no coordinate-search expansion, adaptive budget extension or three-seed reporting.

At evaluation, resize the short side to 512. Predict 512-square windows at stride 341, shifting the final window to the far edge so every pixel is covered. Bilinearly resample each window's logits using adapter geometry, average overlapping logits, then bilinearly resize the complete logit map to the original mask dimensions before argmax. Score original labels with dataset-level mIoU, excluding source label zero and absent classes. No test-time flips or multiple scales. Batch windows from the same image up to the execution batch size and share their features across candidate heads. Accumulate logits on the execution device in class blocks, resolving ties by first class index. Transfer the original-resolution class mask to the host for scoring.

There is no fixed feature bank or training-set standardization file for this protocol. Completed selection stores the winning head including batch-normalization statistics, candidate scores and checksums. Losing heads are removed. A shared workspace can reuse a verified selection; incomplete sweeps restart deterministically. Augmentation draws use private per-draw RNGs, so worker count does not affect sampling; distributed sampler bitwise parity is not claimed. Preserve the caller's model state, modes and RNGs. Record training/selection and final-scoring encoder-view counts and costs separately. Fixed-bank feature diagnostics are explicitly uncomputed. Full-data score and runtime calibration remain pending; synthetic tests do not establish published-score parity.


## Dataset acquisition and preparation

Provide one explicit setup command using the same benchmark names and `data_root` as evaluation:

```nu
(uv run bench prepare 'names=[imagenet-100,pascal]' 'data_root=~/datasets')
(uv run bench prepare 'names=[imagenet-1k,ade20k,spair71k,clevr-count,clevr-distance]' data_root=/data/datasets)
```

`data_root` defaults to `~/datasets`. Expand `~` in both CLI paths and Python `run` paths, resolve relative paths against the caller's working directory, create the destination if necessary, and display the resolved root. Preparation requires no model, checkpoint, CUDA initialization, or experiment tracker. It uses fixed task recipes rather than user-selected split sizes or target overrides.

The command resolves and deduplicates source requirements, reuses compatible local archives or extracted data, downloads available missing sources, validates source checksums and required annotations, prepares the canonical dataset layout, and writes deterministic training/development/final sample manifests and targets. ImageNet-100 and ImageNet-1K share one ImageNet source tree; both CLEVR tasks share one set of images and scene annotations. Existing compatible layouts are indexed in place rather than moved or duplicated. Per-dataset path configuration applies consistently to preparation and evaluation.

Each acquisition recipe pins its dataset edition, official source page, download URLs or supported authenticated/manual acquisition route, archive checksums, expected layout and counts, and preparation revision. Use [ImageNet's download page](https://www.image-net.org/download.php), [VOC2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/), the [ADE20K scene parsing benchmark](https://sceneparsing.csail.mit.edu/), [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/), and [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) as source references. Pin the scene parsing challenge edition for ADE20K and the main CLEVR images plus scene annotations required by the two target definitions. Verify actual download routes and digests during dataset acceptance; a project-page link alone is not a completed acquisition recipe.

If a source requires access credentials or a manually obtained archive, report the official acquisition route and exact expected local path, then continue preparing independent available datasets. Rerunning the same command resumes after the required input is supplied. Do not mark a task ready when any source or manifest is incomplete. The final report lists ready and incomplete tasks, source and manifest paths, counts and digests, download/preparation time, and disk use; return a nonzero exit status if any requested task is not ready.

Report expected download and peak preparation space before acquisition. Keep partial downloads in bench-owned staging and resume them where the source supports it; verify the complete archive before use. Extract into staging without allowing archive members to escape it, and commit verified data and manifests atomically under dataset preparation locks. A repeated successful command must reuse verified state without downloading or extracting again; changed or missing source files invalidate the affected verification. Remove bench-owned intermediate archives after successful extraction when the canonical source data suffices for regeneration, while preserving user-provided archives and unrelated files. Retain one shared source copy and compact preparation manifests, not per-model datasets or feature banks.

## Task visualizations

Every published benchmark must provide a task explanation and annotated real examples through the same CLI:

```nu
(uv run bench visualize 'names=[imagenet-100,pascal,spair71k,clevr-count,clevr-distance]' 'data_root=~/datasets')
(uv run bench visualize 'names=[imagenet-1k,ade20k]' 'data_root=~/datasets' output_dir=outputs/bench/task-examples)
```

`visualize` shares name resolution, `data_root`, and per-dataset paths with `prepare` and evaluation. It requires prepared source data and development manifests, and gives the matching preparation command when they are missing. It needs no model, checkpoint, probe fitting, GPU, or network access. Examples come from the selection manifest. For ImageNet this is also the reporting set; other tasks keep their reserved final examples separate.

Write a standalone local HTML gallery at `output_dir/index.html`, annotated PNG figures, and a compact manifest recording task identities, preparation digests, sample IDs, and visualization revision. Default `output_dir` is `outputs/bench/visualizations`. Print the report path on completion. Use local relative image links and no remote assets or server. Keep an unannotated view of the exact supplied model canvas beside each annotated view; labels and scoring annotations are explanation-only overlays and never become benchmark model inputs. Reports are intentional user-facing artifacts and survive feature-workspace pruning.

Select up to six examples per task deterministically from its development manifest, spanning available labels or difficulty categories. Keep the example selection independent of companion tasks and model checkpoints. Each task explanation states what the model receives, the global or spatial readout required, how any probe is trained, the target definition, and how the primary metric is computed. Captions identify the sample and split, describe resizing/cropping/padding, and distinguish labels used to train a probe from annotations used only for scoring. Show actual annotations, not fabricated predictions or example benchmark scores.

| Benchmark | Annotated examples and explanation |
| --- | --- |
| `imagenet-100`, `imagenet-1k` | Show the original image with the supplied crop marked, the exact classification canvas, and the ground-truth class name. Explain frozen global features, the linear probe, top-1 accuracy, and the recipe's class set. |
| `pascal`, `ade20k` | Show the supplied canvas beside a semantic-mask overlay with a class legend. Mark padding and ignore regions distinctly and explain their exclusion from scoring. Describe the linear pixel classifier and dataset-level mIoU. |
| `spair71k` | Show source/target images side by side with eligible corresponding keypoints linked. Mark the target scoring box and a PCK acceptance radius around an example target keypoint, transformed from the original-image threshold. Explain cosine matching, PCK@0.1, and why the scoring annotations are unavailable to the model. |
| `clevr-count` | Mark the projected object centers from scene annotations and label the object count and classifier target. Explain that the target counts scene objects, including ones difficult to see, and that the supplied canvas preserves the full scene. |
| `clevr-distance` | Mark the object with the minimum annotated camera distance and display that value, the selected bin, and its boundaries. Explain that the target concerns the closest object's distance, not the separation of two objects. |

Use the same preparation, target-generation, coordinate transforms, ignore rules, and eligibility definitions as evaluation. Render overlays with Pillow and a small static HTML template. The visualization is a dataset/protocol inspection tool; model predictions and performance plots remain evaluation artifacts outside this command's v1 scope.

## Execution and performance

`Execution` separates runtime choices from the task recipe: device, extraction batch size, data-loader workers, temporary workspace, progress display, and selection of a named numerical profile. The task owns input resolution, probe seeds and budget, and allowed numerical profiles and tolerances; internal extraction randomness belongs to the adapter recipe. `bf16-v1` uses BF16 autocast on supported CUDA devices, FP32 reductions and probe optimization, and preserves output dtype in temporary feature banks. Unsupported hardware fails with a clear remedy; the caller can choose `fp32-v1`. Numerical profile is part of result and extraction identity. Comparisons across profiles require the registered parity check; they are not silently merged.

`Execution.progress` defaults to `None`: transient tqdm Rich bars appear on interactive stderr terminals and are suppressed in redirected logs. `True` forces display; `False` disables it for caller-owned displays and timing measurements. Progress reports work within the benchmark; downstream callers own scheduling and metric logging. This display setting does not enter scientific or cache identities. Wall-clock timings include its overhead.

The GPU path uses eager execution, pinned host memory, bounded prefetch, and inference mode scoped to adapter execution. Measure setup, warmup, and total evaluation time as well as steady-state throughput. Compilation and its configuration/parity machinery are deferred beyond v1.

For fixed-bank tasks, store the final representation per sample, output, and complete extraction identity; retain usable cold-preflight outputs. Reuse features across hyperparameter candidates, seeds, and compatible requested tasks, including both CLEVR labels. For SPair, extract each distinct image once rather than once per pair. Internal observations or intermediate features are the adapter's responsibility. Changing model weights invalidates feature reuse. Delete each feature bank, its per-example costs, and intermediate predictions once its last consumer in the active run has committed results or a reusable probe selection. Do not retain banks for hypothetical later requests.

Store temporary banks as immutable, bounded tensor shards with an indexed manifest; use memory-mapped reads where supported and allow a bounded working set in memory. Preserve the produced feature dtype, spatial geometry and extent, and per-example extraction costs while needed. The implementation must operate without fitting all features in RAM or requiring a database service. Extraction identity includes model-state digest, adapter source revision/readouts/recipe, dataset/sample identity, input preprocessing, requested method/output, numerical profile, and relevant software versions. Global and spatial results never share a bank merely because their feature widths match. Display names alone are never cache keys. Labels and probe hyperparameters do not belong in the feature key, but do belong in task/result identities.

Acquire exclusive locks for the output directory and workspace before checking identities or mutating state. Concurrent requests targeting either location fail with an actionable busy message; a shared workspace has one active owner. Check the output identity under its lock. Write each shard atomically, then atomically commit its manifest entry. Publish probe-selection records, run manifests, and results atomically only after their referenced artifacts are complete. An interrupted extraction resumes only completed, verified shards. Incomplete probe candidates restart from the beginning in v1; completed candidate scores and surviving selected weights are reused for fixed-bank tasks. ADE20K reuses only a fully committed sweep selection; an incomplete sweep restarts. Repeated requests for a completed run with the same identity return its durable results without rebuilding deleted working state, after finishing any pending cleanup owned by that run. A conflicting identity in the same output directory fails rather than overwriting it.

### State lifetime and regeneration

Durable state consists of shared source data and preparation manifests, requested task-visualization reports, resolved recipes, scores, compact per-image statistics, and provenance. Prepared data may persist only when it is independent of model weights, adapter, readout, and model-specific sampling, and is reusable by every model evaluated under that input protocol. Key it by source and preparation digests, store one shared copy, and require a demonstrated preparation-cost benefit before materializing it. Model feature banks, probe weights, and feature-normalization statistics do not qualify. Prefer regenerating transformed images from source data.

An explicit training workspace retains only the selected probes and normalization statistics for the most recently evaluated model identity after a successful development run. Here model identity includes weights, adapter revision/recipe/readouts, and numerical profile, independent of task and output type. Before evaluating a different model identity, prune the workspace's previous model-specific state while holding its lock. Compact scores and provenance remain in their output directories. This bounds retained probe state to one model per training workspace; choosing an earlier checkpoint for final evaluation may require regeneration. Without an explicit shared workspace, remove all working state on successful return.

Final evaluation removes the workspace's remaining model-specific state after committing its results. If training ends without final evaluation, or interrupted work is abandoned, the caller must close the workspace with `(uv run bench prune work_dir=/path/to/training/.bench-work)`. This narrow CLI action acquires the same workspace lock and removes only bench-owned temporary state; it preserves source/prepared data, model checkpoints, and result directories. Pruning is idempotent and refuses an active workspace. Failures retain verified unfinished work only until retry or explicit pruning; cleanup failures report the remaining paths for retry. There is no automatic eviction service, permanent model cache, or keep-all-state option in v1.

Regeneration requires the caller's original model checkpoint, source datasets, recorded software environment, and resolved task/extraction recipes. `bench` stores their identities and locations, not duplicate checkpoints or datasets. Verify regenerated sample manifests exactly and regenerated scores within the declared numerical tolerance. Completed results remain readable after all model-specific working state has been deleted.

Preflight estimates peak temporary storage from sample count, feature shape, dtype, simultaneously live banks, probes, and atomic-write overhead. Dense banks can be tens of gigabytes even for small backbones. Prune obsolete owned state before allocating new banks, check available space, stream shards, and report the estimate before extraction. Never silently shrink a dataset, lower its resolution, change precision, or delete unrelated state to fit a budget.

Measure dense probe execution early, including feature reads, full-resolution logit resampling, loss/backward, fitting, development scoring, and cleanup. ADE20K fits six candidates for 40,000 updates each and re-extracts augmented features; it has no dense feature-bank disk cost. Include the shared encoder passes, individual dense head losses and sliding validation in runtime measurements. A 16×150×512×512 FP32 logit tensor alone occupies 2.34 GiB before gradients and temporaries. Independent heads may share feature reads when measurements justify it, while retaining separate initialization, optimizer state, batches, update counts, and checkpoint selection. Choose optimizations from these measurements rather than requiring a parallel-head implementation in v1.

Optimization acceptance is measured against the same unoptimized protocol: equal sample counts and predictions within tolerance, plus cold/reused-state wall time, images per second, peak GPU memory, peak host memory, peak temporary bytes, and bytes retained after completion. Reading a valid existing feature bank or completed result must invoke the encoder zero times; a new run after pruning must regenerate missing features. Label these cases separately. No arbitrary speedup is promised before measurement. Start with one process and one GPU; external pueue/SLURM jobs can evaluate checkpoints independently using separate workspaces.

## Results and training integration

`RunResult` is an immutable result with `schema_version`, `status`, `metrics`, and `output_dir`. `metrics` maps task identifiers to named numeric metrics. The JSON artifact is the complete source of provenance, not the in-memory convenience mapping.

Every run retains:

```text
output_dir/
  resolved.yaml
  manifest.json
  results.json
  statistics/         # compact per-image metric statistics
```

Feature banks, probe weights, normalization statistics, and intermediate predictions live only in the temporary workspace. They are not permanent result artifacts.

`results.json` records requested benchmark names, resolved task identifiers, per-task status and evaluation partition, metric name/value/unit/direction, seed results, selected hyperparameters and probe epochs/digests, sample and eligible-pixel counts, model metadata and state digest, requested extraction method and its readout, feature width/grid, data/task/extraction/probe digests, preparation and software/hardware/numerics provenance, declared pretraining and model-selection exposure, extraction-cost summaries, timing, memory, peak temporary and retained bytes, and durable output paths. Record whether probes were fitted, reused, or regenerated; preserve selection metadata after weights are pruned. Separate reused extraction costs from work performed in the current run. Do not advertise deleted temporary paths as available artifacts. Classification accuracy, PCK, and mIoU use percentages; record the scale explicitly.

Retain compact raw-feature health diagnostics from a fixed, bounded subset of each task's probe-training bank before benchmark standardization: RMS variation across images, mean pairwise cosine, and effective rank. For spatial outputs, measure across-image diagnostics separately at each grid position and report within-image token similarity separately. Pin the sample IDs, estimator definitions, sampling limits, and rank convention in the task manifest; report sample count and feature width. Compute diagnostics during fresh bank processing and retain their summaries for reuse without another extraction pass. These describe feature variation, not semantic quality. Record probe training and development loss alongside task scores to expose possible probe underfitting.

Keep sufficient compact statistics for paired analysis: per-image labels and predicted classes for classification, per-image per-class intersection and union counts for segmentation, and per-pair correct/eligible counts with source/target IDs and breakdown labels for SPair. Preserve seed identity and the corresponding grid-ceiling counts. Discard full logits, dense prediction masks, and matching tensors after accumulating these statistics. For segmentation, compute mIoU from the dataset confusion matrix, not a mean of per-image IoUs; summing the retained intersections and unions must reproduce it.

Use `running`, `complete`, and `failed` statuses, with task-specific failure details. Atomically publish each completed task's metrics and committed statistics in `results.json` before starting the next task, keeping the run status `running` until all requested tasks finish. Callers may read these partial results for timely feedback; the Python runner returns its `RunResult` after completion. Completed task artifacts survive a later task failure. A partial run is never summarized as completing all requested benchmarks. For recipes with multiple probe seeds, report their mean, individual scores, and standard deviation. Single-seed recipes report that seed without implying a multi-seed uncertainty estimate. Report tasks individually; no weighted cross-task average.

Paired analysis uses the same source images and retained per-image statistics to recompute the metric. The monitoring acceptance example reports score changes and paired uncertainty against the previous evaluated checkpoint. Repeated adapter-sampling seeds, when applicable, must remain distinct from probe-seed variation and use separate recorded extraction identities. Repeated measurements of one image remain grouped for uncertainty estimation; averaging their probabilities would define a separate ensemble with the combined resource budget. SPair reports category scores and counts without naive pair-independent confidence intervals because source and target images recur across pairs. Statistical comparison belongs in result analysis and does not require model-specific experiment protocols in the runner.

The caller owns experiment tracking. Python callers receive numeric metrics in `RunResult.metrics`; callers launching the CLI read the same results from `results.json`. The training script can upload metrics and selected local artifacts to MLflow or another tracker using its existing run and training epoch. Include evaluation partition, resolved task identifier, and metric in logged names so monitoring and final results stay distinct. Local artifacts remain authoritative regardless of upload success. `bench` has no tracker dependency, configuration, run lifecycle, or upload logic.

Training integration evaluates immutable saved checkpoints in a separate process. The caller chooses benchmark lists and cadence, for example `['imagenet-100', 'pascal']` each epoch and `['imagenet-1k', 'ade20k', 'spair71k', 'clevr-count', 'clevr-distance']` every 25 epochs and at completion. Use development results during training, then evaluate the chosen benchmarks on their final partitions once the training checkpoint is selected. Coalesce duplicate scheduled evaluations of the same checkpoint. Evaluations within one training job use one explicit temporary workspace so obsolete checkpoint state is pruned as training progresses. Final evaluation closes that workspace; the caller invokes pruning when ending or abandoning training without final evaluation. Record training epoch/checkpoint and selection rule in run metadata. The benchmark does not choose training checkpoints, group tasks into speed tiers, or own a scheduler.

A training callback may launch the CLI and log its completed results. GPU allocation and whether training waits or continues belong to the caller; do not promise zero training overhead or hide an accumulating evaluation queue. Measure monitoring cost on representative hardware, including contention if training and evaluation share a GPU. Importing `bench` must not start workers, initialize CUDA, download data, or contact external services.

## CLI and package structure

Use `uv`, Hydra, and packaged hierarchical YAML configs. Preserve a single `bench` executable, moving its implementation into `src/bench/cli/` when implemented, with explicit `prepare`, `visualize`, and `prune` actions for dataset setup, task examples, and closing an idle workspace. Dispatch these actions before constructing any model or evaluation configuration that requires a checkpoint. Python callers do not have to use Hydra. Keep CLI and Python evaluation on the same runner.

Nushell invocation:

```nu
(uv run bench prepare 'names=[imagenet-100,pascal]' 'data_root=~/datasets')
(uv run bench visualize 'names=[imagenet-100,pascal]' 'data_root=~/datasets')
(uv run bench model=dinov3 'names=[imagenet-100,pascal]' 'data_root=~/datasets' evaluation=development model.checkpoint=/path/to/epoch.pt execution.work_dir=/path/to/training/.bench-work)
(uv run bench model=dinov3 'names=[imagenet-1k,ade20k,spair71k,clevr-count,clevr-distance]' evaluation=development model.checkpoint=/path/to/epoch.pt execution.work_dir=/path/to/training/.bench-work)
(uv run bench model=dinov3 'names=[imagenet-1k,ade20k,spair71k,clevr-count,clevr-distance]' evaluation=final model.checkpoint=/path/to/selected.pt execution.work_dir=/path/to/training/.bench-work)
(uv run bench prune work_dir=/path/to/training/.bench-work)
```

The example `model=dinov3` selects a shipped reference adapter. Model configs use Hydra `_target_` factories supplied by the model package or an explicit benchmark adapter, with no source-tree edits to the runner. `data_root` defaults to `~/datasets` for both preparation and CLI evaluation; per-dataset paths can be configured without modifying loaders. Keep Hydra's working-directory changes disabled so relative checkpoint/output paths are predictable. Use distinct output directories for checkpoint, requested benchmark list, and evaluation partition.

Package layout:

```text
src/bench/
  __init__.py          # documented public exports
  api.py              # runner interface and public data types
  runner.py           # preflight, extraction, probes, artifact workflow
  prepare.py          # source acquisition, validation, preparation workflow
  visualize.py        # task explanations and annotated example reports
  features.py         # extraction and disposable feature banks
  tasks/
    classification.py # ImageNet and CLEVR definitions/probes
    segmentation.py   # ADE20K and VOC source/label definitions
    correspondence.py # SPair matching
  adapters/           # only shipped reference adapters
  cli/
    main.py
    configs/
      config.yaml
      model/
      task/
      execution/
```

Keep task-specific source definitions, loading, target preparation, metrics, and preprocessing together. Preparation and evaluation consume the same definitions and manifest formats. Extract shared functions only when two tasks actually share behavior. No public dataset/probe plugin registry in v1. Model adapters are the supported external extension seam.

Use PyTorch/torchvision, NumPy, Pillow, and Hydra/OmegaConf as the initial implementation stack. Experiment trackers remain dependencies of the calling application. Add optional adapter dependencies only when used. Keep research training packages out of the base dependency graph. The package requires Python 3.13 or newer; Python 3.13 is the locked and tested release environment. A reproducible `uv.lock` accompanies the release.

## Reuse and reference implementations

- [DINOv3 evaluation](https://github.com/facebookresearch/dinov3#evaluation): its [cached-feature logistic regression](https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/log_regression.py) is a direct reference for global probing; augmented linear classification and ADE20K segmentation are distinct recipes. Adapt needed algorithms behind the model seam without importing the training framework.
- [Probe3D](https://github.com/mbanani/probe3d): reference SPair/NAVI matching and geometry conventions. Pin the implementation revision and align preprocessing, interpolation, normalization order, and coordinate conventions for algorithm parity checks. Test the task's pooled metric separately from Probe3D's category average.
- [VISSL](https://github.com/facebookresearch/vissl): reference CLEVR targets and classic SSL protocols. Its archived status makes it a reference rather than a required runtime dependency.
- [MTEB model interface](https://docs.mteb.org/get_started/usage/defining_the_model/): useful for a later optional global-embedding export. MTEB's existing few-shot task definitions must keep their own identities; they are not aliases for full-data probes.
- [V-JEPA evaluation](https://github.com/facebookresearch/vjepa2#probe-based-evaluation): reference for a future Something-Something attentive probe. Define temporal inputs when video is implemented.

Check upstream licenses before copying code and retain required attribution. Record which details are reused and which differ. A source citation is not a claim of score parity.

## Acceptance and implementation order

1. **Prepare and inspect shared data.** Implement `bench prepare` with explicit/default data roots, local-data reuse, source acquisition, validation, and deterministic manifests, plus `bench visualize` task reports. Use small source fixtures to verify tilde/relative-path handling, shared-source deduplication, interrupted download/preparation recovery, checksum failures, archive extraction boundaries, concurrent preparation, idempotent reruns, actionable missing-access instructions, and incomplete-task reporting without a model or CUDA. Verify deterministic visualization selection, annotation alignment, class/bin labels, scoring overlays, and exclusion of reserved final examples for tasks with separate partitions. Inspect a rendered report for each real benchmark as its task is implemented, alongside separate acceptance jobs for acquisition routes, layouts, labels, and digests.
2. **Establish the seam.** Implement `run`, result serialization, and adapters for established public CNN and ViT model releases. On fixture data, verify task dispatch to `encode_global` or `encode_spatial`, different feature widths, one-capability adapters, independent calls, shapes, coordinates/extents, normalization ownership, annotation isolation, and preservation of caller model/RNG state on success and exceptions. Verify ordinary tensors reach probe training, deterministic per-example extraction across batching/resumption, and invalidation when either method's extraction identity changes.
3. **Ship global probes and temporary banks.** Implement ImageNet-100 and CLEVR targets using prepared manifests. Verify fresh/reused parity, exact regenerated split membership, deterministic resumption, and zero extraction calls on valid bank/result reuse. Validate selected CLEVR labels against the pinned reference. Test concurrent output/workspace writers and interruption at artifact commits. Verify losing probe weights and finished banks are pruned, final evaluation reuses an available development selection across output directories/task lists, and pruned selections regenerate using training/development data only.
4. **Add spatial tasks.** Implement VOC first, then ADE20K and SPair. Verify affine alignment, declared full extent with inset token centers, border behavior, ignore labels, unequal-valid-pixel microbatch equivalence, mIoU reconstruction from compact statistics, known keypoint matches, the grid-limited PCK ceiling, and one extraction per distinct SPair image. Check matching against the pinned reference under aligned settings and verify the task's aggregation independently. Measure dense bank, full-resolution loss/backward, and probe costs before adding optimizations.
5. **Validate feedback, comparisons, and pruning.** Produce the monitoring calibration report against the declared latency, overhead, precision, agreement, and probe-budget gates using fresh checkpoint identities. Verify per-method readouts, model-input access restrictions, extraction costs and paired analysis on the supported public reference models. Exercise caller-selected lists and schedules, verify task recipes/results are independent of companion tasks, expose completed metrics before a later task finishes, and confirm monitoring never reads reserved final examples for tasks with separate partitions. Verify raw-feature diagnostics survive bank deletion, new checkpoints receive fresh probes and replace obsolete workspace state, and declared prior selection exposure appears in final reports. After standalone success, final evaluation, or explicit pruning, verify no model-specific temporary state remains and results are still readable. Test idempotent pruning, refusal of active workspaces, preservation of source/prepared data and model checkpoints, and regeneration after deleting all derived banks and probe weights.
6. **Calibrate and freeze v1.** Complete probe calibration across supported public CNN/ViT reference representations, including internal weak controls, scale sensitivity, training-budget checks, and search coverage. Record task and acquisition manifests and baseline artifacts, measure numerical-profile parity, total cost including cleanup, and peak/retained storage, then publish stable identifiers and the interface. No unresolved acquisition route, split, sample-bank, monitoring acceptance target, head, or metric defaults remain at release.

Fast CPU tests should finish in under 30 seconds and exercise observable behavior, not internal helper structure. GPU integration tests verify BF16/FP32 behavior, readout geometry, accumulation equivalence, and unchanged model-state hashes. Full dataset evaluations are explicit acceptance jobs rather than unit tests.

Success means a researcher can prepare selected datasets under a chosen root with one CLI command, inspect each task through annotated examples, implement one adapter exposing global vectors and/or spatial grids, and call `bench.run` with any supported benchmark list; obtain timely, calibrated feedback during training and final results with explicit selection provenance; recover interrupted work without mixing identities; prune all model-specific working state at completion; and explain or regenerate every score from compact provenance, the caller's model checkpoint, shared source data, and the recorded preparation/extraction/task recipes.
