import os
import cv2
import faiss
import numpy as np
import tifffile as tiff
import time
import torch
from contextlib import contextmanager
from tqdm import tqdm

from src.utils import augment_image, dists2map, list_images
from src.post_eval import mean_top1p

GATE_RESOLUTION = 224    # cheap screening pass (gate)
MAP_RESOLUTION = 896     # refined anomaly maps (flagged images only)


@contextmanager
def resolution_override(model, edge_size):
    """
    Temporarily run a backbone wrapper at a different resolution (size of the smaller image edge).
    Models without resolution handling (e.g., torchvision ViTs with fixed input size, or the plain
    stand-ins used in the tests) are left unchanged.
    """
    supports = hasattr(model, "smaller_edge_size") and hasattr(model, "_dino_transform")
    if supports:
        edge_size_orig, transform_orig = model.smaller_edge_size, model.transform
        model.smaller_edge_size = edge_size
        model.transform = model._dino_transform()
    try:
        yield model
    finally:
        if supports:
            model.smaller_edge_size, model.transform = edge_size_orig, transform_orig


def patch_distances(knn_index, features, knn_metric, knn_neighbors = 1):
    """
    Distances of the patch features to their nearest neighbors in the memory bank
    (same distance conventions as the scoring in src/detection.py).
    Note: 'L2_normalized' normalizes 'features' in place (as in src/detection.py).
    """
    if knn_metric == "L2":
        distances, _ = knn_index.search(features, k = knn_neighbors)
        if knn_neighbors > 1:
            distances = distances.mean(axis=1)
        distances = np.sqrt(distances)
    else:  # 'L2_normalized' (equivalent to the cosine distance)
        faiss.normalize_L2(features)
        distances, _ = knn_index.search(features, k = knn_neighbors)
        if knn_neighbors > 1:
            distances = distances.mean(axis=1)
        distances = distances / 2
    return distances.squeeze()


def extract_masked_features(model, image, masking):
    """Features of a single image (model's current resolution), with background patches discarded."""
    image_tensor, grid_size = model.prepare_image(image)
    features = model.extract_features(image_tensor)
    if masking:
        mask = model.compute_background_mask(features, grid_size, threshold=10, masking_type=masking)
    else:
        mask = np.ones(features.shape[0], dtype=bool)
    return features, mask, grid_size, image_tensor


class AdmissionTracker:
    """
    Budgeted admission control for test-time memory updates.

    The memory bank is updated with UNLABELED test images that pass the gate. This is a deliberate
    property of the adaptive mode (as in the paper): a test image's final score may depend on the
    other images processed in its batch (transitivity), because admitted images change the bank
    within the same run. The admission audit ('admitted') records exactly which images were
    admitted in which round so that this dependence can be traced.

    Budget: at most 'admission_cap' images per class and round are admitted (default 1, the
    audit-motivated cap from the paper). A round corresponds to one anomaly type of the test set.

    Gate: a test image is only considered for admission if its (cheap, low-resolution) gate score
    is at or above 'gate_threshold' -- images below the screening threshold skip admission entirely.
    """

    def __init__(self, gate_threshold, admission_cap = 1):
        self.gate_threshold = gate_threshold
        self.admission_cap = admission_cap
        self.round = 0
        self.admitted = {}     # audit: round (str) -> admitted sample keys
        self.n_candidates = 0  # images that passed the gate
        self.n_skipped = 0     # images skipped by the gate (below the screening threshold)

    def new_round(self):
        self.round += 1
        self.admitted[str(self.round)] = []

    def passes_gate(self, gate_score):
        if gate_score < self.gate_threshold:
            self.n_skipped += 1
            return False
        self.n_candidates += 1
        return True

    def consider(self, key):
        """Admit 'key' (already above the gate) unless the per-round budget is exhausted. Returns True if admitted."""
        if len(self.admitted[str(self.round)]) >= self.admission_cap:
            return False
        self.admitted[str(self.round)].append(key)
        return True


def build_memory_bank(model, object_name, data_root, n_ref_samples, masking, mask_ref_images,
                      rotation, knn_metric, faiss_on_cpu, seed = 0):
    """Extract the reference features and build the FAISS kNN index (mirrors src/detection.py). Returns index and ref image paths."""
    features_ref = []

    img_ref_folder = f"{data_root}/{object_name}/train/good/"
    if n_ref_samples == -1:
        # full-shot setting
        img_ref_samples = list_images(img_ref_folder)
    else:
        # few-shot setting, pick samples in deterministic fashion according to seed
        img_ref_samples = list_images(img_ref_folder)[seed*n_ref_samples:(seed + 1)*n_ref_samples]

    if len(img_ref_samples) == 0:
        raise ValueError(f"No reference samples left for {object_name} (seed {seed}, {n_ref_samples}-shot) in {img_ref_folder}!")
    if len(img_ref_samples) < n_ref_samples:
        print(f"Warning: Not enough reference samples for {object_name}! Only {len(img_ref_samples)} samples available.")

    for img_ref_n in img_ref_samples:
        img_ref = f"{img_ref_folder}{img_ref_n}"
        image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        if rotation:
            img_augmented = augment_image(image_ref)
        else:
            img_augmented = [image_ref]
        for image_ref in img_augmented:
            features_ref_i, mask_ref, _, _ = extract_masked_features(
                model, image_ref, (mask_ref_images and masking))
            features_ref.append(features_ref_i[mask_ref])

    features_ref = np.concatenate(features_ref, axis=0).astype('float32')

    if faiss_on_cpu:
        # similarity search on CPU
        knn_index = faiss.IndexFlatL2(features_ref.shape[1])
    else:
        # similarity search on GPU
        res = faiss.StandardGpuResources()
        knn_index = faiss.GpuIndexFlatL2(res, features_ref.shape[1])

    if knn_metric == "L2_normalized":
        faiss.normalize_L2(features_ref)
    knn_index.add(features_ref)

    return knn_index, img_ref_samples, img_ref_folder


def calibrate_gate_threshold(model, knn_index, img_ref_folder, img_ref_samples, masking,
                             gate_resolution, knn_metric, knn_neighbors):
    """
    Default gate screening threshold: the maximum gate score of the reference images
    (screened against the memory bank at the gate resolution), as in the reference implementation.
    """
    gate_scores = []
    for img_ref_n in img_ref_samples:
        image_ref = cv2.cvtColor(cv2.imread(f"{img_ref_folder}{img_ref_n}", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        with resolution_override(model, gate_resolution):
            features, mask, _, _ = extract_masked_features(model, image_ref, masking)
        distances = patch_distances(knn_index, features[mask], knn_metric, knn_neighbors)
        gate_scores.append(mean_top1p(np.ravel(distances)))
    return max(gate_scores)


def refine_anomaly_map(model, knn_index, image, masking, knn_metric, knn_neighbors, map_resolution):
    """Recompute the patch-distance anomaly map of one image at a higher resolution (pixel-level routing)."""
    with resolution_override(model, map_resolution):
        features, mask, grid_size, _ = extract_masked_features(model, image, masking)
    distances = patch_distances(knn_index, features[mask], knn_metric, knn_neighbors)
    output_distances = np.zeros_like(mask, dtype=float)
    output_distances[mask] = distances
    return output_distances.reshape(grid_size)


def run_adaptive_detection(model,
                           object_name,
                           data_root,
                           n_ref_samples,
                           object_anomalies,
                           plots_dir,
                           save_examples = False,
                           masking = None,
                           mask_ref_images = False,
                           rotation = False,
                           knn_metric = 'L2_normalized',
                           knn_neighbors = 1,
                           faiss_on_cpu = False,
                           seed = 0,
                           save_patch_dists = True,
                           save_tiffs = False,
                           gate_resolution = GATE_RESOLUTION,
                           map_resolution = MAP_RESOLUTION,
                           gate_threshold = None,
                           admission_cap = 1,
                           flag_threshold = None):
    """
    Adaptive-resolution routing (optional mode; see the 'Adaptive-resolution routing' section in the README):

    1. Gate: a cheap screening pass at 'gate_resolution' scores every incoming test image against the memory
       bank. Images below the screening threshold skip the memory update entirely.
    2. Decision: the image-level anomaly score always comes from the regular-resolution pass (never the gate).
    3. Budgeted admission: images above the gate update the memory bank at the regular resolution, capped at
       'admission_cap' image(s) per class and round (one round = one anomaly type of the test set). Note that
       the bank is updated with UNLABELED test images, so a test image's final score may depend on the other
       images of its batch (transitivity) -- deliberate, and traced by the admission audit (see below).
    4. Selective refinement: only images whose final score exceeds 'flag_threshold' get their anomaly map
       recomputed at 'map_resolution'; pixel routing changes maps only, never the image-level score.

    Default thresholds: 'gate_threshold' is calibrated as the maximum gate score of the reference images
    (as in the reference implementation); 'flag_threshold' defaults to 'gate_threshold'.

    Returns (anomaly_scores, time_memorybank, inference_times, audit), where 'audit' documents the routing
    decisions (gate scores, admissions per round, skipped images, refined maps).
    """

    assert knn_metric in ["L2", "L2_normalized"]

    type_anomalies = list(object_anomalies[object_name]) # copy, to not modify the dataset info
    # add 'good' to the anomaly types, if exists...
    good_folder = f"{data_root}/{object_name}/test/good/"
    if os.path.exists(good_folder):
        type_anomalies.append('good')
    else:
        print(f"Warning: no 'good' test folder for {object_name} (expected to be at {good_folder})! Just running inference, no evaluation will be performed.")

    # ensure that each type is only evaluated once (in a fixed order)
    type_anomalies = sorted(set(type_anomalies))

    with torch.inference_mode():
        # memory bank set up + gate calibration
        start_time = time.time()
        knn_index, img_ref_samples, img_ref_folder = build_memory_bank(
            model, object_name, data_root, n_ref_samples, masking, mask_ref_images, rotation,
            knn_metric, faiss_on_cpu, seed=seed)

        if gate_threshold is None:
            gate_threshold = calibrate_gate_threshold(
                model, knn_index, img_ref_folder, img_ref_samples, masking,
                gate_resolution, knn_metric, knn_neighbors)
        if flag_threshold is None:
            flag_threshold = gate_threshold

        # end measuring time (memory bank set up + calibration; in seconds, same for all test samples of this object)
        time_memorybank = time.time() - start_time

        tracker = AdmissionTracker(gate_threshold, admission_cap)
        audit = {
            "gate_resolution": gate_resolution,
            "map_resolution": map_resolution,
            "gate_threshold": float(gate_threshold),
            "flag_threshold": float(flag_threshold),
            "gate_scores": {},
            "admitted": tracker.admitted,   # filled in place (audit of the budgeted updates)
            "n_skipped_by_gate": 0,
            "n_admission_candidates": 0,
            "n_admitted": 0,
            "n_maps_highres": 0,
            "flagged_highres": [],
        }

        inference_times = {}
        anomaly_scores = {}

        idx = 0
        # Evaluate anomalies for each anomaly type (and "good"); each type is one admission round
        for type_anomaly in tqdm(type_anomalies, desc = f"processing test samples ({object_name}, adaptive)"):
            tracker.new_round()
            data_dir = f"{data_root}/{object_name}/test/{type_anomaly}"

            if save_patch_dists or save_tiffs:
                os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)

            test_images = list_images(data_dir)
            for idx, img_test_nr in tqdm(enumerate(test_images), desc=f"Evaluating {object_name} ({type_anomaly})", leave=False, total=len(test_images)):
                # start measuring time (inference)
                start_time = time.time()
                image_test_path = f"{data_dir}/{img_test_nr}"
                key = f"{type_anomaly}/{img_test_nr}"

                image_test = cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

                # (1) gate: cheap screening pass at the gate resolution
                with resolution_override(model, gate_resolution):
                    gate_features, gate_mask, _, _ = extract_masked_features(model, image_test, masking)
                gate_distances = patch_distances(knn_index, gate_features[gate_mask], knn_metric, knn_neighbors)
                gate_score = mean_top1p(np.ravel(gate_distances))
                audit["gate_scores"][key] = float(gate_score)

                # regular-resolution features for admission and decision
                features2, mask2, grid_size2, _ = extract_masked_features(model, image_test, masking)
                if save_examples and idx < 3:
                    vis_image_test_background = model.get_embedding_visualization(features2, grid_size2, mask2)
                features2 = features2[mask2]

                # (2) decision: the image-level score always comes from the regular resolution.
                # The image is scored against the bank as it is (before its own possible admission);
                # admissions of earlier images of the same round are part of the bank (transitivity, see AdmissionTracker).
                distances = patch_distances(knn_index, features2.copy(), knn_metric, knn_neighbors)
                distances = np.ravel(distances)

                output_distances = np.zeros_like(mask2, dtype=float)
                output_distances[mask2] = distances
                d_masked = output_distances.reshape(grid_size2)

                anomaly_score = mean_top1p(output_distances.flatten())
                anomaly_scores[key] = anomaly_score

                # (3) budgeted admission: update the memory bank with the (unlabeled) test image
                if tracker.passes_gate(gate_score) and tracker.consider(key):
                    features_admit = features2.astype('float32').copy()
                    if knn_metric == "L2_normalized":
                        faiss.normalize_L2(features_admit)
                    knn_index.add(features_admit)
                    audit["n_admitted"] += 1

                # (4) selective refinement: recompute the anomaly map at the high resolution for flagged images only
                if anomaly_score > flag_threshold:
                    d_masked = refine_anomaly_map(model, knn_index, image_test, masking,
                                                  knn_metric, knn_neighbors, map_resolution=map_resolution)
                    audit["n_maps_highres"] += 1
                    audit["flagged_highres"].append(key)

                # save inference time
                torch.cuda.synchronize() # Synchronize CUDA kernels before measuring time
                inf_time = time.time() - start_time
                inference_times[key] = inf_time

                # Save the anomaly maps (raw as .npy or full resolution .tiff files)
                img_test_name = os.path.splitext(img_test_nr)[0]
                if save_tiffs:
                    anomaly_map = dists2map(d_masked, image_test.shape)
                    tiff.imwrite(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_name}.tiff", anomaly_map)
                if save_patch_dists:
                    np.save(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_name}.npy", d_masked)

                # Save some example plots (3 per anomaly type)
                if save_examples and idx < 3:
                    import matplotlib.pyplot as plt

                    fig, (ax1, ax2, ax3, ax4,) = plt.subplots(1, 4, figsize=(16, 4))

                    # plot test image, PCA + mask
                    ax1.imshow(image_test)
                    ax2.imshow(vis_image_test_background)

                    # plot patch distances
                    plt.colorbar(ax3.imshow(d_masked), ax=ax3, fraction=0.12, pad=0.05, orientation="horizontal")

                    # image level anomaly score (mean(top 1%) of patches)
                    ax4.axvline(anomaly_score, color='r', linestyle='dashed', linewidth=1, label=f"Anomaly Score: {anomaly_score:.3f}")
                    ax4.legend()
                    ax4.hist(distances.flatten())

                    ax1.axis('off')
                    ax2.axis('off')
                    ax3.axis('off')

                    ax1.title.set_text("Test Image")
                    ax2.title.set_text("Test Image (PCA + Mask)")
                    ax3.title.set_text("Patch Distances (1NN)" + (f" (refined at {map_resolution})" if key in audit["flagged_highres"] else ""))
                    ax4.title.set_text("Histogram of Distances")

                    plt.suptitle(f"Object: {object_name}, Type: {type_anomaly}, img_path = ...{image_test_path[-40:]}, adaptive (gate score {gate_score:.3f})")

                    plt.tight_layout()
                    plt.savefig(f"{plots_dir}/{object_name}/examples/example_{type_anomaly}_{idx}.png")
                    plt.close()

        audit["n_skipped_by_gate"] = tracker.n_skipped
        audit["n_admission_candidates"] = tracker.n_candidates

    return anomaly_scores, time_memorybank, inference_times, audit
