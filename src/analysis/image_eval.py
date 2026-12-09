"""CIFAR-10 distribution and copy metrics on raw saved denoisers."""
from __future__ import annotations

import numpy as np
import torch

from src.engine.sampler import edm_sde_sample
from src.probes.exp4_memorization import calibrate_copy_detector, evaluate_copy_detector, nearest_two, ratios
from src.utils.seed import derive_seed, make_torch_generator


@torch.no_grad()
def inception_features(images, mean, std, extractor, device, batch_size=64):
    features = []
    for x in images.cpu().split(batch_size):
        rgb = ((x * std + mean).clamp(0, 1) * 255).round().to(device, dtype=torch.uint8)
        features.append(extractor(rgb)[0].cpu())
    return torch.cat(features)


@torch.no_grad()
def polynomial_kid(x, y, device, chunk_size=512):
    x, y = x.to(device), y.to(device)

    def kernel_sum(a, b, self_kernel=False):
        sum_value = torch.zeros((), dtype=torch.float64, device=device)
        for i, batch in enumerate(a.split(chunk_size)):
            kernel = (batch @ b.T / a.shape[1] + 1).pow(3)
            sum_value += kernel.sum(dtype=torch.float64)
            if self_kernel:
                sum_value -= kernel.diagonal(offset=i * chunk_size).sum(dtype=torch.float64)
        return float(sum_value)

    m, n = len(x), len(y)
    return (kernel_sum(x, x, True) / (m * (m - 1)) + kernel_sum(y, y, True) / (n * (n - 1))
            - 2 * kernel_sum(x, y) / (m * n))


@torch.no_grad()
def coverage(generated, real, device, k=5):
    ref, samples = real.to(device), generated.to(device)
    if len(real) <= k:
        raise ValueError("Coverage requires more than k reference images.")
    covered = 0
    for batch in ref.split(512):
        # Include the self-distance in the k+1 nearest real samples.
        radius = torch.cdist(batch, ref).topk(k + 1, largest=False).values[:, -1]
        nearest = torch.cdist(batch, samples).amin(1)
        covered += int((nearest <= radius).sum())
    return covered / len(real)


def evaluate_checkpoints(model, checkpoints, cfg, splits, dev, n_samples, num_steps,
                         gen_bs, ref_split, weights, save_samples, compare_sde):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    seed = int(cfg.get("experiment", {}).get("seed", 0))
    mean, std = splits["mean"], splits["std"]
    train, val = splits["train"], splits["val_cal"]
    ref = splits[ref_split]
    pool_size = min(n_samples, len(train), len(val), len(ref))
    weight_path = str(weights) if weights else None
    extractor = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], weight_path).eval().to(dev)

    def features(images):
        return inception_features(images, mean, std, extractor, dev)

    train_f = features(train)
    val_f = features(val)
    ref_f = val_f[:n_samples] if ref_split == "val_cal" else features(ref[:n_samples])
    full_pools = {"pixel": train, "inception": train_f}
    val_pools = {"pixel": val, "inception": val_f}
    calibrations = {
        key: calibrate_copy_detector(
            full_pools[key], val_pools[key], dev,
            make_torch_generator(derive_seed(seed, "cifar_planted_copies"), "cpu"),
            cosine=key == "inception",
        )
        for key in full_pools
    }
    noise = cfg["noise"]
    noise_gen = make_torch_generator(derive_seed(seed, "cifar_offline_init"), "cpu")
    initial = torch.randn(n_samples, 3, 32, 32, generator=noise_gen)
    realized_fpr = {}
    if ref_split == "test":
        for key, test_query in (("pixel", ref), ("inception", features(ref))):
            test_d, _ = nearest_two(test_query, full_pools[key], dev, cosine=key == "inception")
            realized_fpr[key] = float((ratios(test_d) <= calibrations[key].threshold).float().mean())
    rows = []
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location=dev, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        step = int(payload["step"])
        for method in (("heun", "edm_sde") if compare_sde else ("heun",)):
            gen = make_torch_generator(derive_seed(seed, "cifar_offline"), "cpu")
            samples = edm_sde_sample(
                model, n_samples, (3, 32, 32), noise["sigma_min"], noise["sigma_max"],
                num_steps=num_steps, S_churn=40.0 if method == "edm_sde" else 0.0,
                device=dev, generator=gen, batch_size=gen_bs, initial_noise=initial,
            ).cpu()
            if save_samples is not None:
                save_samples.mkdir(parents=True, exist_ok=True)
                np.save(save_samples / f"{method}_step_{step:07d}.npy", samples.numpy())
            sample_f = features(samples)
            d_train, _ = nearest_two(sample_f, train_f[:pool_size], dev, cosine=True)
            d_val, _ = nearest_two(sample_f, ref_f[:pool_size], dev, cosine=True)
            affinity = ((d_train[:, 0] < d_val[:, 0]).float() + 0.5 * (d_train[:, 0] == d_val[:, 0])).mean()
            row = {
                "step": step, "sampler": method, "nfe": 2 * num_steps - 1,
                "kid": polynomial_kid(sample_f, ref_f, dev),
                "coverage_k5": coverage(sample_f, ref_f, dev),
                "train_affinity": float(affinity), "affinity_pool_size": pool_size,
            }
            for key, query in (("pixel", samples), ("inception", sample_f)):
                stats = evaluate_copy_detector(
                    query, full_pools[key], calibrations[key], dev, cosine=key == "inception"
                )
                row.update({f"{key}_{name}": value for name, value in stats.items()})
                if key in realized_fpr:
                    row[f"{key}_realized_test_fpr"] = realized_fpr[key]
            rows.append(row)
            print(f"Offline CIFAR {step} {method} KID={row['kid']:.5f}", flush=True)
    return rows
