#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass
class MethodResult:
    name: str
    runtime_sec: float
    outlier_indices: np.ndarray
    outlier_points_original: np.ndarray
    scores: np.ndarray  # larger => more outlier


def load_points(path: str) -> np.ndarray:
    """
    Robust loader for 2D points.
    - For CSV: reads numeric columns with pandas.
    - For txt/corrupted: parses line-by-line "x,y" and drops bad rows.
    Keeps only 2 dimensions.
    """
    lower = path.lower()

    if lower.endswith(".csv"):
        df = pd.read_csv(path)
        num = df.select_dtypes(include=[np.number]).copy()
        num = num.dropna().drop_duplicates()
        if num.shape[1] < 2:
            raise ValueError("CSV: δεν βρέθηκαν τουλάχιστον 2 αριθμητικές στήλες.")
        if num.shape[1] > 2:
            num = num.iloc[:, :2]
        return num.to_numpy(dtype=float)

    good = []
    bad = 0
    fixed = 0

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue

            parts = [p.strip() for p in s.split(",")]
            if len(parts) < 2:
                bad += 1
                continue

            # Heuristic for "1.81,40,8" -> "1.81,40.8"
            if len(parts) > 2:
                if (
                    re.fullmatch(r"-?\d+(\.\d+)?", parts[0]) and
                    re.fullmatch(r"-?\d+", parts[1]) and
                    re.fullmatch(r"\d+", parts[2])
                ):
                    parts = [parts[0], parts[1] + "." + parts[2]]
                    fixed += 1
                else:
                    parts = parts[:2]

            try:
                x = float(parts[0])
                y = float(parts[1])
                good.append((x, y))
            except ValueError:
                bad += 1

    X = np.array(good, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"{path}: δεν προέκυψαν 2D σημεία μετά το parsing.")

    print(f"[load_points] Loaded {len(X)} points | dropped {bad} bad lines | fixed {fixed} lines")
    return X


def kmeans_fit_and_scores(X_original: np.ndarray, k: int = 5, seed: int = 42):
    """
    Runs scaling + KMeans and returns:
    - labels
    - distance score per point = ||x - center[label]||
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(X_original)

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_

    dists = np.linalg.norm(X - centers[labels], axis=1)
    return labels, dists


def method_top_percent(X_original: np.ndarray, dists: np.ndarray, top_percent: float = 1.0) -> MethodResult:
    t0 = time.perf_counter()

    p = max(0.0, min(100.0, float(top_percent)))
    n_out = max(1, int(np.ceil(len(dists) * (p / 100.0))))

    idx = np.argpartition(dists, -n_out)[-n_out:]
    idx = idx[np.argsort(dists[idx])[::-1]]

    t1 = time.perf_counter()
    return MethodResult(
        name=f"Top {p:.2f}% by distance",
        runtime_sec=t1 - t0,
        outlier_indices=idx,
        outlier_points_original=X_original[idx],
        scores=dists[idx],
    )


def method_mad_per_cluster(
    X_original: np.ndarray,
    labels: np.ndarray,
    dists: np.ndarray,
    k: int = 5,
    mad_z: float = 3.5
) -> MethodResult:
    """
    Robust threshold per cluster:
      for each cluster c:
        med = median(distances in c)
        mad = median(|d - med|)
        outlier if d > med + mad_z * mad
    """
    t0 = time.perf_counter()

    out_idx = []
    for c in range(k):
        mask = labels == c
        dc = dists[mask]
        if dc.size == 0:
            continue
        med = np.median(dc)
        mad = np.median(np.abs(dc - med)) + 1e-12
        thresh = med + mad_z * mad
        local_idx = np.where(mask)[0][dc > thresh]
        if local_idx.size:
            out_idx.append(local_idx)

    idx = np.unique(np.concatenate(out_idx)) if out_idx else np.array([], dtype=int)
    idx = idx[np.argsort(dists[idx])[::-1]] if idx.size else idx

    t1 = time.perf_counter()
    return MethodResult(
        name=f"MAD per cluster (z={mad_z})",
        runtime_sec=t1 - t0,
        outlier_indices=idx,
        outlier_points_original=X_original[idx],
        scores=dists[idx] if idx.size else np.array([], dtype=float),
    )


def print_method_result(res: MethodResult):
    print("\n" + "=" * 70)
    print(res.name)
    print("=" * 70)
    print(f"Method runtime: {res.runtime_sec:.6f} sec")
    print(f"Outliers found: {len(res.outlier_indices)}")

    # Εκτυπώνουμε τα ORIGINAL σημεία (όπως ζητάει η εκφώνηση) :contentReference[oaicite:1]{index=1}
    for i, pt, sc in zip(res.outlier_indices, res.outlier_points_original, res.scores):
        print(f"index={int(i)} point=({pt[0]:.6f}, {pt[1]:.6f}) score={sc:.6f}")


def print_overlap(res_a: MethodResult, res_b: MethodResult, top_n_examples: int = 10):
    """
    Prints overlap stats between two outlier sets.
    Useful for comparison slide.
    """
    A = set(map(int, res_a.outlier_indices))
    B = set(map(int, res_b.outlier_indices))

    inter = A & B
    only_a = A - B
    only_b = B - A

    print("\n" + "=" * 70)
    print("OVERLAP ANALYSIS (indices)")
    print("=" * 70)
    print(f"A: {res_a.name} -> {len(A)} outliers")
    print(f"B: {res_b.name} -> {len(B)} outliers")
    print(f"A ∩ B (common): {len(inter)}")
    print(f"A \\ B (only A): {len(only_a)}")
    print(f"B \\ A (only B): {len(only_b)}")

    if len(only_a) > 0:
        only_a_sorted = sorted(list(only_a))[:top_n_examples]
        print(f"\nExamples from ONLY A (first {min(top_n_examples, len(only_a_sorted))} indices): {only_a_sorted}")

    if len(only_b) > 0:
        only_b_sorted = sorted(list(only_b))[:top_n_examples]
        print(f"Examples from ONLY B (first {min(top_n_examples, len(only_b_sorted))} indices): {only_b_sorted}")


def main():
    parser = argparse.ArgumentParser(description="KMeans-based outlier detection for 2D points (k=5).")
    # ΜΟΝΑΔΙΚΗ παράμετρος εισόδου: filename :contentReference[oaicite:2]{index=2}
    parser.add_argument("data_file", help="Path to input dataset (csv or txt).")
    args = parser.parse_args()

    total_t0 = time.perf_counter()

    X0 = load_points(args.data_file)

    # KMeans (k=5) για distance scores :contentReference[oaicite:3]{index=3}
    labels, dists = kmeans_fit_and_scores(X0, k=5, seed=42)

    # Κύριο αποτέλεσμα: top_percent = 1%
    res_top = method_top_percent(X0, dists, top_percent=1.0)

    # Δευτερεύουσα ανάλυση: MAD per cluster
    res_mad = method_mad_per_cluster(X0, labels, dists, k=5, mad_z=3.5)

    total_t1 = time.perf_counter()
    print(f"\nTotal program runtime: {total_t1 - total_t0:.6f} sec")

    # Overlap stats (σύγκριση μεθόδων)
    print_overlap(res_top, res_mad, top_n_examples=10)

    # Αναλυτική εκτύπωση outliers (original points)
    print_method_result(res_top)
    print_method_result(res_mad)


if __name__ == "__main__":
    main()
