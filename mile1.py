
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "M1_output"

WAFER_RADIUS = 150.0
MAX_DEFECT_RADIUS = 147.0


def load_wafer(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    wafer_id = data["metadata"]["waferID"]
    defects = data["defectList"]

    points = np.array(
        [[d["x"], d["y"]] for d in defects],
        dtype=float
    )

    return wafer_id, points


def preprocess(points):
    if len(points) == 0:
        return points

    radii = np.linalg.norm(points, axis=1)

    return points[radii <= MAX_DEFECT_RADIUS]


def get_ring_patterns(points):
    remaining = np.arange(len(points))
    found = []

    while len(remaining) >= 45:

        radii = np.linalg.norm(points[remaining], axis=1)
        candidates = np.unique(np.round(radii, 2))

        best = None

        for initial_r0 in candidates:

            matched_local = np.where(
                np.abs(radii - initial_r0) <= 5.0
            )[0]

            if len(matched_local) < 45:
                continue

            matched_radii = radii[matched_local]
            r0 = float(np.mean(matched_radii))

            matched_local = np.where(
                np.abs(radii - r0) <= 5.0
            )[0]

            if len(matched_local) < 45:
                continue

            matched_radii = radii[matched_local]
            r0 = float(np.mean(matched_radii))

            radial_std = float(np.std(matched_radii))

            matched_points = points[remaining[matched_local]]

            angles = (
                np.degrees(
                    np.arctan2(
                        matched_points[:, 1],
                        matched_points[:, 0]
                    )
                ) + 360
            ) % 360

            sectors = len(
                np.unique(
                    np.floor(angles / 15.0).astype(int)
                )
            )

            if radial_std <= 3.0 and sectors >= 19:

                candidate = (
                    len(matched_local),
                    r0,
                    matched_local
                )

                if best is None or candidate[0] > best[0]:
                    best = candidate

        if best is None:
            break

        _, r0, matched_local = best

        ratio = r0 / WAFER_RADIUS

        if 0.20 <= ratio < 0.80:

            pattern_name = "Ring"

            if ratio < 0.50:
                bucket = "Inner"
            elif ratio < 0.70:
                bucket = "Mid"
            else:
                bucket = "Outer"

        elif 0.80 <= ratio <= 0.95:

            pattern_name = "EdgeRing"
            bucket = ""

        else:
            break

        matched_global = remaining[matched_local]

        found.append({
            "patternName": pattern_name,
            "bucket": bucket,
            "indices": matched_global
        })

        keep = np.ones(len(remaining), dtype=bool)
        keep[matched_local] = False

        remaining = remaining[keep]

    return found, remaining


def connected_components(points, indices, max_distance=11.0):

    if len(indices) == 0:
        return []

    local_points = points[indices]

    tree = cKDTree(local_points)

    pairs = tree.query_pairs(max_distance)

    parent = list(range(len(indices)))

    def find(x):

        while parent[x] != x:

            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    def union(a, b):

        ra = find(a)
        rb = find(b)

        if ra != rb:
            parent[rb] = ra

    for a, b in pairs:
        union(a, b)

    groups = {}

    for i in range(len(indices)):

        root = find(i)

        groups.setdefault(root, []).append(indices[i])

    return [
        np.array(group, dtype=int)
        for group in groups.values()
    ]


def pca_geometry(cluster_points):

    centered = cluster_points - np.mean(
        cluster_points,
        axis=0
    )

    covariance = np.cov(
        centered,
        rowvar=False,
        bias=True
    )

    values, vectors = np.linalg.eigh(covariance)

    order = np.argsort(values)[::-1]

    values = np.maximum(values[order], 0)
    vectors = vectors[:, order]

    projected = centered @ vectors

    lengths = np.ptp(projected, axis=0)

    length = float(lengths[0])
    width = float(lengths[1])

    if width == 0:
        aspect = math.inf
    else:
        aspect = length / width

    angle = math.degrees(
        math.atan2(
            vectors[1, 0],
            vectors[0, 0]
        )
    ) % 180.0

    return length, width, aspect, angle


def cluster_bucket(center):

    x, y = center

    if x >= 0 and y >= 0:
        return "Q1"

    elif x < 0 and y >= 0:
        return "Q2"

    elif x < 0 and y < 0:
        return "Q3"

    else:
        return "Q4"


def scratch_bucket(angle):

    if angle <= 22.5 or angle >= 157.5:
        return "H"

    elif angle < 67.5:
        return "D1"

    elif angle < 112.5:
        return "V"

    else:
        return "D2"


def detect_local_patterns(points, remaining):

    patterns = []

    components = connected_components(
        points,
        remaining,
        11.0
    )

    components.sort(
        key=lambda x: (-len(x), int(np.min(x)))
    )

    for indices in components:

        if len(indices) < 15:
            continue

        component_points = points[indices]

        length, width, aspect, angle = pca_geometry(
            component_points
        )

        center = np.mean(
            component_points,
            axis=0
        )

        if aspect <= 2.0:

            patterns.append({
                "patternName": "Cluster",
                "bucket": cluster_bucket(center),
                "indices": indices
            })

        elif (
            length >= 60.0
            and width <= 4.0
            and aspect >= 6.0
        ):

            patterns.append({
                "patternName": "Scratch",
                "bucket": scratch_bucket(angle),
                "indices": indices
            })

    return patterns


def classify_wafer(path):

    wafer_id, points = load_wafer(path)

    points = preprocess(points)

    ring_patterns, remaining = get_ring_patterns(points)

    other_patterns = detect_local_patterns(
        points,
        remaining
    )

    patterns = ring_patterns + other_patterns

    patterns.sort(
        key=lambda p: (
            p["patternName"],
            p["bucket"]
        )
    )

    code = {
        "Ring": "R",
        "EdgeRing": "ER",
        "Cluster": "C",
        "Scratch": "S"
    }

    rows = []

    for number, pattern in enumerate(patterns, start=1):

        rows.append({
            "waferID": wafer_id,
            "patternID": (
                f"{wafer_id}-{code[pattern['patternName']]}{number}"
            ),
            "patternName": pattern["patternName"],
            "bucket": pattern["bucket"]
        })

    if not rows:

        rows.append({
            "waferID": wafer_id,
            "patternID": "",
            "patternName": "Random",
            "bucket": ""
        })

    return rows


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    input_files = sorted(
        BASE_DIR.glob("T*.json")
    )

    if not input_files:
        print("No wafer JSON files found in:", BASE_DIR)
        return

    summary = []

    for test_number, path in enumerate(
        input_files,
        start=1
    ):

        rows = classify_wafer(path)

        output_path = OUTPUT_DIR / (
            f"TestCase_1_{test_number}.csv"
        )

        df = pd.DataFrame(
            rows,
            columns=[
                "waferID",
                "patternID",
                "patternName",
                "bucket"
            ]
        )

        df.to_csv(
            output_path,
            index=False
        )

        summary.append(
            (path.name, rows)
        )

    print("\nMILESTONE 1 RESULTS\n")

    for filename, rows in summary:

        result = "; ".join(
            f"{r['patternName']}:{r['bucket']}"
            for r in rows
        )

        print(filename, "->", result)

    print(
        f"\nGenerated {len(input_files)} CSV files."
    )

    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
