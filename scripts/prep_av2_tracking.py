import pickle
from pathlib import Path
import numpy as np
import pandas as pd

# Maps Argoverse 2's 30 categories to the 10 classes used by pretrained nuScenes CenterPoint
AV2_TO_NUSCENES_CLASS = {
    "REGULAR_VEHICLE": "car",
    "LARGE_VEHICLE": "truck",
    "TRUCK": "truck",
    "BOX_TRUCK": "truck",
    "TRUCK_CAB": "truck",
    "CONSTRUCTION_VEHICLE": "construction_vehicle",
    "BUS": "bus",
    "SCHOOL_BUS": "bus",
    "ARTICULATED_BUS": "bus",
    "VEHICULAR_TRAILER": "trailer",
    "CONSTRUCTION_BARREL": "barrier",
    "CONSTRUCTION_CONE": "traffic_cone",
    "BOLLARD": "barrier",
    "MOTORCYCLIST": "motorcycle",
    "MOTORCYCLE": "motorcycle",
    "BICYCLIST": "bicycle",
    "BICYCLE": "bicycle",
    "PEDESTRIAN": "pedestrian",
}

def build_tracking_ground_truth(val_root: Path, output_pkl: Path, eval_range: float = 50.0):
    tracking_db = {}
    log_dirs = sorted([d for d in val_root.iterdir() if d.is_dir()])

    for log_dir in log_dirs:
        ann_path = log_dir / "annotations.feather"
        if not ann_path.exists():
            continue

        ann_df = pd.read_feather(ann_path)
        lidar_files = sorted((log_dir / "sensors" / "lidar").glob("*.feather"))
        timestamps = [int(f.stem) for f in lidar_files]

        log_frames = []
        for ts in timestamps:
            frame_ann = ann_df[ann_df["timestamp_ns"] == ts].copy()
            dist = np.hypot(frame_ann["tx_m"], frame_ann["ty_m"])
            frame_ann = frame_ann[
                (dist <= eval_range) & (frame_ann["category"].isin(AV2_TO_NUSCENES_CLASS))
            ]

            qw, qx, qy, qz = (
                frame_ann["qw"].values,
                frame_ann["qx"].values,
                frame_ann["qy"].values,
                frame_ann["qz"].values,
            )
            yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

            boxes_3d = np.column_stack([
                frame_ann["tx_m"].values,
                frame_ann["ty_m"].values,
                frame_ann["tz_m"].values,
                frame_ann["length_m"].values,
                frame_ann["width_m"].values,
                frame_ann["height_m"].values,
                yaw,
            ])

            log_frames.append({
                "timestamp_ns": ts,
                "track_uuids": frame_ann["track_uuid"].tolist(),
                "classes": [AV2_TO_NUSCENES_CLASS[c] for c in frame_ann["category"]],
                "boxes_3d": boxes_3d.astype(np.float32),
                "num_interior_pts": frame_ann["num_interior_pts"].values,
            })

        tracking_db[log_dir.name] = log_frames
        print(f"Indexed log {log_dir.name}: {len(log_frames)} frames")

    with open(output_pkl, "wb") as f:
        pickle.dump(tracking_db, f)
    print(f"Saved tracking ground truth ({len(tracking_db)} logs) to {output_pkl}")

if __name__ == "__main__":
    build_tracking_ground_truth(
        Path("data/argo2/sensor/val"),
        Path("data/argo2/av2_tracking_gt_val.pkl"),
        eval_range=50.0,
    )
