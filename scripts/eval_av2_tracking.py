import argparse
import pickle
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class Tracklet:
    def __init__(self, track_id: int, cls_name: str, box_city: np.ndarray, score: float, ts_ns: int, vel_xy=None):
        self.track_id = track_id
        self.cls_name = cls_name
        self.box_city = box_city.copy()
        self.score = float(score)
        self.last_ts_ns = ts_ns
        self.age = 0
        self.vel_xy = np.zeros(2, dtype=np.float64) if vel_xy is None else np.asarray(vel_xy, dtype=np.float64)

    def predict_xy(self, curr_ts_ns: int) -> np.ndarray:
        dt = (curr_ts_ns - self.last_ts_ns) * 1e-9
        return self.box_city[:2] + self.vel_xy * dt

    def update(self, box_city: np.ndarray, score: float, curr_ts_ns: int, pred_vel_xy=None):
        dt = max((curr_ts_ns - self.last_ts_ns) * 1e-9, 1e-3)
        if pred_vel_xy is not None and np.linalg.norm(pred_vel_xy) > 0.05:
            self.vel_xy = np.asarray(pred_vel_xy, dtype=np.float64)
        else:
            inst_vel = (box_city[:2] - self.box_city[:2]) / dt
            self.vel_xy = 0.6 * self.vel_xy + 0.4 * inst_vel
        self.box_city = box_city.copy()
        self.score = float(score)
        self.last_ts_ns = curr_ts_ns
        self.age = 0


class CenterPointTracker:
    CLASS_DIST_THRESH = {
        "car": 2.0, "truck": 2.5, "bus": 2.5, "trailer": 2.5, "construction_vehicle": 2.5,
        "pedestrian": 1.0, "bicycle": 1.5, "motorcycle": 1.5, "barrier": 1.0, "traffic_cone": 1.0,
    }

    def __init__(self, max_age: int = 3):
        self.max_age = max_age
        self.next_id = 1
        self.tracks: list[Tracklet] = []

    def step(self, boxes_city: np.ndarray, scores: np.ndarray, classes: list[str], ts_ns: int, vels_city=None):
        for trk in self.tracks:
            trk.age += 1

        active_outputs = []
        unique_classes = set(classes) | {t.cls_name for t in self.tracks}

        for cls_name in unique_classes:
            det_idx = [i for i, c in enumerate(classes) if c == cls_name]
            trk_idx = [i for i, t in enumerate(self.tracks) if t.cls_name == cls_name]
            max_dist = self.CLASS_DIST_THRESH.get(cls_name, 2.0)

            matched_dets, matched_trks = set(), set()
            if det_idx and trk_idx:
                det_xy = boxes_city[det_idx, :2]
                pred_xy = np.array([self.tracks[i].predict_xy(ts_ns) for i in trk_idx])
                dist_mat = cdist(det_xy, pred_xy)

                for flat_idx in np.argsort(dist_mat, axis=None):
                    d_local, t_local = divmod(flat_idx, len(trk_idx))
                    if dist_mat[d_local, t_local] > max_dist:
                        break
                    if d_local in matched_dets or t_local in matched_trks:
                        continue
                    matched_dets.add(d_local)
                    matched_trks.add(t_local)

                    g_det, g_trk = det_idx[d_local], trk_idx[t_local]
                    vel = vels_city[g_det] if vels_city is not None else None
                    self.tracks[g_trk].update(boxes_city[g_det], scores[g_det], ts_ns, vel)
                    active_outputs.append((self.tracks[g_trk].track_id, cls_name, g_det, scores[g_det]))

            for d_local, g_det in enumerate(det_idx):
                if d_local not in matched_dets:
                    vel = vels_city[g_det] if vels_city is not None else None
                    self.tracks.append(Tracklet(self.next_id, cls_name, boxes_city[g_det], scores[g_det], ts_ns, vel))
                    active_outputs.append((self.next_id, cls_name, g_det, scores[g_det]))
                    self.next_id += 1

        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        return active_outputs


def ego_to_city_boxes(boxes_ego: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    if len(boxes_ego) == 0:
        return boxes_ego.copy()
    out = boxes_ego.copy().astype(np.float64)
    out[:, :3] = (rot @ out[:, :3].T).T + trans
    ego_yaw = np.arctan2(rot[1, 0], rot[0, 0])
    out[:, 6] = (out[:, 6] + ego_yaw + np.pi) % (2 * np.pi) - np.pi
    return out


def compute_tracking_metrics(all_frames_eval: list[dict], class_names: list[str], dist_thresh: float = 2.0):
    summary = {}
    diagnostics = {
        "range_bins": defaultdict(lambda: {"gt": 0, "tp": 0}),
        "point_bins": defaultdict(lambda: {"gt": 0, "tp": 0}),
        "occlusion_reid_failures": 0,
        "short_gap_ids": 0,
    }

    for cls_name in class_names:
        cls_scores = [
            s for fr in all_frames_eval
            for c, s in zip(fr["pred_classes"], fr["pred_scores"]) if c == cls_name
        ]
        total_gt = sum(sum(c == cls_name for c in fr["gt_classes"]) for fr in all_frames_eval)

        if total_gt == 0 or not cls_scores:
            summary[cls_name] = {"AMOTA": 0.0, "AMOTP (m)": 0.0, "MOTA@0.3": 0.0, "IDS": 0, "FN": total_gt, "FP": 0}
            continue

        thresholds = np.quantile(cls_scores, np.linspace(0.05, 0.90, 10))
        mota_list, motp_list = [], []
        best_stats = None

        for thresh in thresholds:
            gt_last_track = {}
            gt_last_seen_frame = {}
            tp_total = fp_total = fn_total = ids_total = 0
            dist_sum = 0.0

            for f_idx, fr in enumerate(all_frames_eval):
                g_idx = [i for i, c in enumerate(fr["gt_classes"]) if c == cls_name]
                p_idx = [
                    i for i, (c, s) in enumerate(zip(fr["pred_classes"], fr["pred_scores"]))
                    if c == cls_name and s >= thresh
                ]

                gt_boxes = fr["gt_boxes_ego"][g_idx]
                gt_uuids = [fr["gt_uuids"][i] for i in g_idx]
                gt_pts = fr["gt_pts"][g_idx]
                pred_boxes = fr["pred_boxes_ego"][p_idx]
                pred_ids = [fr["pred_track_ids"][i] for i in p_idx]

                matched_g, matched_p = set(), set()
                if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                    dmat = cdist(gt_boxes[:, :2], pred_boxes[:, :2])
                    dmat[dmat > dist_thresh] = 1e6
                    r_ind, c_ind = linear_sum_assignment(dmat)
                    for r, c in zip(r_ind, c_ind):
                        if dmat[r, c] <= dist_thresh:
                            matched_g.add(r)
                            matched_p.add(c)
                            tp_total += 1
                            dist_sum += dmat[r, c]

                            uuid, tid = gt_uuids[r], pred_ids[c]
                            if uuid in gt_last_track and gt_last_track[uuid] != tid:
                                ids_total += 1
                                if abs(thresh - 0.3) < 0.15:
                                    gap = f_idx - gt_last_seen_frame.get(uuid, f_idx)
                                    if gap > 3:
                                        diagnostics["occlusion_reid_failures"] += 1
                                    else:
                                        diagnostics["short_gap_ids"] += 1
                            gt_last_track[uuid] = tid
                            gt_last_seen_frame[uuid] = f_idx

                fn_total += len(gt_boxes) - len(matched_g)
                fp_total += len(pred_boxes) - len(matched_p)

                if abs(thresh - 0.3) < 0.15:
                    for r, box in enumerate(gt_boxes):
                        rng = np.hypot(box[0], box[1])
                        r_bin = "0-15m" if rng < 15 else ("15-30m" if rng < 30 else "30-50m")
                        pts = gt_pts[r]
                        p_bin = "1-5_pts" if pts <= 5 else ("6-20_pts" if pts <= 20 else ">20_pts")
                        diagnostics["range_bins"][r_bin]["gt"] += 1
                        diagnostics["point_bins"][p_bin]["gt"] += 1
                        if r in matched_g:
                            diagnostics["range_bins"][r_bin]["tp"] += 1
                            diagnostics["point_bins"][p_bin]["tp"] += 1

            mota_r = max(0.0, 1.0 - (fn_total + fp_total + ids_total) / max(total_gt, 1))
            motp_r = dist_sum / max(tp_total, 1)
            mota_list.append(mota_r)
            motp_list.append(motp_r)

            if best_stats is None or abs(thresh - 0.3) < best_stats["delta"]:
                best_stats = {
                    "delta": abs(thresh - 0.3),
                    "MOTA@0.3": mota_r * 100.0,
                    "IDS": ids_total,
                    "FN": fn_total,
                    "FP": fp_total,
                }

        summary[cls_name] = {
            "AMOTA": float(np.mean(mota_list) * 100.0),
            "AMOTP (m)": float(np.mean(motp_list)),
            **{k: v for k, v in best_stats.items() if k != "delta"},
        }

    return summary, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_pkl", type=Path, required=True)
    parser.add_argument("--infos_pkl", type=Path, default=Path("../data/argo2/argo2_infos_val.pkl"))
    parser.add_argument("--tracking_gt_pkl", type=Path, default=Path("../data/argo2/av2_tracking_gt_val.pkl"))
    parser.add_argument("--sensor_val_dir", type=Path, default=Path("../data/argo2/sensor/val"))
    parser.add_argument("--eval_range", type=float, default=50.0)
    args = parser.parse_args()

    with open(args.result_pkl, "rb") as f:
        det_results = pickle.load(f)
    with open(args.infos_pkl, "rb") as f:
        val_infos = pickle.load(f)
    with open(args.tracking_gt_pkl, "rb") as f:
        tracking_gt = pickle.load(f)

    def _parse_info_id(info):
        if "uuid" in info:
            u = str(info["uuid"])
            if "/" in u:
                lid, ts = u.split("/", 1)
                return lid, int(ts)
            if "_" in u:
                lid, ts = u.split("_", 1)
                return lid, int(ts)
        if "lidar_path" in info:
            p = Path(info["lidar_path"])
            return p.parents[2].name, int(p.stem)
        return info["log_id"], int(info["timestamp_ns"])

    preds_by_log = defaultdict(dict)
    for info, det in zip(val_infos, det_results):
        log_id, ts_ns = _parse_info_id(info)
        preds_by_log[log_id][ts_ns] = det

    all_frames_eval = []
    for log_id, gt_frames in sorted(tracking_gt.items()):
        pose_file = args.sensor_val_dir / log_id / "city_SE3_egovehicle.feather"
        if not pose_file.exists() or log_id not in preds_by_log:
            continue

        poses_df = pd.read_feather(pose_file).set_index("timestamp_ns")
        tracker = CenterPointTracker(max_age=3)

        for fr in gt_frames:
            ts_ns = fr["timestamp_ns"]
            det = preds_by_log[log_id].get(ts_ns, None)

            if det is not None and len(det["boxes_lidar"]) > 0:
                boxes_ego = det["boxes_lidar"][:, :7]
                scores = det["score"]
                names = list(det["name"])

                keep = np.hypot(boxes_ego[:, 0], boxes_ego[:, 1]) <= args.eval_range
                boxes_ego, scores = boxes_ego[keep], scores[keep]
                names = [n for n, k in zip(names, keep) if k]

                pose_row = poses_df.loc[ts_ns]
                rot = quat_wxyz_to_rotmat(pose_row[["qw", "qx", "qy", "qz"]].values)
                trans = pose_row[["tx_m", "ty_m", "tz_m"]].values
                boxes_city = ego_to_city_boxes(boxes_ego, rot, trans)

                vels_city = None
                if det["boxes_lidar"].shape[1] >= 9:
                    vels_ego = det["boxes_lidar"][keep, 7:9]
                    vels_city = (rot[:2, :2] @ vels_ego.T).T

                tracked = tracker.step(boxes_city, scores, names, ts_ns, vels_city)
                pred_track_ids = [t[0] for t in tracked]
                pred_classes = [t[1] for t in tracked]
                pred_boxes_ego = boxes_ego[[t[2] for t in tracked]]
                pred_scores = np.array([t[3] for t in tracked])
            else:
                tracker.step(np.zeros((0, 7)), np.zeros(0), [], ts_ns)
                pred_track_ids, pred_classes, pred_boxes_ego, pred_scores = [], [], np.zeros((0, 7)), np.zeros(0)

            all_frames_eval.append({
                "gt_boxes_ego": fr["boxes_3d"],
                "gt_classes": fr["classes"],
                "gt_uuids": fr["track_uuids"],
                "gt_pts": fr["num_interior_pts"],
                "pred_boxes_ego": pred_boxes_ego,
                "pred_classes": pred_classes,
                "pred_scores": pred_scores,
                "pred_track_ids": pred_track_ids,
            })

    eval_classes = ["car", "truck", "bus", "pedestrian", "bicycle", "motorcycle"]
    summary, diagnostics = compute_tracking_metrics(all_frames_eval, eval_classes)

    df_summary = pd.DataFrame(summary).T
    df_summary.loc["MEAN"] = df_summary.mean(numeric_only=True)

    print("\n=== Argoverse 2 Zero-Shot CenterPoint-PointPillar Tracking Results (<= 50m) ===")
    print(df_summary.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n=== Tracking Error & Lost-Target Diagnostics (Threshold ~0.3) ===")
    for bin_type in ["range_bins", "point_bins"]:
        print(f"\n[{bin_type}]")
        for k, v in sorted(diagnostics[bin_type].items()):
            rec = 100.0 * v["tp"] / max(v["gt"], 1)
            print(f"  {k:10s}: Recall = {rec:5.1f}%  (TP={v['tp']} / GT={v['gt']})")
    print(f"\nPost-Occlusion (>3 frames) Lost-Target Re-ID Switches: {diagnostics['occlusion_reid_failures']}")
    print(f"Short-Gap (<=3 frames) Association ID Switches:        {diagnostics['short_gap_ids']}")


if __name__ == "__main__":
    main()
