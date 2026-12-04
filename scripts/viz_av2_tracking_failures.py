import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.path.append(str(Path(__file__).resolve().parent))
from eval_av2_tracking import CenterPointTracker, ego_to_city_boxes, quat_wxyz_to_rotmat


def draw_bev_box(ax, box: np.ndarray, color: str, linestyle: str = "-", linewidth: float = 1.6, label: str = None):
    cx, cy, _, length, width, _, yaw = box[:7]
    dx, dy = length / 2.0, width / 2.0
    local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    corners = local @ rot.T + np.array([cx, cy])
    front_mid = np.array([cx + dx * c, cy + dx * s])
    poly = np.vstack([corners, corners[0]])
    ax.plot(poly[:, 0], poly[:, 1], color=color, linestyle=linestyle, linewidth=linewidth)
    ax.plot([cx, front_mid[0]], [cy, front_mid[1]], color=color, linestyle=linestyle, linewidth=linewidth)
    if label:
        ax.text(
            cx, cy + 0.9, label, color=color, fontsize=7.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65, edgecolor="none"),
        )


def load_lidar_xy(sensor_val_dir: Path, log_id: str, ts_ns: int) -> np.ndarray:
    p = sensor_val_dir / log_id / "sensors" / "lidar" / f"{ts_ns}.feather"
    return pd.read_feather(p, columns=["x", "y"]).values if p.exists() else np.zeros((0, 2), dtype=np.float32)


def plot_ids_sequence(log_id, frames_history, center_idx, target_uuid, old_id, new_id, sensor_val_dir, out_path):
    start = max(0, min(len(frames_history) - 4, center_idx - 2))
    window = frames_history[start:start + 4]
    fig, axes = plt.subplots(1, len(window), figsize=(4.8 * len(window), 5.0), dpi=220)
    if len(window) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#111317")

    switch_fr = frames_history[center_idx]
    focus_xy = switch_fr["gt_boxes_ego"][switch_fr["gt_uuids"].index(target_uuid), :2]

    for ax, fr in zip(axes, window):
        ax.set_facecolor("#181b20")
        pts = load_lidar_xy(sensor_val_dir, log_id, fr["ts_ns"])
        if len(pts) > 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=0.35, c="#6e7781", alpha=0.55, rasterized=True)

        for g_box, g_uuid, g_cls in zip(fr["gt_boxes_ego"], fr["gt_uuids"], fr["gt_classes"]):
            is_target = (g_uuid == target_uuid)
            draw_bev_box(
                ax, g_box, color="#00e5ff" if is_target else "#4caf50",
                linestyle="--", linewidth=2.0 if is_target else 1.0,
                label=f"GT ({g_cls[:3]})" if is_target else None,
            )

        for p_box, p_id in zip(fr["pred_boxes_ego"], fr["pred_track_ids"]):
            col = "#ffd54f" if p_id == old_id else ("#ff4081" if p_id == new_id else "#b0bec5")
            draw_bev_box(ax, p_box, color=col, linestyle="-", linewidth=1.6, label=f"ID #{p_id}")

        ax.set_xlim(focus_xy[0] - 18.0, focus_xy[0] + 18.0)
        ax.set_ylim(focus_xy[1] - 18.0, focus_xy[1] + 18.0)
        ax.set_aspect("equal")
        ax.tick_params(colors="#adbac7", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444c56")
        ax.set_title(f"Frame {fr['frame_idx']} (t={fr['frame_idx'] * 0.1:.1f}s)", color="white", fontsize=9.5)

    handles = [
        mpatches.Patch(color="#00e5ff", label="Target GT"),
        mpatches.Patch(color="#ffd54f", label=f"Old Track ID #{old_id}"),
        mpatches.Patch(color="#ff4081", label=f"New Track ID #{new_id}"),
        mpatches.Patch(color="#4caf50", label="Other GT"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, labelcolor="white", fontsize=8.5)
    fig.suptitle(f"Lost Target / ID Switch (ID #{old_id} -> #{new_id}) | Log {log_id[:8]}", color="white", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_missed_scene(log_id, fr, matched_g, matched_p, sensor_val_dir, out_path, eval_range=50.0):
    fig, ax = plt.subplots(figsize=(8.0, 8.0), dpi=220)
    fig.patch.set_facecolor("#111317")
    ax.set_facecolor("#181b20")

    pts = load_lidar_xy(sensor_val_dir, log_id, fr["ts_ns"])
    if len(pts) > 0:
        pts = pts[(np.abs(pts[:, 0]) <= eval_range) & (np.abs(pts[:, 1]) <= eval_range)]
        ax.scatter(pts[:, 0], pts[:, 1], s=0.3, c="#768390", alpha=0.5, rasterized=True)

    for r in [15.0, 30.0, 50.0]:
        ax.add_patch(plt.Circle((0, 0), r, color="#444c56", fill=False, linestyle=":", linewidth=0.9))
        ax.text(0, r + 0.8, f"{int(r)}m", color="#768390", fontsize=7.5, ha="center")
    ax.scatter([0], [0], s=45, c="#00e5ff", marker="^", zorder=5)

    fn_count = 0
    for idx, (g_box, g_cls, g_pts) in enumerate(zip(fr["gt_boxes_ego"], fr["gt_classes"], fr["gt_pts"])):
        if idx in matched_g:
            draw_bev_box(ax, g_box, color="#4caf50", linestyle="-", linewidth=1.3)
        else:
            fn_count += 1
            rng = np.hypot(g_box[0], g_box[1])
            draw_bev_box(ax, g_box, color="#ff5252", linestyle="--", linewidth=1.8, label=f"MISS {g_cls[:3]} ({rng:.0f}m, {int(g_pts)}pts)")

    fp_count = 0
    for idx, (p_box, p_cls, p_score) in enumerate(zip(fr["pred_boxes_ego"], fr["pred_classes"], fr["pred_scores"])):
        if idx not in matched_p:
            fp_count += 1
            draw_bev_box(ax, p_box, color="#ffb74d", linestyle=":", linewidth=1.4, label=f"FP {p_cls[:3]} ({p_score:.2f})")

    ax.set_xlim(-eval_range, eval_range)
    ax.set_ylim(-eval_range, eval_range)
    ax.set_aspect("equal")
    ax.tick_params(colors="#adbac7", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444c56")
    handles = [
        mpatches.Patch(color="#4caf50", label=f"Matched GT ({len(matched_g)})"),
        mpatches.Patch(color="#ff5252", label=f"Missed GT / FN ({fn_count})"),
        mpatches.Patch(color="#ffb74d", label=f"False Positive ({fp_count})"),
    ]
    ax.legend(handles=handles, loc="upper right", facecolor="#111317", edgecolor="#444c56", labelcolor="white", fontsize=8)
    ax.set_title(f"BEV Missed Detections | Log {log_id[:8]} | Frame {fr['frame_idx']}", color="white", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_pkl", type=Path, required=True)
    parser.add_argument("--infos_pkl", type=Path, default=Path("../data/argo2/argo2_infos_val.pkl"))
    parser.add_argument("--tracking_gt_pkl", type=Path, default=Path("../data/argo2/av2_tracking_gt_val.pkl"))
    parser.add_argument("--sensor_val_dir", type=Path, default=Path("../data/argo2/sensor/val"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--score_thresh", type=float, default=0.3)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    ids_cases, fn_cases = [], []
    for log_id, gt_frames in sorted(tracking_gt.items()):
        pose_file = args.sensor_val_dir / log_id / "city_SE3_egovehicle.feather"
        if not pose_file.exists() or log_id not in preds_by_log:
            continue

        poses_df = pd.read_feather(pose_file).set_index("timestamp_ns")
        tracker = CenterPointTracker(max_age=3)
        gt_last_track = {}
        history = []

        for f_idx, fr in enumerate(gt_frames):
            ts_ns = fr["timestamp_ns"]
            det = preds_by_log[log_id].get(ts_ns, None)
            if det is not None and len(det["boxes_lidar"]) > 0:
                boxes_ego = det["boxes_lidar"][:, :7]
                scores = det["score"]
                names = list(det["name"])
                keep = (np.hypot(boxes_ego[:, 0], boxes_ego[:, 1]) <= 50.0) & (scores >= args.score_thresh)
                boxes_ego, scores = boxes_ego[keep], scores[keep]
                names = [n for n, k in zip(names, keep) if k]

                pose_row = poses_df.loc[ts_ns]
                rot = quat_wxyz_to_rotmat(pose_row[["qw", "qx", "qy", "qz"]].values)
                trans = pose_row[["tx_m", "ty_m", "tz_m"]].values
                boxes_city = ego_to_city_boxes(boxes_ego, rot, trans)
                vels_city = (rot[:2, :2] @ det["boxes_lidar"][keep, 7:9].T).T if det["boxes_lidar"].shape[1] >= 9 else None

                tracked = tracker.step(boxes_city, scores, names, ts_ns, vels_city)
                pred_ids = [t[0] for t in tracked]
                pred_cls = [t[1] for t in tracked]
                pred_boxes = boxes_ego[[t[2] for t in tracked]]
                pred_scores = np.array([t[3] for t in tracked])
            else:
                tracker.step(np.zeros((0, 7)), np.zeros(0), [], ts_ns)
                pred_ids, pred_cls, pred_boxes, pred_scores = [], [], np.zeros((0, 7)), np.zeros(0)

            rec = {
                "frame_idx": f_idx, "ts_ns": ts_ns, "gt_boxes_ego": fr["boxes_3d"],
                "gt_classes": fr["classes"], "gt_uuids": fr["track_uuids"], "gt_pts": fr["num_interior_pts"],
                "pred_boxes_ego": pred_boxes, "pred_classes": pred_cls,
                "pred_scores": pred_scores, "pred_track_ids": pred_ids,
            }
            history.append(rec)

            matched_g, matched_p = set(), set()
            if len(fr["boxes_3d"]) > 0 and len(pred_boxes) > 0:
                dmat = cdist(fr["boxes_3d"][:, :2], pred_boxes[:, :2])
                dmat[dmat > 2.0] = 1e6
                for r, c in zip(*linear_sum_assignment(dmat)):
                    if dmat[r, c] <= 2.0 and fr["classes"][r] == pred_cls[c]:
                        matched_g.add(r)
                        matched_p.add(c)
                        uuid, tid = fr["track_uuids"][r], pred_ids[c]
                        if uuid in gt_last_track and gt_last_track[uuid] != tid:
                            ids_cases.append((log_id, history, f_idx, uuid, gt_last_track[uuid], tid))
                        gt_last_track[uuid] = tid

            num_fn = len(fr["boxes_3d"]) - len(matched_g)
            if num_fn >= 3:
                fn_cases.append((num_fn, log_id, rec, matched_g, matched_p))

    seen = set()
    for log_id, hist, f_idx, uuid, old_id, new_id in ids_cases:
        if log_id in seen:
            continue
        seen.add(log_id)
        plot_ids_sequence(log_id, hist, f_idx, uuid, old_id, new_id, args.sensor_val_dir, args.output_dir / f"ids_{len(seen)}_{log_id[:8]}.png")
        if len(seen) >= 4:
            break

    fn_cases.sort(key=lambda x: x[0], reverse=True)
    seen_fn = set()
    for num_fn, log_id, rec, mg, mp in fn_cases:
        if log_id in seen_fn:
            continue
        seen_fn.add(log_id)
        plot_missed_scene(log_id, rec, mg, mp, args.sensor_val_dir, args.output_dir / f"fn_{len(seen_fn)}_{log_id[:8]}.png")
        if len(seen_fn) >= 4:
            break
    print(f"Saved {len(seen)} ID-switch plots and {len(seen_fn)} missed-detection plots to {args.output_dir}")


if __name__ == "__main__":
    main()
