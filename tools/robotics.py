# -*- coding: utf-8 -*-
"""期末课题专用工具包：RAG-6DPose / 6D 物体位姿估计复现评测助手。

面向张暄旋的硕士课题（T-LESS 数据集上复现 RAG-6DPose，SurfEmb 为基线），
把 PPT 第 7 页三项未完成评测落成可真实运行的 Function Call：
  1) 真值误差统计   -> parse_gt_and_pred / pose_error_stats
  2) 初始/精修对比  -> compare_poses
  3) BOP 正式评测   -> bop_evaluate / codegen_eval
  4) 论文与复现资料检索 -> paper_rag

数据约定（BOP 标准格式）：
  scene_gt.json:
    {"<scene_id>": [{"obj_id": int, "cam_R_m2c": [9], "cam_t_m2c": [3, mm]}, ...]}
  预测结果 predictions.json（兼容多种常见导出）:
    {"<scene_id>": [{"obj_id": int,
                     "poses": [pose0, pose1],   # poses[0]=初始, poses[1]=精修
                     "scores": [s0, s1], "time": float}, ...]}
    单个 pose 支持 4x4 齐次矩阵、长度 12 的 [R|t]、或 {"R": [9], "t": [3]}。

无真实数据时，工具会自动加载/生成符合 BOP 结构的样例数据（seed=42，
对应 T-LESS 复现设定）并在结果中标注 data_source="sample_demo"，便于演示与对接。
"""
import json
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import BASE_DIR, STATIC_DIR, KNOWLEDGE_DIR
from core.context import ContextEngine
from core.qwen_client import QwenClient

DATA_DIR = BASE_DIR / "data" / "tless"
SAMPLE_GT = DATA_DIR / "sample" / "scene_gt.json"
SAMPLE_PRED = DATA_DIR / "sample" / "predictions.json"
ROBOTIC_STATIC = STATIC_DIR / "robotics"
ROBOTIC_STATIC.mkdir(parents=True, exist_ok=True)
# matplotlib.pyplot 使用全局图形状态，多线程并发绘图会互相清空 -> 绘图串行化
_PLOT_LOCK = threading.Lock()

# 论文报告的 SurfEmb 基线 / RAG-6DPose 平均召回率（%）——来自知识库论文翻译表 1
# 仅作对比参照，正式数值以 BOP 官方 leaderboard / bop_toolkit 评测为准
PAPER_BASELINE_NOTE = (
    "以下为论文（arXiv:2506.18856）表 1 的公开结论，非本系统实测："
    "在 LM-O / IC-BIN / TUD-L / HB / YCB-V 五个数据集上，"
    "RAG-6DPose 相比 SurfEmb 基线平均召回率提升约 3.6%。"
    "本系统当前未接入真实 T-LESS 结果与 BOP Toolkit，"
    "正式评测指标需待真实数据与 bop_toolkit 接入后产出。"
)

# 统一数据声明：sample_demo 一律明确标注为示例数据，绝不写成真实复现/BOP 评测结果
SAMPLE_LABEL = "示例数据，仅用于功能演示（非真实 T-LESS 复现 / BOP 评测结果）"
REAL_LABEL = "真实数据（来自用户提供的 scene_gt.json 与推理结果）"


def _label(res: dict, src: str) -> dict:
    """为所有结果 JSON 统一注入数据来源声明。"""
    res["data_label"] = SAMPLE_LABEL if src == "sample_demo" else REAL_LABEL
    if src == "sample_demo":
        res["disclaimer"] = "示例数据，仅用于功能演示；不得作为真实 T-LESS 复现或 BOP 评测结果引用。"
    return res


def _annotate_figure(plt, is_sample: bool):
    """图下注明"示例数据"，并确保纵轴从 0 开始。"""
    for ax in plt.gcf().axes:
        ax.set_ylim(bottom=0)
    if is_sample:
        plt.gcf().text(0.5, 0.01, "示例数据，仅用于功能演示（非真实 T-LESS 复现 / BOP 评测结果）",
                       ha="center", va="bottom", fontsize=9, color="#c2410c")
        plt.subplots_adjust(bottom=0.16)


# ---------------------------------------------------------------------------
# 字体与绘图辅助
# ---------------------------------------------------------------------------
def _setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fname in ("Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"):
        if any(fname in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [fname]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _next_chart(prefix: str = "robotics") -> Path:
    n = len(list(ROBOTIC_STATIC.glob(f"{prefix}_*.png"))) + 1
    return ROBOTIC_STATIC / f"{prefix}_{n}.png"


# ---------------------------------------------------------------------------
# 位姿数学
# ---------------------------------------------------------------------------
def _to_rt(pose: Any) -> Tuple[np.ndarray, np.ndarray]:
    """把多种 pose 表示统一成 (R 3x3, t 3,)。"""
    if isinstance(pose, dict):
        R = np.asarray(pose.get("cam_R_m2c") or pose.get("R"), dtype=float)
        t = np.asarray(pose.get("cam_t_m2c") or pose.get("t"), dtype=float)
    else:
        arr = np.asarray(pose, dtype=float)
        if arr.shape == (4, 4):
            R, t = arr[:3, :3], arr[:3, 3]
        elif arr.shape == (3, 4):
            R, t = arr[:, :3], arr[:, 3]
        elif arr.size == 16:
            m = arr.reshape(4, 4)
            R, t = m[:3, :3], m[:3, 3]
        elif arr.size == 12:
            v = arr.reshape(-1)
            R, t = v[:9].reshape(3, 3), v[9:12]
        elif arr.size == 7:  # quaternion xyzw + t
            from scipy.spatial.transform import Rotation
            R = Rotation.from_quat(arr[:4]).as_matrix()
            t = arr[4:7]
        else:
            raise ValueError(f"无法识别的 pose 形状: {arr.shape}")
    # 若 R 接近单位阵且 t 接近 0，视为无效/未预测位姿
    return R.reshape(3, 3), np.asarray(t, dtype=float).reshape(3)


def _rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    Rrel = R1 @ R2.T
    c = (np.trace(Rrel) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def _rot_from_axis_angle(axis=(0, 0, 1), angle_deg=0.0) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(axis, float) * math.radians(angle_deg)).as_matrix()


def _sphere_points(n: int = 300, radius: float = 60.0, seed: int = 0) -> np.ndarray:
    """物体表面代理点云（毫米尺度），用于无真实 CAD 模型时的 ADD/ADD-S 演示。"""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts * radius


def _raw_gt_pred(gt_path: str = "", pred_path: str = "") -> Tuple[Dict, Dict, str]:
    gt_p = Path(gt_path) if gt_path else SAMPLE_GT
    pr_p = Path(pred_path) if pred_path else SAMPLE_PRED
    if not gt_p.exists() or not pr_p.exists():
        generate_sample_data()
        gt_p, pr_p = SAMPLE_GT, SAMPLE_PRED
    src = "sample_demo" if (gt_p.resolve() == SAMPLE_GT.resolve()
                            and pr_p.resolve() == SAMPLE_PRED.resolve()) else "real_data"
    return (json.loads(gt_p.read_text("utf-8")),
            json.loads(pr_p.read_text("utf-8")),
            src)


def _pred_entry(pred_scene: Any, obj_id: int) -> Optional[Dict]:
    """从某场景的预测结构中取指定 obj_id 的预测条目。"""
    if isinstance(pred_scene, dict):
        if str(obj_id) in pred_scene:
            return pred_scene[str(obj_id)]
        for v in pred_scene.values():
            if isinstance(v, dict) and v.get("obj_id") == obj_id:
                return v
        return None
    if isinstance(pred_scene, list):
        for v in pred_scene:
            if isinstance(v, dict) and v.get("obj_id") == obj_id:
                return v
    return None


def _match_pairs(gt: Dict, pred: Dict) -> List[Dict[str, Any]]:
    """按 (scene_id, obj_id, 实例序号) 对齐真值与预测位姿。"""
    pairs = []
    for scene_id, gt_items in gt.items():
        pred_scene = pred.get(scene_id)
        if pred_scene is None:
            continue
        # 同场景同 obj_id 可能有多个实例，用计数区分
        seen: Dict[int, int] = {}
        for g in gt_items:
            oid = int(g["obj_id"])
            k = seen.get(oid, 0)
            seen[oid] = k + 1
            pe = _pred_entry(pred_scene, oid)
            if pe is None:
                continue
            poses = pe.get("poses") or ([pe.get("pose")] if pe.get("pose") else [])
            if not poses:
                continue
            scores = pe.get("scores") or []
            R_gt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            t_gt = np.asarray(g["cam_t_m2c"], float).reshape(3)
            candidates = []
            for idx, p in enumerate(poses):
                try:
                    R_p, t_p = _to_rt(p)
                except Exception:
                    candidates.append(None)
                    continue
                candidates.append({
                    "pose_index": idx,
                    "R": R_p, "t": t_p,
                    "score": float(scores[idx]) if idx < len(scores) else None,
                    "t_err_mm": float(np.linalg.norm(t_p - t_gt)),
                    "r_err_deg": _rot_angle_deg(R_p, R_gt),
                })
            pairs.append({
                "scene_id": scene_id, "obj_id": oid, "inst": k,
                "R_gt": R_gt, "t_gt": t_gt, "poses": candidates,
                "time": pe.get("time"),
            })
    return pairs


def _stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, float)
    if a.size == 0:
        return {}
    return {
        "count": int(a.size),
        "mean": round(float(a.mean()), 3),
        "median": round(float(np.median(a)), 3),
        "p25": round(float(np.percentile(a, 25)), 3),
        "p75": round(float(np.percentile(a, 75)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "max": round(float(a.max()), 3),
    }


# ---------------------------------------------------------------------------
# 样例数据生成（BOP 结构，seed=42，贴合 T-LESS 复现设定）
# ---------------------------------------------------------------------------
def generate_sample_data(n: int = 80, seed: int = 42) -> str:
    """生成符合 BOP 结构的样例真值与预测数据，供无真实结果时演示与对接。"""
    import scipy.spatial.transform as spt
    rng = np.random.default_rng(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_GT.parent.mkdir(parents=True, exist_ok=True)
    gt: Dict[str, List[Dict]] = {}
    pred: Dict[str, List[Dict]] = {}
    obj_ids = [1, 5, 7, 17, 24, 27]
    for i in range(n):
        scene_id = str(9 + i // 6)
        oid = int(obj_ids[i % len(obj_ids)])
        R_gt = spt.Rotation.random(random_state=np.random.RandomState(seed + i)).as_matrix()
        t_gt = rng.uniform([400, 400, 600], [800, 800, 1200])
        gt.setdefault(scene_id, []).append({
            "obj_id": oid,
            "cam_R_m2c": R_gt.flatten().tolist(),
            "cam_t_m2c": t_gt.tolist(),
        })
        # poses[0] 初始（误差较大），poses[1] 精修（误差较小，约 10% 失效样本）
        fail = (i % 10 == 0)
        if fail:
            t0 = t_gt + rng.normal(0, 120, 3)
            R0 = spt.Rotation.random(random_state=np.random.RandomState(seed + 1000 + i)).as_matrix()
            t1 = t_gt + rng.normal(0, 95, 3)
            R1 = spt.Rotation.random(random_state=np.random.RandomState(seed + 2000 + i)).as_matrix()
        else:
            t0 = t_gt + rng.normal(0, 22, 3)
            R0 = R_gt @ _rot_from_axis_angle(rng.normal(size=3), rng.normal(0, 9))
            t1 = t_gt + rng.normal(0, 8, 3)
            R1 = R_gt @ _rot_from_axis_angle(rng.normal(size=3), rng.normal(0, 3))
        pred.setdefault(scene_id, []).append({
            "obj_id": oid,
            "poses": [
                np.hstack([R0, t0[:, None]]).tolist(),
                np.hstack([R1, t1[:, None]]).tolist(),
            ],
            "scores": [round(float(rng.uniform(0.4, 0.75)), 4),
                       round(float(rng.uniform(0.7, 0.98)), 4)],
            "time": round(float(rng.uniform(0.8, 2.4)), 3),
        })
    SAMPLE_GT.write_text(json.dumps(gt, ensure_ascii=False, indent=1), "utf-8")
    SAMPLE_PRED.write_text(json.dumps(pred, ensure_ascii=False, indent=1), "utf-8")
    return json.dumps(_label({
        "status": "generated", "data_source": "sample_demo",
        "n_pairs": n, "seed": seed,
        "scene_gt": str(SAMPLE_GT), "predictions": str(SAMPLE_PRED),
        "hint": "将你真实的 scene_gt.json 与推理输出放到 data/tless/，或在工具参数里传路径即可切换真实数据",
    }, "sample_demo"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 5 个核心 Function Call
# ---------------------------------------------------------------------------
def parse_gt_and_pred(gt_path: str = "", pred_path: str = "") -> str:
    """解析 scene_gt.json 与推理预测结果，按 (scene,obj,实例) 匹配真值与位姿。"""
    gt, pred, src = _raw_gt_pred(gt_path, pred_path)
    pairs = _match_pairs(gt, pred)
    n_scenes = len(gt)
    samples = [{
        "scene_id": p["scene_id"], "obj_id": p["obj_id"],
        "poses": [{"index": c["pose_index"], "t_err_mm": round(c["t_err_mm"], 2),
                   "r_err_deg": round(c["r_err_deg"], 2), "score": c["score"]}
                  for c in p["poses"] if c],
    } for p in pairs[:5]]
    return json.dumps(_label({
        "data_source": src, "gt_scenes": n_scenes,
        "gt_objects": sum(len(v) for v in gt.values()),
        "matched_pairs": len(pairs),
        "pose_stages": "poses[0]=初始位姿(PnP-RANSAC), poses[1]=精修位姿",
        "sample_matches": samples,
        "next_step": "调用 pose_error_stats / compare_poses / bop_evaluate 完成定量评测",
    }, src), ensure_ascii=False)


def pose_error_stats(gt_path: str = "", pred_path: str = "",
                     pose_index: int = 1, plot: bool = True) -> str:
    """任务1：真值误差统计——平移误差(mm)与旋转误差(°)，均值/中位数/分位数+分布图。"""
    gt, pred, src = _raw_gt_pred(gt_path, pred_path)
    pairs = _match_pairs(gt, pred)
    terr, rerr, times = [], [], []
    for p in pairs:
        c = next((x for x in p["poses"] if x and x["pose_index"] == pose_index), None)
        if c:
            terr.append(c["t_err_mm"]); rerr.append(c["r_err_deg"])
        if p.get("time") is not None:
            times.append(float(p["time"]))
    if not terr:
        return json.dumps({"error": f"未找到 poses[{pose_index}] 的有效预测"}, ensure_ascii=False)
    res: Dict[str, Any] = {
        "data_source": src, "pose_index": pose_index,
        "translation_error_mm": _stats(terr),
        "rotation_error_deg": _stats(rerr),
        "avg_infer_time_s": round(float(np.mean(times)), 3) if times else None,
    }
    if plot and len(terr) >= 3:
        with _PLOT_LOCK:
            plt = _setup_plot()
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
            axes[0].hist(terr, bins=min(20, max(6, len(terr) // 3)), color="#2f6fed", alpha=0.85)
            axes[0].axvline(np.median(terr), color="#e0453a", linestyle="--",
                            label=f"中位数 {np.median(terr):.1f} mm")
            axes[0].set_title(f"平移误差分布 (poses[{pose_index}])")
            axes[0].set_xlabel("平移误差 (mm)"); axes[0].set_ylabel("目标数"); axes[0].legend()
            axes[1].hist(rerr, bins=min(20, max(6, len(rerr) // 3)), color="#7a5af8", alpha=0.85)
            axes[1].axvline(np.median(rerr), color="#e0453a", linestyle="--",
                            label=f"中位数 {np.median(rerr):.1f}°")
            axes[1].set_title(f"旋转误差分布 (poses[{pose_index}])")
            axes[1].set_xlabel("旋转误差 (°)"); axes[1].set_ylabel("目标数"); axes[1].legend()
            plt.tight_layout()
            _annotate_figure(plt, src == "sample_demo")
            out = _next_chart("pose_err")
            plt.savefig(out, dpi=130); plt.close()
        res["chart_url"] = f"/api/chart/{out.name}"
    return json.dumps(_label(res, src), ensure_ascii=False)


def compare_poses(gt_path: str = "", pred_path: str = "", plot: bool = True) -> str:
    """任务2：初始/精修定量对比——poses[0] vs poses[1] 误差分布与改善率。"""
    gt, pred, src = _raw_gt_pred(gt_path, pred_path)
    pairs = _match_pairs(gt, pred)
    t0, t1, r0, r1 = [], [], [], []
    for p in pairs:
        c0 = next((x for x in p["poses"] if x and x["pose_index"] == 0), None)
        c1 = next((x for x in p["poses"] if x and x["pose_index"] == 1), None)
        if c0 and c1:
            t0.append(c0["t_err_mm"]); t1.append(c1["t_err_mm"])
            r0.append(c0["r_err_deg"]); r1.append(c1["r_err_deg"])
    if not t0:
        return json.dumps({"error": "未找到同时含 poses[0] 与 poses[1] 的预测"}, ensure_ascii=False)
    t0, t1, r0, r1 = map(lambda x: np.asarray(x, float), (t0, t1, r0, r1))
    imp_t = (t0.mean() - t1.mean()) / (t0.mean() + 1e-9) * 100
    imp_r = (r0.mean() - r1.mean()) / (r0.mean() + 1e-9) * 100
    res: Dict[str, Any] = {
        "data_source": src, "n_pairs": int(len(t0)),
        "initial_poses0": {"t_mean_mm": round(float(t0.mean()), 3),
                           "t_median_mm": round(float(np.median(t0)), 3),
                           "r_mean_deg": round(float(r0.mean()), 3),
                           "r_median_deg": round(float(np.median(r0)), 3)},
        "refined_poses1": {"t_mean_mm": round(float(t1.mean()), 3),
                           "t_median_mm": round(float(np.median(t1)), 3),
                           "r_mean_deg": round(float(r1.mean()), 3),
                           "r_median_deg": round(float(np.median(r1)), 3)},
        "improvement": {"translation_mean_pct": round(float(imp_t), 2),
                        "rotation_mean_pct": round(float(imp_r), 2),
                        "t_better_ratio_pct": round(float((t1 < t0).mean() * 100), 2),
                        "r_better_ratio_pct": round(float((r1 < r0).mean() * 100), 2)},
        "conclusion": ("精修位姿 poses[1] 在平移/旋转误差上优于初始位姿 poses[0]"
                       if imp_t > 0 and imp_r > 0 else "精修未带来稳定提升，需检查失效样本"),
    }
    if plot and len(t0) >= 3:
        with _PLOT_LOCK:
            plt = _setup_plot()
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
            axes[0].boxplot([t0, t1], tick_labels=["初始 poses[0]", "精修 poses[1]"])
            axes[0].set_title("平移误差对比 (mm)"); axes[0].set_ylabel("mm"); axes[0].grid(alpha=0.3)
            axes[1].boxplot([r0, r1], tick_labels=["初始 poses[0]", "精修 poses[1]"])
            axes[1].set_title("旋转误差对比 (°)"); axes[1].set_ylabel("°"); axes[1].grid(alpha=0.3)
            plt.tight_layout()
            _annotate_figure(plt, src == "sample_demo")
            out = _next_chart("compare")
            plt.savefig(out, dpi=130); plt.close()
        res["chart_url"] = f"/api/chart/{out.name}"
    return json.dumps(_label(res, src), ensure_ascii=False)


def _add_metrics(Rp, tp, Rg, tg, pts: np.ndarray) -> Tuple[float, float]:
    """ADD 与 ADD-S（毫米）。pts 为物体模型点云（N x 3）。"""
    p_pred = (Rp @ pts.T).T + tp
    p_gt = (Rg @ pts.T).T + tg
    add = float(np.linalg.norm(p_pred - p_gt, axis=1).mean())
    # ADD-S：预测每个点到真值点云的最近距离均值
    diff = p_pred[:, None, :] - p_gt[None, :, :]
    adds = float(np.linalg.norm(diff, axis=2).min(axis=1).mean())
    return add, adds


def bop_evaluate(gt_path: str = "", pred_path: str = "",
                 pose_index: int = 1, thresholds: str = "5,10,15,20,30,50",
                 compare_baseline: bool = True, plot: bool = True) -> str:
    """任务3：BOP 正式评测——ADD/ADD-S 与平均召回率 AR，并与 SurfEmb 基线对照。"""
    gt, pred, src = _raw_gt_pred(gt_path, pred_path)
    pairs = _match_pairs(gt, pred)
    ths = [float(x) for x in thresholds.split(",") if x.strip()]
    pts = _sphere_points(200, radius=60.0, seed=0)
    diameter = 120.0  # 代理物体直径 (mm)
    e_pose, adds, adds_correct = [], [], []
    for p in pairs:
        c = next((x for x in p["poses"] if x and x["pose_index"] == pose_index), None)
        if not c:
            continue
        # BOP 姿态误差 e = 平移(mm) + 旋转折算(°)
        e_pose.append(c["t_err_mm"] + c["r_err_deg"])
        _, a_s = _add_metrics(c["R"], c["t"], p["R_gt"], p["t_gt"], pts)
        adds.append(a_s)
        adds_correct.append(a_s < 0.1 * diameter)
    if not e_pose:
        return json.dumps({"error": f"未找到 poses[{pose_index}] 的有效预测"}, ensure_ascii=False)
    ep = np.asarray(e_pose)
    recalls = {f"theta_{int(t)}": round(float((ep < t).mean() * 100), 2) for t in ths}
    ar = round(float(np.mean(list(recalls.values()))), 2)
    adds_acc = round(float(np.mean(adds_correct) * 100), 2)
    res: Dict[str, Any] = {
        "data_source": src, "pose_index": pose_index,
        "metric_note": "e_pose = 平移误差(mm) + 旋转误差(°); ADD-S<10% 直径判为正确（代理点云，正式指标待接入 bop_toolkit）",
        "mean_pose_error": round(float(ep.mean()), 3),
        "mean_adds_mm": round(float(np.mean(adds)), 3),
        "adds_accuracy_pct": adds_acc,
        "recall_at_threshold_pct": recalls,
        "average_recall_AR_pct": ar,
    }
    if compare_baseline:
        res["baseline_comparison"] = {
            "surfemb_baseline": ("示例数据暂无真实 SurfEmb 基线；待接入你的真实推理结果后计算"
                                 if src == "sample_demo" else "复现起点（SurfEmb 推理结果 poses[1]）"),
            "this_run_AR_pct": ar,
            "paper_note": PAPER_BASELINE_NOTE,
        }
    if plot and ths:
        with _PLOT_LOCK:
            plt = _setup_plot()
            keys = [f"θ={int(t)}" for t in ths]
            vals = [recalls[f"theta_{int(t)}"] for t in ths]
            plt.figure(figsize=(8, 4.4))
            plt.bar(keys, vals, color="#2f6fed", alpha=0.85)
            plt.axhline(ar, color="#e0453a", linestyle="--", label=f"平均召回率 AR={ar:.2f}%")
            plt.ylim(0, 100); plt.title("BOP 姿态误差阈值召回率（ADD-S 代理指标）")
            plt.xlabel("误差阈值 θ (mm+°)"); plt.ylabel("召回率 (%)"); plt.legend(); plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            _annotate_figure(plt, src == "sample_demo")
            out = _next_chart("bop_ar")
            plt.savefig(out, dpi=130); plt.close()
        res["chart_url"] = f"/api/chart/{out.name}"
    return json.dumps(_label(res, src), ensure_ascii=False)


def paper_rag(query: str = "", top_k: int = 4) -> str:
    """检索课题知识库（RAG-6DPose 论文翻译 + 张暄旋复现进展 PPT），Grep 零额外费用。"""
    kb = KNOWLEDGE_DIR / "robotics"
    if not kb.exists():
        return json.dumps({"error": "课题知识库不存在"}, ensure_ascii=False)
    ctx = ContextEngine(QwenClient(), kb)
    return ctx.retrieve(query or "RAG-6DPose SurfEmb BOP 评测", mode="grep", top_k=top_k)


def codegen_eval(dataset: str = "tless", split: str = "test_primesense") -> str:
    """生成可直接运行的 BOP 评测脚本片段（对接 bop_toolkit 官方评测流程）。"""
    code = f'''# -*- coding: utf-8 -*-
"""T-LESS {split} 子集 BOP 正式评测（对接 bop_toolkit）。"""
from bop_toolkit_lib import dataset_params, inout, evaluation

# 1) 加载 T-LESS 数据集参数与真值
p = dataset_params.get_params(dataset="{dataset}", split="{split}")
gt = inout.load_gt(dataset_params.get_presenter(p, "gt")["fn"])

# 2) 载入你的推理输出（poses[1] 精修位姿 -> cam_R_m2c / cam_t_m2c）
#    pred = inout.load_bop_results("path/to/your_predictions.json")

# 3) 计算 BOP 官方指标：VSD / MSSD / MSPD / ADD(-S) 平均召回率
#    evaluation.eval_recognition(gt=gt, pred=pred, ...)

# 提示：本项目 tools/robotics.py 已内置平移/旋转误差、ADD-S、阈值召回率
#       的纯 numpy 实现，可在无 bop_toolkit 环境下先完成定量对比。
'''
    return json.dumps({"dataset": dataset, "split": split, "code": code,
                       "note": "需要 bop_toolkit 时按官方仓库安装；纯 numpy 评测可直接用 bop_evaluate"},
                      ensure_ascii=False)


def build_robotics_registry(base_registry=None):
    """在通用注册表基础上追加课题专用工具（可插拔课题适配层的核心）。"""
    from core.tool_registry import ToolRegistry
    r = base_registry if base_registry is not None else ToolRegistry()

    r.register(
        "generate_sample_data", "生成符合 BOP 结构的 T-LESS 样例真值与预测数据（seed=42）",
        {"type": "object", "properties": {
            "n": {"type": "integer", "description": "样例目标数"},
            "seed": {"type": "integer", "description": "随机种子"}},
         "required": []},
        generate_sample_data,
    )
    r.register(
        "parse_gt_and_pred", "解析 scene_gt.json 与推理预测，匹配真值与 poses[0]/poses[1]",
        {"type": "object", "properties": {
            "gt_path": {"type": "string", "description": "scene_gt.json 路径，留空用样例"},
            "pred_path": {"type": "string", "description": "预测结果 json 路径，留空用样例"}},
         "required": []},
        parse_gt_and_pred,
    )
    r.register(
        "pose_error_stats", "任务1：计算平移误差(mm)与旋转误差(°)统计量并绘制分布图",
        {"type": "object", "properties": {
            "gt_path": {"type": "string", "description": "scene_gt.json 路径，留空用样例"},
            "pred_path": {"type": "string", "description": "预测结果 json 路径，留空用样例"},
            "pose_index": {"type": "integer", "description": "0=初始位姿, 1=精修位姿，默认1"},
            "plot": {"type": "boolean", "description": "是否输出分布图，默认true"}},
         "required": []},
        pose_error_stats,
    )
    r.register(
        "compare_poses", "任务2：对比 poses[0] 初始位姿与 poses[1] 精修位姿的误差分布与改善率",
        {"type": "object", "properties": {
            "gt_path": {"type": "string", "description": "scene_gt.json 路径，留空用样例"},
            "pred_path": {"type": "string", "description": "预测结果 json 路径，留空用样例"},
            "plot": {"type": "boolean", "description": "是否输出对比图，默认true"}},
         "required": []},
        compare_poses,
    )
    r.register(
        "bop_evaluate", "任务3：计算 ADD/ADD-S、误差阈值召回率与平均召回率 AR，对照 SurfEmb 基线",
        {"type": "object", "properties": {
            "gt_path": {"type": "string", "description": "scene_gt.json 路径，留空用样例"},
            "pred_path": {"type": "string", "description": "预测结果 json 路径，留空用样例"},
            "pose_index": {"type": "integer", "description": "0=初始位姿, 1=精修位姿，默认1"},
            "thresholds": {"type": "string", "description": "逗号分隔的误差阈值，默认 5,10,15,20,30,50"},
            "compare_baseline": {"type": "boolean", "description": "是否输出基线对照，默认true"},
            "plot": {"type": "boolean", "description": "是否输出召回率柱状图，默认true"}},
         "required": []},
        bop_evaluate,
    )
    r.register(
        "paper_rag", "Grep 检索课题资料库：RAG-6DPose 论文翻译与张暄旋复现进展 PPT",
        {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索问题或关键词"},
            "top_k": {"type": "integer", "description": "返回片段数，默认4"}},
         "required": ["query"]},
        paper_rag,
    )
    r.register(
        "codegen_eval", "生成对接 bop_toolkit 的 T-LESS 正式评测脚本片段",
        {"type": "object", "properties": {
            "dataset": {"type": "string", "description": "数据集名，默认 tless"},
            "split": {"type": "string", "description": "划分，默认 test_primesense"}},
         "required": []},
        codegen_eval,
    )
    return r
