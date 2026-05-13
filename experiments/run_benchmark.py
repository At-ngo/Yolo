import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _now_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_stem(p: str) -> str:
    s = Path(p).stem
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in s)[:80] or "weights"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _write_csv(path: Path, rows, fieldnames) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _mean_std(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    if n == 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, v**0.5


def _barplot(values, errors, labels, title, ylabel, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 4.5))
    x = list(range(len(labels)))
    plt.bar(x, values, yerr=errors, capsize=6)
    plt.xticks(x, labels, rotation=0)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser("run_benchmark.py")
    parser.add_argument("--weights", type=str, required=True, help="model weights path (.pt)")
    parser.add_argument("--data", type=str, required=True, help="dataset yaml path")
    parser.add_argument("--task", type=str, default="val", choices=["train", "val", "test"], help="split to evaluate")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="", help="cuda device id(s) or 'cpu'")
    parser.add_argument("--conf-thres", type=float, default=0.001)
    parser.add_argument("--iou-thres", type=float, default=0.6)
    parser.add_argument("--runs", type=int, default=5, help="number of repeated evaluations")
    parser.add_argument("--warmup", type=int, default=1, help="number of warmup evaluations (not recorded)")
    parser.add_argument("--half", action="store_true", help="use half precision when possible")
    parser.add_argument("--outdir", type=str, default="experiments/runs", help="base output directory")
    parser.add_argument("--name", type=str, default="", help="optional run name suffix")
    opt = parser.parse_args()

    # Force test.py args to match what we want
    import test as yolo_test  # repo root test.py

    # test.py reads global 'opt' in module scope. We set it here to control device/task/project/name etc.
    test_opt = argparse.Namespace()
    test_opt.device = opt.device
    test_opt.task = opt.task
    test_opt.project = ""  # set after run_dir is known
    test_opt.name = "eval"
    test_opt.exist_ok = True
    test_opt.save_json = False
    test_opt.data = opt.data
    yolo_test.opt = test_opt

    run_id = _now_run_id()
    weights_stem = _safe_stem(opt.weights)
    suffix = f"_{opt.name}" if opt.name else ""
    run_dir = Path(opt.outdir) / f"{run_id}_{opt.task}_{weights_stem}{suffix}"
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    test_opt.project = str((run_dir / "_yolo_eval").as_posix())
    test_opt.single_cls = False

    config = {
        "timestamp": run_id,
        "weights": opt.weights,
        "data": opt.data,
        "task": opt.task,
        "img_size": opt.img_size,
        "batch_size": opt.batch_size,
        "device": opt.device,
        "conf_thres": opt.conf_thres,
        "iou_thres": opt.iou_thres,
        "runs": opt.runs,
        "warmup": opt.warmup,
        "half": bool(opt.half),
    }
    _write_json(run_dir / "config.json", config)

    def _eval_once():
        # returns: mp, mr, map50, map, t_infer, t_nms, t_total (ms/img)
        r, _, t = yolo_test.test(
            data=opt.data,
            weights=opt.weights,
            batch_size=opt.batch_size,
            imgsz=opt.img_size,
            conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres,
            save_json=False,
            single_cls=False,
            augment=False,
            verbose=False,
            model=None,
            dataloader=None,
            save_dir=run_dir / "_noop",  # unused when not training; but test.py expects a Path
            save_txt=False,
            save_hybrid=False,
            save_conf=False,
            plots=False,
            wandb_logger=None,
            compute_loss=None,
            half_precision=bool(opt.half),
            trace=False,
            is_coco=False,
            v5_metric=False,
        )
        mp, mr, map50, map = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        t_infer, t_nms, t_total = float(t[0]), float(t[1]), float(t[2])
        return mp, mr, map50, map, t_infer, t_nms, t_total

    # Warmup (not recorded)
    for _ in range(max(0, opt.warmup)):
        _eval_once()

    rows = []
    for i in range(opt.runs):
        started = time.perf_counter()
        mp, mr, map50, map_, t_infer, t_nms, t_total = _eval_once()
        wall_s = time.perf_counter() - started
        rows.append(
            {
                "run": i + 1,
                "mp": mp,
                "mr": mr,
                "map50": map50,
                "map": map_,
                "t_infer_ms_img": t_infer,
                "t_nms_ms_img": t_nms,
                "t_total_ms_img": t_total,
                "wall_time_s": wall_s,
            }
        )

    _write_csv(
        run_dir / "results_per_run.csv",
        rows,
        fieldnames=list(rows[0].keys()) if rows else [],
    )

    summary = {"config": config, "n": len(rows), "mean": {}, "std": {}}
    for k in ["mp", "mr", "map50", "map", "t_infer_ms_img", "t_nms_ms_img", "t_total_ms_img", "wall_time_s"]:
        m, s = _mean_std([r[k] for r in rows])
        summary["mean"][k] = m
        summary["std"][k] = s
    _write_json(run_dir / "summary.json", summary)

    # Plots
    _barplot(
        values=[summary["mean"]["map50"] * 100.0, summary["mean"]["map"] * 100.0],
        errors=[summary["std"]["map50"] * 100.0, summary["std"]["map"] * 100.0],
        labels=["mAP@0.5", "mAP@0.5:0.95"],
        title="Average accuracy (mean ± std)",
        ylabel="Accuracy (%)",
        out_png=run_dir / "plots" / "accuracy_mean.png",
    )
    _barplot(
        values=[
            summary["mean"]["t_infer_ms_img"],
            summary["mean"]["t_nms_ms_img"],
            summary["mean"]["t_total_ms_img"],
        ],
        errors=[
            summary["std"]["t_infer_ms_img"],
            summary["std"]["t_nms_ms_img"],
            summary["std"]["t_total_ms_img"],
        ],
        labels=["Inference", "NMS", "Total"],
        title="Average time per image (mean ± std)",
        ylabel="Time (ms / image)",
        out_png=run_dir / "plots" / "time_mean.png",
    )

    # Markdown Table for Reports
    md_table = [
        "| Metric | Mean | Std |",
        "| :--- | :--- | :--- |",
        f"| mAP@0.5 | {summary['mean']['map50']:.6f} | {summary['std']['map50']:.6f} |",
        f"| mAP@0.5:0.95 | {summary['mean']['map']:.6f} | {summary['std']['map']:.6f} |",
        f"| Precision | {summary['mean']['mp']:.6f} | {summary['std']['mp']:.6f} |",
        f"| Recall | {summary['mean']['mr']:.6f} | {summary['std']['mr']:.6f} |",
        f"| Inference (ms) | {summary['mean']['t_infer_ms_img']:.3f} | {summary['std']['t_infer_ms_img']:.3f} |",
        f"| NMS (ms) | {summary['mean']['t_nms_ms_img']:.3f} | {summary['std']['t_nms_ms_img']:.3f} |",
        f"| Total Time (ms)| {summary['mean']['t_total_ms_img']:.3f} | {summary['std']['t_total_ms_img']:.3f} |",
    ]
    md_table_str = "\n".join(md_table)

    # Human-readable summary
    lines = [
        "Benchmark summary",
        f"- runs: {summary['n']} (warmup: {config['warmup']})",
        f"- weights: {config['weights']}",
        f"- data: {config['data']} (task: {config['task']})",
        "",
        "Markdown Table for Report:",
        "",
        md_table_str,
        "",
        "Accuracy (mean ± std):",
        f"- mAP@0.5: {summary['mean']['map50']:.6f} ± {summary['std']['map50']:.6f}",
        f"- mAP@0.5:0.95: {summary['mean']['map']:.6f} ± {summary['std']['map']:.6f}",
        "",
        "Time (mean ± std):",
        f"- inference (ms/img): {summary['mean']['t_infer_ms_img']:.3f} ± {summary['std']['t_infer_ms_img']:.3f}",
        f"- nms (ms/img): {summary['mean']['t_nms_ms_img']:.3f} ± {summary['std']['t_nms_ms_img']:.3f}",
        f"- total (ms/img): {summary['mean']['t_total_ms_img']:.3f} ± {summary['std']['t_total_ms_img']:.3f}",
        "",
        f"Saved to: {run_dir.as_posix()}",
    ]
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Analysis template (pros/cons)
    acc_std = summary["std"]["map"]
    time_std = summary["std"]["t_total_ms_img"]
    analysis_lines = [
        "## Phân tích kết quả (tự động + gợi ý)",
        "",
        f"- **Độ chính xác trung bình (mAP@0.5)**: {summary['mean']['map50']:.6f} ± {summary['std']['map50']:.6f}",
        f"- **Độ chính xác trung bình (mAP@0.5:0.95)**: {summary['mean']['map']:.6f} ± {summary['std']['map']:.6f}",
        f"- **Thời gian trung bình (total)**: {summary['mean']['t_total_ms_img']:.3f} ± {summary['std']['t_total_ms_img']:.3f} ms/img",
        "",
        "### Kết quả bảng biểu",
        "",
        md_table_str,
        "",
        "### Ưu điểm (suggested)",
        "- Nếu mAP cao: mô hình bắt đối tượng tốt trên tập đánh giá.",
        "- Nếu thời gian ms/img thấp: suy luận nhanh, phù hợp realtime.",
        "- Nếu std nhỏ: kết quả ổn định giữa các lần chạy.",
        "",
        "### Khuyết điểm (suggested)",
        "- Nếu mAP thấp: có thể do dữ liệu khó, thiếu cân bằng lớp, hoặc threshold chưa phù hợp.",
        "- Nếu thời gian cao: có thể do model lớn, batch nhỏ, hoặc chạy trên CPU.",
        f"- Nếu độ dao động (std) cao: môi trường chạy/IO không ổn định (map std={acc_std:.6f}, time std={time_std:.3f}).",
        "",
        "### File đã lưu",
        "- `results_per_run.csv`: kết quả từng lần chạy",
        "- `summary.json` / `summary.txt`: tổng hợp mean/std",
        "- `plots/accuracy_mean.png`, `plots/time_mean.png`: biểu đồ",
        "",
    ]
    (run_dir / "analysis.md").write_text("\n".join(analysis_lines), encoding="utf-8")

    # Best-effort cleanup of test.py side runs
    try:
        tmp = Path(test_opt.project)
        if tmp.exists():
            # Keep folder but remove per-run clutter if any
            pass
    except Exception:
        pass

    print("\n".join(lines))


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()

