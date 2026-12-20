from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
import json
import dataset

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def select_device(device_name: str = "auto") -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("当前环境无法使用 CUDA，请检查显卡驱动和 PyTorch 安装。")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def find_images(input_dir):
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在：{input_dir.resolve()}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{input_dir.resolve()}")
    image_paths = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if not image_paths:
        raise RuntimeError(f"{input_dir.resolve()} 中没有可处理的图片。")
    return image_paths

def load_image(image_path):
    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"无法读取图片：{image_path}") from exc

def load_model(device: torch.device):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model.to(device)
    model.eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]
    return model, preprocess, categories

def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def run_inference(model, image_tensor, device: torch.device):


    image_tensor = image_tensor.to(device)
    with torch.inference_mode():
        synchronize_if_needed(device)
        start = time.perf_counter()
        prediction = model([image_tensor])[0]
        synchronize_if_needed(device)
        inference_time = time.perf_counter() - start

    prediction_cpu = {
        key: value.detach().cpu()
        for key, value in prediction.items()
        if isinstance(value, torch.Tensor)
    }
    return prediction_cpu, inference_time

def filter_predictions(prediction, score_threshold: float):
    boxes = prediction["boxes"]
    labels = prediction["labels"]
    scores = prediction["scores"]

    detections = []
    epsilon = 1e-6

    for box, label, score in zip(boxes, labels, scores):


        score_value = float(score.item())
        if score_value + epsilon < score_threshold:
            continue
        x1, y1, x2, y2 = (float(value) for value in box)
        detections.append({
            "label_id": int(label.item()),
            "score": score_value,
            "box": (x1, y1, x2, y2),
        })
    return detections

def get_font(size: int = 18):
    font_candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()

def draw_detections(image, detections, categories):
    result_image = image.copy()
    draw = ImageDraw.Draw(result_image)
    font = get_font(18)

    image_width, image_height = result_image.size
    line_width = max(2, round(min(image_width, image_height) / 250))

    for detection in detections:
        label_id = int(detection["label_id"])
        score = float(detection["score"])
        x1, y1, x2, y2 = detection["box"]

        x1 = max(0.0, min(float(x1), image_width - 1))
        y1 = max(0.0, min(float(y1), image_height - 1))
        x2 = max(0.0, min(float(x2), image_width - 1))
        y2 = max(0.0, min(float(y2), image_height - 1))

        class_name = (categories[label_id] if 0 <= label_id < len(categories)
                      else f"class_{label_id}")
        label_text = f"{class_name} {score:.2f}"

        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=line_width)

        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        label_x1 = x1
        label_y1 = max(0.0, y1 - text_height - 8)
        label_x2 = min(float(image_width), label_x1 + text_width + 8)
        label_y2 = min(float(image_height), label_y1 + text_height + 8)

        draw.rectangle([(label_x1, label_y1), (label_x2, label_y2)], fill="red")
        draw.text((label_x1 + 4, label_y1 + 4), label_text, fill="white", font=font)

    return result_image

def make_output_path(image_path, input_dir, output_dir):
    relative_path = Path(image_path).relative_to(Path(input_dir))
    output_subdir = Path(output_dir) / relative_path.parent
    output_subdir.mkdir(parents=True, exist_ok=True)
    return output_subdir / f"{Path(image_path).stem}_detected.jpg"

def save_csv(csv_path, rows):
    fieldnames = [
        "image", "label_id", "label", "score",
        "x1", "y1", "x2", "y2", "inference_time_seconds",
    ]
    with Path(csv_path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DETECTION_DIR = RESULT_DIR / "detection_results"

DEFAULT_THRESHOLD = 0.5

THRESHOLDS = [0.3, 0.5, 0.7]

def main():
    ap = argparse.ArgumentParser(description="预训练目标检测模型推理基准评测")
    ap.add_argument("--input-dir", type=Path, default=BASE_DIR / "data" / "images")
    ap.add_argument("--output-dir", type=Path, default=DETECTION_DIR)
    ap.add_argument("--score-threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="置信度阈值，默认 0.5")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    if not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("--score-threshold 必须位于 0 到 1 之间。")

    device = select_device(args.device)
    print("=" * 70)
    print("预训练目标检测模型推理基准评测（Faster R-CNN, COCO 91 类）")
    print("=" * 70)
    print(f"输入目录: {args.input_dir}")
    print(f"置信度阈值: {args.score_threshold:.2f}")
    print(f"运行设备: {device}")

    image_paths = dataset.find_images(args.input_dir)
    print(f"找到图片数量: {len(image_paths)}")

    print("正在加载 COCO 预训练 Faster R-CNN 模型……")
    print("（首次运行会自动下载预训练权重约 170MB 到 PyTorch 用户缓存，请耐心等待）")
    model, preprocess, categories = load_model(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"模型加载完成，参数量: {params:,}，COCO 类别数: {len(categories)}")
    print("-" * 70)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    inference_times = []
    per_image = []

    threshold_counts = {t: 0 for t in THRESHOLDS}
    threshold_counts[args.score_threshold] = 0

    for index, image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{len(image_paths)}] 正在处理: {image_path.name}")
        image = load_image(image_path)
        image_tensor = preprocess(image)

        prediction, inference_time = run_inference(model, image_tensor, device)
        inference_times.append(inference_time)


        for t in THRESHOLDS:
            threshold_counts[t] += len(filter_predictions(prediction, t))

        detections = filter_predictions(prediction, args.score_threshold)
        result_image = draw_detections(image, detections, categories)
        output_image_path = make_output_path(image_path, args.input_dir, args.output_dir)
        result_image.save(output_image_path, quality=95)

        for det in detections:
            label_id = int(det["label_id"])
            x1, y1, x2, y2 = det["box"]
            label_name = (categories[label_id] if 0 <= label_id < len(categories)
                          else f"class_{label_id}")
            csv_rows.append({
                "image": image_path.name,
                "label_id": label_id,
                "label": label_name,
                "score": f"{float(det['score']):.6f}",
                "x1": f"{float(x1):.2f}", "y1": f"{float(y1):.2f}",
                "x2": f"{float(x2):.2f}", "y2": f"{float(y2):.2f}",
                "inference_time_seconds": f"{inference_time:.6f}",
            })

        per_image.append({
            "image": image_path.name,
            "detections": len(detections),
            "avg_score": (sum(float(d["score"]) for d in detections) / len(detections)
                          if detections else 0.0),
            "inference_ms": inference_time * 1000.0,
        })
        print(f"    检测目标数: {len(detections)}，推理时间: {inference_time*1000:.2f} ms")


    total_detections = len(csv_rows)
    avg_score = (sum(float(r["score"]) for r in csv_rows) / total_detections
                 if total_detections else 0.0)
    avg_ms = sum(inference_times) / len(inference_times) * 1000.0 if inference_times else 0.0

    result = {
        "benchmark": "预训练目标检测模型推理",
        "model": "FasterRCNN_ResNet50_FPN_V2 (COCO pretrained)",
        "parameters": params,
        "n_images": len(image_paths),
        "score_threshold": args.score_threshold,
        "total_detections": total_detections,
        "avg_confidence": avg_score,
        "avg_inference_ms_per_image": avg_ms,
        "per_image": per_image,
        "threshold_analysis": {
            str(t): threshold_counts[t] for t in sorted(set(THRESHOLDS) | {args.score_threshold})
        },
    }

    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    save_csv(RESULT_DIR / "detections.csv", csv_rows)

    with open(RESULT_DIR / "detection_summary.csv", "w", encoding="utf-8-sig",
              newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["image", "detections", "avg_score", "inference_ms"])
        for p in per_image:
            writer.writerow([p["image"], p["detections"], f"{p['avg_score']:.4f}",
                             f"{p['inference_ms']:.4f}"])
        writer.writerow(["TOTAL", total_detections, f"{avg_score:.4f}", f"{avg_ms:.4f}"])


    print("-" * 70)
    print("基准评测报告（Benchmark Results）")
    print("=" * 70)
    print(f"模型          : {result['model']}")
    print(f"参数量        : {params:,}")
    print(f"图像数量      : {len(image_paths)}")
    print(f"检测目标总数  : {total_detections}（置信度阈值 {args.score_threshold:.2f}）")
    print(f"平均置信度    : {avg_score:.4f}")
    print(f"平均推理时延  : {avg_ms:.2f} ms/张")
    print("每张图检测目标数:")
    for p in per_image:
        print(f"  {p['image']:<22} 检测 {p['detections']:>2} 个  "
              f"平均置信度 {p['avg_score']:.4f}  时延 {p['inference_ms']:.1f} ms")
    print("置信度阈值影响分析（检测目标数）:")
    for t, c in result["threshold_analysis"].items():
        print(f"  阈值 {float(t):.2f}: {c} 个检测目标")
    print("-" * 70)
    print(f"结果已保存: {RESULT_DIR / 'benchmark_results.json'}")
    print(f"          {RESULT_DIR / 'detections.csv'}")
    print(f"          {RESULT_DIR / 'detection_summary.csv'}")
    print(f"可视化图  : {args.output_dir}（{len(image_paths)} 张 *_detected.jpg）")

if __name__ == "__main__":
    main()
