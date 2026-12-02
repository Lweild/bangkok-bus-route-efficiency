"""
Vehicle detection for the Bangkok CCTV images (person 1).
Cars, buses and trucks: YOLO26l. Motorcycles: RT-DETR-L (second model, same run).

Reads  data/processed/image_manifest.csv  and writes  data/processed/vehicle_features_edge_density.csv
following docs/data_schema.md (one row per manifest image, image_id as key).

Extra column (not in the original schema, add it to docs/data_schema.md):
  edge_density  share of Canny edge pixels in the frame (0-1). Does not depend on YOLO.
                Static scenery and on-screen text also count, so compare it only within
                the same camera. Empty when is_readable=False.

Colab (Runtime > Change runtime type > GPU), run from the repo folder:
  !pip install ultralytics
  !python yolo_vehicle_features_edge_density.py --benchmark --images-root /content/cctv_images
  !python yolo_vehicle_features_edge_density.py --images-root /content/cctv_images \
      --parts-dir /content/drive/MyDrive/yolo_parts --batch 32
  (keep --parts-dir on Google Drive so progress survives a disconnect; copy images to
  /content first, reading many small files directly from Drive is slow)

Run from the repo root:

  # 1) quick test + speed estimate (200 images, nothing saved to final file)
  python yolo_vehicle_features_edge_density.py --benchmark

  # 2) full run (resumable: if it crashes or you press Ctrl+C, run the same command again)
  python yolo_vehicle_features_edge_density.py

  # 3) optional: split the work across several computers (teammates), e.g. 3 machines
  python yolo_vehicle_features_edge_density.py --shard 0/3      # machine A
  python yolo_vehicle_features_edge_density.py --shard 1/3      # machine B
  python yolo_vehicle_features_edge_density.py --shard 2/3      # machine C
  # copy all data/processed/yolo_parts_edge_density/*.csv into one folder, then:
  python yolo_vehicle_features_edge_density.py --merge

  # 4) build the final file from the parts (also runs automatically after a full run)
  python yolo_vehicle_features_edge_density.py --merge

Install:  pip install ultralytics opencv-python pandas numpy
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# COCO class ids -> schema columns
CLASS_MAP = {2: "n_car", 3: "n_motorcycle", 5: "n_bus", 7: "n_truck"}
COUNT_COLS = ["n_car", "n_motorcycle", "n_bus", "n_truck"]
MOTO_ID = 3
OUT_COLS = ["image_id", "camera_id", "timestamp", *COUNT_COLS, "n_total",
            "occupancy_ratio", "mean_confidence", "is_readable", "model_version",
            "edge_density"]


def load_image(path: Path):
    """Read a JPEG that may contain Thai characters in its path and ~600 bytes of
    HTML after the end marker (FF D9). cv2.imread breaks on Thai paths on Windows,
    so read bytes with numpy, cut at the JPEG end marker and decode from memory."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        end = data.tobytes().rfind(b"\xff\xd9")
        if end > 0:
            data = data[: end + 2]
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def apply_clahe(img, clip):
    """Local contrast enhancement on the lightness channel only (colours are kept)."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def edge_density(img):
    """Share of edge pixels. Always computed on the ORIGINAL image, so --clahe does not change it.
    The light blur suppresses JPEG / night noise."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return float((cv2.Canny(gray, 50, 150) > 0).mean())


def prepare(path, dark, args):
    """Load one frame. Returns (image for YOLO, edge_density) or None if unreadable."""
    img = None if dark else load_image(path)
    if img is None:
        return None
    edges = edge_density(img)
    if args.clahe:
        img = apply_clahe(img, args.clahe_clip)
    return img, edges


def dedupe(boxes, scores, thr=0.6):
    """Drop a box if most of the smaller box lies inside a higher-scoring one."""
    keep = []
    for i in np.argsort(-scores):
        a = boxes[i]
        for j in keep:
            b = boxes[j]
            inter = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                     max(0, min(a[3], b[3]) - max(a[1], b[1])))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if inter / max(small, 1) > thr:
                break
        else:
            keep.append(i)
    return keep


def detect_motorcycles(model, img, args, device):
    """One image at a time, the same way as in the hand-count test."""
    res = model.predict(img, imgsz=args.moto_imgsz, conf=args.moto_conf, classes=[MOTO_ID],
                        verbose=False, device=device)[0]
    boxes, scores = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
    keep = np.array(dedupe(boxes, scores), dtype=int)
    return boxes[keep], scores[keep]


def occupancy_from_boxes(boxes_xyxy, h, w):
    """Area of the UNION of vehicle boxes / image area (overlapping boxes are not double counted)."""
    if len(boxes_xyxy) == 0:
        return 0.0
    mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes_xyxy:
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return float(mask.mean())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/processed/image_manifest.csv")
    p.add_argument("--images-root", default="cctv/cctv_images",
                   help="folder that image_path in the manifest is relative to")
    p.add_argument("--out", default="data/processed/vehicle_features_edge_density.csv")
    p.add_argument("--parts-dir", default="data/processed/yolo_parts_edge_density")
    p.add_argument("--model", default="yolo26l.pt",
                   help="YOLO26l detector for cars, buses and trucks")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--moto-model", default="rtdetr-l.pt",
                   help="RT-DETR-L detector for motorcycles")
    p.add_argument("--moto-conf", type=float, default=0.25)
    p.add_argument("--moto-imgsz", type=int, default=480)
    p.add_argument("--imgsz", type=int, default=480,
                   help="on these 704x576 frames, larger sizes missed close vehicles in testing")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto", help="auto / cpu / 0 (first GPU)")
    p.add_argument("--workers", type=int, default=4, help="threads for image loading")
    p.add_argument("--clahe", action="store_true", help="enhance contrast before YOLO")
    p.add_argument("--clahe-clip", type=float, default=2.0)
    p.add_argument("--min-brightness", type=float, default=30.0,
                   help="frames darker than this (manifest mean_brightness) are marked is_readable=False")
    p.add_argument("--shard", default="0/1", help="i/n : process only every n-th camera group, e.g. 0/3")
    p.add_argument("--benchmark", action="store_true", help="run 200 images only and print speed estimate")
    p.add_argument("--merge", action="store_true", help="only merge parts into the final file")
    return p.parse_args()


def model_tag(args):
    clahe = f"_clahe{args.clahe_clip}" if args.clahe else ""
    moto = f"+{Path(args.moto_model).stem}_moto_conf{args.moto_conf}_imgsz{args.moto_imgsz}"
    return f"{Path(args.model).stem}_conf{args.conf}_imgsz{args.imgsz}{clahe}_fullframe{moto}"


def merge(args, manifest):
    parts = sorted(Path(args.parts_dir).glob("features_shard*.csv"))
    if not parts:
        sys.exit("no part files found in " + args.parts_dir)
    feats = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("image_id", keep="last")
    if "edge_density" not in feats or feats["model_version"].nunique() != 1:
        sys.exit("part files come from different settings or the old script: "
                 f"{list(feats['model_version'].unique())}. Move old files out of {args.parts_dir}.")
    base = manifest[["image_id", "camera_id", "timestamp"]]
    out = base.merge(feats.drop(columns=["camera_id", "timestamp"]), on="image_id", how="left")
    # images never processed (invalid files) -> unreadable row, counts left empty (NOT 0)
    out["is_readable"] = out["is_readable"].fillna(False).astype(bool)
    out["model_version"] = out["model_version"].fillna(feats["model_version"].iloc[0])
    for c in COUNT_COLS + ["n_total"]:
        out[c] = out[c].astype("Int64")
    out = out[OUT_COLS]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"wrote {args.out}: {len(out):,} rows | readable: {int(out.is_readable.sum()):,}")
    assert out.image_id.is_unique and len(out) == len(manifest), "row count must equal manifest"


def main():
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    manifest["is_valid_file"] = manifest["is_valid_file"].astype(str).str.lower().eq("true")

    if args.merge:
        return merge(args, manifest)

    from ultralytics import RTDETR, YOLO  # imported late so --merge works without it

    si, sn = (int(x) for x in args.shard.split("/"))
    todo = manifest[manifest.is_valid_file & (manifest.camera_id % sn == si)].copy()
    todo = todo.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)

    parts_dir = Path(args.parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_file = parts_dir / f"features_shard{si}of{sn}.csv"

    tag = model_tag(args)
    done = set()
    if part_file.exists() and not args.benchmark:
        old = pd.read_csv(part_file)
        if list(old.columns) != OUT_COLS or not old["model_version"].eq(tag).all():
            sys.exit(f"{part_file} was made with different settings or the old script. "
                     "Move it away or use a new --parts-dir.")
        done = set(old["image_id"])
        print(f"resuming: {len(done):,} images already done")
    todo = todo[~todo.image_id.isin(done)]
    if args.benchmark:
        todo = todo.sample(min(200, len(todo)), random_state=0)
        part_file = parts_dir / "benchmark_tmp.csv"
        part_file.unlink(missing_ok=True)
    device = args.device
    if device == "auto":
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    print(f"to process: {len(todo):,} images | {tag} | device={device}")

    root = Path(args.images_root)
    # manifest paths written on Windows use backslashes, which Linux/Colab cannot open
    todo["image_path"] = todo["image_path"].str.replace("\\", "/", regex=False)
    # stop early on a wrong folder, otherwise every row would be saved as unreadable
    missing = [p for p in todo.image_path.head(50) if not (root / p).is_file()]
    if missing:
        sys.exit(f"{len(missing)} of the first {min(50, len(todo))} images not found, "
                 f"e.g. {root / missing[0]}. Check --images-root.")
    model = YOLO(args.model)
    moto_model = RTDETR(args.moto_model)
    yolo_classes = [c for c in CLASS_MAP if c != MOTO_ID]
    pool = ThreadPoolExecutor(args.workers)
    rows, t0, n_done = [], time.time(), 0
    first_write = not part_file.exists()

    def flush():
        nonlocal rows, first_write
        if rows:
            pd.DataFrame(rows, columns=OUT_COLS).to_csv(
                part_file, mode="a", header=first_write, index=False, encoding="utf-8-sig")
            first_write = False
            rows = []

    try:
        for start in range(0, len(todo), args.batch):
            chunk = todo.iloc[start:start + args.batch]
            imgs, metas = [], []
            paths = [root / p for p in chunk.image_path]
            darks = [pd.notna(v) and v < args.min_brightness for v in chunk.mean_brightness]
            loaded = pool.map(prepare, paths, darks, [args] * len(chunk))
            for r, item in zip(chunk.itertuples(), loaded):
                base = dict(image_id=r.image_id, camera_id=r.camera_id,
                            timestamp=r.timestamp, model_version=tag)
                if item is None:  # unreadable -> counts empty, not 0
                    rows.append({**base, **{c: np.nan for c in COUNT_COLS + ["n_total", "occupancy_ratio",
                                                                              "mean_confidence",
                                                                              "edge_density"]},
                                 "is_readable": False})
                else:
                    imgs.append(item[0])
                    metas.append({**base, "edge_density": round(item[1], 5)})

            if imgs:
                results = model.predict(imgs, imgsz=args.imgsz, conf=args.conf,
                                        classes=yolo_classes, verbose=False, device=device)
                for base, img, res in zip(metas, imgs, results):
                    cls = res.boxes.cls.cpu().numpy().astype(int)
                    conf = res.boxes.conf.cpu().numpy()
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    # add the motorcycles from the second model to the YOLO detections
                    m_xyxy, m_conf = detect_motorcycles(moto_model, img, args, device)
                    cls = np.concatenate([cls, np.full(len(m_conf), MOTO_ID)])
                    conf = np.concatenate([conf, m_conf])
                    xyxy = np.concatenate([xyxy, m_xyxy])
                    counts = {name: int((cls == cid).sum()) for cid, name in CLASS_MAP.items()}
                    h, w = img.shape[:2]
                    rows.append({**base, **counts, "n_total": sum(counts.values()),
                                 "occupancy_ratio": round(occupancy_from_boxes(xyxy, h, w), 5),
                                 "mean_confidence": round(float(conf.mean()), 4) if len(conf) else np.nan,
                                 "is_readable": True})

            n_done += len(chunk)
            if n_done % (args.batch * 10) < args.batch or n_done == len(todo):
                flush()
                el = time.time() - t0
                rate = n_done / el
                print(f"{n_done:,}/{len(todo):,} | {rate:.1f} img/s | ETA {(len(todo) - n_done) / rate / 60:.0f} min",
                      flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted - progress saved, run the same command to resume")
    finally:
        flush()

    if args.benchmark:
        df = pd.read_csv(part_file)
        print(df.describe().T[["mean", "min", "max"]])
        print("Look at n_total / occupancy_ratio: do they look sensible? Open a few images to compare.")
        part_file.unlink(missing_ok=True)
        return
    if n_done == len(todo) and sn == 1:
        merge(args, manifest)


if __name__ == "__main__":
    main()
