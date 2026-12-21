"""Evaluation script for Ahmed Hatem's semantic segmentation checkpoint (best_model.pt)."""
import argparse, importlib, json, sys, time
from pathlib import Path
import numpy as np
from seg_metrics import CLASS_NAMES, DEFAULT_IMAGE_SIZE, NUM_CLASSES, SegmentationMetricAccumulator, check_batch_alignment, compute_image_pet_iou, format_metrics_summary
from seg_viz import make_table_2_2_row, plot_predictions_grid, plot_training_curves, save_table_2_2_markdown, write_results_csv

# Actual checkpoint keys saved by seg_model.py:save_checkpoint()
REQUIRED_CKPT_KEYS = ("model_state_dict", "epoch", "val_loss", "config")

# Validate checkpoint dict (supports real seg_model.py format and legacy model/args format)
def validate_checkpoint_dict(ckpt):
    if not isinstance(ckpt, dict): raise ValueError(f"Expected checkpoint dict, got {type(ckpt)}")
    if "model_state_dict" in ckpt:
        missing = [k for k in REQUIRED_CKPT_KEYS if k not in ckpt]
        if missing: raise KeyError(f"Checkpoint missing required keys {missing}. Found: {sorted(ckpt.keys())}")
        cfg = ckpt["config"]
        cfg = cfg if isinstance(cfg, dict) else (vars(cfg) if hasattr(cfg, "__dict__") else {"raw": str(cfg)})
        return {"state_dict": ckpt["model_state_dict"], "epoch": int(ckpt["epoch"]), "val_loss": float(ckpt["val_loss"]),
                "config": cfg, "extra": {k: v for k, v in ckpt.items() if k not in REQUIRED_CKPT_KEYS}}
    if "model" in ckpt and "epoch" in ckpt and "args" in ckpt:
        a = ckpt["args"]; a = a if isinstance(a, dict) else vars(a)
        return {"state_dict": ckpt["model"], "epoch": int(ckpt["epoch"]), "val_loss": ckpt.get("val_loss"),
                "config": a, "extra": {k: v for k, v in ckpt.items() if k not in ("model", "epoch", "args")}}
    raise KeyError(f"Checkpoint missing required keys {REQUIRED_CKPT_KEYS}. Found: {sorted(ckpt.keys())}")

# Load checkpoint onto target device
def load_checkpoint(ckpt_path, device):
    import torch
    if not ckpt_path.exists(): raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return validate_checkpoint_dict(torch.load(ckpt_path, map_location=device, weights_only=False))

# Import seg_model / seg_data from --seg_root (handles flat layout or src/ layout)
def _import_from_root(seg_root, module_name):
    for d in (seg_root / "src", seg_root):
        if (d / f"{module_name}.py").exists():
            if str(d) not in sys.path: sys.path.insert(0, str(d))
            return importlib.import_module(module_name)
    raise FileNotFoundError(f"Could not find {module_name}.py in {seg_root} or {seg_root / 'src'}")

# Patch seg_data globals if seg_data.py sits directly inside CSE480_seg/ instead of src/
def _load_dataloader(seg_data_mod, seg_root, split, batch_size, num_workers):
    from torch.utils.data import DataLoader
    if not (seg_root / "data/images").exists():
        raise FileNotFoundError(f"Dataset not found at {seg_root / 'data/images'}")
    seg_data_mod.REPO = seg_root
    seg_data_mod.IMG_DIR = seg_root / "data/images"
    seg_data_mod.MASK_DIR = seg_root / "data/annotations/trimaps"
    ds = seg_data_mod.PetSegDataset(split=split, augment=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True), ds.names

# Leakage-free eval loop with batch-0 contract check and CUDA-synced inference timing
def evaluate_model(model, dataloader, device, image_names=None, max_vis_samples=8, verify_first_batch=True, save_preds=False):
    import torch
    model.eval()
    acc = SegmentationMetricAccumulator(NUM_CLASSES, CLASS_NAMES)
    vi, vt, vp, vids, ap, at, api, aids = [], [], [], [], [], [], [], []
    n_img, infer_s, checked = 0, 0.0, False
    with torch.no_grad():
        for bi, (imgs, tgts) in enumerate(dataloader):
            if verify_first_batch and not checked:
                rep = check_batch_alignment(imgs, tgts, DEFAULT_IMAGE_SIZE)
                print(f"[Contract Check] Aligned: images={rep['image_shape']}, targets={rep['target_shape']}, unique={rep['unique_target_values']}")
                checked = True
            imgs_d = imgs.to(device, non_blocking=True)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = model(imgs_d).argmax(dim=1)
            if device.type == "cuda": torch.cuda.synchronize()
            infer_s += time.perf_counter() - t0
            p_np, t_np = preds.detach().cpu().numpy().astype(np.uint8), tgts.detach().cpu().numpy().astype(np.uint8)
            acc.update(p_np, t_np); bs = p_np.shape[0]; start = n_img; n_img += bs
            names = image_names[start:start + bs] if image_names else [f"sample_{bi}_{i}" for i in range(bs)]
            if len(vi) < max_vis_samples:
                im_np = imgs.detach().cpu().numpy()
                for i in range(min(bs, max_vis_samples - len(vi))):
                    vi.append(im_np[i]); vt.append(t_np[i]); vp.append(p_np[i]); vids.append(names[i])
            if save_preds:
                ap.append(p_np); at.append(t_np); aids.extend(names)
                api.extend(compute_image_pet_iou(p_np[i], t_np[i]) for i in range(bs))
    out = {"metrics": acc.compute(), "num_images": n_img, "inference_time_sec": infer_s, "vis_images": vi, "vis_targets": vt, "vis_preds": vp, "vis_ids": vids}
    if save_preds and ap:
        out.update({"preds_array": np.concatenate(ap), "targets_array": np.concatenate(at), "per_image_pet_iou": np.asarray(api, np.float32), "image_ids": np.asarray(aids)})
    return out

# Load optional history.json/history.csv to get train_time_s and plot loss curves
def _load_history_meta(run_dir):
    hj = run_dir / "history.json"
    if hj.exists(): return json.loads(hj.read_text(encoding="utf-8")), hj
    hc = run_dir / "history.csv"
    return (None, hc) if hc.exists() else (None, None)

# CLI entry point
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a semantic segmentation checkpoint.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--seg_root", type=Path, default=Path(r"D:\Downloads\vision milestone 2\AHMED HATEM\CSE480_seg"))
    p.add_argument("--results_root", type=Path, default=Path("results/segmentation"))
    p.add_argument("--checkpoint", type=Path, default=None); p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch_size", type=int, default=8); p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_vis_samples", type=int, default=8); p.add_argument("--show_overlay", action="store_true")
    p.add_argument("--save_preds", action="store_true"); p.add_argument("--table_csv", type=Path, default=None)
    p.add_argument("--is_best_val", action="store_true"); p.add_argument("--allow_repeat_test", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()

def main():
    import torch
    args = parse_args()
    run_dir = args.results_root / args.run_name; run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint or (run_dir / "best_model.pt")
    # Single-TEST discipline guard
    if args.split == "test" and (run_dir / "test_metrics.json").exists() and not args.allow_repeat_test:
        raise RuntimeError(f"TEST evaluation already exists at {run_dir / 'test_metrics.json'}. Pass --allow_repeat_test only if intentional.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"Using device: {device}")
    # Load checkpoint, build U-Net (ResNet34), and evaluate split
    ckpt = load_checkpoint(ckpt_path, device); cfg = ckpt["config"]
    print(f"Loaded checkpoint: {ckpt_path} (best_epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']})")
    seg_model = _import_from_root(args.seg_root, "seg_model")
    seg_data = _import_from_root(args.seg_root, "seg_data")
    model = seg_model.build_model(pretrained=False); model.load_state_dict(ckpt["state_dict"], strict=True); model.to(device)
    dl, names = _load_dataloader(seg_data, args.seg_root, args.split, args.batch_size, args.num_workers)
    ev = evaluate_model(model, dl, device, names, args.max_vis_samples, True, args.save_preds); m = ev["metrics"]
    print(format_metrics_summary(m, f"{args.run_name} | {args.split.upper()}"))
    # Save metrics JSON, confusion matrix, and optional predictions .npz
    out_j = {k: v for k, v in m.items() if k != "confusion_matrix"}
    out_j.update({"run_name": args.run_name, "split": args.split.upper(), "best_epoch": ckpt["epoch"], "val_loss": ckpt["val_loss"],
                  "num_images": ev["num_images"], "inference_time_sec": round(ev["inference_time_sec"], 4),
                  "ms_per_image": round(ev["inference_time_sec"] * 1000.0 / max(1, ev["num_images"]), 3),
                  "checkpoint_path": str(ckpt_path), "config": cfg})
    (run_dir / f"{args.split}_metrics.json").write_text(json.dumps(out_j, indent=2), encoding="utf-8")
    np.save(run_dir / f"{args.split}_confusion_matrix.npy", m["confusion_matrix"])
    if args.save_preds and "preds_array" in ev:
        np.savez_compressed(run_dir / f"{args.split}_predictions.npz", preds=ev["preds_array"], targets=ev["targets_array"], per_image_pet_iou=ev["per_image_pet_iou"], image_ids=ev["image_ids"])
        print(f"Saved predicted masks to {run_dir / f'{args.split}_predictions.npz'}")
    # Save prediction grid, training curves (supports history.json & history.csv), and Table 2.2
    grid_title = f"{args.run_name} ({args.split.upper()}) | mIoU={m['mean_iou']:.4f}"
    print(f"Saved predictions grid to {plot_predictions_grid(ev['vis_images'], ev['vis_targets'], ev['vis_preds'], run_dir / f'{args.split}_predictions_grid.png', ev['vis_ids'], grid_title, show_overlay=args.show_overlay)}")
    h_meta, h_path = _load_history_meta(run_dir)
    if h_path is not None:
        print(f"Saved training curves to {plot_training_curves(h_path, run_dir / 'training_curves.png', f'{args.run_name} Training Curves')}")
    train_time = (h_meta or {}).get("train_time_s", cfg.get("train_time_s"))
    row = make_table_2_2_row(
        run_name=args.run_name, model_name=f"unet_{cfg.get('encoder', ckpt['extra'].get('encoder', 'resnet34'))}",
        split=args.split, metrics=m, lr=cfg.get("lr", ""), epochs_max=cfg.get("epochs", ""), best_epoch=ckpt["epoch"],
        patience=cfg.get("patience", ""), seed=cfg.get("seed", ""), train_time_sec=train_time,
        inference_time_sec=ev["inference_time_sec"], num_images=ev["num_images"], is_best_val=args.is_best_val, checkpoint_path=str(ckpt_path),
    )
    t_csv = args.table_csv or (args.results_root / "table_2_2_semantic_segmentation.csv")
    write_results_csv([row], t_csv, append=True); save_table_2_2_markdown(t_csv, t_csv.with_suffix(".md"))
    print(f"Updated Table 2.2 CSV: {t_csv}")

if __name__ == "__main__":
    main()
