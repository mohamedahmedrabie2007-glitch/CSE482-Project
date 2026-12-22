"""Hyperparameter tuning runner for Semantic Segmentation (LR & epochs on VAL)."""
import argparse, json, subprocess, sys, time
from pathlib import Path
import pandas as pd
from seg_viz import make_table_2_2_row, plot_training_curves, plot_tuning_comparison, save_table_2_2_markdown, write_results_csv

DEFAULT_SEG_ROOT = Path(__file__).resolve().parents[1]  # repo root
DEFAULT_LR_GRID, DEFAULT_EPOCH_GRID = [1e-4, 3e-4, 1e-3], [15, 25]

# Detect supported CLI flags (hyphen or underscore) from `seg_train.py --help`
def detect_supported_flags(script):
    p = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    txt = (p.stdout or "") + "\n" + (p.stderr or "")
    candidates = ("--lr", "--epochs", "--patience", "--run-name", "--run_name", "--batch-size", "--batch_size", "--output_dir", "--save_dir", "--seed")
    return {f for f in candidates if f in txt}

# Build unique run name and training command matching Ahmed Hatem's seg_train.py
format_run_name = lambda prefix, lr, ep: f"{prefix}_lr{f'{lr:.0e}'.replace('+', '')}_ep{ep}"

def build_train_command(script, flags, *, run_name, run_dir, lr, epochs, patience, batch_size, seed, extra_args):
    cmd = [sys.executable, str(script), "--lr", str(lr), "--epochs", str(epochs), "--patience", str(patience)]
    if "--run-name" in flags: cmd += ["--run-name", run_name]
    elif "--run_name" in flags: cmd += ["--run_name", run_name]
    if "--batch-size" in flags and batch_size is not None: cmd += ["--batch-size", str(batch_size)]
    elif "--batch_size" in flags and batch_size is not None: cmd += ["--batch_size", str(batch_size)]
    if "--output_dir" in flags: cmd += ["--output_dir", str(run_dir)]
    elif "--save_dir" in flags: cmd += ["--save_dir", str(run_dir)]
    if "--seed" in flags: cmd += ["--seed", str(seed)]
    return cmd + (extra_args or [])

# Load VAL summary JSON produced by seg_eval.py
def load_val_summary(run_dir):
    for name in ("val_metrics.json", "metrics_val.json", "summary.json"):
        if (run_dir / name).exists(): return json.loads((run_dir / name).read_text(encoding="utf-8"))
    return None

# CLI entry point
def parse_args():
    p = argparse.ArgumentParser(description="Tune LR and epochs for semantic segmentation on VAL.")
    p.add_argument("--seg_root", type=Path, default=DEFAULT_SEG_ROOT)
    p.add_argument("--train_script", type=Path, default=None)
    p.add_argument("--eval_script", type=Path, default=Path(__file__).resolve().parent / "seg_eval.py")
    p.add_argument("--results_root", type=Path, default=None)
    p.add_argument("--run_prefix", default="seg")
    p.add_argument("--lrs", type=float, nargs="+", default=DEFAULT_LR_GRID)
    p.add_argument("--epochs_list", type=int, nargs="+", default=DEFAULT_EPOCH_GRID)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--patience", type=int, default=5); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_train", action="store_true"); p.add_argument("--run_test_once", action="store_true")
    p.add_argument("--dry_run", action="store_true"); p.add_argument("--extra_train_args", nargs=argparse.REMAINDER, default=[])
    return p.parse_args()

def main():
    args = parse_args()
    train_script = args.train_script or (args.seg_root / "src" / "seg_train.py")
    results_root = args.results_root or (args.seg_root / "results" / "segmentation")
    results_root.mkdir(parents=True, exist_ok=True)
    # Check run-isolation flags before starting any training
    flags = {"--lr", "--epochs", "--patience", "--run-name", "--batch-size"} if args.dry_run else set()
    if not args.skip_train and not args.dry_run:
        if not train_script.exists(): raise FileNotFoundError(f"Training script not found: {train_script}.")
        flags = detect_supported_flags(train_script)
        print(f"Detected flags in {train_script}: {sorted(flags)}")
        if not ({"--run-name", "--run_name", "--output_dir", "--save_dir"} & flags):
            raise RuntimeError(f"{train_script} lacks --run-name/--run_name/--output_dir/--save_dir; trials would clobber best_model.pt!")
        if "--seed" not in flags: print("[NOTE] seg_train.py uses hardcoded SEED=42 (no --seed CLI flag).")
    # Loop over (lr, epochs) grid
    grid = [(lr, ep) for lr in args.lrs for ep in args.epochs_list]
    print(f"Tuning grid ({len(grid)} trials): {grid}")
    table_csv, rows = results_root / "table_2_2_tuning_val.csv", []
    for idx, (lr, ep) in enumerate(grid, 1):
        run_name = format_run_name(args.run_prefix, lr, ep)
        run_dir, ckpt, t_sec = results_root / run_name, results_root / run_name / "best_model.pt", None
        print(f"\n=== Trial {idx}/{len(grid)}: {run_name} (lr={lr}, epochs={ep}, patience={args.patience}) ===")
        if not args.skip_train:
            t_cmd = build_train_command(train_script, flags, run_name=run_name, run_dir=run_dir, lr=lr, epochs=ep, patience=args.patience, batch_size=args.batch_size, seed=args.seed, extra_args=args.extra_train_args)
            print("Train CMD:", " ".join(t_cmd))
            if not args.dry_run:
                t0 = time.perf_counter(); subprocess.run(t_cmd, cwd=str(args.seg_root), check=True); t_sec = time.perf_counter() - t0
        e_cmd = [sys.executable, str(args.eval_script), "--run_name", run_name, "--seg_root", str(args.seg_root), "--results_root", str(results_root), "--split", "val", "--batch_size", str(args.batch_size), "--table_csv", str(table_csv)]
        print("Eval CMD:", " ".join(e_cmd))
        if args.dry_run: continue
        if not ckpt.exists(): raise FileNotFoundError(f"Expected checkpoint at {ckpt} after training '{run_name}'.")
        subprocess.run(e_cmd, check=True)
        s = load_val_summary(run_dir)
        if s is not None:
            rows.append(make_table_2_2_row(
                run_name=run_name, model_name=f"unet_{s.get('config', {}).get('encoder', 'resnet34')}", split="val",
                metrics={k: s[k] for k in ("mean_iou", "iou_pet", "iou_background", "iou_border", "pixel_accuracy")},
                lr=lr, epochs_max=ep, best_epoch=s.get("best_epoch", ""), patience=args.patience, seed=s.get("config", {}).get("seed", args.seed),
                train_time_sec=t_sec, inference_time_sec=s.get("inference_time_sec"), num_images=s.get("num_images"), checkpoint_path=str(ckpt),
            ))
        for hname in ("history.json", "history.csv"):
            if (run_dir / hname).exists():
                plot_training_curves(run_dir / hname, run_dir / "training_curves.png", f"{run_name} Training Curves"); break
    if args.dry_run: print("\nDry run complete. No training or evaluation executed."); return
    if not rows: print("No completed VAL trials recorded."); return
    # Pick winner strictly on VAL mIoU and save final table + comparison chart
    df = pd.DataFrame(rows).sort_values("mean_iou", ascending=False).reset_index(drop=True)
    df["is_best_val"] = False; df.loc[0, "is_best_val"] = True; best = df.iloc[0]
    write_results_csv(df.to_dict("records"), table_csv, append=False); save_table_2_2_markdown(table_csv, table_csv.with_suffix(".md"))
    plot_tuning_comparison(df, results_root / "tuning_val_comparison.png", "Semantic Segmentation LR & Epoch Tuning (VAL)")
    print(f"\n*** BEST VAL RUN: {best['run_name']} | mIoU={best['mean_iou']:.4f} | lr={best['lr']} | best_epoch={best['best_epoch']} ***")
    print(f"Saved Table 2.2 tuning CSV: {table_csv}")
    # Optional single final TEST evaluation on winning VAL checkpoint
    if args.run_test_once:
        test_cmd = [sys.executable, str(args.eval_script), "--run_name", str(best["run_name"]), "--seg_root", str(args.seg_root), "--results_root", str(results_root), "--split", "test", "--batch_size", str(args.batch_size), "--save_preds", "--is_best_val", "--table_csv", str(results_root / "table_2_2_final.csv")]
        print("\nRunning SINGLE FINAL TEST evaluation for winner:\nTest CMD:", " ".join(test_cmd))
        subprocess.run(test_cmd, check=True)

if __name__ == "__main__":
    main()
