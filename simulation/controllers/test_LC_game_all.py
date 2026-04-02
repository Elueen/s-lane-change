import os
import sys
import argparse
import subprocess
import numpy as np
import pandas as pd


def lane_change_count(lanes: pd.Series) -> int:
    s = lanes.astype(str)
    return int((s.shift() != s).sum() - 1)


def compute_per_vehicle_metrics(df, fps=10.0, ttc_thresh=1.0):
    dt = 1.0 / fps
    vids = df["id"].dropna().unique()
    records = []
    for vid in vids:
        d = df[df["id"] == vid].sort_values("frame")
        if d.empty:
            continue
        n = len(d)
        t_start = d["frame"].iloc[0] * dt
        t_end = d["frame"].iloc[-1] * dt
        travel_time = t_end - t_start
        v = d["xVelocity"].astype(float).to_numpy()
        a = d["xAcceleration"].astype(float).to_numpy() if "xAcceleration" in d.columns else None
        avg_speed = float(np.nanmean(v)) if n > 0 else np.nan
        dist = float(np.nansum(v) * dt)
        if "laneId" in d.columns:
            lc_count = lane_change_count(d["laneId"])
        else:
            lc_count = np.nan
        if "ttc" in d.columns:
            ttc = d["ttc"].to_numpy(dtype=float)
            ttc_valid = ttc[(ttc > 0) & np.isfinite(ttc)]
            min_ttc = float(np.min(ttc_valid)) if ttc_valid.size > 0 else np.nan
            near_miss_frames = int(((ttc > 0) & (ttc < ttc_thresh)).sum())
        else:
            min_ttc = np.nan
            near_miss_frames = np.nan
        if a is not None:
            acc_rms = float(np.sqrt(np.nanmean(a ** 2)))
            jerk = np.diff(a) / dt
            jerk_rms = float(np.sqrt(np.nanmean(jerk ** 2))) if jerk.size > 0 else np.nan
        else:
            acc_rms = np.nan
            jerk_rms = np.nan
        records.append({
            "id": vid,
            "n_frames": n,
            "travel_time": travel_time,
            "distance": dist,
            "avg_speed": avg_speed,
            "lc_count": lc_count,
            "lc_per_km": lc_count / (dist / 1000.0) if dist > 1e-3 else np.nan,
            "min_ttc": min_ttc,
            "near_miss_frames": near_miss_frames,
            "near_miss_rate": near_miss_frames / n if n > 0 else np.nan,
            "acc_rms": acc_rms,
            "jerk_rms": jerk_rms,
        })
    return pd.DataFrame(records)


def aggregate_metrics(per_vehicle_df: pd.DataFrame):
    out = {}
    def m(name):
        return per_vehicle_df[name].replace([np.inf, -np.inf], np.nan)
    out["num_vehicles"] = int(len(per_vehicle_df))
    for col in ["travel_time", "distance", "avg_speed",
                "lc_count", "lc_per_km",
                "min_ttc", "near_miss_rate",
                "acc_rms", "jerk_rms"]:
        if col not in per_vehicle_df.columns:
            continue
        s = m(col)
        out[f"{col}_mean"] = float(s.mean(skipna=True))
        out[f"{col}_std"] = float(s.std(skipna=True))
        out[f"{col}_p05"] = float(s.quantile(0.05)) if s.notna().any() else np.nan
        out[f"{col}_p50"] = float(s.quantile(0.50)) if s.notna().any() else np.nan
        out[f"{col}_p95"] = float(s.quantile(0.95)) if s.notna().any() else np.nan
    return out


def build_model_list(ckpt_dir):
    models = []
    hd = "HD"
    ng = "NG"
    def add(name, fname, scen):
        models.append({"name": name, "ckpt": os.path.join(ckpt_dir, fname), "scenario": scen})
    add("fixed_HD", "lc_fixed_HD.pth", hd)
    add("fixed_NG", "lc_fixed_NG.pth", ng)
    add("game_HD", "lc_game_HD.pth", hd)
    add("game_HD_full", "lc_game_HD_full.pth", hd)
    add("game_HD_no_comfort", "lc_game_HD_no_comfort.pth", hd)
    add("game_HD_no_efficiency", "lc_game_HD_no_efficiency.pth", hd)
    add("game_HD_no_risk", "lc_game_HD_no_risk.pth", hd)
    add("game_HD_noent", "lc_game_HD_noent.pth", hd)
    add("game_HD_nogate", "lc_game_HD_nogate.pth", hd)
    add("game_HD_nolsch", "lc_game_HD_nolsch.pth", hd)
    add("game_HD_safety_only", "lc_game_HD_safety_only.pth", hd)
    add("game_NG", "lc_game_NG.pth", ng)
    add("game_NG_full", "lc_game_NG_full.pth", ng)
    add("game_NG_no_comfort", "lc_game_NG_no_comfort.pth", ng)
    add("game_NG_no_efficiency", "lc_game_NG_no_efficiency.pth", ng)
    add("game_NG_no_risk", "lc_game_NG_no_risk.pth", ng)
    add("game_NG_noent", "lc_game_NG_noent.pth", ng)
    add("game_NG_nogate", "lc_game_NG_nogate.pth", ng)
    add("game_NG_nolsch", "lc_game_NG_nolsch.pth", ng)
    add("game_NG_safety_only", "lc_game_NG_safety_only.pth", ng)
    add("mlp_HD", "lc_mlp_HD.pth", hd)
    add("mlp_NG", "lc_mlp_NG.pth", ng)
    add("nash_HD", "lc_nash_HD.pth", hd)
    add("nash_NG", "lc_nash_NG.pth", ng)
    return models


def parse_seeds(seeds_str: str):
    seeds = []
    for part in seeds_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a.strip())
            b = int(b.strip())
            if b < a:
                a, b = b, a
            seeds.extend(list(range(a, b + 1)))
        else:
            seeds.append(int(part))
    return sorted(list(dict.fromkeys(seeds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--test_script", default="test_LC_game_1.py")
    ap.add_argument("--ckpt_dir", default="models")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--ttc_thresh", type=float, default=1.0)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--hd_sumocfg", default="highD.sumocfg")
    ap.add_argument("--ng_sumocfg", default="NGSIM.sumocfg")
    ap.add_argument("--hd_stats", required=True)
    ap.add_argument("--ng_stats", required=True)
    ap.add_argument("--metrics_csv", default="all_metrics.csv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    seeds = parse_seeds(args.seeds)

    models = build_model_list(args.ckpt_dir)

    scenario_cfg = {
        "HD": {"sumocfg": args.hd_sumocfg, "stats": args.hd_stats},
        "NG": {"sumocfg": args.ng_sumocfg, "stats": args.ng_stats},
    }

    results = []

    for m in models:
        scen = m["scenario"]
        cfg = scenario_cfg[scen]
        for seed in seeds:
            out_prefix = f"{m['name']}_seed{seed}"
            out_csv = os.path.join(args.out_dir, out_prefix + ".csv")
            cmd = [
                sys.executable,
                args.test_script,
                "--sumo", args.sumo,
                "--sumocfg", cfg["sumocfg"],
                "--ckpt", m["ckpt"],
                "--stats", cfg["stats"],
                "--out_csv", out_csv,
                "--seed", str(seed)
            ]
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, check=True)

            if not os.path.exists(out_csv):
                print("WARN: csv not found:", out_csv)
                continue
            df = pd.read_csv(out_csv)
            if df.empty:
                print("WARN: empty csv:", out_csv)
                continue
            per_v = compute_per_vehicle_metrics(df, fps=args.fps, ttc_thresh=args.ttc_thresh)
            if per_v.empty:
                print("WARN: no per-vehicle metrics for", out_csv)
                continue
            agg = aggregate_metrics(per_v)
            row = {
                "method": m["name"],
                "scenario": scen,
                "seed": seed,
                "num_vehicles": agg["num_vehicles"],
            }
            for k, v in agg.items():
                if k == "num_vehicles":
                    continue
                row[k] = v
            results.append(row)

    if results:
        df_all = pd.DataFrame(results)
        out_path = os.path.join(args.out_dir, args.metrics_csv)
        df_all.to_csv(out_path, index=False)
        print("Saved all metrics to", out_path)
    else:
        print("No results collected")


if __name__ == "__main__":
    main()
