import argparse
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
        dist = float(np.nansum(v) * dt)  # 简单积分

        if "laneId" in d.columns:
            lc_count = lane_change_count(d["laneId"])
        else:
            lc_count = np.nan

        if "ttc" in d.columns:
            ttc = d["ttc"].to_numpy(dtype=float)
            ttc_valid = ttc[(ttc > 0) & np.isfinite(ttc)]
            min_ttc = float(np.min(ttc_valid)) if ttc_valid.size > 0 else np.nan
            mask = (ttc > 0) & np.isfinite(ttc) & (ttc < ttc_thresh)
            near_miss_frames = int(mask.sum())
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second")
    ap.add_argument("--ttc_thresh", type=float, default=1.0, help="near-miss TTC threshold (s)")
    ap.add_argument("--id_prefix", type=str, default=None,
                    help="only keep vehicles whose id starts with this prefix, e.g. 'fast' or 'ego'")
    ap.add_argument("--out_per_vehicle", type=str, default=None,
                    help="path to save per-vehicle metrics csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.id_prefix is not None:
        df = df[df["id"].astype(str).str.startswith(args.id_prefix)]

    if df.empty:
        print("No data after filtering. Check csv or id_prefix.")
        return

    per_v = compute_per_vehicle_metrics(df, fps=args.fps, ttc_thresh=args.ttc_thresh)
    agg = aggregate_metrics(per_v)

    print("===== Aggregate metrics (over vehicles) =====")
    print(f"#vehicles: {agg['num_vehicles']}")
    print("\nTravel time (s): mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["travel_time_mean"], agg["travel_time_std"],
        agg["travel_time_p05"], agg["travel_time_p50"], agg["travel_time_p95"]))
    print("Distance (m):    mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["distance_mean"], agg["distance_std"],
        agg["distance_p05"], agg["distance_p50"], agg["distance_p95"]))
    print("Avg speed (m/s): mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["avg_speed_mean"], agg["avg_speed_std"],
        agg["avg_speed_p05"], agg["avg_speed_p50"], agg["avg_speed_p95"]))

    print("\nLane changes per vehicle:")
    print("LC count:        mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["lc_count_mean"], agg["lc_count_std"],
        agg["lc_count_p05"], agg["lc_count_p50"], agg["lc_count_p95"]))
    print("LC per km:       mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["lc_per_km_mean"], agg["lc_per_km_std"],
        agg["lc_per_km_p05"], agg["lc_per_km_p50"], agg["lc_per_km_p95"]))

    print("\nSafety:")
    print("min TTC (s):     mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["min_ttc_mean"], agg["min_ttc_std"],
        agg["min_ttc_p05"], agg["min_ttc_p50"], agg["min_ttc_p95"]))
    print("near-miss rate (TTC<{:.1f}s): mean={:.3f} std={:.3f} p05={:.3f} p50={:.3f} p95={:.3f}".format(
        args.ttc_thresh,
        agg["near_miss_rate_mean"], agg["near_miss_rate_std"],
        agg["near_miss_rate_p05"], agg["near_miss_rate_p50"], agg["near_miss_rate_p95"]))

    print("\nComfort:")
    print("acc RMS (m/s^2): mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["acc_rms_mean"], agg["acc_rms_std"],
        agg["acc_rms_p05"], agg["acc_rms_p50"], agg["acc_rms_p95"]))
    print("jerk RMS (m/s^3): mean={:.2f} std={:.2f} p05={:.2f} p50={:.2f} p95={:.2f}".format(
        agg["jerk_rms_mean"], agg["jerk_rms_std"],
        agg["jerk_rms_p05"], agg["jerk_rms_p50"], agg["jerk_rms_p95"]))

    if args.out_per_vehicle is not None:
        per_v.to_csv(args.out_per_vehicle, index=False)
        print(f"\n[INFO] per-vehicle metrics saved to {args.out_per_vehicle}")


if __name__ == "__main__":
    main()
