import os
import argparse
import random
import numpy as np
import pandas as pd
import traci


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def get_leader(edge_id, lane_idx, vid, ego_pos, search_dist=200.0):
    """在给定 edge+lane 上找到 ego 前方最近的车，返回 (leader_id, gap, v_lead)"""
    leader_id, leader_gap, leader_v = None, None, None
    if edge_id is None or edge_id == "":
        return leader_id, leader_gap, leader_v

    lane_id = f"{edge_id}_{lane_idx}"
    try:
        vehs = traci.lane.getLastStepVehicleIDs(lane_id)
    except traci.TraCIException:
        return leader_id, leader_gap, leader_v

    front_cands = []
    for uid in vehs:
        if uid == vid:
            continue
        pos = traci.vehicle.getLanePosition(uid)
        delta = pos - ego_pos
        if delta >= 0 and delta <= search_dist:
            front_cands.append((delta, uid))

    if front_cands:
        front_cands.sort(key=lambda x: x[0])
        leader_gap, leader_id = front_cands[0]
        leader_gap = float(leader_gap)
        leader_v = float(traci.vehicle.getSpeed(leader_id))

    return leader_id, leader_gap, leader_v


def compute_ttc(dhw, v_ego, v_lead):
    """简单 TTC：前向距离 / 闭合速度"""
    if dhw is None or dhw <= 0:
        return np.nan
    closing = v_ego - v_lead
    if closing <= 0:
        return np.nan
    return dhw / closing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=5000)
    ap.add_argument("--fast_type", default="car_fast")
    ap.add_argument("--out_csv", default="lc2013_fast_trajectories.csv")
    args = ap.parse_args()

    set_seed(args.seed)

    cmd = [
        args.sumo,
        "-c", args.sumocfg,
        "--start",
        "--quit-on-end",
        "--seed", str(args.seed)
    ]
    traci.start(cmd)

    frame = 0
    records = []

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()

            vehs = traci.vehicle.getIDList()

            for vid in vehs:
                # 只记录 fast 车（你也可以改成所有车）
                try:
                    vtype = traci.vehicle.getTypeID(vid)
                except traci.TraCIException:
                    continue
                if vtype != args.fast_type:
                    continue

                try:
                    lane_id = traci.vehicle.getLaneID(vid)
                    if lane_id is None or lane_id == "" or lane_id.startswith(":"):
                        continue

                    lane_idx = traci.vehicle.getLaneIndex(vid)
                    v = float(traci.vehicle.getSpeed(vid))

                    try:
                        a = float(traci.vehicle.getAcceleration(vid))
                    except traci.TraCIException:
                        a = 0.0

                    pos = traci.vehicle.getLanePosition(vid)
                    edge_id = traci.lane.getEdgeID(lane_id)
                except traci.TraCIException:
                    continue

                lead_id, gap, v_lead, = get_leader(edge_id, lane_idx, vid, pos)
                dhw = float(gap) if gap is not None else np.nan
                ttc = compute_ttc(dhw, v, v_lead if v_lead is not None else 0.0)

                records.append({
                    "frame": frame,
                    "id": vid,
                    "laneId": lane_id,
                    "xVelocity": v,
                    "xAcceleration": a,
                    "dhw": dhw,
                    "ttc": ttc
                })

            frame += 1
            if args.max_steps is not None and frame >= args.max_steps:
                break

    finally:
        traci.close()

    if records:
        df = pd.DataFrame(records)
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"[INFO] saved LC2013 trajectories to {args.out_csv}, rows={len(df)}")
    else:
        print("[WARN] no fast vehicle records, csv not written")


if __name__ == "__main__":
    main()
