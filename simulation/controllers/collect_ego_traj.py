import os, argparse, random
import numpy as np
import pandas as pd
import traci

# -----------------------------
# utils
# -----------------------------
def compute_ttc(distance, closing_speed):
    """TTC = distance / closing_speed, only meaningful when closing_speed > 0."""
    if distance is None or distance <= 0:
        return None
    if closing_speed is None or closing_speed <= 0:
        return None
    return float(distance) / float(closing_speed)

def get_leader_same_lane(vid, dist=200.0):
    """Return (leader_id, gap) within dist, else None."""
    try:
        lead = traci.vehicle.getLeader(vid, dist)
        if lead is None:
            return None
        lid, gap = lead
        if lid == "" or lid is None:
            return None
        return lid, float(gap)
    except traci.TraCIException:
        return None

def get_follower_same_lane(vid, dist=200.0):
    """Return (follower_id, gap) within dist, else None."""
    try:
        fol = traci.vehicle.getFollower(vid, dist)
        if fol is None:
            return None
        fid, gap = fol
        if fid == "" or fid is None:
            return None
        return fid, float(gap)
    except traci.TraCIException:
        return None

def get_side_neighbors(lane_id, ego_id, ego_pos, v_ego, eps=2.0):
    """
    Find nearest preceding / alongside / following on a given lane.
    ego_pos is lane position of ego on its current lane (m).
    """
    result = {
        "precedingId": None, "preceding_V": None, "preceding_DHW": None, "preceding_TTC": None,
        "alongsideId": None, "alongside_V": None, "alongside_DHW": None, "alongside_TTC": None,
        "followingId": None, "following_V": None, "following_DHW": None, "following_TTC": None,
    }
    if lane_id is None:
        return result
    try:
        vehs = traci.lane.getLastStepVehicleIDs(lane_id)
    except traci.TraCIException:
        return result
    if not vehs:
        return result

    front_candidates, back_candidates, along_candidates = [], [], []
    for uid in vehs:
        if uid == ego_id:
            continue
        try:
            pos_u = traci.vehicle.getLanePosition(uid)
        except traci.TraCIException:
            continue
        delta = pos_u - ego_pos
        if delta > eps:
            front_candidates.append((delta, uid))
        elif delta < -eps:
            back_candidates.append((-delta, uid))
        else:
            along_candidates.append((abs(delta), uid))

    if front_candidates:
        front_candidates.sort(key=lambda x: x[0])
        dhw, uid = front_candidates[0]
        v_u = float(traci.vehicle.getSpeed(uid))
        ttc = compute_ttc(dhw, v_ego - v_u)
        result.update({
            "precedingId": uid,
            "preceding_V": v_u,
            "preceding_DHW": float(dhw),
            "preceding_TTC": ttc
        })

    if along_candidates:
        along_candidates.sort(key=lambda x: x[0])
        dhw, uid = along_candidates[0]
        v_u = float(traci.vehicle.getSpeed(uid))
        # 并排行 TTC 没有很明确物理意义，这里按距离/相对速度给一个参考
        ttc = compute_ttc(max(dhw, eps), abs(v_ego - v_u))
        result.update({
            "alongsideId": uid,
            "alongside_V": v_u,
            "alongside_DHW": float(dhw),
            "alongside_TTC": ttc
        })

    if back_candidates:
        back_candidates.sort(key=lambda x: x[0])
        dhw, uid = back_candidates[0]
        v_u = float(traci.vehicle.getSpeed(uid))
        ttc = compute_ttc(dhw, v_u - v_ego)
        result.update({
            "followingId": uid,
            "following_V": v_u,
            "following_DHW": float(dhw),
            "following_TTC": ttc
        })

    return result

# -----------------------------
# main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--out_csv", default="ego_trajectory.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--density_th", type=int, default=20)
    ap.add_argument("--min_time", type=float, default=20.0)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--sight_dist", type=float, default=200.0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)

    cmd = [args.sumo, "-c", args.sumocfg,
           "--start", "--quit-on-end", "--seed", str(args.seed)]
    traci.start(cmd)

    ego_id = "ego"
    ego_added = False
    frame = 0
    records = []

    cols = [
        "frame","id","x","y","width","height",
        "xVelocity","yVelocity","xAcceleration","yAcceleration",
        "frontSightDistance","backSightDistance","dhw","thw","ttc",
        "precedingXVelocity","precedingId","followingId",
        "leftPrecedingId","leftAlongsideId","leftFollowingId",
        "rightPrecedingId","rightAlongsideId","rightFollowingId",
        "laneId",
        "leftPreceding_velocity","leftAlongside_velocity","leftFollowing_velocity",
        "rightPreceding_velocity","rightAlongside_velocity","rightFollowing_velocity",
        "leftPreceding_X","leftPreceding_ttc",
        "rightPreceding_X","rightPreceding_ttc",
        "leftAlongside_X","rightAlongside_X",
        "leftAlongside_ttc","rightAlongside_ttc",
        "leftFollowing_X","leftFollowing_ttc",
        "rightFollowing_X","rightFollowing_ttc"
    ]

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            now = traci.simulation.getTime()
            veh_ids = traci.vehicle.getIDList()
            active_n = len(veh_ids)

            # 1) 动态加入 ego
            if (not ego_added) and now >= args.min_time and active_n >= args.density_th:

                traci.vehicle.add(
                    vehID=ego_id,
                    routeID="r_main",
                    typeID="car_fast",
                    departPos="free",
                    departLane="random",
                    departSpeed="max"
                )
                ego_added = True
                print(f"[ADD EGO] t={now:.1f}s active_n={active_n}")

            if ego_added:
                if ego_id not in traci.vehicle.getIDList():
                    frame += 1
                    continue

                lane_id = traci.vehicle.getLaneID(ego_id)

                if lane_id is None or lane_id == "" or lane_id.startswith(":"):
                    if frame % 10 == 0:
                        print("ego lane:", lane_id)
                    frame += 1
                    continue

                if frame % 10 == 0:
                    print("ego lane:", lane_id)

                # ego 自身状态
                x, y = traci.vehicle.getPosition(ego_id)        # world coord
                v_e = float(traci.vehicle.getSpeed(ego_id))
                a_e = float(traci.vehicle.getAcceleration(ego_id))
                width = float(traci.vehicle.getWidth(ego_id))
                length = float(traci.vehicle.getLength(ego_id))

                lane_index = traci.vehicle.getLaneIndex(ego_id)
                lane_pos = traci.vehicle.getLanePosition(ego_id)

                # edge 信息
                edge_id = traci.lane.getEdgeID(lane_id)
                if edge_id is None or edge_id == "" or edge_id.startswith(":"):
                    frame += 1
                    continue

                try:
                    total_lanes = traci.edge.getLaneNumber(edge_id)
                except traci.TraCIException:
                    frame += 1
                    continue

                if frame % 50 == 0:
                    print(f"t={now:.1f}, minExpected={traci.simulation.getMinExpectedNumber()}, active={active_n}")

                # 2) 左右车道 id（保留你原写法，但加保护）
                left_lane_id  = f"{edge_id}_{lane_index+1}" if lane_index + 1 < total_lanes else None
                right_lane_id = f"{edge_id}_{lane_index-1}" if lane_index - 1 >= 0 else None
                # 如果你的 lane 命名不是 edge_idx 形式，这里需要改成别的取邻道方式

                left_info  = get_side_neighbors(left_lane_id,  ego_id, lane_pos, v_e)
                right_info = get_side_neighbors(right_lane_id, ego_id, lane_pos, v_e)

                # 3) 同车道前后车（你原来缺的部分）
                lead = get_leader_same_lane(ego_id, args.sight_dist)
                fol  = get_follower_same_lane(ego_id, args.sight_dist)

                precedingId, dhw, precedingXVelocity, thw, ttc = None, None, None, None, None
                frontSightDistance = args.sight_dist
                if lead is not None:
                    precedingId, dhw = lead
                    v_lead = float(traci.vehicle.getSpeed(precedingId))
                    precedingXVelocity = v_lead
                    frontSightDistance = dhw
                    thw = dhw / max(v_e, 1e-3)
                    ttc = compute_ttc(dhw, v_e - v_lead)

                followingId = None
                backSightDistance = args.sight_dist
                if fol is not None:
                    followingId, back_gap = fol
                    backSightDistance = back_gap

                def fnum(val):
                    return None if val is None else float(val)

                rec = {
                    "frame": frame,
                    "id": ego_id,
                    "x": float(x), "y": float(y),
                    "width": width, "height": length,    # 你原字段 height 实际存 length
                    "xVelocity": v_e, "yVelocity": 0.0,
                    "xAcceleration": a_e, "yAcceleration": 0.0,
                    "frontSightDistance": fnum(frontSightDistance),
                    "backSightDistance": fnum(backSightDistance),
                    "dhw": fnum(dhw), "thw": fnum(thw), "ttc": fnum(ttc),
                    "precedingXVelocity": fnum(precedingXVelocity),
                    "precedingId": precedingId,
                    "followingId": followingId,

                    "leftPrecedingId": left_info["precedingId"],
                    "leftAlongsideId": left_info["alongsideId"],
                    "leftFollowingId": left_info["followingId"],

                    "rightPrecedingId": right_info["precedingId"],
                    "rightAlongsideId": right_info["alongsideId"],
                    "rightFollowingId": right_info["followingId"],

                    "laneId": lane_id,

                    "leftPreceding_velocity": fnum(left_info["preceding_V"]),
                    "leftAlongside_velocity": fnum(left_info["alongside_V"]),
                    "leftFollowing_velocity": fnum(left_info["following_V"]),
                    "rightPreceding_velocity": fnum(right_info["preceding_V"]),
                    "rightAlongside_velocity": fnum(right_info["alongside_V"]),
                    "rightFollowing_velocity": fnum(right_info["following_V"]),

                    "leftPreceding_X": fnum(left_info["preceding_DHW"]),
                    "leftPreceding_ttc": fnum(left_info["preceding_TTC"]),
                    "rightPreceding_X": fnum(right_info["preceding_DHW"]),
                    "rightPreceding_ttc": fnum(right_info["preceding_TTC"]),

                    "leftAlongside_X": fnum(left_info["alongside_DHW"]),
                    "rightAlongside_X": fnum(right_info["alongside_DHW"]),
                    "leftAlongside_ttc": fnum(left_info["alongside_TTC"]),
                    "rightAlongside_ttc": fnum(right_info["alongside_TTC"]),

                    "leftFollowing_X": fnum(left_info["following_DHW"]),
                    "leftFollowing_ttc": fnum(left_info["following_TTC"]),
                    "rightFollowing_X": fnum(right_info["following_DHW"]),
                    "rightFollowing_ttc": fnum(right_info["following_TTC"]),
                }

                records.append(rec)

            frame += 1
            if args.max_steps is not None and frame >= args.max_steps:
                break

    finally:
        traci.close()

    df = pd.DataFrame(records, columns=cols)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"saved {args.out_csv}, rows={len(df)}")

if __name__ == "__main__":
    main()
