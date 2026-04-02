import os, argparse, json
import numpy as np
import pandas as pd
import traci

def compute_ttc(distance, closing_speed):
    if distance is None or distance <= 0:
        return None
    if closing_speed is None or closing_speed <= 0:
        return None
    return distance / closing_speed

def get_follower_same_lane(vid, dist=200.0):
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
    result = {
        "precedingId": None, "preceding_V": None, "preceding_DHW": None, "preceding_TTC": None,
        "alongsideId": None,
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
        pos_u = traci.vehicle.getLanePosition(uid)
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
        v_u = traci.vehicle.getSpeed(uid)
        ttc = compute_ttc(dhw, v_ego - v_u)
        result["precedingId"] = uid
        result["preceding_V"] = float(v_u)
        result["preceding_DHW"] = float(dhw)
        result["preceding_TTC"] = ttc

    if along_candidates:
        along_candidates.sort(key=lambda x: x[0])
        _, uid = along_candidates[0]
        result["alongsideId"] = uid

    if back_candidates:
        back_candidates.sort(key=lambda x: x[0])
        dhw, uid = back_candidates[0]
        v_u = traci.vehicle.getSpeed(uid)
        ttc = compute_ttc(dhw, v_u - v_ego)
        result["followingId"] = uid
        result["following_V"] = float(v_u)
        result["following_DHW"] = float(dhw)
        result["following_TTC"] = ttc

    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--out_csv", default="fast_trajectories.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=None)
    args = ap.parse_args()

    cmd = [args.sumo, "-c", args.sumocfg, "--start", "--quit-on-end", "--seed", str(args.seed)]
    traci.start(cmd)

    records = []
    frame = 0

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()

            veh_ids = traci.vehicle.getIDList()
            for vid in veh_ids:
                try:
                    if traci.vehicle.getTypeID(vid) != "car_fast":
                        continue
                except traci.TraCIException:
                    continue

                pos_xy = traci.vehicle.getPosition(vid)
                x, y = float(pos_xy[0]), float(pos_xy[1])
                lane_id = traci.vehicle.getLaneID(vid)
                lane_index = traci.vehicle.getLaneIndex(vid)
                lane_pos = traci.vehicle.getLanePosition(vid)
                v_e = float(traci.vehicle.getSpeed(vid))
                a_e = float(traci.vehicle.getAcceleration(vid))
                length = float(traci.vehicle.getLength(vid))
                width = float(traci.vehicle.getWidth(vid))

                leader = traci.vehicle.getLeader(vid, 200.0)
                precedingId = None
                precedingXVelocity = None
                dhw = None
                ttc = None
                thw = None
                frontSightDistance = None

                if leader is not None:
                    precedingId, gap = leader
                    dhw = float(gap)
                    precedingXVelocity = float(traci.vehicle.getSpeed(precedingId))
                    frontSightDistance = dhw
                    rel_v = v_e - precedingXVelocity
                    ttc = compute_ttc(dhw, rel_v)
                    if v_e > 1e-3:
                        thw = dhw / v_e

                follower = get_follower_same_lane(vid, 200.0)
                followingId = None
                backSightDistance = None
                if follower is not None:
                    followingId, back_gap = follower
                    backSightDistance = float(back_gap)

                if "_" in lane_id:
                    edge_id = lane_id.split("_")[0]
                else:
                    edge_id = traci.vehicle.getRoadID(vid)
                total_lanes = traci.edge.getLaneNumber(edge_id)
                left_lane_id  = f"{edge_id}_{lane_index+1}" if lane_index + 1 < total_lanes else None
                right_lane_id = f"{edge_id}_{lane_index-1}" if lane_index - 1 >= 0 else None

                left_info  = get_side_neighbors(left_lane_id,  vid, lane_pos, v_e)
                right_info = get_side_neighbors(right_lane_id, vid, lane_pos, v_e)

                rec = {
                    "frame": frame,
                    "id": vid,
                    "x": x, "y": y,
                    "width": width, "height": length,
                    "xVelocity": v_e, "yVelocity": 0.0,
                    "xAcceleration": a_e, "yAcceleration": 0.0,
                    "frontSightDistance": frontSightDistance,
                    "backSightDistance": backSightDistance,
                    "dhw": dhw, "thw": thw, "ttc": ttc,
                    "precedingXVelocity": precedingXVelocity,
                    "precedingId": precedingId,
                    "followingId": followingId,
                    "leftPrecedingId": left_info["precedingId"],
                    "leftAlongsideId": left_info.get("alongsideId", None),
                    "leftFollowingId": left_info["followingId"],
                    "rightPrecedingId": right_info["precedingId"],
                    "rightAlongsideId": right_info.get("alongsideId", None),
                    "rightFollowingId": right_info["followingId"],
                    "laneId": lane_id,
                    "leftPreceding_velocity": left_info["preceding_V"],
                    "leftFollowing_velocity": left_info["following_V"],
                    "rightPreceding_velocity": right_info["preceding_V"],
                    "rightFollowing_velocity": right_info["following_V"],
                    "leftPreceding_X": left_info["preceding_DHW"],
                    "leftPreceding_ttc": left_info["preceding_TTC"],
                    "rightPreceding_X": right_info["preceding_DHW"],
                    "rightPreceding_ttc": right_info["preceding_TTC"],
                    "leftFollowing_X": left_info["following_DHW"],
                    "leftFollowing_ttc": left_info["following_TTC"],
                    "rightFollowing_X": right_info["following_DHW"],
                    "rightFollowing_ttc": right_info["following_TTC"],
                }

                records.append(rec)

            frame += 1
            if args.max_steps is not None and frame >= args.max_steps:
                break

    finally:
        traci.close()

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"saved {args.out_csv}, rows={len(df)}")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
