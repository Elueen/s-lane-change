import os
import math

import pandas as pd
import traci

SUMO_CONFIG = "citylane.sumocfg"
DEFAULT_SUMO_BINARY = os.environ.get("SUMO_BINARY", "sumo")
STEP_LENGTH = 0.1


def compute_ttc(distance, closing_speed):
    if distance is None:
        return None
    if distance <= 0:
        return None
    if closing_speed is None or closing_speed <= 0:
        return None
    return distance / closing_speed


def get_side_neighbors(lane_id, ego_id, ego_pos, v_ego, eps=2.0):
    result = {
        "precedingId": None,
        "preceding_V": None,
        "preceding_DHW": None,
        "preceding_TTC": None,
        "alongsideId": None,
        "alongside_V": None,
        "alongside_DHW": None,
        "alongside_TTC": None,
        "followingId": None,
        "following_V": None,
        "following_DHW": None,
        "following_TTC": None,
    }

    if lane_id is None:
        return result

    vehs = traci.lane.getLastStepVehicleIDs(lane_id)
    if len(vehs) == 0:
        return result

    front_candidates = []
    back_candidates = []
    along_candidates = []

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
        result["preceding_V"] = v_u
        result["preceding_DHW"] = dhw
        result["preceding_TTC"] = ttc

    if along_candidates:
        along_candidates.sort(key=lambda x: x[0])
        dhw, uid = along_candidates[0]
        v_u = traci.vehicle.getSpeed(uid)
        result["alongsideId"] = uid
        result["alongside_V"] = v_u
        result["alongside_DHW"] = dhw
        result["alongside_TTC"] = None

    if back_candidates:
        back_candidates.sort(key=lambda x: x[0])
        dhw, uid = back_candidates[0]
        v_u = traci.vehicle.getSpeed(uid)
        ttc = compute_ttc(dhw, v_u - v_ego)
        result["followingId"] = uid
        result["following_V"] = v_u
        result["following_DHW"] = dhw
        result["following_TTC"] = ttc

    return result


def main(run_idx: int):
    seed = run_idx
    sumo_cmd = [
        DEFAULT_SUMO_BINARY,
        "-c",
        SUMO_CONFIG,
        "--start",
        "--quit-on-end",
        "--seed",
        str(seed),
    ]
    traci.start(sumo_cmd)

    frame = 0
    prev_vel = {}
    records = []
    vid2int = {}
    next_int_id = 0

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            veh_ids = traci.vehicle.getIDList()

            for vid in veh_ids:
                if vid not in vid2int:
                    vid2int[vid] = next_int_id
                    next_int_id += 1
                int_id = vid2int[vid]

                x, y = traci.vehicle.getPosition(vid)
                v = traci.vehicle.getSpeed(vid)
                angle_deg = traci.vehicle.getAngle(vid)
                angle_rad = angle_deg * math.pi / 180.0

                vx = v * math.cos(angle_rad)
                vy = v * math.sin(angle_rad)

                if vid in prev_vel:
                    vx_prev, vy_prev = prev_vel[vid]
                    ax = (vx - vx_prev) / STEP_LENGTH
                    ay = (vy - vy_prev) / STEP_LENGTH
                else:
                    ax = 0.0
                    ay = 0.0
                prev_vel[vid] = (vx, vy)

                length = traci.vehicle.getLength(vid)
                width = traci.vehicle.getWidth(vid)

                lane_id = traci.vehicle.getLaneID(vid)
                lane_index = traci.vehicle.getLaneIndex(vid)
                lane_pos = traci.vehicle.getLanePosition(vid)

                if "_" in lane_id:
                    edge_id = lane_id.split("_")[0]
                else:
                    edge_id = traci.vehicle.getRoadID(vid)

                frontSightDistance = None
                backSightDistance = None
                dhw = None
                thw = None
                ttc = None
                precedingXVelocity = None
                precedingId = None
                followingId = None

                leader = traci.vehicle.getLeader(vid, 200.0)
                if leader is not None:
                    precedingId = leader[0]
                    frontSightDistance = leader[1]
                    dhw = frontSightDistance
                    v_lead = traci.vehicle.getSpeed(precedingId)
                    precedingXVelocity = v_lead
                    if v > 0 and dhw is not None:
                        thw = dhw / v
                    rel_v = v - v_lead
                    ttc = compute_ttc(dhw, rel_v)

                follower = traci.vehicle.getFollower(vid)
                if follower is not None:
                    followingId = follower[0]
                    backSightDistance = follower[1]

                try:
                    total_lanes = traci.edge.getLaneNumber(edge_id)
                except traci.TraCIException:
                    total_lanes = None

                left_lane_id = None
                right_lane_id = None

                if total_lanes is not None:
                    if lane_index + 1 < total_lanes:
                        left_lane_id = f"{edge_id}_{lane_index + 1}"
                    if lane_index - 1 >= 0:
                        right_lane_id = f"{edge_id}_{lane_index - 1}"

                left_info = get_side_neighbors(left_lane_id, vid, lane_pos, v)
                right_info = get_side_neighbors(right_lane_id, vid, lane_pos, v)

                record = {
                    "frame": frame,
                    "id": int_id,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": length,
                    "xVelocity": vx,
                    "yVelocity": vy,
                    "xAcceleration": ax,
                    "yAcceleration": ay,
                    "frontSightDistance": frontSightDistance,
                    "backSightDistance": backSightDistance,
                    "dhw": dhw,
                    "thw": thw,
                    "ttc": ttc,
                    "precedingXVelocity": precedingXVelocity,
                    "precedingId": vid2int.get(precedingId) if precedingId in vid2int else None,
                    "followingId": vid2int.get(followingId) if followingId in vid2int else None,
                    "leftPrecedingId": vid2int.get(left_info["precedingId"]) if left_info["precedingId"] in vid2int else None,
                    "leftAlongsideId": vid2int.get(left_info["alongsideId"]) if left_info["alongsideId"] in vid2int else None,
                    "leftFollowingId": vid2int.get(left_info["followingId"]) if left_info["followingId"] in vid2int else None,
                    "rightPrecedingId": vid2int.get(right_info["precedingId"]) if right_info["precedingId"] in vid2int else None,
                    "rightAlongsideId": vid2int.get(right_info["alongsideId"]) if right_info["alongsideId"] in vid2int else None,
                    "rightFollowingId": vid2int.get(right_info["followingId"]) if right_info["followingId"] in vid2int else None,
                    "laneName": lane_id,
                    "laneId": lane_index,
                    "leftPreceding_V": left_info["preceding_V"],
                    "leftPreceding_TTC": left_info["preceding_TTC"],
                    "leftPreceding_DHW": left_info["preceding_DHW"],
                    "rightPreceding_V": right_info["preceding_V"],
                    "rightPreceding_TTC": right_info["preceding_TTC"],
                    "rightPreceding_DHW": right_info["preceding_DHW"],
                    "leftAlongside_V": left_info["alongside_V"],
                    "leftAlongside_TTC": left_info["alongside_TTC"],
                    "leftAlongside_DHW": left_info["alongside_DHW"],
                    "rightAlongside_V": right_info["alongside_V"],
                    "rightAlongside_TTC": right_info["alongside_TTC"],
                    "rightAlongside_DHW": right_info["alongside_DHW"],
                    "leftFollowing_V": left_info["following_V"],
                    "leftFollowing_TTC": left_info["following_TTC"],
                    "leftFollowing_DHW": left_info["following_DHW"],
                    "rightFollowing_V": right_info["following_V"],
                    "rightFollowing_TTC": right_info["following_TTC"],
                    "rightFollowing_DHW": right_info["following_DHW"],
                }

                records.append(record)

            frame += 1

    finally:
        traci.close()

    df = pd.DataFrame(records)
    out_name = f"driving_data_city_{run_idx:02d}.csv"
    df.to_csv(out_name, index=False)
    print(f"Saved {out_name}, total records: {len(records)}")


if __name__ == "__main__":
    for i in range(1, 11):
        main(i)
