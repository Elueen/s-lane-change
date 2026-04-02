import os
import argparse
import random
import numpy as np
import pandas as pd
import traci

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def idm_accel(v, s, v_lead, v0=33.33, T=1.5, s0=2.0, a_max=1.5, b=3.0):
    if s is None or s <= 0:
        return 0.0
    dv = v - max(v_lead, 0.0)
    s_star = s0 + max(0.0, v * T + v * dv / (2.0 * max(b, 1e-3)))
    term = s_star / max(s, 1e-3)
    acc = a_max * (1.0 - (v / max(v0, 1e-3)) ** 4 - term * term)
    return acc

def get_leader_follower(edge_id, lane_idx, ego_id, ego_pos, search_dist=200.0):
    leader_id, leader_gap, leader_v = None, None, None
    follower_id, follower_gap, follower_v = None, None, None
    if edge_id is None or edge_id == "":
        return leader_id, leader_gap, leader_v, follower_id, follower_gap, follower_v
    lane_id = f"{edge_id}_{lane_idx}"
    try:
        vehs = traci.lane.getLastStepVehicleIDs(lane_id)
    except traci.TraCIException:
        return leader_id, leader_gap, leader_v, follower_id, follower_gap, follower_v

    front_cands, back_cands = [], []
    for vid in vehs:
        if vid == ego_id:
            continue
        pos = traci.vehicle.getLanePosition(vid)
        delta = pos - ego_pos
        if delta >= 0:
            if delta <= search_dist:
                front_cands.append((delta, vid))
        else:
            if -delta <= search_dist:
                back_cands.append((-delta, vid))

    if front_cands:
        front_cands.sort(key=lambda x: x[0])
        leader_gap, leader_id = front_cands[0]
        leader_gap = float(leader_gap)
        leader_v = float(traci.vehicle.getSpeed(leader_id))
    if back_cands:
        back_cands.sort(key=lambda x: x[0])
        follower_gap, follower_id = back_cands[0]
        follower_gap = float(follower_gap)
        follower_v = float(traci.vehicle.getSpeed(follower_id))

    return leader_id, leader_gap, leader_v, follower_id, follower_gap, follower_v

def compute_ttc(dhw, v_ego, v_lead):
    if dhw is None or dhw <= 0:
        return np.nan
    closing = v_ego - v_lead
    if closing <= 0:
        return np.nan
    return dhw / closing

def mobil_decision(vid,
                   politeness=0.3,
                   a_thr=0.1,
                   b_safe=3.0,
                   v0=33.33,
                   T=1.5,
                   s0=2.0,
                   a_max=1.5,
                   b_idm=3.0,
                   dwell_time=2.0,
                   state=None):
    if state is None:
        state = {}
    pending_lane = state.get("pending_lane", None)
    pending_until = state.get("pending_until", -1.0)
    last_lane = state.get("last_lane", None)
    now = traci.simulation.getTime()

    try:
        lane_id = traci.vehicle.getLaneID(vid)
    except traci.TraCIException:
        return None, state
    if lane_id is None or lane_id == "" or lane_id.startswith(":"):
        return None, state

    edge_id = traci.lane.getEdgeID(lane_id)
    if edge_id is None or edge_id == "" or edge_id.startswith(":"):
        return None, state

    lane_idx = traci.vehicle.getLaneIndex(vid)
    ego_pos = traci.vehicle.getLanePosition(vid)
    v_e = float(traci.vehicle.getSpeed(vid))

    if last_lane is None:
        last_lane = lane_idx

    # 正在 pending 的时候不发起新的请求
    if pending_lane is not None:
        if lane_idx == pending_lane:
            if now >= pending_until:
                pending_lane = None
                last_lane = lane_idx
        state["pending_lane"] = pending_lane
        state["pending_until"] = pending_until
        state["last_lane"] = last_lane
        return None, state

    try:
        n_lanes = traci.edge.getLaneNumber(edge_id)
    except traci.TraCIException:
        return None, state

    left_idx = lane_idx + 1 if lane_idx + 1 < n_lanes else None
    right_idx = lane_idx - 1 if lane_idx - 1 >= 0 else None

    cur_lead_id, cur_gap, cur_v_lead, cur_f_id, cur_gap_back, cur_v_back = \
        get_leader_follower(edge_id, lane_idx, vid, ego_pos)

    a_ego_old = idm_accel(
        v_e,
        cur_gap if cur_gap is not None else 1e6,
        cur_v_lead if cur_v_lead is not None else v_e,
        v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
    )

    a_f_old = None
    if cur_f_id is not None and cur_gap_back is not None:
        a_f_old = idm_accel(
            cur_v_back,
            cur_gap_back,
            v_e,
            v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
        )

    def eval_target(tgt_idx):
        if tgt_idx is None:
            return None
        lead_id, gap_lead, v_lead, fol_id, gap_fol, v_fol = \
            get_leader_follower(edge_id, tgt_idx, vid, ego_pos)

        a_ego_new = idm_accel(
            v_e,
            gap_lead if gap_lead is not None else 1e6,
            v_lead if v_lead is not None else v_e,
            v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
        )

        a_new_f_old = None
        a_new_f_new = None
        if fol_id is not None and gap_fol is not None:
            a_new_f_old = idm_accel(
                v_fol,
                gap_fol,
                v_lead if v_lead is not None else v_fol,
                v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
            )
            a_new_f_new = idm_accel(
                v_fol,
                gap_fol - v_e * 0.1,
                v_e,
                v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
            )

        # 安全条件：新车道后车不能急刹
        if a_new_f_new is not None and a_new_f_new < -b_safe:
            return None

        delta_ego = a_ego_new - a_ego_old

        delta_new_f = 0.0
        if a_new_f_old is not None and a_new_f_new is not None:
            delta_new_f = a_new_f_new - a_new_f_old

        delta_old_f = 0.0
        if a_f_old is not None:
            a_f_new = idm_accel(
                cur_v_back,
                cur_gap_back + v_e * 0.1,
                cur_v_lead if cur_v_lead is not None else cur_v_back,
                v0=v0, T=T, s0=s0, a_max=a_max, b=b_idm
            )
            delta_old_f = a_f_new - a_f_old

        incentive = delta_ego + politeness * (delta_new_f + delta_old_f)
        if incentive > a_thr:
            return incentive
        return None

    g_left = eval_target(left_idx) if left_idx is not None else None
    g_right = eval_target(right_idx) if right_idx is not None else None

    chosen = None
    if g_left is None and g_right is None:
        chosen = None
    elif g_left is not None and (g_right is None or g_left >= g_right):
        chosen = left_idx
    elif g_right is not None:
        chosen = right_idx

    if chosen is not None and chosen != lane_idx:
        pending_lane = chosen
        pending_until = now + dwell_time

    state["pending_lane"] = pending_lane
    state["pending_until"] = pending_until
    state["last_lane"] = last_lane

    return chosen, state

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=5000)
    ap.add_argument("--dwell_time", type=float, default=2.0)
    ap.add_argument("--politeness", type=float, default=0.3)
    ap.add_argument("--a_thr", type=float, default=0.1)
    ap.add_argument("--b_safe", type=float, default=3.0)
    ap.add_argument("--fast_type", default="car_fast")
    ap.add_argument("--out_csv", default="mobil_fast_trajectories.csv")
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

    state_map = {}      # vid -> MOBIL 状态
    last_lane_idx = {}  # vid -> 上一帧 laneIndex

    total_lane_changes = 0
    total_left_attempts = 0
    total_right_attempts = 0
    frame = 0
    records = []

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()

            vehs = traci.vehicle.getIDList()

            for vid in vehs:
                try:
                    vtype = traci.vehicle.getTypeID(vid)
                except traci.TraCIException:
                    continue
                if vtype != args.fast_type:
                    continue

                # 当前 lane（用于 attempt 方向）
                try:
                    lane_before = traci.vehicle.getLaneIndex(vid)
                except traci.TraCIException:
                    continue

                st = state_map.get(vid, {})
                tgt_lane, st = mobil_decision(
                    vid,
                    politeness=args.politeness,
                    a_thr=args.a_thr,
                    b_safe=args.b_safe,
                    dwell_time=args.dwell_time,
                    state=st
                )
                state_map[vid] = st

                if tgt_lane is not None and tgt_lane != lane_before:
                    traci.vehicle.changeLane(
                        vid,
                        int(tgt_lane),
                        int(args.dwell_time * 10)
                    )
                    if tgt_lane > lane_before:
                        total_left_attempts += 1
                    elif tgt_lane < lane_before:
                        total_right_attempts += 1

                # 统计 lane change（跨时间）
                try:
                    lane_now = traci.vehicle.getLaneIndex(vid)
                except traci.TraCIException:
                    continue

                prev_lane = last_lane_idx.get(vid, None)
                if prev_lane is not None and lane_now is not None and lane_now != prev_lane:
                    total_lane_changes += 1
                last_lane_idx[vid] = lane_now

                # 记录轨迹：frame, id, laneId, xVelocity, xAcceleration, ttc, dhw
                try:
                    lane_id = traci.vehicle.getLaneID(vid)
                    v = float(traci.vehicle.getSpeed(vid))
                    try:
                        a = float(traci.vehicle.getAcceleration(vid))
                    except traci.TraCIException:
                        a = 0.0
                    pos = traci.vehicle.getLanePosition(vid)
                    edge_id = traci.lane.getEdgeID(lane_id)
                except traci.TraCIException:
                    continue

                lead_id, gap, v_lead, _, _, _ = get_leader_follower(
                    edge_id,
                    lane_now,
                    vid,
                    pos
                )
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

    print(f"[RESULT] fast_type={args.fast_type}")
    print(f"[RESULT] lane_changes={total_lane_changes} "
          f"left_attempts={total_left_attempts} right_attempts={total_right_attempts}")

    if records:
        df = pd.DataFrame(records)
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"[INFO] saved trajectories to {args.out_csv}, rows={len(df)}")
    else:
        print("[WARN] no fast vehicle records, csv not written")


if __name__ == "__main__":
    main()
