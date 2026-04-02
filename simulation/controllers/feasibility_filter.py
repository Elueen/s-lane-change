import os, math, random, argparse, json
from collections import defaultdict

import traci

try:
    import torch
    TORCH_OK = True
except Exception:
    TORCH_OK = False

STEP_LENGTH = 0.1

def compute_ttc(distance, closing_speed):
    if distance is None or distance <= 0:
        return None
    if closing_speed is None or closing_speed <= 0:
        return None
    return distance / closing_speed

def get_side_neighbors(lane_id, ego_id, ego_pos, v_ego, eps=2.0):
    result = {
        "precedingId": None, "preceding_V": None, "preceding_DHW": None, "preceding_TTC": None,
        "alongsideId": None, "alongside_V": None, "alongside_DHW": None, "alongside_TTC": None,
        "followingId": None, "following_V": None, "following_DHW": None, "following_TTC": None,
    }
    if lane_id is None:
        return result
    vehs = traci.lane.getLastStepVehicleIDs(lane_id)
    if not vehs:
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

def lane_change_gate(lane_index, total_lanes, left_info, right_info,
                     ttc_front_th=2.0, ttc_back_th=2.0,
                     dhw_front_th=8.0, dhw_back_th=8.0):
    left_feasible = False
    right_feasible = False

    if total_lanes is not None and lane_index + 1 < total_lanes:
        lf_ttc = left_info["preceding_TTC"]
        lf_dhw = left_info["preceding_DHW"]
        lb_ttc = left_info["following_TTC"]
        lb_dhw = left_info["following_DHW"]

        front_ok = (lf_ttc is None or lf_ttc > ttc_front_th) and (lf_dhw is None or lf_dhw > dhw_front_th)
        back_ok  = (lb_ttc is None or lb_ttc > ttc_back_th)  and (lb_dhw is None or lb_dhw > dhw_back_th)
        left_feasible = front_ok and back_ok

    if total_lanes is not None and lane_index - 1 >= 0:
        rf_ttc = right_info["preceding_TTC"]
        rf_dhw = right_info["preceding_DHW"]
        rb_ttc = right_info["following_TTC"]
        rb_dhw = right_info["following_DHW"]

        front_ok = (rf_ttc is None or rf_ttc > ttc_front_th) and (rf_dhw is None or rf_dhw > dhw_front_th)
        back_ok  = (rb_ttc is None or rb_ttc > ttc_back_th)  and (rb_dhw is None or rb_dhw > dhw_back_th)
        right_feasible = front_ok and back_ok

    if left_feasible:
        return lane_index + 1
    if right_feasible:
        return lane_index - 1
    return None

def apply_lane_change(vid, target_lane_index, duration=2.0):
    try:
        traci.vehicle.changeLane(vid, target_lane_index, duration)
        return True
    except traci.TraCIException:
        return False

class SimpleNNPolicy:
    def __init__(self, model_path=None, device="cpu"):
        self.has_model = False
        self.device = device
        if model_path and TORCH_OK and os.path.exists(model_path):
            self.model = torch.jit.load(model_path, map_location=device)
            self.model.eval()
            self.has_model = True

    def __call__(self, state):
        if self.has_model:
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(x).squeeze(0).cpu().numpy().tolist()
            a = int(max(range(len(logits)), key=lambda i: logits[i]))
            return ["L", "K", "R"][a]
        v_ego, dhw, rel_v = state[0], state[1], state[2]
        if dhw is not None and dhw < 15 and rel_v > 0.5:
            return "L" if random.random() < 0.7 else "R"
        return "K"

def build_state(v_ego, dhw, rel_v):
    if dhw is None:
        dhw_val = 1e3
    else:
        dhw_val = float(dhw)
    return [float(v_ego), dhw_val, float(rel_v)]

def run_episode(sumo_binary, sumocfg, seed=0, use_gate=True, max_steps=None, nn_model=None):
    cmd = [sumo_binary, "-c", sumocfg, "--start", "--quit-on-end", "--seed", str(seed)]
    traci.start(cmd)

    nn_policy = SimpleNNPolicy(nn_model)

    prev_lane_index = {}
    metrics = {
        "collisions": 0,
        "near_miss": 0,
        "hard_brake_neighbors": 0,
        "gate_actions": 0,
        "nn_actions": 0,
        "lane_changes": 0,
        "steps": 0,
        "vehicles_seen": 0,
    }

    seen_vehicles = set()
    step = 0

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            veh_ids = traci.vehicle.getIDList()
            metrics["vehicles_seen"] += len(veh_ids)
            for vid in veh_ids:
                seen_vehicles.add(vid)

                lane_id = traci.vehicle.getLaneID(vid)
                lane_index = traci.vehicle.getLaneIndex(vid)
                lane_pos = traci.vehicle.getLanePosition(vid)
                v = traci.vehicle.getSpeed(vid)

                if "_" in lane_id:
                    edge_id = lane_id.split("_")[0]
                else:
                    edge_id = traci.vehicle.getRoadID(vid)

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

                leader = traci.vehicle.getLeader(vid, 200.0)
                dhw = None
                rel_v = 0.0
                ttc = None
                if leader is not None:
                    lead_id, gap = leader
                    dhw = gap
                    v_lead = traci.vehicle.getSpeed(lead_id)
                    rel_v = v - v_lead
                    ttc = compute_ttc(dhw, rel_v)
                    if ttc is not None and ttc < 1.5:
                        metrics["near_miss"] += 1

                if use_gate:
                    target_lane = lane_change_gate(
                        lane_index, total_lanes, left_info, right_info,
                        ttc_front_th=2.0, ttc_back_th=2.0,
                        dhw_front_th=8.0, dhw_back_th=8.0
                    )
                    if target_lane is not None:
                        ok = apply_lane_change(vid, target_lane)
                        if ok:
                            metrics["gate_actions"] += 1
                else:
                    state = build_state(v, dhw, rel_v)
                    action = nn_policy(state)
                    metrics["nn_actions"] += 1
                    if action == "L" and total_lanes is not None and lane_index + 1 < total_lanes:
                        apply_lane_change(vid, lane_index + 1)
                    elif action == "R" and total_lanes is not None and lane_index - 1 >= 0:
                        apply_lane_change(vid, lane_index - 1)

                if vid in prev_lane_index and prev_lane_index[vid] != lane_index:
                    metrics["lane_changes"] += 1
                prev_lane_index[vid] = lane_index

                neigh_ids = [
                    left_info["precedingId"], left_info["alongsideId"], left_info["followingId"],
                    right_info["precedingId"], right_info["alongsideId"], right_info["followingId"]
                ]
                for nid in neigh_ids:
                    if nid is None:
                        continue
                    try:
                        a_n = traci.vehicle.getAcceleration(nid)
                        if a_n < -3.0:
                            metrics["hard_brake_neighbors"] += 1
                    except traci.TraCIException:
                        pass

            col_list = traci.simulation.getCollidingVehiclesIDList()
            if col_list:
                metrics["collisions"] += len(col_list)

            metrics["steps"] += 1
            step += 1
            if max_steps is not None and step >= max_steps:
                break
    finally:
        traci.close()

    metrics["unique_vehicles"] = len(seen_vehicles)
    return metrics

def pretty_compare(m0, m1):
    keys = sorted(set(m0.keys()) | set(m1.keys()))
    lines = []
    for k in keys:
        v0 = m0.get(k, None)
        v1 = m1.get(k, None)
        if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
            if v0 == 0:
                diff = "inf" if v1 != 0 else "0"
            else:
                diff = f"{(v1 - v0) / v0 * 100:.1f}%"
        else:
            diff = ""
        lines.append((k, v0, v1, diff))
    return lines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumocfg", default="citylane.sumocfg")
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--nn_model", default=None)
    args = ap.parse_args()

    random.seed(args.seed)

    m_gate = run_episode(args.sumo, args.sumocfg, seed=args.seed, use_gate=True, max_steps=args.max_steps, nn_model=args.nn_model)
    m_nogate = run_episode(args.sumo, args.sumocfg, seed=args.seed, use_gate=False, max_steps=args.max_steps, nn_model=args.nn_model)

    print("WITH_GATE")
    print(json.dumps(m_gate, indent=2))
    print("NO_GATE")
    print(json.dumps(m_nogate, indent=2))
    print("DIFF_NO_GATE_MINUS_GATE")
    for k, v_gate, v_nogate, diff in pretty_compare(m_gate, m_nogate):
        print(f"{k}: {v_gate} -> {v_nogate}  ({diff})")

if __name__ == "__main__":
    main()
