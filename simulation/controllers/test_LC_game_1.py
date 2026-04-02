import os, math, argparse, random, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import traci

STEP_LENGTH = 0.1

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks.append(nn.Linear(d, hidden))
            blocks.append(nn.SiLU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            d = hidden
        blocks.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)

class QRELayer(nn.Module):
    def __init__(self, iters=40, adv_clip=5.0):
        super().__init__()
        self.iters = iters
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.adv_clip = adv_clip

    def forward(self, A):
        temp = torch.exp(self.log_temp).clamp(1e-3, 100.0)
        A = torch.tanh(A / self.adv_clip) * self.adv_clip
        p = torch.full_like(A, 1/3)
        for _ in range(self.iters):
            u = A - temp * torch.log(p + 1e-8)
            p = torch.softmax(u / temp, dim=-1)
        return p

class LCGameNet(nn.Module):
    def __init__(self, x_dim=14):
        super().__init__()
        self.enc_n = MLP(x_dim, 64, hidden=64, layers=2)
        self.enc_r = MLP(x_dim, 64, hidden=64, layers=2)
        self.head_S = MLP(128, 1, hidden=64, layers=2)
        self.head_C = MLP(128, 1, hidden=64, layers=2)
        self.qre = QRELayer(iters=40, adv_clip=5.0)

    def forward(self, Xn, Xr):
        h = torch.cat([self.enc_n(Xn), self.enc_r(Xr)], dim=-1)
        S = self.head_S(h)
        C = self.head_C(h)
        A_L = S + C
        A_R = S + C
        A_K = torch.zeros_like(A_L)
        A = torch.cat([A_L, A_R, A_K], dim=-1)
        p_all = self.qre(A)
        return {"S": S, "C": C, "A": A, "p_all": p_all, "p": p_all[:, 0:1]}

def compute_ttc(distance, closing_speed):
    if distance is None or distance <= 0:
        return None
    if closing_speed is None or closing_speed <= 0:
        return None
    return float(distance) / float(closing_speed)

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

def get_lr_side_info(ego_id, side="left", dist=200.0):
    result = {
        "precedingId": None, "preceding_V": None, "preceding_DHW": None, "preceding_TTC": None,
        "followingId": None, "following_V": None, "following_DHW": None, "following_TTC": None,
    }
    try:
        v_e = float(traci.vehicle.getSpeed(ego_id))
    except traci.TraCIException:
        return result

    if side == "left":
        leaders = traci.vehicle.getLeftLeaders(ego_id, dist)
        followers = traci.vehicle.getLeftFollowers(ego_id, dist)
    else:
        leaders = traci.vehicle.getRightLeaders(ego_id, dist)
        followers = traci.vehicle.getRightFollowers(ego_id, dist)

    if leaders:
        lid, gap = min(leaders, key=lambda x: x[1])
        try:
            v_l = float(traci.vehicle.getSpeed(lid))
        except traci.TraCIException:
            v_l = None
        result["precedingId"] = lid
        result["preceding_V"] = v_l
        result["preceding_DHW"] = float(gap)
        result["preceding_TTC"] = compute_ttc(float(gap), v_e - (v_l if v_l is not None else v_e))

    if followers:
        fid, gap = min(followers, key=lambda x: x[1])
        try:
            v_f = float(traci.vehicle.getSpeed(fid))
        except traci.TraCIException:
            v_f = None
        result["followingId"] = fid
        result["following_V"] = v_f
        result["following_DHW"] = float(gap)
        result["following_TTC"] = compute_ttc(float(gap), (v_f if v_f is not None else v_e) - v_e)

    return result

def build_feature_vector(v_e, leader, side_info, lane_w=3.7):
    v_c, ttc_c, dhw_c, has_c = 0.0, 0.0, 0.0, 0.0
    if leader is not None:
        lead_id, gap = leader
        v_c = float(traci.vehicle.getSpeed(lead_id))
        dhw_c = float(gap)
        rel_v = float(v_e - v_c)
        ttc_c = compute_ttc(dhw_c, rel_v) or 0.0
        has_c = 1.0
    v_f = side_info["preceding_V"] or 0.0
    ttc_f = side_info["preceding_TTC"] or 0.0
    dhw_f = side_info["preceding_DHW"] or 0.0
    v_r = side_info["following_V"] or 0.0
    ttc_r = side_info["following_TTC"] or 0.0
    dhw_r = side_info["following_DHW"] or 0.0
    has_f = 1.0 if side_info["precedingId"] is not None else 0.0
    has_r = 1.0 if side_info["followingId"] is not None else 0.0
    X_raw = np.array([v_e, v_c, ttc_c, dhw_c,
                      v_f, ttc_f, dhw_f,
                      v_r, ttc_r, dhw_r,
                      has_c, has_f, has_r, lane_w], dtype=np.float32)
    return np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

def lane_safe(front_ttc, front_dhw, back_ttc, back_dhw,
              ttc_front_th=2.0, ttc_back_th=2.0, dhw_front_th=8.0, dhw_back_th=8.0):
    front_ok = (front_ttc is None or front_ttc > ttc_front_th) and (front_dhw is None or front_dhw > dhw_front_th)
    back_ok = (back_ttc is None or back_ttc > ttc_back_th) and (back_dhw is None or back_dhw > dhw_back_th)
    return front_ok and back_ok

def apply_lane_change(vid, target_lane_index, duration=1.0):
    try:
        traci.vehicle.changeLane(vid, target_lane_index, duration)
        return True
    except traci.TraCIException:
        return False

def load_mu_std(stats_path):
    ext = os.path.splitext(stats_path)[1].lower()
    if ext in [".json", ".txt"]:
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                j = json.load(f)
        except UnicodeDecodeError:
            with open(stats_path, "r", encoding="latin-1") as f:
                j = json.load(f)
        mu = np.array(j["mu"], dtype=np.float32)
        std = np.array(j["std"], dtype=np.float32)
    elif ext == ".npz":
        z = np.load(stats_path)
        mu = np.array(z["mu"], dtype=np.float32)
        std = np.array(z["std"], dtype=np.float32)
    elif ext == ".npy":
        arr = np.load(stats_path, allow_pickle=True)
        d = arr.item()
        mu = np.array(d["mu"], dtype=np.float32)
        std = np.array(d["std"], dtype=np.float32)
    elif ext in [".pt", ".pth", ".pkl"]:
        d = torch.load(stats_path, map_location="cpu", weights_only=True)
        mu = np.array(d["mu"], dtype=np.float32)
        std = np.array(d["std"], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported stats format: {ext}")
    std = np.where(std < 1e-6, 1.0, std)
    return mu, std

def load_model(ckpt, device="cpu"):
    m = LCGameNet(x_dim=14).to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m

def make_fast_and_ego(vid, fast_max_speed, fast_accel, fast_decel, fast_tau):
    try:
        traci.vehicle.setMaxSpeed(vid, fast_max_speed)
    except traci.TraCIException:
        pass
    try:
        traci.vehicle.setAccel(vid, fast_accel)
    except traci.TraCIException:
        pass
    try:
        traci.vehicle.setDecel(vid, fast_decel)
    except traci.TraCIException:
        pass
    try:
        traci.vehicle.setTau(vid, fast_tau)
    except traci.TraCIException:
        pass
    try:
        traci.vehicle.setLaneChangeMode(vid, 0)
    except traci.TraCIException:
        pass

def update_pending_state(ego_id, now, lane_id, lane_index, pending, dwell_time, timeout):
    if pending["target"] is None:
        return pending, False
    if lane_id is None or lane_id == "" or lane_id.startswith(":"):
        return pending, False
    if now - pending["start_time"] > timeout:
        pending["target"] = None
        pending["start_time"] = None
        pending["entered_time"] = None
        return pending, False
    if lane_index == pending["target"]:
        if pending["entered_time"] is None:
            pending["entered_time"] = now
            return pending, False
        if now - pending["entered_time"] >= dwell_time:
            pending["target"] = None
            pending["start_time"] = None
            pending["entered_time"] = None
            return pending, True
    else:
        pending["entered_time"] = None
    return pending, False

def run(sumo_binary, sumocfg, ckpt, stats, out_csv,
        seed=0, thr_e=0.5, min_interval=2.0, max_steps=None,
        num_ego=1, select_after_time=0.0,
        fast_max_speed=33.0, fast_accel=3.0, fast_decel=4.5, fast_tau=0.6,
        dwell_time=1.0, pending_timeout=6.0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ckpt, device=device)
    mu, std = load_mu_std(stats)

    cmd = [sumo_binary, "-c", sumocfg, "--start", "--quit-on-end", "--seed", str(seed)]
    traci.start(cmd)

    ego_ids = []
    ego_last_complete = {}
    ego_pending = {}
    prev_lane_index = {}
    metrics = {"lane_changes": 0, "frames": 0, "left_attempts": 0, "right_attempts": 0}
    frame_idx = 0
    records = []

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            now = traci.simulation.getTime()

            departed = traci.simulation.getDepartedIDList()
            if now >= select_after_time:
                for vid in departed:
                    if len(ego_ids) >= num_ego:
                        break
                    if vid in ego_ids:
                        continue
                    ego_ids.append(vid)
                    ego_last_complete[vid] = -1e9
                    ego_pending[vid] = {"target": None, "start_time": None, "entered_time": None}
                    make_fast_and_ego(vid, fast_max_speed, fast_accel, fast_decel, fast_tau)

            for ego_id in list(ego_ids):
                if ego_id not in traci.vehicle.getIDList():
                    continue

                lane_id = traci.vehicle.getLaneID(ego_id)
                if lane_id is None or lane_id == "" or lane_id.startswith(":"):
                    continue

                lane_index = traci.vehicle.getLaneIndex(ego_id)
                v_e = float(traci.vehicle.getSpeed(ego_id))

                ego_pending[ego_id], completed = update_pending_state(
                    ego_id, now, lane_id, lane_index,
                    ego_pending[ego_id], dwell_time, pending_timeout
                )
                if completed:
                    metrics["lane_changes"] += 1
                    ego_last_complete[ego_id] = now

                edge_id = traci.lane.getEdgeID(lane_id)
                if edge_id is None or edge_id == "" or edge_id.startswith(":"):
                    continue

                total_lanes = traci.edge.getLaneNumber(edge_id)
                left_lane_id = f"{edge_id}_{lane_index+1}" if lane_index + 1 < total_lanes else None
                right_lane_id = f"{edge_id}_{lane_index-1}" if lane_index - 1 >= 0 else None

                left_info = get_lr_side_info(ego_id, side="left", dist=200.0)
                right_info = get_lr_side_info(ego_id, side="right", dist=200.0)

                leader = traci.vehicle.getLeader(ego_id, 200.0)
                if leader is not None:
                    lead_id, gap = leader
                    v_lead = float(traci.vehicle.getSpeed(lead_id))
                    dhw = float(gap)
                    ttc = compute_ttc(dhw, v_e - v_lead)
                    thw = dhw / max(v_e, 1e-3)
                    precedingId = lead_id
                    precedingXVelocity = v_lead
                else:
                    precedingId, precedingXVelocity, dhw, ttc, thw = None, None, None, None, None

                follower = get_follower_same_lane(ego_id, 200.0)
                followingId = follower[0] if follower else None

                no_pending = ego_pending[ego_id]["target"] is None
                interval_ok = (now - ego_last_complete[ego_id]) >= min_interval
                can_request = no_pending and interval_ok

                if can_request:
                    X_raw_L = build_feature_vector(v_e, leader, left_info)
                    X_raw_R = build_feature_vector(v_e, leader, right_info)

                    Xn_L = np.nan_to_num((X_raw_L - mu) / std, nan=0.0, posinf=0.0, neginf=0.0)
                    Xn_R = np.nan_to_num((X_raw_R - mu) / std, nan=0.0, posinf=0.0, neginf=0.0)

                    Xn_L_t = torch.from_numpy(Xn_L).unsqueeze(0).to(device)
                    Xr_L_t = torch.from_numpy(X_raw_L).unsqueeze(0).to(device)
                    Xn_R_t = torch.from_numpy(Xn_R).unsqueeze(0).to(device)
                    Xr_R_t = torch.from_numpy(X_raw_R).unsqueeze(0).to(device)

                    with torch.no_grad():
                        out_L = model(Xn_L_t, Xr_L_t)
                        out_R = model(Xn_R_t, Xr_R_t)

                    p_left = float(out_L["p"].item())
                    p_right = float(out_R["p"].item())
                    if not np.isfinite(p_left): p_left = 0.0
                    if not np.isfinite(p_right): p_right = 0.0

                    left_safe = left_lane_id is not None and lane_safe(
                        left_info["preceding_TTC"], left_info["preceding_DHW"],
                        left_info["following_TTC"], left_info["following_DHW"]
                    )
                    right_safe = right_lane_id is not None and lane_safe(
                        right_info["preceding_TTC"], right_info["preceding_DHW"],
                        right_info["following_TTC"], right_info["following_DHW"]
                    )

                    action = "K"
                    if left_safe and right_safe:
                        probs = np.array([p_left, p_right, max(0.0, 1.0 - p_left - p_right)], dtype=np.float32)
                        if probs.sum() > 1e-6:
                            probs = probs / probs.sum()
                            action = np.random.choice(["L", "R", "K"], p=probs)
                    elif left_safe:
                        if p_left >= thr_e * 0.5:
                            action = "L" if np.random.rand() < p_left else "K"
                    elif right_safe:
                        if p_right >= thr_e * 0.5:
                            action = "R" if np.random.rand() < p_right else "K"

                    if action == "L" and left_lane_id is not None:
                        ok = apply_lane_change(ego_id, lane_index + 1, duration=pending_timeout)
                        if ok:
                            metrics["left_attempts"] += 1
                            ego_pending[ego_id]["target"] = lane_index + 1
                            ego_pending[ego_id]["start_time"] = now
                            ego_pending[ego_id]["entered_time"] = None
                    elif action == "R" and right_lane_id is not None:
                        ok = apply_lane_change(ego_id, lane_index - 1, duration=pending_timeout)
                        if ok:
                            metrics["right_attempts"] += 1
                            ego_pending[ego_id]["target"] = lane_index - 1
                            ego_pending[ego_id]["start_time"] = now
                            ego_pending[ego_id]["entered_time"] = None

                pos_xy = traci.vehicle.getPosition(ego_id)
                x, y = float(pos_xy[0]), float(pos_xy[1])
                length = float(traci.vehicle.getLength(ego_id))
                width = float(traci.vehicle.getWidth(ego_id))
                a_e = float(traci.vehicle.getAcceleration(ego_id))

                rec = {
                    "frame": frame_idx,
                    "id": ego_id,
                    "x": x, "y": y,
                    "width": width, "height": length,
                    "xVelocity": v_e, "yVelocity": 0.0,
                    "xAcceleration": a_e, "yAcceleration": 0.0,
                    "dhw": dhw, "thw": thw, "ttc": ttc,
                    "precedingXVelocity": precedingXVelocity,
                    "precedingId": precedingId,
                    "followingId": followingId,
                    "leftPrecedingId": left_info["precedingId"],
                    "leftFollowingId": left_info["followingId"],
                    "rightPrecedingId": right_info["precedingId"],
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
                    "pending_target_lane": ego_pending[ego_id]["target"],
                    "pending_start_time": ego_pending[ego_id]["start_time"],
                }
                records.append(rec)

                prev_lane_index[ego_id] = lane_index
                metrics["frames"] += 1

            frame_idx += 1
            if max_steps is not None and frame_idx >= max_steps:
                break

    finally:
        traci.close()

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"saved {out_csv}, rows={len(df)}, egos={len(ego_ids)}")
    print(json.dumps(metrics, indent=2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out_csv", default="ego_trajectory.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr_e", type=float, default=0.5)
    ap.add_argument("--min_interval", type=float, default=2.0)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--num_ego", type=int, default=1)
    ap.add_argument("--select_after_time", type=float, default=0.0)
    ap.add_argument("--fast_max_speed", type=float, default=33.0)
    ap.add_argument("--fast_accel", type=float, default=3.0)
    ap.add_argument("--fast_decel", type=float, default=4.5)
    ap.add_argument("--fast_tau", type=float, default=0.6)
    ap.add_argument("--dwell_time", type=float, default=1.0)
    ap.add_argument("--pending_timeout", type=float, default=6.0)
    args = ap.parse_args()

    run(args.sumo, args.sumocfg, args.ckpt, args.stats, args.out_csv,
        seed=args.seed, thr_e=args.thr_e, min_interval=args.min_interval,
        max_steps=args.max_steps, num_ego=args.num_ego, select_after_time=args.select_after_time,
        fast_max_speed=args.fast_max_speed, fast_accel=args.fast_accel,
        fast_decel=args.fast_decel, fast_tau=args.fast_tau,
        dwell_time=args.dwell_time, pending_timeout=args.pending_timeout)


if __name__ == "__main__":
    main()
