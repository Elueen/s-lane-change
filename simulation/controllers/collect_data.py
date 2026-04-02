import traci
import pandas as pd
import math

STEP_LENGTH = 0.1

records = []

def main():
    traci.start(["sumo", "-c", "highway.sumocfg"])

    frame = 0
    prev_vel = {}

    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()

        for vid in traci.vehicle.getIDList():
            x, y = traci.vehicle.getPosition(vid)
            v = traci.vehicle.getSpeed(vid)
            angle = traci.vehicle.getAngle(vid) * math.pi / 180.0

            # velocity decomposition
            vx = v * math.cos(angle)
            vy = v * math.sin(angle)

            # acceleration (x,y)
            if vid in prev_vel:
                px, py = prev_vel[vid]
                ax = (vx - px) / STEP_LENGTH
                ay = (vy - py) / STEP_LENGTH
            else:
                ax = 0
                ay = 0

            prev_vel[vid] = (vx, vy)

            length = traci.vehicle.getLength(vid)
            width = traci.vehicle.getWidth(vid)
            lane = traci.vehicle.getLaneID(vid)

            # 前车（leader）
            lead = traci.vehicle.getLeader(vid, dist=200)
            precedingId = None
            frontSightDistance = None
            precedingXVelocity = None
            dhw = None
            thw = None
            ttc = None

            if lead is not None:
                precedingId = lead[0]
                gap = lead[1]
                frontSightDistance = gap

                v_lead = traci.vehicle.getSpeed(precedingId)
                precedingXVelocity = v_lead

                dhw = gap
                if v > 0:
                    thw = dhw / v

                rel_v = v - v_lead
                if rel_v > 0:
                    ttc = dhw / rel_v

            # 后车（follower）
            foll = traci.vehicle.getFollower(vid)
            followingId = None
            backSightDistance = None
            if foll is not None:
                followingId = foll[0]
                backSightDistance = foll[1]

            # 保存数据
            records.append({
                "frame": frame,
                "id": vid,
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
                "precedingId": precedingId,
                "followingId": followingId,
                "laneId": lane,
            })

        frame += 1

    traci.close()

    df = pd.DataFrame(records)
    df.to_csv("driving_data_basic.csv", index=False)
    print("Saved driving_data_basic.csv")

if __name__ == "__main__":
    main()
