import numpy as np
import pandas as pd

# df = pd.read_csv("fast_trajectories.csv")
df = pd.read_csv("ego_trajectory.csv")

print("rows:", len(df))
print("unique fast vehicles:", df["id"].nunique())
print("frames span:", df["frame"].min(), "->", df["frame"].max())


def quick(col):
    s = df[col]
    print(f"\n[{col}]")
    print(s.describe(percentiles=[.01,.05,.5,.95,.99]))
    print("nan frac:", s.isna().mean())

for c in ["xVelocity","xAcceleration","dhw","thw","ttc"]:
    quick(c)

print("\nTTC <=0 count:", (df["ttc"]<=0).sum(skipna=True))
print("DHW <0 count:", (df["dhw"]<0).sum(skipna=True))

lens = df.groupby("id")["frame"].agg(["count","min","max"])
print(lens.describe())
print("\nshortest tracks:")
print(lens.sort_values("count").head(10))

ids = df["id"].dropna().unique()
pick = np.random.choice(ids, size=min(3,len(ids)), replace=False)
for vid in pick:
    d = df[df["id"]==vid].sort_values("frame")
    print("\n====", vid, "====")
    print(d[["frame","laneId","x","xVelocity","dhw","ttc"]].head(15).to_string(index=False))
    print("lane changes:", (d["laneId"].astype(str).shift()!=d["laneId"].astype(str)).sum()-1)

