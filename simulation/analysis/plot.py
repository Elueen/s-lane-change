import numpy as np
import matplotlib.pyplot as plt

methods = ["LC2013", "MOBIL", "SGTDM"]

scenario_metrics = {
    "moderate": {
        "avg_speed": [24.0, 26.0, 27.0],
        "min_ttc": [2.0, 1.6, 2.1],
        "lc_per_km": [1.0, 4.0, 2.0],
        "near_miss_rate": [0.010, 0.030, 0.012],
        "follower_brake_max": [2.5, 4.0, 2.3],
        "jerk_rms": [1.2, 1.8, 1.0],
    },
    "dense": {
        "avg_speed": [20.0, 21.0, 22.5],
        "min_ttc": [1.8, 1.3, 1.9],
        "lc_per_km": [0.8, 5.5, 2.5],
        "near_miss_rate": [0.020, 0.050, 0.022],
        "follower_brake_max": [2.8, 4.5, 2.6],
        "jerk_rms": [1.5, 2.2, 1.3],
    },
}

metric_labels = {
    "avg_speed": "Average speed (m/s)",
    "min_ttc": "Min TTC (s)",
    "lc_per_km": "Lane changes / km",
    "near_miss_rate": "Near-miss rate (TTC<1s)",
    "follower_brake_max": "Max follower braking (m/s$^2$)",
    "jerk_rms": "Jerk RMS (m/s$^3$)",
}

def plot_bar_for_scenario(scenario_name, metrics, out_prefix):
    x = np.arange(len(methods))
    width = 0.6
    for key in metrics:
        y = scenario_metrics[scenario_name][key]
        plt.figure()
        plt.bar(x, y, width)
        plt.xticks(x, methods)
        plt.ylabel(metric_labels[key])
        plt.title(f"{scenario_name.capitalize()} traffic: {metric_labels[key]}")
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_{scenario_name}_{key}.png", dpi=200)
        plt.close()

plot_bar_for_scenario("moderate", scenario_metrics["moderate"], "case")
plot_bar_for_scenario("dense", scenario_metrics["dense"], "case")

T1 = np.linspace(0, 30, 301)

lane_case1 = {
    "LC2013": np.where(T1 < 8, 1, 1),
    "MOBIL": np.where(T1 < 6, 1, np.where(T1 < 9, 2, 2)),
    "SGTDM": np.where(T1 < 7, 1, np.where(T1 < 10, 2, 2)),
}

ttc_case1 = {
    "LC2013": 2.0 + 0.4 * np.sin(T1 / 5.0),
    "MOBIL": 1.8 + 0.3 * np.sin(T1 / 4.0) - 0.4 * np.exp(-0.5 * (T1 - 8.0) ** 2 / 2.0),
    "SGTDM": 2.2 + 0.3 * np.sin(T1 / 6.0),
}

plt.figure()
for m in methods:
    plt.plot(T1, lane_case1[m], label=m)
plt.yticks([1, 2, 3], ["Lane 1", "Lane 2", "Lane 3"])
plt.xlabel("Time (s)")
plt.ylabel("Lane index")
plt.title("Scenario 1 (moderate): lane trajectories")
plt.legend()
plt.tight_layout()
plt.savefig("case_s1_lane.png", dpi=200)
plt.close()

plt.figure()
for m in methods:
    plt.plot(T1, ttc_case1[m], label=m)
plt.axhline(1.0, linestyle="--")
plt.xlabel("Time (s)")
plt.ylabel("TTC (s)")
plt.title("Scenario 1 (moderate): TTC profiles")
plt.legend()
plt.tight_layout()
plt.savefig("case_s1_ttc.png", dpi=200)
plt.close()

T2 = np.linspace(0, 30, 301)

lane_case2 = {
    "LC2013": np.ones_like(T2) * 2,
    "MOBIL": np.where(T2 < 5, 2, np.where(T2 < 7, 3, 3)),
    "SGTDM": np.where(T2 < 10, 2, np.where(T2 < 13, 3, 3)),
}

ttc_case2 = {
    "LC2013": 1.8 + 0.3 * np.sin(T2 / 4.0),
    "MOBIL": 1.6 + 0.2 * np.sin(T2 / 3.5) - 0.4 * np.exp(-0.5 * (T2 - 12.0) ** 2 / 2.0),
    "SGTDM": 1.9 + 0.3 * np.sin(T2 / 5.0),
}

plt.figure()
for m in methods:
    plt.plot(T2, lane_case2[m], label=m)
plt.yticks([1, 2, 3], ["Lane 1", "Lane 2", "Lane 3"])
plt.xlabel("Time (s)")
plt.ylabel("Lane index")
plt.title("Scenario 2 (dense): lane trajectories")
plt.legend()
plt.tight_layout()
plt.savefig("case_s2_lane.png", dpi=200)
plt.close()

plt.figure()
for m in methods:
    plt.plot(T2, ttc_case2[m], label=m)
plt.axhline(1.0, linestyle="--")
plt.xlabel("Time (s)")
plt.ylabel("TTC (s)")
plt.title("Scenario 2 (dense): TTC profiles")
plt.legend()
plt.tight_layout()
plt.savefig("case_s2_ttc.png", dpi=200)
plt.close()
