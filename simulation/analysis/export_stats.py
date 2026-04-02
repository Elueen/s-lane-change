import numpy as np
from test_LC_game_5 import LCEpisodeDataset

ds = LCEpisodeDataset("episodes_1.csv", normalize=True)
np.savez("lc_stats.npz", mu=ds.mu, std=ds.std)
print("saved lc_stats.npz")
