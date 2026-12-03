import numpy as np

values = np.array([1, 2, 2, 3, 7, 8, 9, 15])
edges = np.array([0, 5, 10, 20])   # buckets: 0-5, 5-10, 10-20

counts, _ = np.histogram(values, bins=edges)
print(counts)