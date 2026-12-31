import os

from MultiMediaOutput import METRICS


def init_filesystem(run):
	os.makedirs(f"Models/{run}", exist_ok=True)
	for metric in METRICS:
		os.makedirs(f"Outputs/{run}/images/{metric}", exist_ok=True)
		path = f"Outputs/{run}/{metric}.csv"
		if not os.path.exists(path):
			with open(path, "w") as f:
				f.write(f"phase,{metric}\n")
