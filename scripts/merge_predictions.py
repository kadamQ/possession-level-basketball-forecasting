from __future__ import annotations
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True)
parser.add_argument("--mc", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

base = pd.read_csv(args.baseline)
mc = pd.read_csv(args.mc)
merged = base.merge(mc, on=["date", "home_team", "visitor_team"], how="left")
merged.to_csv(args.output, index=False)
print(f"Written: {args.output}")
