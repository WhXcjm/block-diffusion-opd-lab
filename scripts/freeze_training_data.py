import argparse
import json

from opd.config import load
from opd.data import freeze_order

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
print(json.dumps(freeze_order(load(args.config)), indent=2))
