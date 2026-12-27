"""Export the common metric journals; diagnostic timings are opt-in."""
import argparse
import json
from pathlib import Path
from opd.metrics import export_metrics

parser = argparse.ArgumentParser()
parser.add_argument('journals',type=Path,nargs='+')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--include-diagnostics',action='store_true')
args = parser.parse_args()
print(json.dumps(export_metrics(args.journals,args.output,include_diagnostics=args.include_diagnostics),ensure_ascii=False))
