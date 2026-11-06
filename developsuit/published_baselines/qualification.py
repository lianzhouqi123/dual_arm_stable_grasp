"""Print fail-closed qualification status; never starts an unqualified rollout."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request-phase-d', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[2]/'results/p7_c0_published_baseline_qualification_v1/qualification_gate.json'
    if not path.is_file():
        raise SystemExit('Qualification ledger missing; run audits before requesting any rollout')
    result = json.loads(path.read_text())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.request_phase_d:
        raise SystemExit('Phase D refused: Liu K, Zeng Ko/passive-base interfaces and Phase C qualification are unresolved')


if __name__ == '__main__':
    main()
