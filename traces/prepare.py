"""Extract timing inputs from user-supplied logs."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

import numpy as np


COOLING = re.compile(
    r"^(\S+ \S+)<\d+>:([^:]+):INFO - Waiting for hotplate to cool down: "
    r"([0-9.]+) C / ([0-9.]+) C"
)
CONFIRMATION = re.compile(
    r"^(\S+ \S+)<\d+>:([^:]+):INFO - Temperature is now below "
    r"([0-9.]+) degrees Celsius\."
)


def write_result(output_dir, name, data):
    output = Path(output_dir).resolve()
    repository = Path(__file__).resolve().parents[1]
    if output == repository or repository in output.parents:
        raise ValueError("Choose an output directory outside the source checkout.")
    output.mkdir(parents=True, exist_ok=True)
    target = output / name
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with target.open("x", encoding="utf-8") as handle:
        handle.write(content)
    print(target)


def extract_robot(database, minimum_route_count=3):
    path = Path(database).resolve(strict=True)
    processing = defaultdict(list)
    transfers = defaultdict(list)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        records = connection.execute(
            """SELECT cmd_type, cmd, "metadata$plate_id", "metadata$step_desc", t0, t
               FROM CommandState WHERE state = 'completed' ORDER BY t0, id"""
        )
        for row in records:
            kind = row["cmd_type"]
            command = json.loads(row["cmd"])
            plate, step = row["metadata$plate_id"], row["metadata$step_desc"]
            start, end = row["t0"], row["t"]
            if kind == "RobotarmCmd":
                route, _, phase = command["program_name"].rpartition(" ")
                if "-to-" in route and phase in ("prep", "transfer", "return"):
                    transfers[plate, step, route].append((phase, start, end))
            elif kind in ("BiotekCmd", "BlueCmd") and plate and command.get("action") in ("Run", "RunValidated"):
                processing[command["protocol_path"]].append(end - start)

    services = defaultdict(list)
    for (_, _, route), stages in transfers.items():
        by_phase = {phase: (start, end) for phase, start, end in stages}
        if len(stages) != 3 or by_phase.keys() != {"prep", "transfer", "return"}:
            continue
        prep, transfer, back = [by_phase[key] for key in ("prep", "transfer", "return")]
        if prep[1] > transfer[0] + 1e-8 or transfer[1] > back[0] + 1e-8:
            raise ValueError("A complete transfer has overlapping or out-of-order phases.")
        services[route].append(sum(end - start for _, start, end in stages))

    processing = dict(sorted(processing.items()))
    service = dict(sorted((route, v) for route, v in services.items() if len(v) >= minimum_route_count))
    if not processing or not service:
        raise ValueError("No usable processing or service timing pools were found.")
    return {"processing_pools": processing, "service_pools": service}


def extract_cooling(log, reference_device, ambient, threshold):
    if not ambient < threshold:
        raise ValueError("Ambient temperature must be lower than the threshold.")
    polls = defaultdict(list)
    last_below = confirmed = None
    with Path(log).open(encoding="utf-8-sig") as handle:
        for line in handle:
            sample = COOLING.match(line)
            if sample:
                timestamp, device, reading, target = sample.groups()
                if float(target) != threshold:
                    continue
                time = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S,%f").timestamp()
                temperature = float(reading)
                if temperature <= ambient:
                    raise ValueError("Cooling samples must be warmer than ambient.")
                polls[device].append((time, temperature))
                if device == reference_device and temperature < threshold:
                    last_below = time
                continue
            confirmation = CONFIRMATION.match(line)
            if confirmation and confirmation[2] == reference_device and float(confirmation[3]) == threshold:
                confirmed = datetime.strptime(confirmation[1], "%Y-%m-%d %H:%M:%S,%f").timestamp()

    rates, intervals = [], []
    for _, device_polls in sorted(polls.items()):
        for (first_time, first), (second_time, second) in zip(device_polls, device_polls[1:]):
            interval = second_time - first_time
            if interval <= 0 or second >= first:
                raise ValueError("Provide one strictly cooling segment per device.")
            rates.append(float(np.log((first - ambient) / (second - ambient)) / interval))
            intervals.append(interval)
    if not rates or last_below is None or confirmed is None or confirmed < last_below:
        raise ValueError("The log must include a matching below-threshold reading and confirmation.")
    return {
        "cooling_rates": rates,
        "ambient_temperature": ambient,
        "threshold_temperature": threshold,
        "confirmation_seconds": confirmed - last_below,
        "observed_poll_seconds": median(intervals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    robot = subparsers.add_parser("robot", help="Extract command timings from a CellPainter SQLite log.")
    robot.add_argument("--database", type=Path, required=True)
    robot.add_argument("--minimum-route-count", type=int, default=3)
    robot.add_argument("--output-dir", type=Path, required=True)
    cooling = subparsers.add_parser("cooling", help="Estimate cooling rates from MINERVA log segments.")
    cooling.add_argument("--log", type=Path, required=True)
    cooling.add_argument("--reference-device", required=True)
    cooling.add_argument("--ambient", type=float, required=True)
    cooling.add_argument("--threshold", type=float, required=True)
    cooling.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "robot":
        if args.minimum_route_count < 1:
            parser.error("--minimum-route-count must be positive.")
        write_result(args.output_dir, "timing-pools.json", extract_robot(args.database, args.minimum_route_count))
    else:
        write_result(
            args.output_dir, "cooling-model.json",
            extract_cooling(args.log, args.reference_device, args.ambient, args.threshold),
        )


if __name__ == "__main__":
    main()
