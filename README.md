# Exact safety inversion

These Python modules schedule an ordered set of jobs that complete upstream processing and then share a single service resource. They compute start times, evaluate the resulting wait before service, and determine a margin above which the wait limit is respected for a given batch.

## Run the checks

Use Python 3.9 and run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python -B -c "from core import validate; print(validate())"
```

The checks generate synthetic batches and compare the vectorized schedule with an independent event-based simulation. They also test the boundary returned by the inverse.

## Example

Rows represent batches. Columns represent jobs in service order. Pass floating-point arrays of matching shape with at least two jobs per batch, and use a consistent time unit for processing times, service times, and the wait limit.

```python
import numpy as np

from core import execute, scores, starts

prediction = np.array([[12., 15., 11.]])
duration = np.array([[13., 16., 10.]])
service = np.array([[2., 3., 2.]])
limit = 2.

margin = scores(prediction, duration, service, limit)["exact"][0]
launch = starts(prediction, margin, service, limit)
cycle, wait, ready, pickup = execute(duration, launch, service)
print("Cycle duration:", cycle[0])
print("Wait before service:", wait[0])
```

`scores` also returns directed and symmetric residual ranges. `replay` simulates a single batch by processing start, completion, and service events in time order.

## Controlled experiments

The runner generates synthetic process durations, fits duration-contrast predictors, and compares three scores on the same batches. Training, development, calibration, margin selection, and testing use separate samples. The runner writes model checkpoints and numerical results to the output directory you pass.

```sh
python -B -m controlled.run_validation --smoke --output-dir ../des-runs/controlled-smoke
```

The smoke run exercises the pipeline on a small CPU case. For the full configuration, omit `--smoke`. The full configuration includes a multilayer perceptron and requires PyTorch. Use `--no-mlp` to run the other model families with the dependencies above. Use `--domain` to restrict the run to one duration mechanism.

## Trace-based simulation

The robot simulation samples processing and service durations from timing pools. The thermal simulation combines those service pools with cooling rates estimated from temperature observations. Start with synthetic inputs to check that both paths run.

```sh
python -B -m traces.run smoke --output-dir ../des-runs/trace-smoke
```

To use measured inputs, place a Robotlab SQLite database and a MINERVA cooling log outside the checkout. The preparation commands read the source files and write intermediate inputs to a separate directory. Set the reference device to the identifier recorded in the cooling log. [Robotlab traces](https://github.com/pharmbio/robotlab/tree/d2aa090c6fed9ab2bca6b90d1c2792c34b151fb4/cellpainter/logs) · [MINERVA](https://github.com/BAMresearch/MAPz_at_BAM/tree/ad4cd71528aa7d9fa1b74379dcf02266318081cb/Minerva)

```sh
python -B -m traces.prepare robot --database ../des-inputs/robot.sqlite --output-dir ../des-runs/trace-inputs
python -B -m traces.prepare cooling --log ../des-inputs/cooling.txt --reference-device RCTDigital5@COM6 --ambient 22 --threshold 40 --output-dir ../des-runs/trace-inputs
```

Run with the prepared inputs. The settings here illustrate how to select a wait limit, an initial temperature range, and a polling interval.

```sh
python -B -m traces.run robot --pools ../des-runs/trace-inputs/timing-pools.json --limit 1 --output-dir ../des-runs/robot
python -B -m traces.run thermal --pools ../des-runs/trace-inputs/timing-pools.json --cooling ../des-runs/trace-inputs/cooling-model.json --lower-temperature 42 --upper-temperature 55 --poll-period 2 --limit 20 --output-dir ../des-runs/thermal
```

Use a fresh output directory for each run. See the command's `--help` for batch sizes, sample counts, and calibration settings.

## Runtime benchmark

The benchmark times exact inversion and an interval-grid baseline on the same group of calibration batches. It separately measures prediction and start-time planning for individual batches.

```sh
python -B -m benchmarks.runtime_benchmark --calibration-batches 20 --warmup 2 --samples 5 --intervals 32 512
```

The default offline workload uses up to 500 calibration batches. Offline times are total wall-clock milliseconds for the group. Exact inversion uses the median of three runs, and each grid is timed once. A grid with 512 intervals evaluates 513 points, including both endpoints. The default online measurement reports the mean and 95th percentile over 130 batches after 20 warm-up calls.

Pass `--case-dir` with a case directory from the controlled runner to use its locally trained predictor and calibration inputs. Loading a neural predictor requires PyTorch. Timing depends on the device and numerical environment.
