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
