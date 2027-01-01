# A batch on a cluster

A sweep that is too long for one computer can run as a job array of a cluster's
queue. Each job computes one part with `batch_part` and saves every row as it
ends; `join_batch` then gives the rows of one plain `batch`.

**Not tried on a real cluster.** The job scripts ran on one computer without
Slurm, as several processes with Slurm's variables set by hand, one of them
killed and started again; `dask.sh` only with Dask on the address 127.0.0.1.
Your cluster may also need an account, a partition or a memory limit, and a
network file system was not tried.

## What to copy

Into one folder that all nodes can reach:

1. [`scripts/cluster_sweep.py`](https://github.com/JJBalisan/msoaxon/blob/main/scripts/cluster_sweep.py).
   As it is, it finds the threshold of a coincident EPSG pair in 8 cells.
   Put your own cells in `cells()` and your own function in `QUANTITY`.
2. This job script, as `parts.sh`:

```bash
#!/bin/bash
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --requeue

parts=4  # all parts of the sweep, also when only some run again
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python cluster_sweep.py part "$SLURM_ARRAY_TASK_ID" "$parts" \
  --folder sweep --workers "$SLURM_CPUS_PER_TASK"
```

## Start it

Load the Python environment that has msoaxon (by default `sbatch` hands it to
the jobs), then, in that folder:

```bash
sbatch parts.sh
```

`--time` must be longer than one row: a job that reaches it loses the rows in
flight.

## Join

```bash
python cluster_sweep.py join --folder sweep  # when the jobs have ended
```

It prints how many rows there are. In Python,
`rows = msoaxon.join_batch("sweep")` returns the rows themselves.

## When a job was stopped

`join` stops and names the parts that are missing or not finished. Start those
again, here 1 and 3, then join:

```bash
sbatch --array=1,3 parts.sh
```

A part that starts again computes only the rows that are not saved.
`--requeue` lets Slurm do this by itself, for example after a node failed.

## What it cannot do

- **Join parts from different systems.** All jobs need the same files of
  msoaxon, its compiled part too, and the same minor version of Python: one
  environment on one kind of node.
- **See every change.** Other cells, another seed or an edit of your function
  are refused. An edit of a function that it calls, of a global or of a
  numerical library is not seen: use a new folder after any change.
- **Follow an edit of msoaxon.** Do not edit or reload msoaxon while a sweep
  is under way.
- **Take any function.** It must be at the top level of a module, or a
  `functools.partial` of one: no lambda, method or nested function.
- **Try a failed row again.** A row whose run raised is saved with its
  `error`. For another try, use a new folder.

[A batch on a queue](api.md#a-batch-on-a-queue) has the rest.

## With Dask, if you have it

msoaxon does not need or install Dask; `uv pip install distributed` does. A
free Dask worker takes the next row at once, which helps when rows take very
different times. On your own computer, with two worker processes:

```bash
python cluster_sweep.py dask --folder sweep-dask --workers 2
```

In your own code, give Dask's executor to `batch_part`, or to `batch`:

```python
from dask import distributed

from msoaxon import Multi, batch, somatic

if __name__ == "__main__":
    with distributed.Client(
        n_workers=2, threads_per_worker=1, dashboard_address="127.0.0.1:0"
    ) as client:
        pool = client.get_executor(pure=False)
        rows = batch(somatic.rheobase_current, [Multi()] * 4, executor=pool)
```

- Keep the main guard, as Dask's worker processes import the script, and
  `pure=False`: without it Dask computes equal calls only once, also those
  that draw random numbers.
- Use one thread for each worker process, leave Dask's nanny on (the default:
  it sets the BLAS libraries to one thread), and do not give the function
  `workers` above 1.
- With Dask, `batch_part` and so `cluster_sweep.py dask` refuse a function
  of the script that is run, with a `TypeError`. Put your own function in a
  file of its own that the workers can import, such as `my_quantity.py` next
  to the script.
- If a worker process dies, Dask tries its rows on others, and raises
  `KilledWorker` when it gives up. Then, and after an edit of msoaxon, start
  the program and the workers again.
- Keep `dashboard_address="127.0.0.1:0"`. Dask's dashboard is a web page
  about the cluster, and by default every computer that can reach yours can
  open it. With this address only your own computer can, on a free port.
- **Dask's connections are neither encrypted nor authenticated by default.**
  On a cluster the scheduler and the workers must listen to other nodes, so
  anyone who can reach their ports can run code as you. On a shared cluster,
  set up [TLS](https://distributed.dask.org/en/stable/tls.html).

On a cluster, one job can hold the scheduler, the workers and the script.
`sbatch dask.sh` starts it, also after a stop. Save this as `dask.sh`:

```bash
#!/bin/bash
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # for your function's file
file="$PWD/scheduler-$SLURM_JOB_ID.json"
rm -f "$file"  # of an earlier start of this job
dask scheduler --scheduler-file "$file" --port 0 \
  --dashboard-address 127.0.0.1:0 &
scheduler=$!
srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  dask worker --scheduler-file "$file" --dashboard-address 127.0.0.1:0 \
  --nworkers "$SLURM_CPUS_PER_TASK" --nthreads 1 --death-timeout 60 &
workers=$!
# until the scheduler has written its file, or has failed
until [[ -e $file ]] || ! kill -0 "$scheduler" 2> /dev/null; do sleep 1; done
[[ -e $file ]] &&
  python cluster_sweep.py dask --folder sweep-dask --scheduler-file "$file"
status=$?
kill "$scheduler" "$workers" 2> /dev/null  # they may still be starting
wait
rm -f "$file"
exit "$status"
```

The job ends when the sweep does, with its exit code, also when every row
was saved before or the sweep stops with an error. The workers may print
errors about a closed connection then. A worker that finds no scheduler for
60 seconds ends by itself (`--death-timeout`).

Not tried with Dask: a real `srun`, which must pass the stop on to its
workers, several computers, more than two worker processes, more than one
thread for each, and Windows.
