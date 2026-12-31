# A batch on a cluster

A sweep that is too long for one computer can run as a job array of the queue
Slurm, or on a Dask cluster. Both ways give the rows of one plain `batch`, to
the last bit on the same kind of computer with the same libraries.

**Not run on a cluster.** The job scripts on this page ran only on one computer
without Slurm, with its variables set by hand. Your cluster may also need an
account, a partition or a memory limit.

## Which one

Use the **job array** if you can: it needs nothing but msoaxon, and a part that
stops does not disturb the others. Use **Dask** if you already have a Dask
cluster, or if rows take very different times: a free worker takes the next row
at once, while a part of the array keeps its own rows. For rows of a few
milliseconds Dask is too slow, since each row is a task of its own: 4 to 9 ms
of overhead a row on one computer with 2 to 4 workers, against about 1 ms or
less in msoaxon's own pool.

Not tried: several computers, more than 4 workers or 2000 rows with Dask, more
than one thread for each Dask worker, and Dask on Windows.

## The example

[`scripts/cluster_sweep.py`](https://github.com/JJBalisan/msoaxon/blob/main/scripts/cluster_sweep.py)
finds the threshold of a coincident EPSG pair in 8 cells, which takes a few
seconds. `--lengths 1000` makes 2000 cells; give it to every command. For your
own sweep, change `cells()` and `QUANTITY` in it.

Copy it and the job scripts below into one folder that all nodes can reach. Load
the Python environment that has msoaxon, then submit from that folder: by default
`sbatch` hands your environment to the job.

## With a job array

Save this as `parts.sh`:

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

```bash
sbatch parts.sh                           # all parts
python cluster_sweep.py join              # when they have ended
```

If a part is missing or not finished, `join` stops and names it. Start those
parts again, here 1 and 3:

```bash
sbatch --array=1,3 parts.sh
```

A part that starts again computes only the rows that are not saved. At its time
limit a job loses the rows in flight, so the limit must be longer than one
row. `--requeue` lets Slurm start a job again by itself, for example after its
node failed. Do not use `SLURM_ARRAY_TASK_COUNT` for the number of parts: in
the second call it is 2, not 4.

[A batch on a queue](api.md#a-batch-on-a-queue) says what is saved, and which
changes between two jobs are refused.

## With Dask

msoaxon does not install Dask: `uv pip install distributed` does. Try it on your
own computer first, with two worker processes:

```bash
python cluster_sweep.py dask --folder sweep-dask --workers 2
```

Starting two workers took up to 6 s.

On a cluster, one job can hold the scheduler, the workers and the script. Save
this as `dask.sh`:

```bash
#!/bin/bash
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00

file="$PWD/scheduler-$SLURM_JOB_ID.json"
rm -f "$file"  # of an earlier start of this job
dask scheduler --scheduler-file "$file" --port 0 --no-dashboard &
scheduler=$!
srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  dask worker --scheduler-file "$file" --no-dashboard \
  --nworkers "$SLURM_CPUS_PER_TASK" --nthreads 1 &
python cluster_sweep.py dask --folder sweep-dask --scheduler-file "$file"
status=$?
kill "$scheduler"  # the workers end with it
wait
exit "$status"
```

`sbatch dask.sh` starts it, and starts it again after a stop: the script saves
each row as it comes back, as part 0 of 1. Every node needs the same versions of
Python, msoaxon and Dask.

By default Dask's connections are neither encrypted nor authenticated. On a
shared cluster another user may be able to run code as you: ask its
administrators, or set up [TLS](https://distributed.dask.org/en/stable/tls.html).

In your own code, give Dask's executor to `batch`, or to `batch_part` to save the
rows:

```python
from dask import distributed

from msoaxon import Multi, batch, somatic

if __name__ == "__main__":
    with distributed.Client(n_workers=2, threads_per_worker=1) as client:
        pool = client.get_executor(pure=False)
        rows = batch(somatic.rheobase_current, [Multi()] * 4, executor=pool)
```

- **`pure=False`**: without it Dask computes equal calls only once, which is wrong
  for a function that draws random numbers without a seed.
- **One process for each core**, with one thread. Leave Dask's nanny on (the
  default): it sets the BLAS variables to one thread, and a quantity that has
  `workers` of its own, such as `spike_probability`, then runs inside its
  worker. With `--no-nanny` or `processes=False` each would start a pool of all
  CPUs. Do not give the quantity `workers` above 1 (with `functools.partial`):
  under a nanny every row then has an `error`.
- **Errors**: a row whose run raised has its `error`, as always. If a worker
  process dies, Dask tries its rows on others. After the fourth death the call
  raises `KilledWorker`, mostly within 10 s, once after 30 s. Once a later
  call on that cluster did not return within two minutes: start the program and
  the cluster again. `batch_part` then computes only the rows that are not saved.
- **Ctrl-C** raises `KeyboardInterrupt` at once. Rows that wait are cancelled,
  and those that run go on to their end. If the workers were started by the same
  program in a terminal, Ctrl-C stops them too: end the program, since a new call
  on that cluster can wait for ever.
