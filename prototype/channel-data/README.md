> **Throwaway trial of #614, not part of msoaxon.** Written against
> `dd7cea88` (2.0.0rc2) with rustc 1.99.1 and diffsol 0.18.0. CI does not
> build it, the wheel and the source package do not hold it, and nothing
> promises it still builds. It uses the engine through its public interface
> and changes nothing in `rust/`.

# channel-data

What does it cost to read a cell's channels from data instead of writing
them out in Rust? `DataRhs` (`src/lib.rs`) is the 45-compartment cell of
`MultiRhs` with the same states, Jacobian pattern, integrator and linear
solver; what its gates compute is decided at run time by
`data/channels.txt`, which `dump.py` writes from the channel files of #613.
Two designs are measured:

- **calls**: the kind of gate and of function is looked at for every
  compartment (a `match` per call), and the currents are summed compartment
  by compartment;
- **columns**: it is looked at once per gate or channel, and a loop then
  runs over the compartments. Both give the same numbers, bit for bit.

Both take a power of a gate from libm's `pow`, as `core.rs` does (`m.powf(4.0)`),
each power once per compartment: that is the like-for-like comparison.
**columns, mul** is the columns design with the power by repeated
multiplication. It is no cost of reading from data: it is #589's kind of
change, which moves last digits and which the hand-written equations could
have as well.

```bash
uv run python prototype/channel-data/dump.py   # from the repository's root
cd prototype/channel-data
cargo test --release             # the equality checks below
cargo run --release -- gates     # about a minute each
cargo run --release -- rhs
cargo run --release -- run
cargo run --release -- search
```

## Checked before timing

Over 2,000 random states (voltages from -120 to +60 mV, gates from 0 to 1):

| | Largest difference from `MultiRhs` |
|---|---|
| Equations, of each block's largest value | 3.1e-16 (98.7% of the entries equal to the last bit with `pow`, 98.5% with multiplication) |
| Jacobian, entry by entry | 2.6e-13 |
| Halving search for the step threshold | none: 3960.5712890625 pA in every variant, as msoaxon's own search |

The rest of the difference is the open fraction's float order: a sum of
products, 0.993 m^4 h + 0.007 m^4, where `core.rs` has m^4 (0.993 h + 0.007).

## Cost

Apple M1 Max, 31 December 2026, **not a quiet machine**: other jobs kept its
load average between 210 and 300 on 10 cores. Times are the thread's own
processor time, so waiting for a processor is left out, but the times of one
variant still vary by a third from round to round. The variants run in turn,
round after round, and a ratio is taken within a round: the table has the
median ratio to the hand-written equations and its quartiles.

| | hard, median | calls | columns | columns, mul |
|---|---|---|---|---|
| One gate's rate, grid of -120 to +60 mV | 16 ns | +23% [+20, +26] | +6% [+2, +13] | as columns |
| **Equations, states of a run at 4000 pA** | 7.9 µs | +25% [+19, +36] | **+10% [+0, +17]** | -7% [-15, -0] |
| Equations, voltages on the grid | 6.7 µs | +25% [+24, +26] | +10% [+9, +12] | -8% [-9, -6] |
| Equations, 64 random states | 10.3 µs | +23% [+22, +27] | +25% [+20, +26] | +11% [+6, +13] |
| of which the voltages (all three kinds of states) | 2.7 µs | +29% | +19% | -34% |
| Jacobian, states of a run | 12.5 µs | +134% | +0% [-7, +7] | as columns |
| Jacobian, random states | 13.0 µs | +125% | +27% [+20, +30] | as columns |
| **Whole threshold search** (its Jacobian takes powers by multiplication in every data variant) | 194 ms | +14% [+11, +19] | **+6% [+1, +12]** | -4% [-8, +0] |

562, 567, 192 and 42 rounds. The states of a run are the 1,363 accepted
steps of one run of the hand-written cell just above its threshold: what a
search calls the equations on. The run before this one, with the currents
of the columns design still summed compartment by compartment, gave +14%
[+9, +19] for its equations on those states and +9% [+2, +13] for the search.

## What it says

**No-go, as measured.** #614's limit is "equations cost at most 10% more",
and like for like the better design is at it, not under it:

- The better design, columns, costs 10% more on the states of a run and on
  the grid, with a quarter of the rounds above 17%, and 25% more on random
  states. That is at the limit, not under it, on a machine that was not
  quiet. Calls is at 25% and out.
- A whole threshold search, what a user waits for, costs 6% more with
  columns [+1, +12].
- Where the cost is: looking at what a gate computes is about 1 ns of 16 a
  column at a time (4 ns call by call). The rest is the currents: the
  voltages' part costs 19% more with the same two `pow` calls per
  compartment as `core.rs`. The causes were not measured: probably the open
  fractions, sums of products walked through lists, and two more
  allocations per call than `MultiRhs` makes. Why random states cost more
  than a run's was not measured either.
- With powers by multiplication the data version is 7% faster than today's
  equations and the search 4% faster. That is the gain of #589's change, not
  of this design, and `core.rs` would gain it too.
- The Jacobian a column at a time costs what the hand-written one does on a
  run's states. It takes powers by multiplication in every variant.
- There is no room for a general expression tree: it would add a look per
  operation, not per gate.

What would change the verdict, each the owner's to choose, is one of (a) the same measurement on a quiet computer, where the limit
may hold or fail by a clear margin; (b) the limit set on the whole search,
where 6% is under it; (c) #589's change in both, after which the question
is whether data stays within 10% of a faster `core.rs`, which this trial
does not answer.

Not measured: a quiet computer (the issue asks for one), x86, Linux and
Windows, the two-compartment cell, other stimuli than a step, and a cell that
stores only the gates it has (#616), which removes work that both versions
do here. #614 also lists the trial of #589 (a vector `exp`) as needed first;
it has not been run, and it would change both sides of every ratio.
