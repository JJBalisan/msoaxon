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
  compartment (a `match` per call);
- **columns**: it is looked at once per gate, and a loop then runs over the
  compartments. Both give the same numbers, bit for bit.

```bash
uv run python prototype/channel-data/dump.py   # from the repository's root
cd prototype/channel-data
cargo test --release             # the equality checks below
cargo run --release -- gates     # about a minute each
cargo run --release -- rhs
cargo run --release -- search
```

## Checked before timing

Over 2,000 random states (voltages from -120 to +60 mV, gates from 0 to 1):

| | Largest difference from `MultiRhs` |
|---|---|
| Equations, of each block's largest value | 3.1e-16 (98.5% of the entries equal to the last bit) |
| Jacobian, entry by entry | 2.7e-13 |
| Halving search for the step threshold | none: 3960.5712890625 pA, as msoaxon's own search |

The rest of the difference is the open fraction's float order: a sum of
products, 0.993 m^4 h + 0.007 m^4, where `core.rs` has m^4 (0.993 h + 0.007),
and powers by multiplication where it calls `pow`.

## Cost

Apple M1 Max, 31 December 2026, **not a quiet machine**: other jobs kept its
load average between 130 and 165 on 10 cores. Times are the thread's own
processor time, so waiting for a processor is left out; the variants run in
turn, round after round, and a ratio is taken within a round. Medians, with
the quartiles of the ratio.

| | hard | data, calls | data, columns |
|---|---|---|---|
| One gate's rate, grid of -120 to +60 mV [ns] | 24.4 | 29.9, +22% [+12, +37] | 25.6, +5% [-9, +16] |
| Equations of the cell, random states [µs] | 13.67 | 15.07, +10% [+6, +14] | 15.27, +12% [+7, +15] |
| of which the voltages [µs] | 3.33 | 2.67, -20% | 2.67, -20% |
| Jacobian [µs] | 16.88 | 37.89, +125% | 22.25, +33% [+25, +37] |
| Whole threshold search [ms] | 282.8 | 294.7, +4.6% [+3.5, +5.3] | 273.8, -3.4% [-4.3, -2.2] |

524, 195 and 24 rounds. The run before it, with two more passes over each
column, gave +12% and +16% for the equations and +5.9% and -0.4% for the
search.

## What it says

- **The limit of #614 is on the equations: at most 10% more.** Measured:
  10 to 12% more, with quartiles from 6 to 15%. That straddles the limit, on
  a machine that was not quiet: **not shown to pass**.
- **A whole threshold search**, what a user waits for, costs 5% more call by
  call and nothing more a column at a time (-3% here, -0.4% in the run
  before).
- The search is not slower because the voltages' part is 20% faster: a
  gate's power is a multiplication here and libm's `pow` in `core.rs`. That
  is #589's kind of change (last digits move), which the hand-written
  equations could have too. With `pow` in the data version as well, a sum of
  products calls it three times where `core.rs` calls it twice.
- A gate is about 24 ns, two or three `exp`. Looking at what to compute
  costs about 5 ns per call, and about 1 ns a column at a time. There is no
  room for a general expression tree at this size.
- The Jacobian was written once, without care for speed: its 33% is an upper
  bound, not a finding.

Not measured: a quiet computer (the issue asks for one), x86, Linux and
Windows, the two-compartment cell, other stimuli than a step, and a cell that
stores only the gates it has (#616), which removes work that both versions
do here. #614 also lists the trial of #589 (a vector `exp`) as needed first;
it has not been run, and it would change both sides of every ratio.
