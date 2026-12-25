# msoaxon-core

The compiled part of [msoaxon](https://github.com/JJBalisan/msoaxon), which
simulates the axon of a neuron that compares the timing of sounds at the two
ears. It holds the equations of both models, their solver and the threshold
searches, written in Rust.

You don't need to use it directly: installing msoaxon also installs the
msoaxon-core of its own version. The two work only at the same version. Up to
1.14.0 this package was called `msoaxon-fast`; uninstall that one.

In the repository, `uv sync` builds it (needs
[Rust](https://rustup.rs)).
[The Rust engine](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/rust.md) has the
details.

## Credits

- **The two-compartment model** started from the MATLAB code of Joshua H.
  Goldwyn, Michiel W. H. Remme and John Rinzel for
  [their paper of 2019](https://doi.org/10.1371/journal.pcbi.1006476):
  [TwoCompartmentModel](https://github.com/jhgoldwyn/TwoCompartmentModel),
  GPL-3.0. It was changed from 2019 on (`TwoCpt.m`, `TwoCptODE.m`), then
  ported to Python and to the Rust code here.
- **The MATLAB code of the 45-compartment model** (`msoAxon.m`, `Constants.m`,
  `Synaptic.m`), which follows
  [Lehnert et al. 2014](https://doi.org/10.1523/JNEUROSCI.4038-13.2014), was
  built by JJ Balisanyuka-Smith and Madison Shoraka during a summer research
  internship supervised by Joshua H. Goldwyn.
- **The Python package and this Rust code** and all work since 2020 are by JJ
  Balisanyuka-Smith.

msoaxon is the work of JJ Balisanyuka-Smith, who designed it, directed it and
checked its results. AI tools helped to write and review the code and
documentation: Anthropic's Claude for both, and OpenAI models for review. The
author takes full responsibility for the content.

## Licence

Copyright (C) 2019-2026 JJ Balisanyuka-Smith and the msoaxon contributors. Parts
of the two-compartment model: copyright (C) 2018 Joshua H. Goldwyn, Michiel W. H.
Remme and John Rinzel.

GNU General Public License v3.0; see [LICENSE](https://github.com/JJBalisan/msoaxon/blob/main/LICENSE). The compiled file also contains Rust crates
by others, under their own licences: `THIRD-PARTY-LICENSES.txt`, in the source
package and in each wheel, lists them and has the texts.
