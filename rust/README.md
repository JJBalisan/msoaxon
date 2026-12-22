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
[The Rust engine](https://github.com/JJBalisan/msoaxon/blob/main/docs/rust.md) has the
details.

GNU General Public License v3.0. The compiled file also contains Rust crates
by others, under their own licences: `THIRD-PARTY-LICENSES.txt`, in the source
package and in each wheel, lists them and has the texts.
