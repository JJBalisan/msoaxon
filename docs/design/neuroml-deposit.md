# Publishing the NeuroML files

For the owner (#86). `scripts/neuroml_deposit.py` builds everything that is
published. Nothing is published by a script or a workflow.

What the two sites ask for was read in their documentation on 31 December 2026:

- [Open Source Brain](https://docs.opensourcebrain.org/OSBv2/Repositories.html)
  takes no upload. It shows a public repository on GitHub (or Figshare or
  DANDI). Its form is shown there only as a picture; by the description of the
  site's interface in its source code, it takes a name, a summary, the address,
  the branch and the kind of content ("modeling").
- [Zenodo](https://help.zenodo.org/docs/deposit/create-new-upload/) takes at
  most 100 files in an upload, and the folder has more, so it gets the zip. It
  can [reserve a DOI](https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/)
  before publishing, so that the DOI can stand in the files.

## Before release 2.1.0

1. Decide the open points below.
2. Add `affiliation:` and `orcid:` under your name in `CITATION.cff`, if you
   want them in the deposit.
3. Build a preview and read it:
   `uv run scripts/neuroml_deposit.py --preview --out-dir preview`.

## Publishing

1. Check out the release in a clean clone: `git checkout v2.1.0`, then
   `uv sync --locked --group neuroml`.
2. Run the checks: `uv run --group neuroml pytest -n 2 -rs
   tests/test_export_neuroml.py tests/test_neuroml_deposit.py`.
3. Run the comparison in NEURON (below).
4. On Zenodo, start a new upload, answer that you have no DOI, and press "Get a
   DOI now!".
5. Build the folder and the zip with that DOI:
   `uv run scripts/neuroml_deposit.py --doi 10.5281/zenodo.NUMBER`, with
   `--without affiliation orcid` for what you leave out on purpose.
6. Create a new, empty, public repository on GitHub, and push the contents of
   the folder to it, with the hidden files.
7. Clone that repository afresh and run `shasum -a 256 -c SHA256SUMS` in it.
8. Upload the zip to the draft on Zenodo, copy the fields from `.zenodo.json`,
   and change the licence, which starts as CC BY 4.0.
9. Read the draft once more and publish it: Zenodo lets you correct its files
   for 30 days only, and after that a change needs a new version with a new DOI.
10. Log in to [Open Source Brain](https://v2.opensourcebrain.org/repositories),
    press "Add new repository", and give the address of the GitHub repository.
11. Open the repository there and run one LEMS file in a workspace.
12. Add the DOI and both addresses to `README.md` and `docs/models.md` of
    msoaxon in a pull request, and close #86.

Do not switch on Zenodo's archiving of GitHub releases for the new repository as
well: it would make a second record with another DOI.

## The comparison in NEURON

It needs Java, and NEURON and jNeuroML in an environment of their own:

```bash
uv venv --python 3.14 nrn
uv pip install --python nrn neuron==9.0.2 pyneuroml==1.3.25
export PATH="$PWD/nrn/bin:$PATH" NEURON_HOME="$PWD/nrn"
export JNEUROML_JAR="$(find "$PWD/nrn" -name 'jNeuroML-*.jar')"
.venv/bin/python -m pytest -n 2 -rs tests/test_neuroml_deposit.py -k neuron_agrees
```

It passes if every voltage is within 0.02 mV of msoaxon's. No test may be
skipped.

## The licence

This says what follows from the licence, and decides nothing.

- msoaxon is under the GPL, version 3. Both sites accept it: Zenodo has it in
  its list, and Open Source Brain asks only that a repository states a licence.
- The two-compartment model started from code of Goldwyn, Remme and Rinzel,
  which is under the GPL-3.0. As far as the files derive from it, another
  licence needs their consent too, not only the owner's.
- The GPL asks that every copy carries a copyright notice. The folder has the
  licence text, but only a link to the notices in msoaxon's `README.md`.
- Zenodo gives the metadata of a record (title, description, names) to everyone
  under CC0, whatever the licence of the files is.
- Whoever passes on changed files must do so under the GPL, with the notices
  kept. This can keep the files out of collections under a permissive licence;
  many models on Open Source Brain are under the MIT licence.
- `CITATION.cff` says `GPL-3.0`. Zenodo reads that as "version 3 only"
  (`gpl-3.0-only`), not as "version 3 or later" (`gpl-3.0-or-later`).

## Open points

- Affiliation and ORCID iD: neither is in `CITATION.cff`, `LICENSE` or
  `pyproject.toml`.
- The name: `CITATION.cff` has "JJ Balisanyuka-Smith", `pyproject.toml` "Julius
  John Balisanyuka-Smith". The deposit takes the first.
- Whether the people that `README.md` credits for the MATLAB code are named as
  contributors: `CITATION.cff` does not name them all.
- The licence: "version 3 only" or "version 3 or later".
- The copyright notice: whether the folder's `README.md` should have its text.
  `CITATION.cff`, `LICENSE` and `pyproject.toml` do not contain it.
- Two works that the files rely on are not in `CITATION.cff`: Jing et al. 2025
  (its DOI is in the notes of the Kv7 cells) and Scott et al. 2010 (named in the
  folder's `README.md`). Add them there if they should be cited.
- The name and the account of the new GitHub repository. The Open Source Brain
  team can also host it in their organisation, if you ask them.
- The title, the description, and whether the type on Zenodo is "Software".
- Keywords, funding and a community on Zenodo: all optional, none is filled in.
- Tests for Open Source Brain's own checker (OMV): recommended by
  [NeuroML's guide](https://docs.neuroml.org/Userdocs/ConvertingModels.html), not
  required, and not prepared.
- Whether msoaxon's own voltage traces go in too. #86 names the golden traces;
  the folder has none.
