"""The small reference that the Rust integrator is compared with (#28).

Both models' equations and a short loop around scipy's BDF, a second time, in
numpy. For the tests alone: in no wheel, and not importable as msoaxon.

It reads the fields of what multi.membrane, with_axon, with_dendrites,
two.get_params, SynParams and Event build. So the code behind those, and
synaptic.synaptic's noise table, is shared with the Rust models, and a mistake
in it is in both: test_reference.py has a number per setting against that. The
numbers of the gates, the 45-compartment model's reversal potentials and
starting gates, and the EPSG's peak are written out here again.

It leaves out the searches, the caches, the settled stop and the batch runs.
A new setting needs its term here and a case in cases.py; test_reference.py
names the fields that nothing here reads and the keywords without a case.
"""
