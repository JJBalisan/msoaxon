"""A warning that both msoaxon.initiation and the worker pool must know.

msoaxon._parallel lists the package's warnings, so that a pool worker can
issue them in the parent's place, and cannot import the analysis modules.
"""


class ShortLeadWarning(UserWarning):
    """The look-back window may not hold the true start of some spikes.

    initiation.initiation_fractions issues this, once a call. Its text
    names the lead and one or both of two reasons. Both rest on a
    heuristic. Each spike that is not named in the AIS is read again with
    the widest window there is. It is doubted when that read shows the
    spike travelling to its site from further up the axon: a compartment
    there rises, in the widest window only, no more than initiation.HOPS
    (3) hop delays before its neighbour. A spike whose site rises at the
    very start of its window (initiation.EDGE, 0.05 ms) is doubted too.

    - The lead is too short: such a spike comes from another group of
      compartments, or a spike is found that this lead loses. Give a
      `lead` that covers the conduction time from the start site to the
      last node.
    - A longer lead will probably not help: with the widest window too,
      such a spike is named at a node at the very start of the window,
      or it fires as the run begins. The window never reaches further
      back than 1.5 ms before the last node's spike (REACH), than halfway
      to the previous spike, or than the run. Read the run with
      initiation.spike_sites and a nearer reference node, or lower the
      input rate.

    The warning can be missed, and a run without it is not proven right.
    A wider window can also take an EPSP's peak in the AIS for the start
    of a spike, so a site that changes with the lead does not warn by
    itself: with weak input (freq=200, g_e=5e6) on internodes of 150 um,
    3 of 14 named starts change between lead=0.6 and lead=1.5 without a
    warning, and neither read is known to be right. A spike whose AIS
    has no rise in the window does not count by itself either: a spike
    that starts at a node looks like that.
    """
