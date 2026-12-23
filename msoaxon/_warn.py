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
    that starts at a node looks like that. With a short AIS the delay
    from the AIS to node 1 is many hop delays, and the warning stops
    just before the result is right: with ais_length=5 (freq=200,
    g_e=1.04e8) lead=0.427 gives 7 of 8 starts to the AIS in silence,
    and 0.428 all 8. The same holds where weak input makes the AIS lead
    node 1 by 4 to 9 hop delays (internodes of 135 to 280 um at the
    default g_e, 300 to 450 Hz): a lead up to 0.2 ms too short can pass
    in silence. And a spike in which the AIS and a node rise within
    0.01 ms of each other can be named at the node at every lead
    (internodes of 135 and 165 um at 450 Hz, g_e=1.04e8: 1 spike of 15),
    where a nearer reference names the AIS: no window shows that.
    """
