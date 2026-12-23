"""A warning that both msoaxon.initiation and the worker pool must know.

msoaxon._parallel lists the package's warnings, so that a pool worker can
issue them in the parent's place, and cannot import the analysis modules.
"""


class ShortLeadWarning(UserWarning):
    """The look-back window may not hold the true start of some spikes.

    initiation.initiation_fractions issues this, once a call, when it
    finds a look-back (`lead`) that is too short or cut off. It is a
    heuristic: it caught these faults in the cases that were tested, and
    a read without the warning is not proof that the sites are right. To
    be sure, read again with a longer lead (math.inf, or twice the lead)
    and see whether the fractions change; if they do, compare with
    initiation.spike_sites and a nearer reference node.

    The text names the lead in full and one or both of two reasons:

    - The lead is too short. Each spike that is not named in the AIS is
      read again with the widest window there is. It is doubted when that
      read shows it travelling to its site from further up the axon: a
      compartment there rises, in the widest window only, no more than
      initiation.HOPS (3) hop delays before its neighbour, or for the
      AIS before node 1 no more than initiation.AIS_HOPS (9). A spike
      whose site rises at the very start of its window (initiation.EDGE,
      0.05 ms) is doubted too, and so is a spike that this lead loses.
      Give a `lead` that covers the conduction time from the start site
      to the last node.
    - A longer lead will probably not help. With the widest window too,
      such a spike is named at a node at the very start of the window,
      or it fires as the run begins. The window never reaches further
      back than 1.5 ms before the last node's spike (REACH), than halfway
      to the previous spike, or than the run. Read the run with
      initiation.spike_sites and a nearer reference node, or lower the
      input rate.

    Wrong reads that gave no warning were observed (docs/geometry.md
    lists them with all settings). Examples, each against nearer
    references: internodes of 135 um at freq=450, default g_e, t_end=40
    give 3 of 5 starts to the AIS at lead=0.7 and 5 of 5 from 0.835;
    internodes of 165 um at freq=450, g_e=1.04e8, random_in=1, t_end=40
    give 14 of 15 at every tested lead from 0.8 to inf, and the
    references 15 of 15. A wider window is also not always the better
    one: with weak input it can take an EPSP's peak in the AIS for the
    start (internodes of 150 um, freq=200, g_e=5e6: 11 of 14 at lead=0.6,
    14 of 14 at 1.5, and neither is known to be right). A spike whose
    AIS has no rise in the window does not count by itself: a spike that
    starts at a node looks like that.
    """
