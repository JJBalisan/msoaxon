"""A warning that both msoaxon.initiation and the worker pool must know.

msoaxon._parallel lists the package's warnings, so that a pool worker can
issue them in the parent's place, and cannot import the analysis modules.
"""


class ShortLeadWarning(UserWarning):
    """The look-back window may not hold the true start of some spikes.

    initiation.initiation_fractions issues this, once a call. Its text
    names the lead and one or both of two reasons. Both rest on a
    heuristic: a spike is doubted when the earliest steepest rise it has
    is at the very start of its look-back window, within initiation.EDGE
    (0.05 ms), or for a node within the time the rise takes to the next
    node.

    - The lead is too short: read with the widest window there is, such a
      spike starts in another group of compartments, or a spike is found
      that this lead loses. Give a `lead` that covers the conduction time
      from the start site to the last node.
    - A longer lead will probably not help: with the widest window too,
      such a spike is named at a node at the very start of the window.
      The window never reaches further back than 1.5 ms before the last
      node's spike (REACH), or than halfway to the previous spike. Read
      the run with initiation.spike_sites and a nearer reference node, or
      lower the input rate.

    The warning can be missed, and a run without it is not proven right:
    a start further before the window than one node's delay leaves a later
    node's rise well inside the window. A spike whose AIS has no rise in
    the window does not count by itself: a spike that starts at a node
    looks like that.
    """
