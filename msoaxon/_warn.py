"""A warning that both msoaxon.initiation and the worker pool must know.

msoaxon._parallel lists the package's warnings, so that a pool worker can
issue them in the parent's place, and cannot import the analysis modules.
"""


class ShortLeadWarning(UserWarning):
    """The look-back window may not hold the true start of some spikes.

    initiation.initiation_fractions issues this, once a call, when it
    finds a look-back (`lead`) that is too short or cut off. It is a
    heuristic: it caught these faults in many of the reads that were
    tested and missed them in others (below), so a read without the
    warning is not proof that the sites are right.
    Compare with a longer lead (math.inf, or twice the lead). Unchanged
    fractions do not establish that the sites are right. Where the sites
    matter, compare with a nearer reference even if the fractions agree:
    make the run with msoaxon.run (stimulus "Synaptic", syn=SynParams),
    read it with initiation.spike_sites(t, x, morph, reference=...,
    lead=...) and sort the spikes with initiation.site_fractions.
    docs/geometry.md gives the call.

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

    Reads that gave no warning, and that nearer references contradict,
    were observed. docs/geometry.md lists them with all settings. Three
    of them, each with agreeing nearer references (the lead at which a
    count changes moves by about 0.001 ms between machines; these leads
    are 0.01 ms or more from a change on those tried):

    - Unchanged with a longer lead: internodes of 165 um, freq=450,
      g_e=1.04e8, random_in=1, t_end=40 give 14 of 15 starts to the AIS
      at leads 0.8, 1.0, 1.5, 1.6, 2.0 and inf; the references give 15
      of 15. The default cell at freq=550, g_e=4e7 gives 31 of 32 at
      leads 0.9, 1.0, 1.2 and inf; the references give 32 of 32.
    - Weak input: internodes of 135 um, freq=450, t_end=40 give 3 of 5
      at lead=0.7 and 5 of 5 at 0.87.
    - Unequal internodes: internodes of 80 um after a first one of 400
      um, freq=200, g_e=1.04e8, t_end=20 give 0 of 3 at lead=0.38 and
      3 of 3 at 0.45. A later, shorter AIS (ais_length=16, ais_start=2,
      freq=475, g_e=1.04e8, random_in=31, t_end=16.75: 5 of 6 at
      lead=0.6, 6 of 6 at 0.65) and a high rate (internodes of 151 um,
      ais_length=24, freq=650, g_e=1.04e8, random_in=73, t_end=9.4: 1
      of 2 at lead=0.96, 2 of 2 at 1.03) gave the same.

    A wider window is also not always the better one: with weak input it
    can take an EPSP's peak in the AIS for the start (internodes of 150
    um, freq=200, g_e=5e6: 11 of 14 at lead=0.6, 14 of 14 at 1.5, and
    neither is known to be right). A spike whose AIS has no rise in the
    window does not count by itself: a spike that starts at a node looks
    like that.
    """
