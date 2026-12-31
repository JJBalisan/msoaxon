"""The code of docs/quickstart.md in one file; tests/test_quickstart.py."""

import matplotlib.pyplot as plt

import msoaxon
from msoaxon import Multi, coincidence, multi, somatic


def main():
    cell = Multi()
    t, x = msoaxon.run(cell, "step", start=5, stop=10, amp=4000, t_end=15)
    soma = x[:, 0]  # compartment 1
    axon = x[:, 2]  # compartment 3, in the axon initial segment
    print(f"peak: soma {soma.max():.1f} mV, axon {axon.max():.1f} mV")

    plt.plot(t, soma, label="soma")
    plt.plot(t, axon, label="axon initial segment")
    plt.xlabel("time [ms]")
    plt.ylabel("voltage [mV]")
    plt.legend()
    plt.savefig("first_spike.png")

    print(f"rheobase: {somatic.rheobase_current(cell):.0f} pA")

    low, high = 0, 20000  # pA: low does not fire, high does
    while high - low > 1:
        amp = (low + high) / 2
        t, x = msoaxon.run(cell, "step", start=5, stop=5.5, amp=amp, t_end=20)
        if (x[:, 2] - x[:, 0]).max() > 10:  # a spike
            high = amp
        else:
            low = amp
    print(f"threshold of a 0.5 ms step: {high:.0f} pA")

    for delay in (0.0, 0.1, 0.2):
        g = coincidence.coincident_threshold(cell, delay)
        print(f"two EPSGs {delay} ms apart: {g:.1f} nS each")

    changed = Multi(
        morph=multi.with_axon(ais_length=30),
        membrane={"soma_klt_scale": 0.5, "rebalance_rest": True},
    )
    print(f"rheobase, changed cell: {somatic.rheobase_current(changed):.0f} pA")


if __name__ == "__main__":
    main()
