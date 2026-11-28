"""Minimal single phase oscillator with a three-regime pulse response.

Phase phi runs 0 -> 1 at rate 1/T. Reaching 1 is a spike; phi then wraps to 0.
An incoming pulse at phase phi does one of three things:
  - early (refractory) window:  phase delay  (phi decreases)
  - middle / late window:       phase advance (phi increases)
  - close to spiking:           reset (spike fires immediately)
"""
import matplotlib.pyplot as plt
import numpy as np

CFG = dict(
    T=0.5,            # intrinsic period (s) -> 2 Hz
    dt=1e-3,          # time step (s)
    early_end=0.2,    # end of delay window (fraction of cycle)
    reset_start=0.85, # phase above which a pulse triggers an immediate spike
    delay_max=0.05,   # peak phase delay
    advance_max=0.10, # peak phase advance
)


def prc(phi, c=CFG):
    """Phase shift (in cycle fractions) caused by a pulse arriving at phase phi."""
    if phi < c["early_end"]:
        return -c["delay_max"] * np.sin(np.pi * phi / c["early_end"])
    if phi < c["reset_start"]:
        x = (phi - c["early_end"]) / (c["reset_start"] - c["early_end"])
        return c["advance_max"] * np.sin(np.pi * x)
    return 1.0 - phi  # reset: jump straight to threshold


def simulate(pulse_times, t_end, c=CFG):
    """Run one oscillator; return spike times and a (t, phi) trace."""
    n = int(t_end / c["dt"])
    pulses = set(np.round(np.asarray(pulse_times) / c["dt"]).astype(int))
    phi, spikes, trace = 0.0, [], np.empty(n)
    for i in range(n):
        phi += c["dt"] / c["T"]
        if i in pulses:
            phi = max(phi + prc(phi, c), 0.0)
        if phi >= 1.0:
            spikes.append(i * c["dt"])
            phi = 0.0
        trace[i] = phi
    return np.array(spikes), trace


def measure_prc(c=CFG, n_points=20):
    """Inject one pulse at each phase and report the resulting spike-time shift."""
    base, _ = simulate([], 3 * c["T"], c)
    t_spike = base[0]
    out = []
    for phi0 in np.linspace(0.025, 0.975, n_points):
        t_pulse = t_spike + phi0 * c["T"]          # pulse in the cycle after spike 1
        spikes, _ = simulate([t_pulse], 3 * c["T"], c)
        shift = (base[1] - spikes[1]) / c["T"]     # +ve = advance, -ve = delay
        out.append((phi0, shift))
    return out


def plot_phase(c=CFG, beat_hz=2.05, t_end=10.0, zoom=(0.0, 3.0)):
    """Plot the oscillator phase: free-running, entrained (with pulses), and the PRC."""
    t = np.arange(int(t_end / c["dt"])) * c["dt"]
    beat = np.arange(0.1, t_end, 1 / beat_hz)
    _, free_trace = simulate([], t_end, c)
    spikes, ent_trace = simulate(beat, t_end, c)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    ax = axes[0]
    m = (t >= zoom[0]) & (t <= zoom[1])
    ax.plot(t[m], free_trace[m], label="free-running", color="0.6")
    ax.plot(t[m], ent_trace[m], label=f"driven by {beat_hz} Hz beat", color="C0")
    for bt in beat[(beat >= zoom[0]) & (beat <= zoom[1])]:
        ax.axvline(bt, color="C3", lw=0.8, alpha=0.6)
    ax.set(xlabel="time (s)", ylabel=r"phase $\phi$", ylim=(0, 1.05),
           title=f"Phase trace (first {zoom[1] - zoom[0]:g} s; red lines = pulses)")
    ax.legend(loc="upper right")

    ax = axes[1]
    # Phase at which each pulse arrives -> shows convergence to a locked phase
    idx = np.clip(np.round(beat / c["dt"]).astype(int) - 1, 0, len(t) - 1)
    ax.plot(beat, ent_trace[idx], "o-", ms=3, color="C0")
    ax.set(xlabel="time (s)", ylabel="phase at pulse", ylim=(0, 1),
           title="Oscillator phase at each pulse arrival (flat = phase-locked)")

    ax = axes[2]
    phis = np.linspace(0, 1, 500)
    ax.plot(phis, [prc(p, c) for p in phis], color="0.3", label="PRC (model)")
    meas = np.array(measure_prc(c))
    ax.plot(meas[:, 0], meas[:, 1], "o", color="C1", label="measured")
    ax.axhline(0, color="k", lw=0.5)
    for x in (c["early_end"], c["reset_start"]):
        ax.axvline(x, ls="--", color="0.7")
    ax.set(xlabel=r"phase at pulse $\phi$", ylabel="phase shift (cycles)",
           title="Phase response curve: delay / advance / reset")
    ax.legend()

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    print("Free-running spikes (s):", simulate([], 2.0)[0])

    print("\nMeasured PRC (phase at pulse -> shift of next spike, in cycles):")
    for phi0, shift in measure_prc():
        label = "delay" if shift < -1e-3 else "advance" if shift > 1e-3 else "none"
        print(f"  {phi0:5.2f} -> {shift:+.3f}  {label}")

    # Entrain to a 2.05 Hz beat (slightly faster than the 2 Hz natural rate)
    beat = np.arange(0.1, 10, 1 / 2.05)
    spikes, _ = simulate(beat, 10.0)
    print("\nBeat period: %.3f s" % (1 / 2.05))
    print("Last 5 inter-spike intervals:", np.round(np.diff(spikes)[-5:], 3))

    plot_phase()
    plt.show()
