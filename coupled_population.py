"""Population of pulse-coupled phase oscillators driven by one pulse train.

Same features as the uncoupled population (log-spaced frequencies, staggered
starts, three-panel phase traces, heatmap, rotation number and stroboscopic
plots), with one addition: each time an oscillator wraps to phase 0 it emits a
spike that shifts the phase of every other oscillator.

A received spike acts through the same phase response curve as the input pulse,
but more weakly. It arrives one time step (1 ms) after it is fired.
"""
import matplotlib.pyplot as plt
import numpy as np

import entrainment_plots as ent
import population_oscillators as pop

CFG = pop.single.CFG
# Strengths are relative to one input pulse (= 1). COUPLING is the total an
# oscillator receives if all the others spike at once; each of the N - 1
# connections carries an equal share, so population size doesn't change it.
COUPLING = 0.5


def prc_array(phi, c=CFG):
    """Array version of the single-oscillator prc(); keep the two in step."""
    x = (phi - c["early_end"]) / (c["reset_start"] - c["early_end"])
    return np.select(
        [phi < c["early_end"], phi < c["reset_start"]],
        [-c["delay_max"] * np.sin(np.pi * phi / c["early_end"]),
         c["advance_max"] * np.sin(np.pi * x)],
        default=np.maximum(1.0 - phi, 0.0))  # reset


def simulate_population(freqs, starts, pulse_times, t_end, coupling=COUPLING):
    """Run all oscillators together; return spike lists and phase traces.

    Each oscillator begins at phase 0 at its own start time. Before then its
    trace is NaN, and it neither sends nor receives anything.
    """
    if not 0 <= coupling < 1:
        raise ValueError("coupling must be at least 0 and weaker than the input (< 1)")
    dt = CFG["dt"]
    n_osc, n_steps = len(freqs), int(t_end / dt)
    weight = coupling / max(n_osc - 1, 1)  # strength of one connection
    step = dt / (1 / np.asarray(freqs))    # phase gained per time step
    first = np.round(np.asarray(starts) / dt).astype(int)
    pulses = set(np.round(np.asarray(pulse_times) / dt).astype(int))

    phi = np.zeros(n_osc)
    fired = np.zeros(n_osc, dtype=bool)
    raster = np.zeros((n_osc, n_steps), dtype=bool)
    traces = np.full((n_osc, n_steps), np.nan)
    for i in range(n_steps):
        active = i >= first
        phi[active] += step[active]
        # Input to each oscillator: the external pulse, plus the spikes the
        # *other* oscillators fired on the previous step
        strength = weight * (fired.sum() - fired) + float(i in pulses)
        hit = active & (strength > 0)
        if hit.any():
            shift = strength[hit] * prc_array(phi[hit])
            phi[hit] = np.maximum(phi[hit] + shift, 0.0)
        fired = phi >= 1.0
        phi[fired] = 0.0
        raster[:, i] = fired
        traces[active, i] = phi[active]
    spikes = [np.flatnonzero(row) * dt for row in raster]
    return spikes, traces


def relabel(fig, starts_with, new_label):
    """Change one legend entry on a finished figure."""
    for ax in fig.axes:
        if ax.get_legend():
            for text in ax.get_legend().get_texts():
                if text.get_text().startswith(starts_with):
                    text.set_text(new_label)


def plot_traces():
    """Three-panel phase traces for the small population."""
    beat = np.arange(0.1, pop.T_END, 1 / pop.BEAT_HZ)
    spikes, traces = simulate_population(pop.FREQS, pop.STARTS, beat, pop.T_END)

    print(f"Input pulse: {pop.BEAT_HZ} Hz, coupling: {COUPLING:g}")
    print("natural (Hz) -> driven rate over the second half (Hz)")
    for f, s in zip(pop.FREQS, spikes):
        late = s[s >= pop.T_END / 2]
        print(f"  {f:4.2f} -> {1 / np.diff(late).mean():.2f}")

    fig = pop.plot_population(pop.FREQS, beat, traces)
    fig.suptitle(f"{len(pop.FREQS)} coupled oscillators (coupling {COUPLING:g}) "
                 "driven by a shared pulse train")
    return fig


def plot_entrainment():
    """Heatmap, rotation number and stroboscopic plot for the dense population."""
    result = ent.run(ent.FREQS, ent.BEAT_HZ, ent.T_END, simulate=simulate_population)
    fig = ent.plot_entrainment(ent.FREQS, *result)
    fig.suptitle(f"{len(ent.FREQS)} coupled oscillators (coupling {COUPLING:g}), "
                 f"{ent.FREQS[0]:g}-{ent.FREQS[-1]:g} Hz, driven at {ent.BEAT_HZ} Hz")
    # The prediction uses the input pulse alone, so say so
    relabel(fig, "stable 1:1", "stable 1:1 phase predicted by PRC without coupling")
    return fig


if __name__ == "__main__":
    plot_traces()
    plot_entrainment()
    plt.show()
