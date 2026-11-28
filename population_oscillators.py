"""Population of phase oscillators driven by one shared pulse train.

Natural frequencies span the range of musical entrainment (about 1-4 Hz),
log-spaced so they are denser at the low end. Start times are staggered.
Each oscillator is independent and uses the same pulse response as the
single-oscillator model, which is loaded from that file.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# The single-oscillator filename contains spaces, so a plain import won't work
_path = Path(__file__).with_name("Minimal single phase oscillator Numpy.py")
_spec = spec_from_file_location("single_oscillator", _path)
single = module_from_spec(_spec)
_spec.loader.exec_module(single)

FREQS = np.geomspace(1.0, 4.0, 13)  # natural frequencies (Hz), constant ratio
BEAT_HZ = 1.95                      # input pulse rate (Hz)
T_END = 10.0                        # simulation length (s)
N_PANELS = 3                        # frequency groups, one subplot each
# Line colours within a panel (colour-blind-checked order); red is not used here
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
START_SPREAD = 0.020                # start times cover this interval (s)
SEED = 1                            # fixes which oscillator gets which start time
# Evenly spaced start times, shuffled so start order is unrelated to frequency
STARTS = np.random.default_rng(SEED).permutation(
    np.linspace(0.0, START_SPREAD, len(FREQS)))


def simulate_population(freqs, starts, pulse_times, t_end):
    """Run one oscillator per frequency; return spike lists and phase traces.

    Each oscillator begins at phase 0 at its own start time. Its trace is NaN
    before then, and it ignores any pulse that arrives earlier.
    """
    dt = single.CFG["dt"]
    spikes, traces = [], []
    for f, start in zip(freqs, starts):
        k = int(round(start / dt))  # start time in whole time steps
        # Simulate on the oscillator's own clock, then shift back to shared time
        s, trace = single.simulate(np.asarray(pulse_times) - k * dt, t_end,
                                   dict(single.CFG, T=1 / f))
        s = s + k * dt
        spikes.append(s[s < t_end])
        traces.append(np.concatenate([np.full(k, np.nan), trace[:len(trace) - k]]))
    return spikes, np.array(traces)  # traces: (n_oscillators, n_steps)


def plot_population(freqs, beat, traces, window=(0.0, 5.0), n_panels=N_PANELS):
    """Overlay phase traces in stacked panels, each covering a frequency band."""
    t = np.arange(traces.shape[1]) * single.CFG["dt"]
    m = (t >= window[0]) & (t <= window[1])
    visible = beat[(beat >= window[0]) & (beat <= window[1])]
    # Neighbouring frequencies share a panel (13 over 3 panels -> 5, 4, 4)
    groups = np.array_split(np.arange(len(freqs)), n_panels)
    if max(map(len, groups)) > len(COLORS):
        raise ValueError("too many frequencies per panel: increase n_panels")

    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 3 * n_panels), sharex=True,
                             squeeze=False, layout="constrained")
    for ax, group in zip(axes[:, 0], groups):
        for i, color in zip(group, COLORS):
            ax.plot(t[m], traces[i, m], color=color, lw=1.6,
                    label=f"{freqs[i]:.2f} Hz")
        for j, bt in enumerate(visible):
            ax.axvline(bt, color="#52514e", ls="--", lw=1, alpha=0.8,
                       label=None if j else f"input pulse ({BEAT_HZ} Hz)")
        ax.set(ylabel=r"phase $\phi$", xlim=window, ylim=(0, 1.02),
               title=f"{freqs[group[0]]:.2f}-{freqs[group[-1]]:.2f} Hz")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)

    axes[-1, 0].set_xlabel("time (s)")
    fig.suptitle(f"{len(freqs)} oscillators driven by a shared pulse train")
    return fig


if __name__ == "__main__":
    beat = np.arange(0.1, T_END, 1 / BEAT_HZ)
    spikes, traces = simulate_population(FREQS, STARTS, beat, T_END)

    print(f"Input pulse: {BEAT_HZ} Hz")
    print("natural (Hz), start (ms) -> driven rate over the second half (Hz)")
    for f, start, s in zip(FREQS, STARTS, spikes):
        late = s[s >= T_END / 2]
        print(f"  {f:4.2f}, {1000 * start:4.1f} -> {1 / np.diff(late).mean():.2f}")

    plot_population(FREQS, beat, traces)
    plt.show()
