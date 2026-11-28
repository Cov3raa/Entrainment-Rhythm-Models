"""Entrainment of a dense oscillator population to one pulse train.

Top left:  relative-phase heatmap (time x natural frequency)
Top right: rotation number against natural frequency (devil's staircase)
Bottom:    stroboscopic (Poincare) plot of phase at the last pulses

Phase "relative to the stimulus" is the oscillator's phase sampled as each pulse
arrives, so a 1:1 locked oscillator keeps a constant value.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patheffects import withStroke

import population_oscillators as pop

# Plateaus only show up with many more oscillators than the 13-oscillator plot
FREQS = np.geomspace(1.0, 4.0, 241)  # natural frequencies (Hz); includes 2.0
BEAT_HZ = pop.BEAT_HZ                # input pulse rate (Hz)
T_END = 60.0                         # simulation length (s)
TRANSIENT = 10.0                     # ignored when measuring mean frequency (s)
N_STROBE = 30                        # pulses shown in the stroboscopic plot
FREQ_TICKS = [1, 1.25, 1.5, 2, 2.5, 3, 4]
RATIOS = {"1:2": 1 / 2, "2:3": 2 / 3, "3:4": 3 / 4, "1:1": 1, "5:4": 5 / 4,
          "3:2": 3 / 2, "7:4": 7 / 4, "2:1": 2}  # oscillator spikes : pulses


def run(freqs=FREQS, beat_hz=BEAT_HZ, t_end=T_END,
        simulate=pop.simulate_population):
    """Simulate; return pulse times and each oscillator's phase at every pulse.

    wrapped:   phase just before each pulse acts, in [0, 1)
    unwrapped: the same plus the number of spikes fired so far
    Both have shape (n_oscillators, n_pulses).
    """
    dt = pop.single.CFG["dt"]
    beat = np.arange(0.1, t_end, 1 / beat_hz)
    starts = np.random.default_rng(pop.SEED).permutation(
        np.linspace(0.0, pop.START_SPREAD, len(freqs)))
    spikes, traces = simulate(freqs, starts, beat, t_end)

    idx = np.round(beat / dt).astype(int)         # time step of each pulse
    phase = traces[:, idx - 1] + dt * freqs[:, None]
    n_spikes = np.array([np.searchsorted(np.round(s / dt), idx - 1, side="right")
                         for s in spikes])
    return beat, phase % 1.0, n_spikes + phase


def rotation_numbers(beat, unwrapped, transient=TRANSIENT):
    """Mean oscillator cycles per pulse (= mean frequency / pulse frequency)."""
    late = np.flatnonzero(beat >= transient)
    # Slope of a straight-line fit is less sensitive to where the window ends
    return np.polyfit(late, unwrapped[:, late].T, 1)[0]


def predicted_lock(beat_hz=BEAT_HZ):
    """Stable 1:1 phases from the PRC: prc(phi) = 1 - f_natural / f_pulse."""
    phi = np.linspace(0.0, 0.999, 2000)
    shift = np.array([pop.single.prc(p) for p in phi])
    slope = np.gradient(shift, phi)
    stable = (slope < 0) & (slope > -2)
    return phi, np.where(stable, beat_hz * (1 - shift), np.nan)


def log_frequency_axis(axis, ax, which):
    """Put plain-number ticks on a logarithmic frequency axis."""
    ax.set(**{f"{which}scale": "log"})
    axis.set_ticks(FREQ_TICKS, [f"{f:g}" for f in FREQ_TICKS])
    axis.set_ticks([], minor=True)


def plot_entrainment(freqs, beat, wrapped, unwrapped, beat_hz=BEAT_HZ):
    fig, axes = plt.subplot_mosaic([["heat", "stair"], ["strobe", "strobe"]],
                                   figsize=(15, 11), layout="constrained")
    step = np.sqrt(freqs[1] / freqs[0])  # half a log-spaced row
    f_edges = np.append(freqs / step, freqs[-1] * step)
    f_lim = (f_edges[0], f_edges[-1])
    # Same legend entry on every panel; white edge keeps it visible on any colour
    drive = dict(color="black", ls="--", lw=1.2,
                 label=f"driving frequency ({beat_hz:g} Hz)",
                 path_effects=[withStroke(linewidth=3, foreground="white")])
    below = dict(loc="upper center", frameon=False)

    # 1. Relative-phase heatmap
    ax = axes["heat"]
    t_edges = np.append(beat, beat[-1] + 1 / beat_hz) - 0.5 / beat_hz
    mesh = ax.pcolormesh(t_edges, f_edges, wrapped, cmap="twilight",
                         vmin=0, vmax=1, rasterized=True)
    ax.axhline(beat_hz, **drive)
    log_frequency_axis(ax.yaxis, ax, "y")
    ax.legend(bbox_to_anchor=(0.5, -0.12), **below)
    ax.set(xlabel="time (s)", ylabel="natural frequency (Hz, log)", ylim=f_lim,
           title="Relative phase at each pulse")
    fig.colorbar(mesh, ax=ax, label="phase at pulse (cycles)")

    # 3. Rotation number (devil's staircase)
    ax = axes["stair"]
    rot = rotation_numbers(beat, unwrapped)
    ax.plot(freqs, freqs / beat_hz, "--", color="#8a8984", lw=1,
            label="no input (natural / pulse)")
    ax.plot(freqs, rot, "o", color="#2a78d6", ms=3, label="driven")
    for value in RATIOS.values():
        ax.axhline(value, color="0.85", lw=0.8, zorder=0)
    ax.axvline(beat_hz, **drive)
    log_frequency_axis(ax.xaxis, ax, "x")
    y_lim = (0.45, 2.08)
    ax.set(xlabel="natural frequency (Hz, log)", xlim=f_lim, ylim=y_lim,
           ylabel="mean frequency / pulse frequency", title="Rotation number")
    right = ax.secondary_yaxis("right")
    right.set_yticks(list(RATIOS.values()), list(RATIOS))
    right.set_ylabel("ratio (spikes : pulses)")
    ax.legend(loc="upper left", frameon=False)

    # 2. Stroboscopic (Poincare) plot
    ax = axes["strobe"]
    phi, f_lock = predicted_lock(beat_hz)
    ax.plot(phi, f_lock, color="#eb6834", lw=7, alpha=0.4, solid_capstyle="round",
            label="stable 1:1 phase predicted by PRC")
    n = min(N_STROBE, len(beat))
    number = np.arange(len(beat) - n + 1, len(beat) + 1)  # 1-based pulse number
    cmap = LinearSegmentedColormap.from_list("blues", ["#86b6ef", "#0d366b"])
    points = ax.scatter(wrapped[:, -n:], np.repeat(freqs[:, None], n, axis=1),
                        c=np.tile(number, (len(freqs), 1)), cmap=cmap, s=5,
                        linewidths=0, zorder=3)
    ax.axhline(beat_hz, zorder=1, **drive)
    log_frequency_axis(ax.yaxis, ax, "y")
    ax.set(xlabel="phase at pulse (cycles)", ylabel="natural frequency (Hz, log)",
           xlim=(0, 1), ylim=f_lim,
           title=f"Stroboscopic plot: last {n} pulses")
    ax.legend(bbox_to_anchor=(0.5, -0.09), ncols=2, **below)
    fig.colorbar(points, ax=ax, label="pulse number")

    for name in ("stair", "strobe"):
        axes[name].spines["top"].set_visible(False)
    fig.suptitle(f"{len(freqs)} oscillators, {freqs[0]:g}-{freqs[-1]:g} Hz, "
                 f"driven at {beat_hz} Hz")
    return fig


if __name__ == "__main__":
    plot_entrainment(FREQS, *run())
    plt.show()
