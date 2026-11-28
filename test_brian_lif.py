import brian2 as b2
import matplotlib.pyplot as plt


def main() -> None:
    b2.start_scope()

    tau = 10 * b2.ms
    eqs = """
    dv/dt = (1 - v) / tau : 1
    """

    group = b2.NeuronGroup(1, eqs, threshold="v > 0.8", reset="v = 0", method="exact")
    state = b2.StateMonitor(group, "v", record=True)
    spikes = b2.SpikeMonitor(group)

    b2.run(100 * b2.ms)

    print(f"Spike count: {spikes.num_spikes}")
    print(f"Spike times: {spikes.t}")

    plt.figure(figsize=(8, 4))
    plt.plot(state.t / b2.ms, state.v[0], label="v")
    plt.axhline(0.8, linestyle="--", label="threshold")
    plt.xlabel("Time (ms)")
    plt.ylabel("Membrane potential v")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
