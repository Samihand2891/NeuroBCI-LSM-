"""Paste into Colab after loading eeg_trial_counts, eeg_dt_ms, eeg_input_names."""

import brian2 as b2
import numpy as np
import matplotlib.pyplot as plt

# 1. Check the already-loaded EEG trial.
trial_counts = np.asarray(eeg_trial_counts)
dt_ms = float(eeg_dt_ms)
stream_names = list(eeg_input_names)
assert trial_counts.ndim == 2 and trial_counts.shape[0] == 6
assert trial_counts.shape[1] > 0
assert np.issubdtype(trial_counts.dtype, np.integer)
assert np.all(trial_counts >= 0)
assert np.isclose(dt_ms, 1.0), "This checkpoint expects 1 ms encoder bins."
assert stream_names == ["C3 UP", "C3 DOWN", "Cz UP", "Cz DOWN", "C4 UP", "C4 DOWN"]

# Starting probes, to be selected later using development data.
N, N_EXC = 12, 10
INPUT_GAIN = 0.5
W_E, W_I = 0.2, 0.4
TAIL_MS = 100.0
trial_ms = trial_counts.shape[1] * dt_ms

# 2. Fresh clock, neurons and dynamic state on every execution.
b2.start_scope()
b2.prefs.codegen.target = "numpy"
trial_clock = b2.Clock(dt=dt_ms * b2.ms)
reservoir = b2.NeuronGroup(
    N,
    """
    dv/dt = (-v + I_syn) / tau_m : 1 (unless refractory)
    dI_syn/dt = -I_syn / tau_syn : 1
    outgoing_sign : integer (constant)
    """,
    threshold="v >= 1", reset="v = 0",
    refractory=5 * b2.ms, method="euler", clock=trial_clock,
    namespace={"tau_m": 10 * b2.ms, "tau_syn": 20 * b2.ms},
)
reservoir.v = 0
reservoir.I_syn = 0
source_signs = np.where(np.arange(N) < N_EXC, 1, -1)
reservoir.outgoing_sign = source_signs

# 3. Five excitatory and one inhibitory recurrent source per target.
rec_rng = np.random.default_rng(42)
rec_sources, rec_targets = [], []
exc_ids = np.flatnonzero(source_signs > 0)
inh_ids = np.flatnonzero(source_signs < 0)
for target in range(N):
    chosen = np.concatenate([
        rec_rng.choice(exc_ids[exc_ids != target], 5, replace=False),
        rec_rng.choice(inh_ids[inh_ids != target], 1, replace=False),
    ])
    rec_sources.extend(chosen)
    rec_targets.extend([target] * 6)

recurrent = b2.Synapses(
    reservoir, reservoir,
    model="strength : 1 (constant)",
    on_pre="I_syn_post += outgoing_sign_pre * strength",
    delay=1 * b2.ms, clock=trial_clock,
)
recurrent.connect(i=rec_sources, j=rec_targets)
rec_i = np.asarray(recurrent.i[:])
rec_j = np.asarray(recurrent.j[:])
recurrent.strength = np.where(source_signs[rec_i] > 0, W_E, W_I)
assert len(rec_i) == 72 and np.all(rec_i != rec_j)
assert len(set(zip(rec_i.tolist(), rec_j.tolist()))) == 72
assert np.all(np.bincount(rec_j[source_signs[rec_i] > 0], minlength=N) == 5)
assert np.all(np.bincount(rec_j[source_signs[rec_i] < 0], minlength=N) == 1)

# 4. Six counted input streams. Terminal zero row stops input after the trial.
input_counts = b2.TimedArray(
    np.vstack([trial_counts.T.astype(float), np.zeros((1, 6))]),
    dt=dt_ms * b2.ms,
)
inputs = b2.NeuronGroup(
    6, "event_count : integer",
    threshold="event_count > 0", reset="", clock=trial_clock,
    namespace={"input_counts": input_counts},
)
inputs.run_regularly("event_count = int(input_counts(t, i))", when="start")

# 5. Each target receives one UP/DOWN stream from each electrode.
input_rng = np.random.default_rng(43)
chosen_streams = 2 * np.arange(3)[None, :] + input_rng.integers(0, 2, size=(N, 3))
input_synapses = b2.Synapses(
    inputs, reservoir,
    model="w_in : 1 (constant)",
    on_pre="I_syn_post += w_in * event_count_pre",
    delay=0 * b2.ms, clock=trial_clock,
)
input_synapses.connect(i=chosen_streams.ravel(), j=np.repeat(np.arange(N), 3))
input_synapses.w_in = INPUT_GAIN
in_i = np.asarray(input_synapses.i[:])
in_j = np.asarray(input_synapses.j[:])
assert len(in_i) == 36
for electrode in range(3):
    assert np.all(np.bincount(in_j[in_i // 2 == electrode], minlength=N) == 1)

# 6. Monitor input multiplicity and reservoir activity; run once from t=0.
input_monitor = b2.SpikeMonitor(inputs, variables=["event_count"])
spike_monitor = b2.SpikeMonitor(reservoir)
trace_ids = [0, N_EXC]  # One excitatory and one inhibitory example.
state_monitor = b2.StateMonitor(
    reservoir, ["v", "I_syn"], record=trace_ids, when="end"
)
eeg_net = b2.Network(
    reservoir, recurrent, inputs, input_synapses,
    input_monitor, spike_monitor, state_monitor,
)
eeg_net.run((trial_ms + TAIL_MS) * b2.ms, namespace={})

# Check exact stream/bin/count replay, including the absence of input in the tail.
input_bins = np.rint(input_monitor.t / (dt_ms * b2.ms)).astype(int)
assert np.all(input_bins < trial_counts.shape[1])
replayed_counts = np.zeros_like(trial_counts)
np.add.at(replayed_counts, (np.asarray(input_monitor.i), input_bins),
          np.asarray(input_monitor.event_count))
np.testing.assert_array_equal(replayed_counts, trial_counts)

spike_times_ms = np.asarray(spike_monitor.t / b2.ms)
spike_ids = np.asarray(spike_monitor.i)
within_trial = spike_times_ms < trial_ms
trial_spike_counts = np.bincount(spike_ids[within_trial], minlength=N)
tail_spike_counts = np.bincount(spike_ids[~within_trial], minlength=N)

print("Brian2:", b2.__version__)
print("Replay verified: stream, bin and event count match the saved trial.")
print("Encoder crossing events:", int(trial_counts.sum()))
print("Occupied input bins (relay spikes):", len(input_monitor.t))
print("Recurrent / EEG input synapses:", len(rec_i), "/", len(in_i))
print("Reservoir spike counts during trial:", trial_spike_counts)
print("Reservoir spike counts during tail:", tail_spike_counts)
print("Total reservoir spikes:", len(spike_times_ms))
print("\nTarget | C3 input | Cz input | C4 input")
for target, selected in enumerate(chosen_streams):
    print(f"{target:6d} | " + " | ".join(stream_names[s] for s in selected))

# 7. Plot input bins, output spikes, membrane state and synaptic drive.
fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, layout="constrained")
streams, bins = np.nonzero(trial_counts)
points = axes[0].scatter(
    bins * dt_ms, streams, c=trial_counts[streams, bins],
    marker="|", s=30, cmap="viridis",
)
axes[0].set(ylabel="EEG stream", yticks=np.arange(6), yticklabels=stream_names,
            ylim=(-0.5, 5.5), title="Encoded EEG input")
if len(bins):
    fig.colorbar(points, ax=axes[0], label="Events per bin")

for label, mask, color in [
    ("Excitatory", spike_ids < N_EXC, "tab:blue"),
    ("Inhibitory", spike_ids >= N_EXC, "tab:orange"),
]:
    axes[1].scatter(spike_times_ms[mask], spike_ids[mask],
                    color=color, marker="|", s=35, label=label)
axes[1].set(ylabel="Neuron ID", yticks=np.arange(N), ylim=(-0.5, N - 0.5),
            title="Reservoir spikes")
axes[1].legend(loc="upper right")

for row, neuron_id in enumerate(trace_ids):
    label = f"Neuron {neuron_id} ({'E' if neuron_id < N_EXC else 'I'})"
    axes[2].plot(state_monitor.t / b2.ms, state_monitor.v[row], label=label)
    axes[3].plot(state_monitor.t / b2.ms, state_monitor.I_syn[row], label=label)
axes[2].axhline(1, color="gray", linestyle=":", label="Threshold")
axes[2].set(ylabel="Membrane state", title="Example neuron states")
axes[3].set(ylabel="Synaptic drive", xlabel="Time (ms)")
axes[2].legend(loc="upper right")
axes[3].legend(loc="upper right")
for ax in axes:
    ax.axvline(trial_ms, color="black", linestyle="--", linewidth=1)
    ax.axvspan(trial_ms, trial_ms + TAIL_MS, color="gray", alpha=0.12)
    ax.set_xlim(0, trial_ms + TAIL_MS)
plt.show()
