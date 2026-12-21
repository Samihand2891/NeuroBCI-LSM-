"""Paste after run_eeg_trial.py. Reads existing monitors; no simulation run."""

import brian2 as b2
import numpy as np
import matplotlib.pyplot as plt

BIN_MS = 50.0
START_MS, END_MS = 1000.0, 1150.0
NEURON = 0  # Current state recordings contain neurons 0 and 10.

plot_times = np.asarray(spike_monitor.t / b2.ms)
plot_ids = np.asarray(spike_monitor.i)
plot_n = len(spike_monitor.source)
plot_signs = np.asarray(spike_monitor.source.outgoing_sign[:])
plot_trial_ms = np.asarray(eeg_trial_counts).shape[1] * float(eeg_dt_ms)
plot_stop_ms = float(eeg_net.t / b2.ms)
assert BIN_MS > 0 and 0 <= START_MS < END_MS <= plot_stop_ms
if NEURON not in np.asarray(state_monitor.record):
    raise ValueError(f"Choose a recorded neuron: {state_monitor.record}")

# Check the currently referenced synapses, rather than discarded earlier objects.
for label, obj in [("Recurrent", recurrent), ("EEG input", input_synapses)]:
    print(f"{label}: in current network={obj in eeg_net.objects}, active={obj.active}")

# Full-run overview: per-neuron rate in non-overlapping time bins.
plot_edges = np.r_[np.arange(0, plot_stop_ms, BIN_MS), plot_stop_ms]
plot_counts, _, _ = np.histogram2d(
    plot_ids, plot_times,
    bins=[np.arange(plot_n + 1) - 0.5, plot_edges],
)
plot_rates = plot_counts / (np.diff(plot_edges)[None, :] / 1000)
plot_trial_counts = np.bincount(plot_ids[plot_times < plot_trial_ms], minlength=plot_n)
plot_mean_rates = plot_trial_counts / (plot_trial_ms / 1000)
plot_colors = np.where(plot_signs > 0, "tab:blue", "tab:orange")

fig, ax = plt.subplots(
    1, 2, figsize=(13, 4), width_ratios=[3, 1], layout="constrained"
)
mesh = ax[0].pcolormesh(
    plot_edges, np.arange(plot_n + 1) - 0.5, plot_rates,
    cmap="magma", vmin=0, shading="flat",
)
fig.colorbar(mesh, ax=ax[0], label="Spikes/s per neuron")
ax[0].axvline(plot_trial_ms, color="cyan", linestyle="--", label="EEG ends")
ax[0].set(xlabel="Time (ms)", ylabel="Neuron ID", yticks=np.arange(plot_n),
          title=f"Activity in {BIN_MS:g} ms bins")
ax[0].legend(loc="upper right")
ax[1].barh(np.arange(plot_n), plot_mean_rates, color=plot_colors)
ax[1].set(xlabel="Spikes/s", ylabel="Neuron ID", yticks=np.arange(plot_n),
          ylim=(-0.5, plot_n - 0.5), title="Mean during EEG")
plt.show()

# Read the actual input edges and weights to calculate direct EEG additions.
plot_input_i = np.asarray(input_synapses.i[:])
plot_input_j = np.asarray(input_synapses.j[:])
plot_target_edges = plot_input_j == NEURON
plot_target_sources = plot_input_i[plot_target_edges]
plot_target_weights = np.asarray(input_synapses.w_in[:])[plot_target_edges]
plot_eeg_added = (
    np.asarray(eeg_trial_counts)[plot_target_sources]
    * plot_target_weights[:, None]
).sum(axis=0)
plot_input_times = np.arange(len(plot_eeg_added)) * float(eeg_dt_ms)
plot_input_mask = (plot_input_times >= START_MS) & (plot_input_times < END_MS)
plot_zoom = (plot_times >= START_MS) & (plot_times < END_MS)
plot_state_times = np.asarray(state_monitor.t / b2.ms)
plot_state_mask = (plot_state_times >= START_MS) & (plot_state_times < END_MS)
plot_selected_spikes = plot_times[plot_zoom & (plot_ids == NEURON)]

# Short-window explanation: direct input -> spikes -> voltage/reset -> net drive.
fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True, layout="constrained")
ax[0].vlines(
    plot_input_times[plot_input_mask], 0, plot_eeg_added[plot_input_mask],
    color="tab:green", linewidth=1.2,
)
ax[0].set(ylabel="Input increment", title=f"Direct EEG input to neuron {NEURON}")
ax[1].scatter(
    plot_times[plot_zoom], plot_ids[plot_zoom],
    c=plot_colors[plot_ids[plot_zoom]], marker="|", s=100,
)
ax[1].axhspan(NEURON - 0.45, NEURON + 0.45, color="black", alpha=0.08)
ax[1].set(ylabel="Neuron ID", yticks=np.arange(plot_n),
          ylim=(-0.5, plot_n - 0.5), title="Spikes; shaded row is the selected neuron")
ax[2].plot(
    plot_state_times[plot_state_mask],
    np.asarray(state_monitor[NEURON].v)[plot_state_mask],
    color="tab:blue", marker=".", markersize=3, label="Recorded membrane",
)
ax[2].axhline(1, color="gray", linestyle="--", label="Threshold")
ax[2].vlines(plot_selected_spikes, 0, 1, color="red", alpha=0.3, label="Spike times")
ax[2].set(ylabel="Membrane state", title=f"Neuron {NEURON}: integration, reset and refractory")
ax[2].legend(loc="upper right")
ax[3].plot(
    plot_state_times[plot_state_mask],
    np.asarray(state_monitor[NEURON].I_syn)[plot_state_mask],
    color="tab:purple", marker=".", markersize=3,
)
ax[3].set(xlabel="Time (ms)", ylabel="Synaptic drive",
          title="Combined EEG + recurrent drive, with decay")
for panel in ax:
    panel.set_xlim(START_MS, END_MS)
    panel.grid(axis="x", alpha=0.15)
    if START_MS <= plot_trial_ms <= END_MS:
        panel.axvline(plot_trial_ms, color="black", linestyle="--")
        panel.axvspan(plot_trial_ms, END_MS, color="gray", alpha=0.12)
plt.show()

print(f"Mean trial rate: {plot_mean_rates.mean():.2f} spikes/s per neuron")
print(f"Neuron rate range: {plot_mean_rates.min():.2f}-{plot_mean_rates.max():.2f} spikes/s")
