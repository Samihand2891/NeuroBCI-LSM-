# Flow

## 2026-12-21 — README figure export

`resources/export_readme_figures.py` reads saved PNG outputs from the executed local notebooks. `collect_figures` resolves each declared notebook/cell/image, decodes and validates PNG bytes, and computes source and image hashes. If a source image is missing, collection fails before any figures are written. `main` creates docs/figures, writes the twelve named images and manifest.json, and prints the export count.

README.md links the exported images and explains the current data, encoder, reservoir, features, readout and evaluation dependencies. Its final table tracks ongoing work and planned optimizations. Changing notebook source alone does not refresh its saved plots; rerun affected notebooks before exporting updated README images. The exporter itself never runs Colab, Drive reads, EEG simulation or fitting.

## R12 evaluation

Notebook 10 opens the notebook 09 folder and verifies the notebook 08 feature archive. It loads the original encoder snapshot, reconstructs the reservoir from the archived edges and checks both feature vectors on a known R04 trial. It restores the initial simulation state and extracts both feature types for each R12 trial. The saved subject pipelines predict R12 probabilities, and the notebook writes the paired scores, plots and trial features under the readout folder.

## Subject readout training

Notebook 09 imports packages and mounts Drive, then loads the feature archive. It checks alignment, temporal-count sums, classes and per-subject run coverage. For each subject, it creates R04 folds and fits both pipelines with GridSearchCV. Selected pipelines predict R08, producing per-trial probabilities, per-subject metrics and confusion plots. The final cell saves models, scores, predictions, R04 cross-validation results and configuration for notebook 10.

## Batch reservoir features

Notebook 08 follows the saved trial’s encoder path and aligns the encoded trials to their metadata. It builds and snapshots the reservoir at time zero. `simulate_trial` restores that snapshot, runs one encoded trial, and returns spike IDs and time steps. `count_features` accumulates spikes by window and neuron, then produces the whole-trial row and the flattened temporal row. After validating the replay against notebook 07, the batch cell processes R04 and R08 and writes a Drive archive for the readout.

## Single-trial reservoir features

Notebook 07 exports spike IDs, times in milliseconds, trial identity, duration, gain and reference counts to a timestamped Drive file. Notebook 08 opens the chosen file, counts spikes before EEG offset, checks agreement with notebook 07 and reshapes counts into one feature row.

## Readable activity inspection without a new simulation

Source: `resources/plot_eeg_activity.py`; interpretation: `resources/reservoir_activity_plotting.md`. No functions added.

1. Read existing spike/state monitors and choose overview bin size, zoom bounds and a recorded neuron ID.
2. Print current recurrent/input synapse network membership and active status, then histogram output spikes by neuron and time. Divide by bin duration to obtain rates; calculate trial-only mean rates for comparison.
3. Plot the full-run rate heatmap and trial mean-rate bars, marking EEG input removal.
4. Read actual input edges terminating on the selected neuron and sum their weight-times-count contributions at each EEG bin.
5. Display a short aligned window of direct EEG additions, all-neuron spikes, the selected neuron's post-reset membrane and net I_syn. Mark spike times and the input-off tail when visible.
6. Change only plotting controls to inspect onset, ongoing activity or the tail; no network state or parameters are changed.

## Complete one-trial EEG simulation

Source: `resources/run_eeg_trial.py`; usage: `resources/reservoir_module_04c_run_eeg.md`. One Colab cell, no functions added.

1. Validate loaded count matrix, input stream order and 1 ms timing; define provisional parameters and trial/tail durations.
2. Create a fresh Clock and zero-initialized 12-neuron LIF group with fixed outgoing signs.
3. Generate signed recurrent wiring, then build the zero-padded TimedArray and six counted relay units.
4. Generate one input from each electrode per target using an independent RNG. Counted input arrivals add gain times event_count to I_syn; recurrent arrivals add signed strength.
5. Attach input count/spike monitors and reservoir spike/state monitors to an explicit Network and simulate the trial plus 100 ms of zero input.
6. Reconstruct all replayed stream/bin/count values and compare them with the original matrix. Separate reservoir spikes before and after trial end.
7. Print input/recurrent accounting, spike counts and input wiring. Plot four activity panels with trial end and tail marked, retaining monitors/arrays for later feature extraction.

## How counted EEG input reaches I_syn

Source: `resources/reservoir_module_04b_input_explained.md`. Explanatory snippets; no functions added.

1. Transpose saved (6,time) counts to (time,6), append a zero row, and create a TimedArray on the saved 1 ms grid.
2. A run_regularly operation at the start of each source step copies the appropriate stream/time bin into the input unit's stored integer event_count. A positive count triggers one relay spike for that bin.
3. A zero-delay input synapse reads event_count_pre and adds w_in times that count to its target I_syn_post. Multiple crossings in one bin therefore retain proportional drive.
4. The reservoir's existing synaptic decay/membrane integration, threshold and refractory mechanisms process that drive. Under the default schedule, this input arrival affects the next membrane integration step.
5. Reservoir spikes activate the existing signed recurrent synapses and are recorded as reservoir output. Counted EEG events and reservoir spikes are separate quantities.
6. The complete fixed input wiring, fresh trial reset and output monitors will be assembled in the next runnable cell after the explanation.

## EEG module 4A: saved counts to one inspected trial

Source: `resources/reservoir_module_04_eeg_input.md`. Two Colab cells; no functions added.

1. Mount Google Drive and set the exact encoded snapshot folder printed by the earlier encoder saving cell.
2. Load counts, labels, stream names and dt from spike_counts.npz. Load metadata/settings from that same snapshot.
3. Verify trial count alignment, labels, integer nonnegative event counts, exact six-stream order, (6,3000) per-trial shape, 1 ms timing and saved R04-normalization provenance.
4. Find the first S001/R04 metadata row and select the same array row. Copy its count matrix into eeg_trial_counts and retain source identity/timing variables.
5. Print the trial identity, shape, duration and event statistics; plot nonempty input bins colored by multiplicity.
6. Review this checkpoint before adding count-preserving input replay and fixed input connections to a fresh reservoir. No reservoir state is changed by these cells.

## Follow-up after the latest full-run trace

1. The pasted full run has the expected first four spikes at 12 ms and neuron 2 trace [0.45, 0.8325, 0] at 10/11/12 ms. Accept that initial response checkpoint.
2. Inspect `recurrent.pre.code`, each neuron's outgoing_sign and unique strength magnitudes grouped by source sign using the read-only follow-up in `resources/reservoir_runtime_inspection.md`.
3. Compare the actual event rule with source-sign-times-positive-strength. Resolve any observed rule/sign/magnitude mismatch before explaining the 136-spike response or advancing to EEG input.

## Inspecting the positive-count failed checkpoint

1. After the assertion fails, retain the current objects and run the read-only cell in `resources/reservoir_runtime_inspection.md`.
2. Compare actual equations, threshold/reset, parameters, dtype and recorded times with the intended model. Check whether any spikes occurred before the 10 ms pulse.
3. Use the full neuron 2 membrane/drive traces and event timestamps to distinguish initialization, parameter, timing and monitoring differences. Confirm the actual executed build cell before naming a cause.
4. On the next fresh run, module 3 now checks zero initial state and no pre-pulse spikes, verifies the sampled timestamps, and excludes incidental notebook globals with explicit empty run namespaces.

## Diagnosing a blank recurrent spike raster

1. Rerun module 3 cell 1 to rebuild neurons and wiring. Use the updated cell 2 to print version/dt and check neuron, state updater and spike threshold activity.
2. Record 10 ms of silence, explicitly set and verify the [1.5, 3.0, 4.5] repeated pulse vector.
3. Run three pulse steps before recurrent arrivals can affect the response. Print neuron 2 membrane values and spike counts; verify [0.45, 0.8325, 0] and [0, 0, 1] repeated four times.
4. A failed pulse check points to input assignment. An unexpected early membrane trace points to integration, parameters, initial state or mismatched objects. Correct integration with absent spike/reset points to threshold/reset/monitor configuration.
5. After the early checkpoint passes, run the remaining 197 ms and plot the original matrix/raster. Original-code local control runs produced 16 spikes without recurrence and 24 with recurrence; the user's runtime difference is not yet identified.

## Reservoir module 3: recurrent connections

Source: `resources/reservoir_module_03.md`. Two standalone Colab cells; no project functions added.

1. Rebuild the 12-neuron population with zero dynamic state and the module 2 fixed source roles.
2. For each target, remove itself from source pools, sample five excitatory and one inhibitory source without replacement, and append six source/target pairs. A fixed RNG seed preserves wiring on reruns.
3. Construct Synapses from the reservoir to itself and call connect with those arrays. Assign positive strength magnitudes according to source role and a 1 ms delay.
4. A source spike schedules its outgoing events. On arrival, each event adds source outgoing_sign multiplied by strength to the target's I_syn. This signed drive decays and feeds membrane integration; target firing repeats the process through its own outgoing edges.
5. Inspect actual edges for 72 total connections, no self-connections or duplicates, and exactly five E/one I input per neuron.
6. Add monitors and both neurons/synapses to an explicit Network. Run 10 ms of silence, apply the module 2 pulse pattern once, then observe 200 ms of recurrent response.
7. Plot the signed matrix with target rows/source columns, plot the spike raster, and print counts for review. Rerun both cells together after parameter changes.

If wiring checks fail, inspect source pools and index direction first. If inhibitory arrivals increase drive, inspect source signs and whether the sign is applied more than once. If recurrence seems absent, inspect source spikes, connectivity, delay and Network membership. Fading or sustained activity must be examined before choosing parameters; neither alone establishes useful reservoir features.

## Reservoir module 2: population and fixed outgoing roles

Source: `resources/reservoir_module_02.md`. Standalone Colab cell; no project functions are added.

1. Start a fresh scope, choose a 1 ms time step and create a 12-neuron LIF group with the module 1 dynamics.
2. Initialize v/I_syn to zero and assign outgoing_sign +1 to neurons 0-9 and -1 to neurons 10-11. Future synapses must use these roles when assigning signed weights.
3. Attach a SpikeMonitor for all neurons and a StateMonitor for membrane traces of neurons 0/1/2. Add the population and monitors to an explicit Network.
4. Run 10 ms of silence, inject the repeated pulse vector [1.5, 3.0, 4.5] four times, then simulate 100 ms of decay and firing.
5. Plot all spike times against neuron IDs, color them by outgoing role, and compare the three representative membrane traces. Print ID, role, pulse amplitude and spike count.

Equal pulse amplitudes should give equal responses because dynamics and initial conditions match. An inhibitory role does not reverse its own input or prevent firing; the role will set the sign of its outgoing effects after connectivity is added. If matched-pulse responses differ, inspect initial conditions, parameters and unintended connections before continuing.

## Reservoir module 1: one neuron with fading drive

Source: `resources/reservoir_module_01.md`. No project functions are added; the cell is a standalone Colab checkpoint.

1. Install/import Brian2, start a fresh scope, select NumPy code generation and a 1 ms simulation step.
2. Construct one LIF NeuronGroup with membrane state v and synaptic state I_syn. I_syn decays with a 20 ms time constant and drives membrane integration with a 10 ms time constant.
3. Attach end-of-step StateMonitor and SpikeMonitor objects to an explicit Network. Run 10 ms at zero drive, inject one pulse into I_syn, then run for another 100 ms with no further input.
4. Each step integrates the states, tests the threshold, emits a spike if eligible and resets v. After a spike, v stays at reset during the 5 ms refractory period while I_syn keeps decaying.
5. Check silence, firing, spike spacing, expected Euler current decay and reset. Plot current and membrane traces and print version/spike times for user review.

If current decay is wrong, check the injected amplitude, dt, tau_syn and recording phase. If current is correct but spikes/reset differ, check tau_m, threshold, reset and refractory handling. Rerun the whole simulation cell after edits. Population construction and count-preserving encoder connections follow only after this checkpoint.

## First neuron in `notebooks/06_neuron_model.ipynb`

1. Install Brian2 and import the simulation, array, and plotting libraries.
2. Feed 12 dimensionless stimulus samples to the neuron with one sample per millisecond.
3. The LIF neuron updates its membrane voltage, checks the firing threshold, and resets after firing. Voltage is held at reset during the refractory interval.
4. The voltage monitor records the end-of-step value. The spike monitor records the spike time.
5. The test cell compares both records with the expected values. The plot cell displays the stimulus, voltage, and spike marker.

If the expected spike time differs, check the stimulus samples and simulation time step first. If the spike time matches and the voltage at that time differs, check the reset rule and the voltage monitor's recording phase.

For the late leakage check, trace the initial voltage at 8 ms to the value at 7 ms and the input delivered at 8 ms. With zero voltage at 7 ms and an input of 4.0, the Euler update gives 0.4. The next two steps use zero input and should record 0.36 and 0.324.

## EEG data download in Colab

1. Mount Google Drive so recordings fetched in Colab persist across sessions.
2. Pass participant IDs, run numbers, and the project's raw-data folder to MNE's EEGBCI downloader.
3. Keep the returned list of local EDF paths for the dataset exploration notebook. Change the participant or run selection to retrieve a subset from the same cache.

## Dataset exploration

The summary-building cell must iterate over the full list returned for subjects 1–8 and runs 4, 8, and 12. Append each recording's metadata inside the loop, then create the DataFrame and validate all 24 subject/run pairs before generating the grouped plot.

1. Use the downloader's returned EDF paths to verify all 24 requested participant/run pairs.
2. Read headers and annotations from each file. Standardize channel names and tabulate sampling frequency, channel count, and left/right cue counts.
3. Convert T0, T1, and T2 annotations to events with IDs 0, 1, and 2. Read the first selected event, extract 480 samples at 160 Hz from C3, Cz, and C4, and display those samples in microvolts using its matching class label.
4. Review the table and plot before selecting preprocessing and evaluation partitions.
5. Compare the first valid three-second T0, T1, and T2 segments from S001R04 on shared axes, then aggregate the existing summary table into rest, left, and right annotation counts per participant.

## Exploratory frequency analysis

1. Read S001R04, standardize channel names, and select C3, Cz, and C4.
2. Extract the first three seconds from each T0, T1, or T2 interval whose duration supports that window.
3. Estimate Welch power spectra for each window and average across windows within each class.
4. Plot the three class spectra per channel in microvolts squared per hertz, highlighting the candidate 8–30 Hz analysis band.

## First preprocessing checkpoint

1. Mount Drive and retrieve the cached S001R04 path with a distinct variable.
2. Read the full run, standardize channel names, check sample frequency and selected electrodes, and retain original three-channel data for comparison.
3. Apply average referencing over the EEG montage, filter the run to 8–30 Hz, and then select C3, Cz, and C4.
4. Extract complete three-second windows within T0/T1/T2 annotations. Record each included interval's identity, label, and sample start, and record exclusion reasons for windows that do not fit.
5. Check data shape and finite values, tabulate class counts, and compare original and processed versions of the same samples.

## Batch preprocessing

1. Retrieve and verify the exact 24 EDF paths for subjects 1–8 and runs 4, 8, and 12.
2. Pass each recording to the same preprocessing function. Validate its sampling frequency and channels, apply average reference over the montage, filter to 8–30 Hz, then select C3, Cz, and C4.
3. Extract the first three seconds of each valid T0/T1/T2 interval. Return windows, source metadata, and excluded-interval records, and close the recording even if processing raises an error.
4. Stack the windows into X_all, derive y_all from metadata_all, validate subject/run coverage and unique interval identities, and display class counts per recording.
5. Save arrays, metadata, exclusions, and settings to a new timestamped subfolder under datasets/processed. Array row i corresponds to metadata row i. Training partitions and normalization follow later.

## Loading processed data in another notebook

1. Mount Drive in the destination notebook and set DATA_DIR to the exact folder printed by the preprocessing saving cell.
2. Load EEG arrays, labels, channel order, and sampling frequency from eeg_windows.npz. Load metadata.csv and settings.json from the same folder.
3. Check matching row counts and labels before using source IDs to define evaluation partitions and fitting normalization.

## CPU CSP + LDA baseline

1. Mount Drive and load one explicitly chosen preprocessing snapshot. Verify aligned arrays and metadata, unique interval IDs, and all 24 recording pairs.
2. For each participant, fit two-component and three-component CSP + LDA candidates on R04. CSP produces log-power features, and LDA predicts the three classes with equal priors.
3. Score each candidate on R08 using balanced accuracy and select its component count. Refit the selected pipeline on that participant's R04 and R08 windows.
4. Predict R12 once, store the corresponding source metadata, and calculate per-subject accuracy, balanced accuracy, and macro F1.
5. Display all validation results, test metrics, a classification report, and a combined confusion matrix. Save fitted pipelines and evaluation artifacts with their source snapshot and split settings.

## Baseline diagnosis

1. Use the reported test predictions and matching metadata to calculate each subject's majority-class comparator, choosing that class from R04/R08 labels only.
2. Display normalized confusion rows per subject to identify which true classes are being confused.
3. Choose subsequent feature or channel experiments using development-run validation and retain the first R12 results as the initial observed benchmark.

## Bipolar delta spike encoding

1. Load the saved volt-valued windows, labels, and matching metadata in the encoding notebook.
2. Fit per-channel normalization from each participant's R04 windows and apply the same statistics to their R04/R08/R12 windows.
3. Reset the reference at each trial's first sample. Emit positive or negative event counts for complete threshold crossings and update the reference by that many threshold units.
4. Map events onto a 1 ms grid while retaining their EEG acquisition times. Each three-channel, three-second trial becomes six streams with 3,000 bins.
5. Verify synthetic inputs, reconstruct the reference for a development trial, and visualize the event raster. Encode all trials and save counts, normalization statistics, labels, metadata, and settings to Drive.

The Brian2 implementation supplies the held EEG values through TimedArray, calculates the difference and complete crossing count at the start of a simulation step, and checks UP/DOWN custom events. EventMonitor records the crossing count; event-triggered code updates the reference, which StateMonitor records at the end of the step. The function returns six count streams and the three tracked-reference traces.

For batch encoding, verify all eight subjects and three runs, fit each participant's channel means and standard deviations on R04, and encode their windows at their original row indices. Save the encoded arrays and matching metadata with the normalization and encoder configuration in a new Drive folder. Reopen the compressed archive and compare counts and labels to the in-memory arrays.

## Selected reservoir framework

Brian2 will simulate the LIF reservoir and its fixed synaptic connections. Connect the verified encoder output, reset independent trial states, record reservoir spikes, and calculate firing-rate features. Pass those features to a scikit-learn readout that predicts rest, left imagery, and right imagery. The Brian2 encoder and reservoir integration still require notebook implementation and testing.
