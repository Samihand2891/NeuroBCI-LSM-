# Change log

## 2026-12-21 — README and saved figures

- Added README.md from the current local notebooks, documenting the actual 12-neuron model, 100 ms features, R04/R08/R12 protocol, recorded metrics, notebook order, Drive artifacts and an editable ongoing-work table.
- Added resources/export_readme_figures.py to validate and extract twelve existing PNG outputs without executing notebooks. Added figure provenance with cell indices and source/image hashes under docs/figures.
- Added explicit Git ignore exceptions for README.md and the three required project documentation files. Captioned the saved encoding demonstration as threshold 1.0, distinct from the 0.5 batch threshold.
- Distinguished saved Colab evidence from fresh execution, flagged the differing classical/SNN training amounts, and kept size sweeps and target-specific inhibition marked planned.
- Verification: exporter execution, PNG signatures/hashes, README relative links and reproducible export were checked locally. No EEG simulations or training were rerun.

## R12 evaluation

Added `notebooks/10_evaluation.ipynb` to load the saved readouts and associated feature archive, replay R12 through the same reservoir, and save scores, predictions, features and confusion matrices. Reviewed the eight-subject R08 results: binned features improved mean balanced accuracy from 37.96% to 43.78% and macro F1 from 0.2957 to 0.3930. Mean log loss increased from 1.3674 to 1.4509, driven by S006.

Ran the notebook 08, 09 and 10 Python cells together on synthetic trials using Brian2 2.10.1 and scikit-learn 1.7.2. Verified reference replay, the R12 trial filter, the feature sums, selection transfer and all five evaluation outputs. The Colab notebook defaults to Brian2 2.11.0 to match notebook 08. Real R12 scores remain pending.

## Subject readout training

Created `notebooks/09_readout.ipynb` with ordered Colab cells for archive checks, subject-level R04 model fitting, R08 comparison, plots and saving fitted pipelines and results.

Executed the notebook's Python cells locally with synthetic trials for two subjects under scikit-learn 1.7.2. Verified that each scaler uses its subject's R04 statistics, saved probabilities match reloaded pipelines, both representations use the expected trial counts, missing-class input is rejected, and all five output files are written. The real EEG readouts remain to be trained in Colab.

## Batch reservoir features

Extended `notebooks/08_features.ipynb` to replay the notebook 07 reference trial, build 12 whole-trial and 360 binned features for each R04 and R08 trial, and save both matrices with aligned labels and trial IDs.

Verified the replay and archive locally with synthetic trials in Brian2 2.10.1. A silent trial stayed silent after an active trial, repeated inputs produced identical rows across runs, the temporal counts summed to the whole-trial counts, and the R12 fixture was excluded. The real EEG batch will run in Colab.

## Single-trial reservoir features

Added `notebooks/08_features.ipynb` with a Colab export snippet for notebook 07 and a single-trial spike-count feature checkpoint.

## Interpret and replot the real EEG response

- Reviewed user-supplied real EEG output: exact replay passed for 1247 crossings/771 occupied bins; 4509 reservoir spikes during the three-second trial and 13 in the tail (4522 total). Mean trial rate is 125.25 Hz per neuron, with a 124.00-126.33 Hz range.
- Added `resources/plot_eeg_activity.py` and interpretation guide `resources/reservoir_activity_plotting.md`. The plotting cell reads retained monitors without rerunning or modifying the simulation.
- Added a time-binned per-neuron rate heatmap, trial mean-rate bars, and a short-window view separating direct weighted EEG input, spikes, one membrane trace and its combined synaptic drive.
- Added read-only current-network membership/active status reporting to distinguish abandoned-object warnings from a genuinely missing current synapse object. Actual warning causes remain unconfirmed without those checks.
- Executed the plotting cell on synthetic monitors under Brian2 2.10.1 for neuron 0/ongoing and neuron 10/tail windows. Both figures rendered without advancing simulation time or changing spike records. Verified overview accounting and correct normalization of a shorter final time bin.

## Complete single-trial EEG reservoir cell

- Added `resources/run_eeg_trial.py` and usage guide `resources/reservoir_module_04c_run_eeg.md`. The Colab cell consumes the loaded trial and recreates all objects on a fresh explicit clock.
- Combined counted event replay, 72 signed recurrent synapses and 36 fixed EEG input synapses. Each reservoir neuron receives one chosen UP/DOWN stream per electrode; both input polarities use a positive provisional gain of 0.5.
- Added exact stream/bin/count replay validation, actual-edge structural checks, separate trial/tail spike counts and a 100 ms zero-input tail.
- Added four aligned activity panels: input counts, reservoir raster, example membrane traces and synaptic drive. Preserved trial data and retained monitors for later inspection.
- Executed the full cell with Brian2 2.10.1: silent input remained silent; 1325 synthetic crossings (including a final-bin event) replayed exactly; two fresh executions produced identical spike times/IDs despite old notebook globals. Tail had no replay events, total duration was 3100 ms, and all plots executed headlessly. Actual EEG and Brian2 2.11.0 remain pending in Colab.

## Explain count-preserving EEG input delivery

- Added `resources/reservoir_module_04b_input_explained.md` with explanatory TimedArray, six-source counted relay and input Synapses snippets. This is not yet a full EEG experiment.
- Kept each bin's crossing multiplicity in event_count and applied w_in times event_count_pre to target I_syn. Used a zero input delay and the saved input clock to avoid reading later bins or duplicating bins.
- Added terminal zero padding for TimedArray, documented default scheduling and separated UP/DOWN identity from reservoir E/I sign. Marked the one illustrated connection and 0.5 gain as examples.
- Materialized current-bin counts with run_regularly into stored integer state so downstream synapses/monitors can read them without a source-subexpression namespace dependency.
- Executed a focused Brian2 2.10.1 synthetic replay check: counts [0,3,1,5] with weight 0.5 produced cumulative target drive [0,1.5,2,4.5,4.5,4.5,4.5]. Verified multiplicity, consecutive bins, target selection, zero padding and delivery timing; actual EEG reservoir execution remains pending.

## EEG input checkpoint: load one saved encoded trial

- Recovered the previous encoder archive schema: counts/y/input_names/dt_ms/threshold in spike_counts.npz, row-aligned metadata.csv and settings.json. Actual Drive files remain unverified.
- Prepared `resources/reservoir_module_04_eeg_input.md` with Colab cells to mount Drive, load an explicitly selected snapshot, validate shapes/count types/labels/stream order/timing, and inspect the first S001/R04 trial.
- Preserved integer crossing multiplicity and existing R04 normalization. Added stream event totals and a count-colored event plot; did not attach EEG input synapses or run the reservoir yet.
- Syntax checked the two cells locally. Actual loading, printed counts and plot remain pending in Colab.

## Latest full-run output: early response matches

- Parsed the user's pasted event/state output: 136 spikes, first at 12 ms and last at 170 ms; no pre-pulse spikes. Counts are [13, 13, 14, 13, 14, 14, 13, 13, 14, 13, 1, 1].
- Confirmed the supplied neuron 2 trace at 10/11/12 ms is [0.45, 0.8325, 0], so this run matches the expected early membrane response. The previous failed assertion came from a different recorded state; its cause is not established.
- Added a read-only source-sign/strength/event-rule inspection to `resources/reservoir_runtime_inspection.md` because the long response differs from the saved local example. No weight or model changes were made and no sign error has yet been confirmed.

## Inspecting positive early spike counts with a failed membrane assertion

- User reports Brian2 2.11.0, a verified pulse, positive early counts, and neuron 2 end-of-step membrane [0, 0, 0]. The cause remains unconfirmed; the old notebook-variable warning says the internal neuron variable is used.
- Added `resources/reservoir_runtime_inspection.md` to print actual equations, threshold/reset, explicit parameters, dtype, recorded timestamps, pre-pulse spikes and neuron 2 state traces without rerunning the failed experiment.
- Strengthened module 3 diagnostics with zero initial state, absent pre-pulse spikes and timestamp checks; supplied namespace={} to runs to avoid implicit notebook namespace collisions.
- A matching temporary Brian2 2.11.0 installation was unavailable from the configured package index. Earlier executed results remain specific to Brian2 2.10.1.
- Executed the latest initial-state/timestamp checks and read-only inspection under Brian2 2.10.1, including an incidental notebook variable named v. The run retained 24 spikes, pre-pulse counts were zero, and explicit run namespaces avoided the collision warning.

## Investigating the reported zero-spike recurrent pulse run

- User supplied a blank raster and confirmed counts [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]. The graph establishes wiring visualization and absent recorded spikes, not the runtime cause.
- Executed the original saved module 3 cells in an isolated temporary Brian2 2.10.1 environment: 16 spikes with recurrence disabled and 24 enabled, first spike at 12 ms in both cases. Structural assertions passed. Global/project Python dependencies were not changed.
- Strengthened module 3 cell 2 with checks for active integration/thresholding, 1 ms dt, actual pulse delivery, and the independently calculated first three membrane updates. Used explicit drive assignment and split the original 200 ms post-pulse simulation into 3 ms and 197 ms.
- Executed the revised cells with recurrence disabled and enabled. All behavioral/structural checks passed, original counts were preserved, and both runs ended at 210 ms.
- The user's Colab mismatch remains unresolved pending their updated diagnostics; no claim was made that inhibition, wiring or pulse amplitude caused the silence.

## Reservoir module 3: recurrent connections

- Prepared `resources/reservoir_module_03.md` with Colab cells that rebuild the 12-neuron population and create fixed, seeded recurrent wiring: five excitatory and one inhibitory source per target, no self-connections or duplicate directed edges (72 synapses).
- Applied each source neuron's `outgoing_sign_pre` directly in the synaptic arrival rule, multiplying a positive strength once and updating the target's fading `I_syn_post`.
- Marked excitatory/inhibitory magnitudes 0.2/0.4 and the 1 ms delay as proposed debugging probes. Added structural assertions on actual Brian2 connections, a signed connectivity matrix, a pulse-driven raster and spike counts.
- Syntax checked both Python cells locally; Brian2 execution, structural assertions and simulation remain pending in Colab. This checkpoint does not establish EEG accuracy or fading memory.

## 2026-12-18

- Reviewed the user's module 1 graph: one spike/reset, a refractory plateau, continued synaptic decay, and a later subthreshold membrane rise are visible. The screenshot does not verify all printed checks.
- Prepared `resources/reservoir_module_02.md`: 12 identical LIF neurons, fixed 10 excitatory/2 inhibitory role labels, three repeated synthetic pulse strengths, a raster, example membrane traces and per-neuron spike counts. Roles will take effect when outgoing synapses are added. Syntax checked locally; Colab execution remains pending.
- Prepared `resources/reservoir_module_01.md` with two pasteable Colab cells for one LIF neuron with decaying synaptic drive, a single synthetic pulse, monitors, checks and a plot. Notebook execution remains with the user.
- Used the discussed 10 ms membrane, 20 ms synaptic decay and 5 ms refractory settings. Marked normalized threshold/reset and stimulus amplitude as debugging choices; EEG performance and numerical sensitivity remain untested.
- Syntax checked the simulation cell locally. Brian2 execution and the Colab checkpoint remain pending; no reservoir population, wiring or readout has been implemented.

## 2026-12-17

- Added Colab instructions to encode all S001–S008 R04/R08/R12 windows with the tested Brian2 function, keeping global row order and fitting normalization on each participant's R04 windows.
- Prepared timestamped Drive storage for event-count arrays, labels, input stream names, metadata, normalization statistics, and encoder settings, followed by a save/readback check.
- Ran the Brian2 batch workflow on 24 synthetic trials with interleaved subject IDs. Verified R04-only calibration, preserved array row order, and compressed array save/readback. Actual EEG batch encoding remains pending in Colab.
- Implemented and tested a Brian2 custom-event delta encoder for the user to copy into Colab. TimedArray supplies held EEG samples, NeuronGroup computes threshold crossings, custom events update the reference, and EventMonitor records crossing counts.
- Executed tests using Brian2 2.10.1 in an isolated validation environment. Tests passed for UP/DOWN polarity, multiple crossings, threshold equality, 160 Hz timing, silent inputs, independent trials, and an independently computed three-channel random-signal encoding.
- Prepared a Colab checkpoint that loads the preprocessing snapshot, fits S001 normalization on R04, and plots one encoded R04 trial. Actual EEG execution remains pending.
- Recorded the user's confirmation to use Brian2 for reservoir development, with LIF NeuronGroup dynamics, fixed Synapses connectivity, spike monitoring, and a separate scikit-learn supervised readout.
- Prepared the bipolar delta-encoding notebook instructions. Normalize per participant using R04 statistics, use a fixed threshold of 0.5 normalized units, and preserve multiple threshold crossings as event counts.
- Map EEG sample times to the first simulation bin at or after acquisition, using a 1 ms grid and resetting the reference to each trial's initial value.
- Added synthetic checks, a waveform reconstruction and event raster, and a full-batch encoding/save workflow. Encoder syntax was checked; NumPy execution and EEG outputs remain pending in Colab.

## 2026-12-16

- Reviewed the user's baseline output: mean R12 accuracy 0.500, balanced accuracy 0.472, and macro F1 0.434, with substantial variation across subjects. These replace the earlier pending-score status for the reported run.
- Prepared a Colab diagnostic cell to compare against a development-set majority-class predictor and inspect row-normalized confusion per subject before changing the model. The cell's syntax was checked; execution on saved predictions remains pending.
- Prepared the CPU CSP + LDA baseline notebook instructions for all eight subjects. R04 trains candidates, R08 selects two or three CSP components by balanced accuracy, and R12 tests the selected model after refitting on R04/R08.
- Added dataset/label/recording checks, per-subject metrics, a combined confusion matrix, and instructions for saving models and results to Drive. Training cell syntax was checked. Actual training and metrics remain pending in Colab.
- Added guidance for loading the saved preprocessing snapshot in another Colab notebook, using its printed Drive folder path and validating labels against the metadata.
- Prepared Colab batch-preprocessing cells for S001–S008 and R04/R08/R12. Each run is referenced and filtered separately, then converted into three-second rest/left/right windows with source metadata and exclusion reasons.
- Added instructions to verify all 24 recording pairs, tabulate retained class counts, and save unnormalized arrays, metadata, exclusions, and preprocessing settings to a new timestamped Drive folder.
- Checked batch window selection, labels, processing order, source identities, and resource cleanup with synthetic recording objects across 24 file names. Real EEG execution remains pending in Colab.

## 2026-12-15

- Prepared the first preprocessing checkpoint for S001R04 in Colab, including average referencing, offline 8–30 Hz filtering, three-second windows for T0/T1/T2, trial metadata, and an original-versus-processed plot. The code preserves the full-dataset path variable and awaits execution on the user's recordings.
- Prepared replacement Colab cells that explicitly select S001–S008 and runs 4, 8, and 12, rebuild the summary from every recording, validate the complete subject/run coverage, and regenerate the count plot. Verification on the user's Colab recordings is pending.

## 2026-12-14

- Prepared two remaining exploration plots for the user to run in Colab: matched-scale raw EEG examples of all three classes and annotation counts grouped by participant. Frequency analysis follows completion of dataset exploration.
- Prepared exploratory power spectrum cells for S001R04 using three-second windows fully contained within annotated rest, left-imagery, and right-imagery intervals. Execution in Colab is pending.
- Updated the proposed Colab event mapping to T0=0 (rest), T1=1 (imagined left fist), and T2=2 (imagined right fist), with matching plot labels. Colab execution remains pending.
- Prepared dataset exploration cells for S001–S008, runs 4, 8, and 12. They check the file selection, list metadata and cue counts, and plot three seconds from the first imagery cue. Execution on the downloaded recordings is pending.
- Prepared a Colab cell to download the PhysioNet EEGBCI recordings to Google Drive with MNE. It supports selecting all participants and runs or just the motor imagery pilot. The download has not been run.
- Diagnosed the reported LIF test failure. The spike and reset checks passed, and the voltage decayed by the expected factor of 0.9. The late pulse produced 0.8 instead of 0.4 at 8 ms.
- Added instructions to check the late stimulus, rebuild the simulation, and rerun the original assertions in Colab. The corrected run is pending.

## 2026-12-13

- Prepared Colab instructions for the first LIF neuron checkpoint in `notebooks/06_neuron_model.ipynb`.
- Calculated the expected synthetic voltage trace and spike time independently. Execution in Brian2 is pending the notebook run.

