# Decisions

## 2026-12-21 — README evidence and plots

- Use conventional README.md for repository rendering, interpreting the requested readme.d as Markdown documentation.
- Describe the notebooks with saved execution outputs as the recorded workflow. The alternate 08/09/10 versions have no saved outputs; the implemented features are 12 whole-trial and 360 temporal counts, superseding earlier discussion proposals.
- Export embedded PNGs rather than simulate or invent missing EEG data. Record notebook/image hashes and cell indices so users can locate the source and refresh figures deliberately.
- Allow the README and required ChangeLog/Decisions/Flow files through the existing Markdown ignore rule so the documentation can be included in Git normally.
- Omit the single-S001 annotation bar chart as evidence for all participants. Use the full preprocessing coverage output instead.
- Report observed balanced accuracy together with macro F1/log loss and training-protocol differences. Do not claim superiority, validated optimal size, hardware power savings or unseen-subject performance.
- Keep an editable optimization log at the README end with evidence, next action and update fields. Preserve existing notebook code and user modifications.

## R12 evaluation

Use the representation recorded by notebook 09 as the primary R12 result and report the other representation for reference. For the reported run, the primary representation is binned counts. Evaluate the original R04-fitted scalers and classifiers. Treat R12 as exploratory because the earlier baseline has already been viewed.

## Subject readout training

Use a StandardScaler and L2 logistic regression pipeline for each subject and representation. Select C from 0.001/0.01/0.1/1/10 using R04-only stratified cross-validation log loss, with the scaler inside the folds. Compare representations by mean R08 balanced accuracy, using counts for exact ties. These are starting experiment choices. Pin scikit-learn 1.7.2 for the C/penalty API. Preserve the source archive hash, model versions and class order with the outputs.

## Batch reservoir features

Use 100 ms windows for the first comparison with whole-trial counts. Keep the same reservoir wiring and weights across trials and restore the starting state for every replay. Validate the batch setup against the reference spike IDs and times before generating the matrices. Save R04 and R08 together with their original run labels so the readout can reproduce the train and validation split.

## Single-trial reservoir features

Use whole-trial per-neuron counts as the first baseline. Exclude post-input tail spikes, retain the label separately, and preserve event times in the saved trial so future temporal features can use the same run.

## Readable EEG reservoir activity plots

- Preserve the existing simulation and build a plotting-only cell. Bin output spikes into 50 ms windows for an overview and retain exact events/state samples in a 150 ms zoom.
- Normalize each heatmap bin by its actual duration and compute mean trial rates excluding the tail. Do not compare encoder counts and reservoir spikes as if they were conserved one-to-one.
- Plot one recorded neuron's membrane at a time and index the state monitor by actual neuron ID. Expose only recorded neuron choices 0/10 to prevent confusing a monitor row with a neuron ID.
- Calculate direct EEG drive additions from actual input edges and weights, then display net I_syn separately because it also includes recurrent contributions and decay.
- Report current network membership before interpreting warnings. Similar high single-trial mean rates suggest inspecting temporal diversity but do not justify automatically changing gain, claiming saturation or inferring class separability.

## Full EEG trial: deterministic construction and explicit timing

- Supply one pasteable cell that recreates the reservoir, input layer, synapses and monitors. Use a fresh Clock shared by every object to avoid dependence on earlier notebook simulation time; use explicit namespaces.
- Keep the discussed recurrent/input degree constraints and independent fixed RNG seeds for reproducible comparisons. Apply inhibitory source signs once in recurrent on_pre; EEG input magnitude stays positive for either polarity.
- Use the previously illustrated gain 0.5 as a starting probe, not a validated EEG parameter. Print the actual per-neuron stream map and activity so the response can guide later development choices.
- Verify exact replay against the original matrix rather than only a sum of events. A weighted count monitor distinguishes occupied bins from crossing multiplicity and detects mistimed or repeated tail events.
- Add 100 ms of zero input after the trial to observe residual activity. Report in-trial and tail spikes separately so future features can use a stated window.
- Record two representative neurons (0 E and 10 I) for readable state plots. Do not assert a desired reservoir spike count or classification result.
- Validate silent input, exact counted replay including the final bin, and repeatability despite prior notebook globals. These target the earlier state/timing failures without imposing a synthetic firing count on real EEG.

## Counted relay for encoded EEG input

- Explain the input adapter before assembling a full runnable EEG network, as requested. Use six non-LIF replay source units, one per encoder stream, with one relay spike per occupied bin and event_count storing crossing multiplicity.
- Use TimedArray on the transposed saved counts and append a zero row because TimedArray repeats its boundary values outside the supplied time interval.
- Deliver event_count_pre times a synaptic input weight to I_syn_post. Keep input delay zero because this subexpression reads the source's current bin at delivery; delayed transmission would require retaining the original count.
- Match replay dt to the saved bin interval. Retain default Brian2 scheduling and document that the arriving drive affects membrane integration on the next step.
- Materialize each current bin into an integer state variable with run_regularly at the start of the step. This avoids downstream synapses/monitors needing to resolve an external TimedArray hidden inside a source subexpression.
- Use one C3 UP to neuron 4 connection and gain 0.5 only to illustrate the rule. The later complete map follows the discussed one polarity per electrode per target design. Positive weights for both input polarities are an initial proposal; reservoir recurrent E/I roles remain independent.

## EEG module 4A: establish the data interface first

- Follow the user's request to move to EEG with one input checkpoint: load and inspect an encoded development trial before implementing event replay. This confirms the actual schema and avoids mixing data-loading problems with network-state problems.
- Use the encoder's explicitly selected saved folder and original array row order. Verify labels against metadata, exact stream order, 1 ms bins, three-second duration and nonnegative integer counts.
- Select the first S001/R04 row independent of its class. Reuse saved encoding/normalization without refitting, and keep the class label outside the future simulation input.
- Preserve count magnitudes, including multiple crossings per bin; plot bin count as color instead of collapsing input to binary events.
- Leave input gain and stream-to-neuron wiring for the next cell after actual output is reviewed. Loading data does not imply the previous recurrent discrepancy was resolved or that EEG input integration is complete.

## Accept latest early dynamics; inspect recurrence separately

- Use the actual pasted full-run traces as evidence: their early response passes the intended hand-calculated checkpoint. Do not continue treating that run as a zero-voltage or zero-spike failure.
- The 136-spike response differs from the saved local example; inspect the live synaptic arrival rule, source signs and strength magnitudes before interpreting the difference. Long activity and low inhibitory spike counts alone do not establish incorrect inhibition.
- Keep the source sign and positive magnitude convention. The intended arrival rule applies the source sign exactly once; target signs and signed magnitudes would need separate scrutiny.

## Inspect actual model state before asserting a runtime cause

- The failed early-trace assertion is a mismatch with the diagnostic assumptions, not evidence that the simulator failed. Positive early counts show that neurons did fire in this run.
- Inspect the retained run before recreating objects so spike timing and state evidence are not lost. Request the actual executed build cell if its definitions differ from the saved guide.
- Check both initial state and pre-pulse spike count: a zero end-of-step voltage trace alone can conceal repeated threshold/reset events.
- Pass namespace={} to runs because the saved group defines all external model parameters explicitly. This prevents incidental notebook globals from entering resolution; it does not establish that namespace collisions caused the user's failure.

## Diagnosing the zero-spike pulse response

- Treat the reported all-zero spike counts as an execution/input/state discrepancy to locate. In a zero-initialized network with no background drive, recurrence cannot suppress the first spikes because recurrent arrivals require prior source spikes.
- Reproduce the exact saved code with recurrence both disabled and enabled before changing weights. Local original-code results (16 versus 24 spikes, both starting at 12 ms) show the intended model is excitable, but do not establish the user's runtime cause.
- Add an early behavioral checkpoint derived independently from Euler updates: a 4.5 drive gives membrane states 0.45, 0.8325 and a threshold-crossing 1.155375 before reset. Compare the recorded [0.45, 0.8325, 0] and the four initial spikes at 12 ms.
- Keep the same pulse magnitudes, network parameters and total duration. Replace pulse addition with explicit assignment for a directly verifiable initial condition. Print diagnostics before asserting to preserve evidence when a check fails.

## Reservoir module 3: fixed recurrent wiring

- Reconstruct the neuron population at t=0 in a standalone Colab cell so recurrence is present from the start and previous simulation/monitor state cannot be confused with the new experiment.
- Implement the discussed fixed incoming degree by choosing five distinct excitatory and one inhibitory source for every target, removing the target from each source pool. Sample without replacement using a fixed NumPy seed (42); outgoing degree can vary.
- Keep positive synaptic strength magnitudes and apply `outgoing_sign_pre` in `on_pre`. This makes the stored source role effective without double-applying a negative sign. All outgoing effects from a given neuron have its assigned sign.
- Use proposed debugging magnitudes 0.2 for excitation and 0.4 for inhibition with a 1 ms propagation delay. These are explicit starting probes; five E inputs and one I input do not establish balanced activity.
- Deliver recurrent events to I_syn, preserving the previously chosen synaptic decay, including during membrane refractoriness. Add no plasticity rule.
- Inspect the actual Brian2 edge arrays for degree, self-connection and duplicate errors, and display a signed matrix plus pulse response. Delay EEG integration until the user has inspected this checkpoint.

## Reservoir module 2: neuron population (2026-12-18)

- Start the population checkpoint at 12 neurons, the smallest size in the discussed sweep, with 10 excitatory and 2 inhibitory roles. This is a starting experiment, not a claim that 12 is the best reservoir size.
- Assign indices 0-9 to excitatory roles and 10-11 to inhibitory roles for simple inspection. Store a fixed outgoing sign per neuron for use in later connectivity; the labels alone do not enforce signed synapses.
- Keep all neuron dynamics identical to module 1. Apply repeated pulse amplitudes 1.5/3.0/4.5 to distinguish input-dependent responses from any later network effects. These are debugging inputs, not selected EEG gains.
- Record all spikes but membrane traces only for neurons 0/1/2, one per pulse group. Use a raster and printed counts to include silent neurons and make the population response readable.
- Retain independent neurons for this checkpoint so input response can be inspected before adding recurrent interactions. The cell starts a fresh scope and owns an explicit Network.

## Reservoir module 1: fading synaptic drive (2026-12-18)

- Continue the Colab-first workflow with one module and an output checkpoint at a time. Keep pasteable code in `resources/reservoir_module_01.md`; leave notebook editing and execution to the user.
- Check one LIF neuron with a decaying synaptic state before constructing a population or adding EEG/recurrent connections. This isolates neuron dynamics from input mapping and connectivity bugs.
- Start with the previously discussed 10 ms membrane time constant, 20 ms synaptic time constant and 5 ms refractory period. Use dimensionless threshold 1/reset 0 and an artificial pulse of 3 only as debugging scales, not validated EEG settings.
- Retain a 1 ms Euler step for transparent updates and consistency with the encoder grid. Check time-step sensitivity later before interpreting experimental outcomes.
- Hold membrane state during refractoriness with `(unless refractory)` while synaptic drive continues decaying. Use explicit Network ownership and end-of-step monitoring to make reruns and reset interpretation clear.
- Check silence, firing, spike spacing, synaptic decay and reset using the synthetic stimulus. Leave real EEG execution, wiring parameters and classification choices for later modules.

## First LIF neuron checkpoint

- Use Brian2 with its NumPy backend in a Colab CPU runtime for a single-neuron simulation.
- Use dimensionless voltage and drive, with Euler updates every 1 ms and a membrane time constant of 10 ms. These example values make the expected trace easy to calculate by hand.
- Use a known input sequence to test integration, firing, reset, suppression of a strong input during the refractory interval, and leakage. These checks establish basic neuron behavior before adding EEG or recurrent synapses.
- Record voltage at the end of each simulation step so the recorded voltage at the spike time is the reset value. Record spikes separately.
- Keep the expected leakage values tied to the input of 4.0 at 8 ms. Preserve this assertion when troubleshooting so it can catch a wrong input amplitude as well as a wrong decay rate.

## EEG recordings in Colab

- Encode each participant with their own R04 normalization and write results into the original global trial indices. Save metadata in this same order so future run splits select the correct event streams.
- Store a new timestamped Brian2 encoding snapshot with its source preprocessing path, threshold, time step, input ordering, normalization statistics, and package versions. Read back saved counts and labels before confirming storage.
- The user confirmed Brian2 for reservoir development from this point onward. Use NeuronGroup for LIF neurons, Synapses for fixed input/recurrent connections, and SpikeMonitor/StateMonitor for inspection. Train the readout with scikit-learn.
- Use the tested Brian2 custom-event delta encoder for the next Colab checkpoint. Each EEG channel has UP/DOWN event conditions; EventMonitor captures n_crossings before the reference updates. A single custom event can represent several threshold crossings, and downstream synaptic input must retain this multiplicity.
- Feed the latest acquired EEG sample to each 1 ms simulation step. Initialize the reference from each trial's first sample and record the reference at the end of the step. This reproduces the earlier count-based encoding.
- Begin spike encoding with deterministic bipolar delta modulation and a fixed threshold of 0.5 normalized units. Fit channel means and standard deviations separately for each participant using R04 only and retain them for reproducibility.
- Initialize each trial's delta reference from its first sample. This represents waveform changes and discards the initial absolute level. Keep all crossings as integer counts instead of clipping multiple events in one input bin.
- Preserve 160 Hz acquisition timestamps on a 1 ms simulation grid by placing events in the first bin at or after each sample time. The future reservoir input must multiply synaptic contributions by event counts.
- Preserve the first reported R12 baseline. Inspect per-subject/class confusion and a majority-class comparator before attributing weak scores to an implementation bug or choosing an improvement.
- Select further channel, timing, or feature changes using R04/R08 development results. R12 has now been observed, so subsequent adaptive comparisons on that run are exploratory and require additional untouched recordings for a fresh final generalization claim.
- Use subject-specific CSP + LDA baselines to match the original subject-specific research protocol. Holding out R12 evaluates new recording runs from known participants.
- Select two or three CSP components on R08 using candidates fitted on R04, then refit the chosen pipeline on R04/R08 before a single R12 evaluation. Ties retain two components.
- Use regularized CSP covariance and LDA with automatic covariance shrinkage. Use equal class priors so class frequency alone does not give rest a larger model prior. Pass saved volt-valued windows directly to CSP's log-power transformation.
- Persist the validation search, per-subject test metrics, test predictions, fitted subject models, source data path, and split definition so later SNN comparisons can use the same trials.
- Connect notebooks through an explicitly selected saved preprocessing folder. Read arrays and metadata from that same snapshot to maintain the window-to-label mapping across fresh runtimes.
- Batch all eight participants and three selected runs through the same preprocessing function. Keep each run separate during filtering to preserve later recording-based partitions.
- Keep batch arrays and metadata in distinct variables from the single-recording checkpoint. Save unnormalized volt-valued EEG and matching row-ordered metadata in a new timestamped folder, retaining exclusions and configuration.
- Validate preprocessing on S001R04 before processing all 24 recordings. Use a distinct single-recording path variable so the full participant/run selection is preserved.
- Average-reference the complete EEG montage, excluding channels already marked bad, before selecting C3, Cz, and C4. This three-channel feature representation still uses the full montage for referencing.
- Apply a fixed zero-phase FIR 8–30 Hz filter to each full run before extracting windows. This supports offline analysis. Keep whole runs separate during later evaluation.
- Extract one three-second window per sufficiently long class interval, log shorter intervals, keep EEG in volts, and retain subject, run, annotation index, class, and sample position. Fit normalization after assigning training partitions.
- Recreate the full participant/run path selection when rebuilding summary, since later single-recording exploration can overwrite notebook variables. Check 24 rows and the exact subject/run pairs before plotting counts.
- Complete the exploration notebook with one valid three-second example per class on shared voltage axes and participant-level annotation counts. These counts describe available intervals before preprocessing or window rejection.
- Compare mean Welch power spectra across valid trials for each class at C3, Cz, and C4 using one development recording. Require each three-second segment to fit within its annotation and recording. This inspection precedes filtering and model training.
- Check participant and run coverage, sampling frequency, channel names, and cue counts before preprocessing. Preserve each recording separately during this inspection so participant and run identity remain visible.
- Include rest in the classifier using T0=0, T1=1, and T2=2 for runs 4, 8, and 12. Use the same code-to-label mapping for plots and later classification.
- Display a three-second, three-channel raw EEG segment in microvolts for the first selected event, which can now be rest. Preserve sample times and check annotation duration when extracting training windows.
- Use MNE's EEGBCI downloader to obtain EDF recordings by participant and run and reuse existing files in the project's Drive folder.
- Allow a complete download while selecting runs 4, 8, and 12 for the left-versus-right imagery classifier. Keep the raw recordings and any later derivatives in their respective folders.

