# EEG-based applications using spiking neural networks

> **Only fixed goal** — Build applications that use spiking neural networks (SNNs) to process electroencephalography (EEG) signals.

The application, dataset, architecture, learning rule, parameters, evaluation criteria, and deployment platform are open. The working name *NeuroBCI-LSM* and the number *36* in the folder name come from the original research proposal. They do not constrain the project.

**Current status** — Research planning. The detailed design below is a candidate experiment. No model performance, hardware mapping, or energy savings have been established for this project.

### How to use this document

| Sections | What they cover |
| --- | --- |
| [1–3](#1-project-background-and-context) | Prior work, application selection, and research questions |
| [4–7](#4-candidate-dataset) | A worked motor imagery example, from EEG recordings to labelled trials |
| [8–13](#8-spike-encoding) | Spike encoding, neuron dynamics, reservoir parameters, features, and readout |
| [14–17](#14-baseline-models) | Baselines, data splits, metrics, and nine experiments |
| [18–19](#18-relationship-to-the-36-neuron-btbt-project) | Possible hardware integration and a recorded-data demonstration |
| [20–23](#20-candidate-technology-stack) | Software options, proposed directory layout, roadmap, and possible deliverables |
| [24–25](#24-foundational-references) | Reading list and guidance for future development |

Sections 4–23 preserve the original proposal in enough detail to run it if selected. Instructions in those sections apply within that example. If the application changes, revisit the assumptions that depend on it before reusing any settings.

## 1. Project Background and Context

Samihan Deshmukh is an Electronics and Telecommunication Engineering undergraduate interested in neuromorphic computing, VLSI, digital signal processing, and hardware–software co-design. This project brings together two strands of his prior work.

### Neuromorphic hardware

During a research internship at MeLoDe Labs, IIT Bombay, Samihan worked with a hardware Liquid State Machine (LSM) comprising 36 band-to-band tunnelling (BTBT) spiking neurons and 256 synapses, fabricated in GlobalFoundries 45 nm PDSOI CMOS technology. His work involved FPGA–ASIC interfacing, embedded firmware, spike acquisition, bias configuration, and reservoir characterization for speech recognition.

That experience motivates a research question for EEG. How much useful temporal information can a small network retain when the number of neurons and synapses is limited?

### EEG decoding

Samihan previously worked on motor imagery classification with the following tools and methods.

- Common Spatial Patterns (CSP) and Linear Discriminant Analysis (LDA).
- EEGNet, implemented using PyTorch.
- MNE-Python for EEG signal preprocessing.
- The PhysioNet EEG Motor Movement/Imagery Dataset.

The earlier classifiers provide comparison points for a spiking model. Reuse depends on the availability of the code and whether its labels, preprocessing, and evaluation splits match the new experiment. The internship work remains separate from this project.

## 2. Motivation and application selection

An EEG application uses electrical activity recorded at the scalp to produce an output that matters to a user. A brain–computer interface (BCI) is one possibility. It can translate activity into a command for a cursor or communication interface. Other applications may assign labels to recorded intervals without issuing commands.

### Start with the output

| Possible direction | What the SNN would help produce | What would change in the experiment |
| --- | --- | --- |
| Cued motor imagery | A left or right command after a cue | Use labelled imagery trials and measure accuracy across recording runs. |
| Continuous interaction | A command or a decision to stay idle | Include idle periods, preserve timing, and measure unintended actions per unit of time. |
| Assistive selection | A selected item from several options | Choose recordings with stimulus times and intended targets. Measure selection accuracy and time per selection. |
| Offline EEG annotation | A sequence of labels for recorded intervals | Choose a corpus with matching time annotations. Evaluate on separate recordings or participants. |

Other interests include rehabilitation research, prosthetic interfaces, and wearable devices. The examples describe possible research directions. No application has been selected for deployment.

Before choosing a dataset, define what a single prediction means, when it is due, whether the user is known during training, and what happens when the model is uncertain. A left-or-right classifier can run during a known cue. In continuous use, the same classifier would force a direction even while the user is idle.

### Why explore spiking models?

EEG analysis presents several challenges.

- Low signal-to-noise ratio.
- Significant variation between individuals.
- Temporal and spatial dependencies.
- Limited labelled training data.
- Computational and power constraints in portable devices.

Conventional deep-learning approaches can achieve useful classification performance but generally require training multiple neural network layers and performing dense numerical operations.

A Liquid State Machine offers an alternative approach. It uses a recurrent network of spiking neurons as a dynamic temporal feature extractor, while typically training only a lightweight output layer.

The LSM experiment would test whether a fixed reservoir and a small trainable readout offer the following benefits.

- Useful temporal feature extraction.
- Sparse, event-based information processing.
- Reduced trainable parameter count.
- Lightweight subject-specific calibration.
- Compatibility with compact neuromorphic hardware.
- A practical trade-off between classification performance and computational cost.

These are hypotheses. A small spiking network may still require many simulation steps, and a simpler EEG baseline may perform just as well.

## 3. Research questions

**Across applications, what does the SNN contribute to the chosen EEG task?** Compare it with a suitable baseline on the same data and measure the cost of obtaining each decision. The answer could depend on accuracy, calibration effort, response time, memory, or a combination of these.

### Choices to revisit when the application changes

| Decision | Evidence to collect before committing |
| --- | --- |
| Application and output | Who uses the result, available actions, timing, and the consequences of errors |
| Dataset | Matching tasks and labels, usable participants, signal quality, recording conditions, and access terms |
| Signal representation | Which channels, frequency bands, and time intervals contain useful information for this task |
| SNN and training method | Whether explicit spike encoding, recurrence, a fixed reservoir, or learned spiking layers improve on simpler alternatives |
| Evaluation | What must generalize to a new trial, session, participant, or device and which metric represents success |
| Deployment | Whether offline software, recorded replay, streaming acquisition, or hardware is relevant |

### Original research proposal — motor imagery with a compact LSM

Can a compact, resource-constrained Liquid State Machine effectively classify EEG motor imagery signals while maintaining low spike activity, limited synaptic resources, and lightweight readout training?

The following questions guide that particular experiment.

1. How does reservoir size influence classification performance?
2. Can a reservoir containing only 36 neurons extract useful motor imagery features?
3. Which spike encoding method provides the best accuracy–sparsity trade-off?
4. How do recurrent connectivity, excitation, inhibition, and neuron dynamics affect classification?
5. Does recurrent connectivity improve performance compared with non-recurrent spiking networks?
6. How robust is the reservoir to quantization, noise, and hardware non-idealities?
7. Can subject-specific adaptation be achieved by retraining only the readout?
8. Can this architecture eventually be mapped onto a BTBT-based neuromorphic reservoir?

## 4. Candidate dataset

The [PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)](https://physionet.org/content/eegmmidb/1.0.0/) is a candidate because it contains cued imagery recordings and was used in Samihan’s earlier EEG work. Check the actual files before relying on the nominal values below.

### Dataset specifications

| Parameter | Value |
|---|---|
| Subjects | 109 originally recorded |
| EEG channels | 64 |
| Nominal sampling frequency | 160 Hz |
| Recording format | EDF+ |
| Runs per subject | 14 |
| Relevant motor imagery runs | R04, R08, R12 |
| Approximate duration per task run | 2 minutes |
| Typical imagery trials per relevant run | 15 |
| Classification task | Binary classification |

### Class labels

For the proposed binary task, apply this mapping only to runs R04, R08, and R12.

| Annotation | Meaning in these runs | Treatment |
| --- | --- | --- |
| T0 | Rest | Exclude from this two-class experiment |
| T1 | Imagined left-fist movement | Class 0 |
| T2 | Imagined right-fist movement | Class 1 |

Do not mix actual motor execution runs with motor imagery runs.

The meaning of T1 and T2 depends on the selected run, so label mapping must be explicitly validated.

### Possible evaluation stages

| Stage | Participants | Purpose |
| --- | --- | --- |
| Development | S001–S003 | Inspect recordings, labels, and intermediate plots |
| Initial evaluation | 10 | Check whether results vary across participants |
| Extended evaluation | 20–30 | Examine difficult cases and variability across seeds |
| Broader benchmark | All usable participants | Apply a predefined protocol and report exclusions |

Keep track of participants used to make design choices. When evaluating generalization to new people, reserve unseen participants or repeat model selection inside each training fold.

Validate sampling frequency, channel availability, annotations, recording duration, and trial counts before including a subject.

Record all exclusions and their reasons.

MNE-Python’s EEGBCI loader is one option for retrieving the recordings. Keep a manifest with participant ID, run, file, sampling rate, channel names, annotation counts, retained trials, and exclusion reasons.

## 5. Understanding the EEG Signals

Imagined movements produce changes in oscillatory activity over the sensorimotor cortex.

The relevant phenomenon is Event-Related Desynchronization and Synchronization (ERD/ERS), particularly in the mu and beta frequency bands.

| Frequency band | Range | Relevance |
|---|---|---|
| Mu | 8–13 Hz | Sensorimotor activity |
| Beta | 13–30 Hz | Motor-related cortical activity |
| Combined motor imagery band | 8–30 Hz | Initial classification input |

### Candidate electrode groups

| Channels | Region and interpretation |
| --- | --- |
| C3 | Left sensorimotor region, often informative for right-hand imagery |
| C4 | Right sensorimotor region, often informative for left-hand imagery |
| Cz | Midline sensorimotor region |
| FC3, FCz, FC4 | Frontocentral regions |
| CP3, CPz, CP4 | Centroparietal regions |

Motor imagery often produces contralateral changes in sensorimotor rhythm power, although these patterns vary between subjects.

Inspect power spectra and time-resolved bandpower at C3 and C4 separately for each class in the development data. Look for consistent changes across trials and participants. Avoid hardcoding a side-to-class rule.

## 6. Overall system architecture

The general path is **EEG recording → task-specific preparation → SNN → application output**. A model can accept a separate spike encoder or integrate the conversion to spikes in its first layer.

For the proposed LSM, the stages would connect as follows.

```text
EEG recording + cue annotations
                │
                ▼
Channel checks, referencing, filtering, epoch extraction
                │
                ▼
Labelled trial ────────────────► CSP + LDA or EEGNet comparison
                │
                ▼
Spike encoder ─────────────────► Spike counts + linear classifier
                │
                ▼
Input synapses ──► Recurrent LIF reservoir ◄── Previous spikes
                            │                        ▲
                            ├────────────────────────┘
                            ▼
                 Reservoir state features
                            │
                            ▼
                   Trained linear readout
                            │
                            ▼
                 Left or right prediction
                            │
                            ▼
                   Cued cursor movement
```

Carry participant, run, trial, and timing information alongside each signal. Labels are used for training and scoring. The inference path only receives information that would be available at decision time. Keeping these stages separate allows the encoder, neuron model, reservoir, and readout to change independently.

## 7. EEG Preprocessing Pipeline

The proposed software pipeline uses MNE-Python, NumPy, and SciPy.

### Processing stages

1. Download and load the EDF recordings.
2. Standardize EEG channel names.
3. Apply the appropriate standard EEG electrode montage.
4. Validate recording metadata and annotations.
5. Mark bad channels and apply common-average referencing over the chosen set of valid electrodes.
6. Apply an 8–30 Hz bandpass filter.
7. Select the required EEG channels.
8. Extract motor imagery events.
9. Segment EEG into labelled epochs.
10. Assign trials to partitions before estimating channel means and standard deviations. Apply training statistics to the other partitions.
11. Generate datasets with subject, run, trial, and class metadata.

### Initial preprocessing parameters

| Parameter | Initial configuration |
|---|---|
| Sampling frequency | 160 Hz |
| Bandpass filter | 8–30 Hz |
| Reference | Common average |
| Epoch duration | 3 seconds |
| Epoch start | 0 seconds relative to cue |
| Epoch end | 3 seconds, exclusive |
| Samples per epoch | 480 |
| Initial channels | C3, Cz, C4 |
| Extended channels | 9 sensorimotor channels |
| Full benchmark | 64 channels |
| Normalization | Training-set channel-wise z-score |
| Classes | Left and right |

The previous EEGNet implementation used a −0.5 to 2.5 second inclusive epoch containing 481 samples. This configuration can be supported as an alternative for reproducing earlier experiments.

The proposed interval is `[0, 3)` seconds relative to the cue. At 160 Hz it includes sample indices 0 through 479. Including the sample at exactly 3 seconds would add a 481st value. Check epoch lengths explicitly before comparing pipelines.

### Expected data representation

| Quantity | Shape |
| --- | --- |
| EEG epochs | `(trials, channels, samples)` |
| EEGNet input | `(trials, 1, channels, samples)` |
| Encoded spikes | `(trials, input_spike_channels, simulation_steps)` |
| Labels | `(trials,)` |

For initial three-channel experiments, a single EEG trial contains an array of shape `(3, 480)`.

Keep offline and streaming filters separate. Streaming decisions may only use samples already received. For offline evaluation, avoid filtering across partition boundaries. When comparing three electrodes with a full montage, document the reference electrodes too. A three-channel input computed using a 64-channel average still depends on the larger acquisition system.

## 8. Spike Encoding

For this LSM, the encoder converts EEG voltages or derived features into timed events. The key comparison is how much task information survives at a given spike count. A sparse representation that discards the useful rhythm changes would be a poor choice.

### A. Rate encoding

Convert normalized EEG amplitude or extracted signal energy into a firing rate.

Use a Poisson process to generate spikes according to the specified rate.

For signed EEG signals, use separate positive and negative encoding channels or a suitable non-negative transformation.

The proposed starting maximum is 100 Hz. Compare 25, 50, 100, and 200 Hz at a 1 ms simulation step. Log the random seed and the mapping from signal amplitude to rate, including clipping.

For a constant rate `r` over a bin lasting `dt` seconds, the probability of at least one event is `1 − exp(−r × dt)`. A binary bin merges multiple events. Record whether the implementation stores a binary event or the full Poisson count. Rate encoding is a useful stochastic baseline, though it can produce high activity.

### B. Bipolar delta modulation

This is the first encoder suggested in the proposal. Maintain a reference for each EEG channel. Emit an UP event when the signal rises by at least the threshold above the reference, or a DOWN event when it falls by at least that amount. Move the reference by one threshold in the event direction.

Try thresholds of 0.25, 0.5, and 1.0 in normalized signal units. With C3, Cz, and C4, the two polarities give six input streams.

**Example.** If the reference is 0.0, the next value is 1.2, and the threshold is 0.5, the signal crosses two levels. A count-based encoder can record two UP events at the sample time and advance the reference to 1.0. A binary interface needs a documented policy for multiple crossings. Test that policy on synthetic ramps before applying it to EEG.

This encoder has several potential advantages.

- Deterministic event generation.
- Potentially sparse representation.
- Compatible with event-based sensor interfaces.
- Preserves temporal waveform changes.

### C. Ben's Spiker Algorithm (BSA)

Implement BSA as an additional encoder using a configurable reconstruction filter and encoding threshold.

Handle signed EEG inputs using separate channels or another documented representation.

This is particularly relevant because BSA was used in the speech-processing pipeline associated with the BTBT reservoir research.

### D. Band-specific feature encoding — extension

Separate EEG into mu and beta frequency bands, then derive bandpower or envelope features before spike encoding.

This may be useful because motor imagery is often represented more clearly through changes in oscillatory power than instantaneous voltage.

Compare this method with direct waveform encoding.

### Encoding evaluation metrics

- Number of spikes per trial.
- Mean firing rate per channel.
- Spike density and sparsity.
- Signal reconstruction error, where applicable.
- Preservation of frequency-band information.
- Final classification accuracy.
- Encoding latency.

## 9. Liquid State Machine Architecture

The reference LSM has three components.

1. Input spike channels.
2. Fixed recurrent reservoir of spiking neurons.
3. Trainable readout classifier.

The example uses 36 neurons to explore the scale of the earlier BTBT reservoir. Keep the neuron count configurable. An ideal leaky integrate-and-fire (LIF) model offers a starting point for testing the following behaviours.

- Integration of synaptic inputs.
- Membrane leakage.
- Firing threshold.
- Spike generation.
- Reset mechanism.
- Refractory period.
- Excitatory and inhibitory synaptic inputs.

In the readout-only experiment, hold input and recurrent synapses fixed. This isolates what the chosen reservoir dynamics contribute. Surrogate-gradient training and spike-timing-dependent plasticity (STDP) could be studied separately if learned spiking connections become relevant.

## 10. Mathematical Neuron Model

The proposal uses a dimensionless, current-based LIF model in discrete time. Its parameters describe a simulation. A physical BTBT circuit would need separate characterization.

### State update

For simulation step `t`, compute the filtered synaptic input and the voltage before reset.

```text
lambda = exp(−dt / tau_m)
beta   = exp(−dt / tau_s)

q[t]     = beta × q[t−1] + W_in × u[t] + alpha_res × W_rec × s[t−1]
V_pre[t] = lambda × V[t−1] + q[t]
```

| Symbol | Meaning |
| --- | --- |
| `dt` | Simulation step, expressed in the same units as the time constants |
| `tau_m`, `tau_s` | Membrane and synaptic time constants |
| `lambda`, `beta` | Fractions of voltage and synaptic drive retained from the previous step |
| `u[t]` | Input spike vector at the current step |
| `W_in`, `W_rec` | Input and recurrent weight matrices, with rows indexing receiving neurons |
| `alpha_res` | Scale applied to recurrent input |
| `s[t−1]` | Reservoir spikes from the preceding step |
| `q[t]` | Filtered synaptic drive |
| `V_pre[t]`, `V[t]` | Membrane voltage before and after the firing decision |

Using the previous step’s reservoir spikes gives recurrent connections a one-step delay. All neurons see the same previous state even if software updates them in a loop.

### Firing, reset, and refractory interval

Apply the following rules independently to each neuron.

| Condition | Spike `s[t]` | Stored voltage `V[t]` | Next action |
| --- | --- | --- | --- |
| Refractory period active | 0 | `V_reset` | Decrement refractory counter |
| Available and `V_pre[t] >= V_threshold` | 1 | `V_reset` | Start refractory counter |
| Available and below threshold | 0 | `V_pre[t]` | Continue integrating |

One candidate convention is to keep updating synaptic drive while clamping voltage. At a 1 ms step with a 2 ms refractory interval, a spike at step 10 would suppress firing at steps 11 and 12. Step 13 would be eligible again. Document how durations are rounded if the ratio is nonintegral.

Test leakage with zero input and zero synaptic drive, threshold equality with a single pulse, inhibition with a negative input, and refractory timing with sustained excitation. These checks help distinguish a neuron bug from a problem in the EEG encoder.

## 11. Reservoir Parameters

These are starting values and candidate sweeps from the proposal. They have no experimental validation or device calibration in this project.

| Parameter | Example value | Experimental range |
|---|---:|---|
| Reservoir neurons | 36 | 12, 24, 36, 72, 128, 256 |
| Excitatory neurons | 29 | Configurable |
| Inhibitory neurons | 7 | Configurable |
| Recurrent connectivity | 20% | 10–60% |
| Input connectivity | 30% | 10–100% |
| Membrane time constant | 20 ms | 5–100 ms |
| Synaptic time constant | 5 ms | 2–50 ms |
| Refractory period | 2 ms | 1–5 ms |
| Simulation timestep | 1 ms | 0.5–2 ms |
| Normalized threshold | 1.0 | 0.5–1.5 |
| Reset potential | 0.0 | Fixed initially |
| Recurrent scaling | 1.0 | 0–3 |
| Input weight magnitude | 0.3 | 0.1–1.0 |
| Excitatory recurrent weight magnitude | 0.1 | Tunable |
| Inhibitory recurrent weight magnitude | 0.2 | Tunable |
| Readout trace time constant | 50 ms | 10–200 ms |
| Random seeds | 42 initially | At least 5 seeds for final experiments |

Use fixed seeded random connectivity initially.

Apply positive outgoing recurrent weights to excitatory neurons and negative outgoing recurrent weights to inhibitory neurons.

Exclude self-connections in the initial implementation.

For 36 neurons, there are 1,260 possible directed recurrent connections excluding self-connections. A 20% connection probability produces approximately 252 connections on average.

The recurrent count alone leaves out input synapses. At 30% input connectivity, six input streams and 36 neurons give another `6 × 36 × 0.30 = 64.8` expected connections. If both kinds share a single budget, the expected total is about 317. Count actual connections for each seed and check the hardware routing rules before comparing against 256 physical synapses.

### Matrix dimensions

For three EEG channels and bipolar delta encoding, one trial passes through the following shapes.

| Quantity | Shape | Interpretation |
| --- | --- | --- |
| EEG trial | `(3, 480)` | Three channels sampled at 160 Hz for three seconds |
| Encoded trial | `(6, 3000)` | Two polarities per channel over 1 ms bins |
| Input weights | `(36, 6)` | Six possible input sources per receiving neuron |
| Recurrent weights | `(36, 36)` | One row per receiver and one column per source |
| Reservoir spikes at one step | `(36,)` | One binary decision per neuron |
| Reservoir raster | `(36, 3000)` | All reservoir spikes during the trial |

An EEG sample arrives every 6.25 ms at 160 Hz. Map each original timestamp onto the simulation grid explicitly. For causal replay, placing an event in the first bin at or after its acquisition time prevents early use. Avoid treating each EEG sample as a 1 ms step or creating extra events through interpolation.

## 12. Reservoir State Extraction

The readout needs a feature vector for each trial. The feature choice determines how much within-trial timing remains available to the classifier.

| Method | Computation | Features with 36 neurons |
| --- | --- | --- |
| Spike counts | Sum each neuron’s spikes over the trial | 36 |
| Mean firing rates | Divide those counts by the duration in seconds | 36 |
| Temporal bins | Compute counts or rates in six successive 500 ms windows | 216 |
| Filtered spike traces | Sample or average a decaying trace per neuron | 36 for one summary, 216 for six windows |

Counts and mean rates differ by a constant factor for trials of equal duration. A comparison with temporal bins asks a different question. For example, a burst at the start and a burst at the end can give the same trial count but different binned features.

### Exponentially filtered spike traces

```text
gamma = exp(−dt / tau_readout)
x[t]  = gamma × x[t−1] + s[t]
```

A short time constant emphasizes recent spikes. A longer time constant retains more of the trial history. Compare the final trace, the time average, and windowed summaries. Begin with one value per neuron to keep the readout small and report any extra storage required by temporal features.

## 13. Readout Layer and Training

The proposed readout is regularized logistic regression. Ridge classification and linear discriminant analysis are alternatives. The reservoir and input weights stay fixed in this experiment.

For a feature vector `x` and binary labels 0 and 1, a single-logit readout computes `z = wᵀx + b`. The model assigns probability `1 / (1 + exp(−z))` to class 1, imagined right-fist movement in this example.

| Readout | Weights | Biases | Trainable scalars |
| --- | --- | --- | --- |
| Binary logistic regression, 36 features | 36 | 1 | 37 |
| Two-output softmax, 36 features | 2 × 36 | 2 | 74 |
| Binary logistic regression, 216 features | 216 | 1 | 217 |

These counts cover the classifier only. Fixed synaptic weights, neuron state, and normalization statistics still occupy memory.

### Training workflow for each split

1. Generate reservoir weights using a fixed seed.
2. Process training EEG trials through the reservoir.
3. Extract reservoir state features.
4. Fit feature normalization using training data.
5. Train the linear readout.
6. Tune hyperparameters using validation data.
7. Evaluate on untouched test data.

For each validation fold, refit all data-dependent preprocessing on its training portion. After selecting settings, refit on the development data before scoring the held-out run.

Reservoir states must be reset between independent offline trials. A continuous streaming experiment should instead maintain state between incoming samples.

## 14. Baseline Models

Compare the LSM against conventional and neuromorphic alternatives.

| Model | Purpose |
|---|---|
| Majority-class classifier | Sanity-check baseline |
| Bandpower + Logistic Regression | Simple EEG feature baseline |
| CSP + LDA | Classical motor imagery classification |
| EEGNet | Compact deep-learning baseline |
| Echo State Network | Non-spiking reservoir baseline |
| Spike encoder + Linear Readout | Determine whether the reservoir adds value |
| Non-recurrent LIF network | Isolate the effect of recurrence |
| Recurrent LIF LSM | Primary proposed model |
| BTBT-inspired LSM | Future hardware-aware model |

All models must use equivalent data partitions, task definitions, and evaluation conditions.

Reuse earlier CSP + LDA and EEGNet implementations where their data handling matches the current protocol. Record input channels, time windows, and reference choices for each model.

## 15. Evaluation Methodology

Choose the evaluation protocol according to the intended user. Each protocol below supports a different claim.

### Subject-specific classification

Train and evaluate a separate readout for each subject.

Use stratified trial-level cross-validation for initial debugging, followed by run-wise evaluation.

### Run-wise generalization

Use two motor imagery runs for development and the remaining run for testing.

Rotate the held-out run across R04, R08, and R12.

| Fold | Development runs | Test run |
| --- | --- | --- |
| 1 | R08, R12 | R04 |
| 2 | R04, R12 | R08 |
| 3 | R04, R08 | R12 |

Within each fold, one development run can serve as training data and the other as validation data, then swap their roles. Select settings from those internal comparisons. Keep the test run out of all model selection. This measures generalization across runs from the same person.

### Subject-independent classification

Train using multiple subjects and evaluate on entirely unseen subjects.

Use grouped cross-validation or leave-one-subject-out evaluation.

### Personalized adaptation — extension

Use a fixed reservoir and adapt only the readout using a small number of labelled trials from a new subject.

Plot performance against the number of labelled calibration trials. Keep the new participant’s calibration trials separate from their evaluation trials.

### Data leakage prevention

- Split data before fitting normalization or supervised feature extraction.
- Keep overlapping windows from the same trial in the same partition.
- Fit CSP only using training data.
- Tune reservoir and encoder parameters without accessing test results.
- Keep subjects separated during subject-independent evaluation.
- Preserve subject and run metadata throughout the pipeline.
- Report mean performance, variability, and results across multiple reservoir seeds.

## 16. Performance Metrics

### Classification performance

- Accuracy.
- Balanced accuracy.
- Macro F1-score.
- Precision and recall.
- Confusion matrix.
- Cohen's kappa.
- Per-subject performance.
- Mean and standard deviation across subjects and seeds.

For this two-class task, balanced accuracy is the mean of left-class recall and right-class recall. Its chance expectation under independent random guessing is 50%. Report the number of test trials alongside the score. A result above 50% alone does not establish statistical significance. A permutation test should respect the grouping of trials and repeat any model selection that used labels.

### Reservoir quality

- Average neuronal firing rate.
- Fraction of silent neurons.
- Fraction of excessively active neurons.
- Spike raster visualization.
- State-space dimensionality.
- Between-class separation.
- Within-class variability.
- Fading memory characteristics.
- Stability under perturbations.

### Computational efficiency

- Total neuron count.
- Number of instantiated synapses.
- Number of trainable parameters.
- Input and reservoir spike counts.
- Synaptic operations per inference.
- Neuron state updates.
- Readout computational cost.
- Model memory footprint.
- Measured software inference latency.

Count synaptic operations using the actual number of outgoing connections activated by each spike.

Distinguish event-driven synaptic operations from clock-driven neuron updates. For example, 36 neurons updated over 3,000 steps give 108,000 potential neuron updates per trial even when few spikes occur. Separate the time spent collecting a decision window from the time spent computing its prediction.

Spike counts and operation counts are computational efficiency proxies. They must not be presented as measured energy consumption.

If energy is estimated later, clearly document the hardware energy model and its assumptions.

## 17. Core research experiments

These nine studies are options for the motor imagery proposal. Start with the comparison that answers the immediate research question. Keep splits, preprocessing, and seeds paired across conditions where possible. Log what changed, which comparison was used, and whether the result supports the hypothesis.

### Experiment 1 — Reservoir scaling

Compare 12, 24, 36, 72, 128, and 256 neurons.

Determine how classification performance changes with reservoir resources.

### Experiment 2 — Spike encoding comparison

Compare rate encoding, delta modulation, BSA, and bandpower-based encoding.

Evaluate accuracy versus spike activity.

### Experiment 3 — Recurrent strength

Sweep alpha_res from 0 to 3.

Study classification accuracy, firing rates, state separation, and reservoir activity.

Setting `alpha_res = 0` disables recurrence. Keep the same input weights and neuron parameters for the paired run. Record how firing rates change so a drop in activity is visible alongside any drop in accuracy.

### Experiment 4 — Reservoir connectivity

Compare connection probabilities and excitation/inhibition configurations.

Determine the effect of recurrent topology on temporal feature extraction.

### Experiment 5 — Channel reduction

Compare 3, 9, and 64 EEG channels.

Compare both accuracy and electrode requirements. If the intent is to reduce acquisition hardware, recompute the reference using only available electrodes.

### Experiment 6 — Temporal decoding

Compare decision windows of 0.5, 1, 2, and 3 seconds.

Measure accuracy against decision latency. Restrict preprocessing and features to the data available by each deadline. Filtering a full trial with future samples can make a short decision window look artificially informative.

### Experiment 7 — Readout complexity

Compare 36-dimensional firing-rate features with filtered traces and 216-dimensional temporally binned features.

Evaluate the accuracy–memory trade-off.

### Experiment 8 — Hardware non-idealities

Possible perturbations include the following.

- 2-bit, 4-bit, and 8-bit weight quantization.
- Membrane threshold variations.
- Synaptic weight variations.
- Timing jitter.
- Neuron mismatch.
- Saturation of firing frequency.

Initially treat these as hypothetical non-idealities. Use measured device distributions only when authorized characterization data becomes available.

### Experiment 9 — BTBT versus ideal LIF

Implement a behavioral model inspired by the published BTBT neuron characteristics.

Compare its reservoir dynamics and classification performance against the ideal LIF reservoir.

This comparison can wait until the reference model is understood and appropriate device information is available.

## 18. Relationship to the 36-Neuron BTBT Project

The original proposal treats BTBT-LSM-36 and the EEG project as separate repositories. Their connection is the possibility of exchanging spike trains through a common interface.

### BTBT-LSM-36 hardware project

- Semiconductor device physics.
- BTBT spiking neuron circuits.
- Hardware reservoir characterization.
- FPGA–ASIC interfacing.
- Embedded firmware.
- Speech recognition experiments.

### Proposed EEG research

- EEG signal processing.
- Spike encoding.
- Reservoir computing algorithms.
- Biomedical inference.
- Resource-constrained classification.
- Hardware-aware model design.

### Possible interface

Keeping the reservoir separate would allow the same encoded trial to be passed through several implementations.

    Input spike trains
           |
    Reservoir backend
           |
    Output spike trains

Possible implementations include the following.

- Ideal LIF simulator.
- Fixed-point LIF simulator.
- BTBT-inspired behavioral simulator.
- Physical neuromorphic hardware through an FPGA interface.

Physical hardware integration requires verification of input routing, synaptic topology, operating timescales, bias settings, and spike acquisition capabilities.

Before connecting hardware, define channel ordering, event timestamps, simultaneous spike handling, trial reset, and output capture. Report simulated, hardware-inspired, and physically measured results separately. Claim physical deployment only after the EEG pipeline has run on the device.

## 19. Candidate demonstration — virtual cursor

Replay a previously unseen recording at its original sampling frequency. During each known imagery interval, pass EEG through the trained pipeline and display the following signals.

- Incoming EEG waveforms.
- Encoded input spike trains.
- Live reservoir spike raster.
- Reservoir firing activity.
- Left-hand and right-hand prediction probabilities.
- Predicted control direction.
- Processing and decision latency.

Use the predicted class to move a virtual cursor left or right. Cue timing can open the decision window. The true cue class must remain hidden from the predictor and cursor controller. Use it only to score the decision afterward.

### Optional extensions

- Send predictions over UART to an ESP32 or TM4C123 microcontroller.
- Control LEDs or a servo motor.
- Develop a virtual robotic arm interface.
- Connect an actual EEG acquisition device in a later phase.

Label the first demonstration as recorded-data replay. Live acquisition would require separate validation of acquisition timing, dropped samples, channel order, filtering, and state management.

Because the first model is binary and excludes rest, the demonstration should operate during known motor imagery windows. Add rest detection or an abstention mechanism before attempting asynchronous control.

The demonstration would be a research prototype. Clinical use and safety-critical control are outside the evidence provided by a replay experiment.

## 20. Candidate technology stack

| Component | Technology |
|---|---|
| Programming language | Python |
| EEG processing | MNE-Python |
| Numerical computation | NumPy, SciPy |
| Initial LSM simulator | NumPy |
| Advanced SNN simulation | Brian2 |
| Machine learning | Scikit-learn |
| EEGNet | PyTorch |
| Visualization | Matplotlib |
| Data management | Pandas, NumPy, HDF5 if needed |
| Experiment configuration | YAML |
| Interactive demonstration | Streamlit or Pygame |
| Testing | Pytest |
| Documentation | Markdown |
| Version control | Git and GitHub |

The proposed development target is a laptop with 16 GB RAM and an NVIDIA RTX 3050 with 4 GB of GPU memory.

The small LSM should primarily run on the CPU. GPU acceleration is optional and most relevant for EEGNet training or larger experiments.

## 21. Proposed repository structure

This layout illustrates how the LSM experiment could be organized as it grows. Create folders as they become useful. The current project folder can retain its existing name.

    Neuron BCI -36/
    ├── README.md
    ├── Context.md
    ├── ChangeLog.md
    ├── Decisions.md
    ├── Flow.md
    ├── ROADMAP.md
    ├── requirements.txt
    ├── configs/
    │   ├── baseline.yaml
    │   └── experiments/
    ├── resources/
    │   ├── papers.md
    │   ├── datasets.md
    │   └── references.md
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── src/
    │   ├── preprocessing/
    │   ├── encoding/
    │   ├── neurons/
    │   ├── reservoir/
    │   ├── features/
    │   ├── readout/
    │   ├── baselines/
    │   └── evaluation/
    ├── scripts/
    │   ├── download_data.py
    │   ├── preprocess.py
    │   ├── train.py
    │   └── evaluate.py
    ├── notebooks/
    ├── experiments/
    ├── results/
    │   ├── figures/
    │   ├── metrics/
    │   └── logs/
    ├── demo/
    ├── docs/
    └── tests/

Keep raw downloads, large intermediate files, and model checkpoints out of version control unless there is a specific reason to include them. Preserve the dataset version, scripts, configuration, and split definitions needed to reproduce the experiment.

## 22. Implementation roadmap for the LSM example

### Before implementation

Select the application, dataset, primary metric, and comparison baseline. Write one sentence describing the claim a successful experiment would support. If the choice is motor imagery, the following phases provide a path from data inspection to a working demonstration.

### Phase 1 — Dataset and EEG exploration

- Download data for three subjects.
- Validate event annotations.
- Visualize raw and filtered EEG.
- Plot power spectral density and sensorimotor activity.
- Reproduce CSP-LDA baseline.

**Checkpoint** — A trial can be traced back to its source run and annotation. The baseline produces predictions for a held-out run.

### Phase 2 — Spiking neuron fundamentals

- Implement an ideal LIF neuron from scratch.
- Verify integration, leakage, firing, reset, and refractory behavior.
- Implement excitatory and inhibitory synapses.
- Test simple recurrent networks using synthetic spike trains.

**Checkpoint** — A short synthetic input produces the expected voltage, spike, reset, and refractory sequence.

### Phase 3 — EEG spike encoding

- Implement bipolar delta modulation.
- Implement rate encoding.
- Visualize encoded EEG.
- Measure spike sparsity.

**Checkpoint** — A constant signal, upward ramp, and downward ramp produce predictable event counts and polarities for the delta encoder.

### Phase 4 — Minimum viable LSM

- Construct a 36-neuron recurrent reservoir.
- Feed encoded EEG trials into the reservoir.
- Generate raster plots.
- Extract firing-rate features.
- Train logistic regression.
- Evaluate binary motor imagery classification.

**Checkpoint** — A held-out trial passes through every stage. Saved settings reproduce its features and prediction.

### Phase 5 — Research experiments

- Expand to more subjects.
- Compare against classical and deep-learning baselines.
- Sweep reservoir size and recurrent strength.
- Compare encoding methods.
- Perform recurrence ablation.
- Investigate computational efficiency.

**Checkpoint** — Results include per-participant scores, seed variability, compute counts, and paired baselines.

### Phase 6 — Optional hardware-aware extensions

- Implement fixed-point or quantized weights.
- Simulate hardware non-idealities.
- Implement a BTBT-inspired neuron model.
- Investigate physical hardware compatibility.

**Checkpoint** — Each hardware assumption is labelled as simulated, estimated, or measured.

### Phase 7 — Application and research documentation

- Build the virtual BCI demonstration.
- Generate publication-style figures.
- Document experimental methodology.
- Prepare a research-style technical report.
- Prepare reproducible results and limitations for review.

**Checkpoint** — Replay uses held-out data and the report describes how to reproduce both successful and unsuccessful runs.

## 23. Possible deliverables

For the motor imagery direction, a useful first milestone would be a reproducible comparison on held-out recordings between an EEG baseline, an encoder-only classifier, and an SNN. A broader study could produce the following artifacts.

- Reusable Liquid State Machine simulator.
- EEG preprocessing pipeline.
- Multiple spike encoding algorithms.
- Configurable recurrent reservoir architecture.
- Lightweight readout training pipeline.
- Reproducible baseline comparisons.
- Reservoir dynamics and hardware-aware analysis.
- Interactive motor imagery demonstration.
- Experimental plots and result tables.
- Research-style technical documentation.

No particular classification accuracy should be promised before experiments are conducted. Negative results and identified limitations are valid research findings.

## 24. Foundational References

1. [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
2. [Real-Time Computing Without Stable States — Maass et al., 2002](https://doi.org/10.1162/089976602760407955)
3. [Quantum Tunnelling based Ultra-compact and Energy Efficient Spiking Neuron enables Hardware Liquid State Machine](https://doi.org/10.21203/rs.3.rs-1008844/v1)
4. [EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain-Computer Interfaces](https://doi.org/10.1088/1741-2552/aace8c)
5. [Decoding EEG With Spiking Neural Networks on Neuromorphic Hardware](https://github.com/combra-lab/snn-eeg)
6. [Quantized Liquid State Machines](https://github.com/m4urin/quantized-liquid-state-machines)
7. [IGITUGraz Liquid State Machine implementation](https://github.com/IGITUGraz/LSM)
8. [Brian2 Documentation](https://brian2.readthedocs.io/)
9. [MNE-Python Documentation](https://mne.tools/stable/)

## 25. Guidance for future development

Begin by checking the current application and experiment decisions. If Samihan chooses another direction, preserve the overall EEG and SNN goal and carry over only the assumptions that still apply. The 36-neuron LSM, motor imagery labels, and PhysioNet runs are examples.

### Research and implementation practices

- Build incrementally and explain the scientific reasoning behind each module.
- Inspect the existing repository before creating or modifying files.
- Prefer transparent implementations using NumPy before introducing complex frameworks.
- Explain mathematical equations and their correspondence to code.
- Keep experiment settings in configuration files.
- Maintain reproducibility through fixed seeds, configuration files, and experiment logs.
- Implement unit tests for neuron dynamics, encoding, matrix dimensions, and event labels.
- Visualize intermediate outputs before integrating modules.
- Validate scientific methodology and prevent data leakage.
- Establish working baselines before introducing advanced features.
- Do not fabricate experimental results.
- Clearly distinguish simulated results, estimated hardware costs, and measured hardware results.
- Do not assume access to proprietary internship code or experimental data.
- Document limitations, design decisions, and unsuccessful experiments.
- Keep the model interface modular if future hardware integration is being considered.

### Project documentation

When writing code, maintain the three project records alongside this context.

| File | What to record |
| --- | --- |
| `ChangeLog.md` | What changed, where it changed, and which checks were run |
| `Decisions.md` | Why a design, parameter, library, or test was chosen, the alternatives considered, and the evidence behind the choice |
| `Flow.md` | How functions and modules exchange data, including shapes, units, state resets, and upstream and downstream dependencies |

### Record for each experiment

- **Question** — What would this experiment establish for the chosen application?
- **Data** — Which dataset version, participants, runs, labels, and exclusions were used?
- **Method** — Which preprocessing, encoding, SNN, readout, parameters, and seeds were used?
- **Comparison** — Which baseline, partition rules, validation procedure, and primary metric were chosen?
- **Outcome** — What was observed, how variable was it, and where are the results stored?
- **Decision** — What will change next, what remains open, and why?

When the application, dataset, or model changes, keep earlier results tied to their original conditions. Update the current direction at the top of this file so future work starts from the latest decision.
