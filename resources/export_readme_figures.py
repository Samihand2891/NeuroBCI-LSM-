"""Export saved notebook PNGs for README.md without executing notebook cells.

Run from any directory with Python 3: python resources/export_readme_figures.py
Only Python's standard library is required. Cell indices in provenance are zero-based.
"""

import base64
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs" / "figures"
# filename, source notebook, zero-based cell, PNG number within that cell
FIGURES = [
    ("raw_eeg_classes.png", "1_Dataset_exploration.ipynb", 10, 0),
    ("class_power_spectra.png", "2_Signal_Analysis.ipynb", 4, 0),
    ("preprocessing_comparison.png", "3_Preprocessing.ipynb", 5, 0),
    ("csp_lda_confusion.png", "4_Baseline_.ipynb", 9, 0),
    ("delta_encoding.png", "5_spike_encoding.ipynb", 6, 0),
    ("lif_neuron.png", "Neuron_model.ipynb", 5, 0),
    ("eeg_reservoir_response.png", "6_SNN_Reservoir.ipynb", 13, 0),
    ("reservoir_activity.png", "6_SNN_Reservoir.ipynb", 15, 0),
    ("reservoir_timing_zoom.png", "6_SNN_Reservoir.ipynb", 15, 1),
    ("r08_readout_comparison.png", "8_Readout.ipynb", 6, 0),
    ("r08_subject_confusion.png", "8_Readout.ipynb", 7, 0),
    ("r12_confusion.png", "9_Evaluation.ipynb", 8, 0),
]


def collect_figures():
    """Validate all sources before writing any images; return bytes and provenance."""
    collected = []
    for filename, notebook, cell_index, image_index in FIGURES:
        source = ROOT / "notebooks" / notebook
        notebook_bytes = source.read_bytes()
        document = json.loads(notebook_bytes)
        cell = document["cells"][cell_index]
        outputs = [
            output for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        if image_index >= len(outputs):
            raise ValueError(f"Missing saved PNG: {notebook}, cell {cell_index}, image {image_index}")
        encoded = outputs[image_index]["data"]["image/png"]
        if isinstance(encoded, list):
            encoded = "".join(encoded)
        payload = base64.b64decode(encoded)
        if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG signature: {filename}")
        provenance = {
            "figure": f"docs/figures/{filename}",
            "notebook": source.relative_to(ROOT).as_posix(),
            "cell_index_zero_based": cell_index,
            "png_index_in_cell": image_index,
            "execution_count": cell.get("execution_count"),
            "notebook_sha256": hashlib.sha256(notebook_bytes).hexdigest(),
            "figure_sha256": hashlib.sha256(payload).hexdigest(),
            "origin": "saved notebook output; notebook was not re-executed",
        }
        collected.append((filename, payload, provenance))
    return collected


def main():
    figures = collect_figures()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for filename, payload, _ in figures:
        (DESTINATION / filename).write_bytes(payload)
    (DESTINATION / "manifest.json").write_text(
        json.dumps([item[2] for item in figures], indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported {len(figures)} saved figures to {DESTINATION}")


if __name__ == "__main__":
    main()
