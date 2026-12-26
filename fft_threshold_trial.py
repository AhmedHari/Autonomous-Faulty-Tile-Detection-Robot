"""Reproduce the professor's 4-count FFT threshold experiment on two saved hits."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal.windows import hann


THRESHOLD = 4.0
RECORDINGS = {
    "Professor’s office table": "2026-11-11_10-37-07_767405_200-1350Hz_50dB",
    "Ceramic": "2026-11-11_10-38-50_683688_200-1350Hz_50dB",
}


def analyze_hit(result_dir):
    settings = json.loads((result_dir / "settings_and_coefficients.json").read_text())
    with np.load(result_dir / "waveforms.npz", allow_pickle=False) as waveform:
        time = waveform["time_ms_after_B"]
        raw = waveform["input_centered"]
        sample_rate = float(waveform["sample_rate_hz"])

    # Match the displayed single-sided FFT amplitude, including its Hann taper.
    window = hann(raw.size, sym=False)
    tapered = (raw - raw.mean()) * window
    coefficients = np.fft.rfft(tapered)
    amplitude = abs(coefficients) / window.sum()
    amplitude[1:-1 if raw.size % 2 == 0 else None] *= 2
    frequency = np.fft.rfftfreq(raw.size, 1 / sample_rate)
    keep = amplitude >= THRESHOLD
    retained = np.where(keep, coefficients, 0)
    reconstructed = np.fft.irfft(retained, n=raw.size)

    np.testing.assert_allclose(np.fft.irfft(coefficients, n=raw.size), tapered, atol=1e-12)
    np.testing.assert_allclose(np.fft.rfft(reconstructed), retained, atol=1e-10, rtol=1e-12)

    sensitivity = {}
    for level in (3.5, THRESHOLD, 4.5, 5.0):
        mask = amplitude >= level
        trial = np.fft.irfft(np.where(mask, coefficients, 0), n=raw.size)
        sensitivity[str(level)] = {
            "retained_bins": int(mask.sum()),
            "retained_bins_hz": frequency[mask].round(3).tolist(),
            "waveform_difference_relative_to_threshold_4": float(
                np.linalg.norm(trial - reconstructed) / np.linalg.norm(reconstructed)
            ),
        }
    return {
        "time": time,
        "raw": raw,
        "reconstructed": reconstructed,
        "summary": {
            "run": settings["run"],
            "hit": settings["hit"],
            "crop_ms_after_down_command": settings["crop_ms_after_down_command"],
            "sample_rate_hz": sample_rate,
            "source_result": result_dir.name,
            "retained_bin_amplitudes_adc_counts": amplitude[keep].round(4).tolist(),
            "sensitivity": sensitivity,
        },
    }


def plot_comparison(results, output_dir):
    colors = ("#176A80", "#9C492E")
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 9.1), sharey="row")
    fig.subplots_adjust(left=.11, right=.975, top=.845, bottom=.10, hspace=.57, wspace=.17)
    fig.text(.11, .956, "Reconstructing the dominant tones", fontsize=22, weight="bold", color="#183544")
    fig.text(.11, .919, "Two recorded hits  ·  Same 80–250 ms crop  ·  FFT threshold of 4 ADC counts",
             fontsize=11, color="#475960")
    for col, ((name, hit), color) in enumerate(zip(results.items(), colors)):
        time = hit["time"]
        for row, (trace, limits, caption) in enumerate([
            (hit["raw"], (80, 250), "Original crop"),
            (hit["reconstructed"], (80, 250), "Reconstructed waveform"),
            (hit["reconstructed"], (115, 145), "Reconstruction detail"),
        ]):
            ax = axes[row, col]
            ax.plot(time, trace, lw=.82, color=color)
            ax.set_xlim(limits)
            ax.set_title(f"{name} · {caption}" if row == 0 else caption,
                         loc="left", fontsize=11.5, color="#183544", pad=9)
            ax.grid(alpha=.20)
            ax.spines[["right", "top"]].set_visible(False)
            if row == 2:
                ax.set_xlabel("Time after downward command (ms)")
            if col == 0:
                ax.set_ylabel("ADC counts")

    limit = 1.1 * max(np.max(abs(hit["raw"])) for hit in results.values())
    for row in (0, 1):
        axes[row, 0].set_ylim(-limit, limit)
    detail_limit = 1.1 * max(np.max(abs(hit["reconstructed"][
        (hit["time"] >= 115) & (hit["time"] <= 145)
    ])) for hit in results.values())
    axes[2, 0].set_ylim(-detail_limit, detail_limit)
    fig.text(.11, .04, "Inverse FFT uses the retained complex coefficients of the Hann-tapered crop. "
             "The detail panels share a tighter vertical scale.", fontsize=9, color="#475960")
    for extension in ("png", "svg"):
        fig.savefig(output_dir / f"FFT_Threshold_Comparison.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source = args.project_root / "Analysis/Filter Band Test/Results"
    results = {name: analyze_hit(source / folder) for name, folder in RECORDINGS.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, args.output)
    summary = {"threshold_adc_counts": THRESHOLD,
               "recordings": {name: hit["summary"] for name, hit in results.items()}}
    (args.output / "FFT_Threshold_Settings.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
