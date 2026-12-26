"""Prepare a two-surface pilot dataset from the two recorded meeting runs."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

RUNS = {
    "table": "2026-11-11_10-43-42_professor_table_test_multiple_hits",
    "ceramic": "2026-11-11_10-45-51_professor_ceramic_test_multiple_hits",
}
SEARCH_MS = (175, 245)
BACKGROUND_MS = (90, 155)
DIAGNOSTIC_BAND_HZ = (3000, 8000)
RMS_MS = 5
NEIGHBORHOOD_MS = (42, 52)
NEIGHBOR_SEPARATION_MS = 18
MIN_BACKGROUND_RATIO = 1.30
MAX_NEIGHBOR_RATIO = 0.75
CROP_MS = (-20, 30)
MAX_PER_SURFACE = 20


def fingerprint(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def read_run(directory):
    raw_path = directory / "Raw/samples.npz"
    event_path = directory / "Raw/events.json"
    summary = json.loads((directory / "Setup/summary.json").read_text())
    with np.load(raw_path) as source:
        indices = source["sample_index"]
        raw = source["adc_u10"]
        rate = float(source["sample_rate_hz"])
        bits = int(source["adc_stored_bits"])
    events = json.loads(event_path.read_text())
    commands = [event for event in events if event["code"] == 3 and event["cycle"] > 0]
    if not (
        summary["transport_ok"] and summary["capture_timing_check_ok"]
        and not summary["simulated"] and not summary["adc_rail_samples"]
        and len(raw) == summary["received_samples"]
        and len(indices) == len(raw) and np.array_equal(indices, np.arange(len(raw)))
        and len(commands) == summary["end_record"]["cycles_commanded"]
        and len({event["cycle"] for event in commands}) == len(commands)
        and bits == 10 and raw.max() < (1 << bits)
    ):
        raise ValueError(f"Unexpected recording or sample coverage: {directory.name}")
    source = {
        "run_id": directory.name, "sample_rate_hz": rate, "adc_stored_bits": bits,
        "samples": len(raw), "commanded_cycles": len(commands),
        "source_samples_sha256": fingerprint(raw_path),
        "source_events_sha256": fingerprint(event_path),
        "crc_errors": summary["crc_errors"],
        "missing_samples": summary["host_missing_samples"],
        "firmware_dropped_samples": summary["firmware_dropped_samples"],
        "adc_rail_samples": summary["adc_rail_samples"], "transport_ok": True,
    }
    return raw, commands, source


def assess(label, raw, commands, source):
    fs = source["sample_rate_hz"]
    n_context = round(0.42 * fs)
    t = np.arange(n_context) / fs * 1000
    search = np.flatnonzero((t >= SEARCH_MS[0]) & (t < SEARCH_MS[1]))
    background = (t >= BACKGROUND_MS[0]) & (t < BACKGROUND_MS[1])
    sos = signal.butter(3, DIAGNOSTIC_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    rows = []
    for event in commands:
        anchor = event["sample"]
        context = raw[anchor:anchor+n_context].astype(float)
        if context.size != n_context:
            raise ValueError(f"Missing diagnostic context for {label} cycle {event['cycle']}")
        band = signal.sosfiltfilt(sos, context - np.median(context))
        rms = np.sqrt(np.maximum(0, ndimage.uniform_filter1d(band**2, round(RMS_MS * fs / 1000))))
        peak = search[np.argmax(rms[search])]
        local = np.flatnonzero(
            (t >= max(150, t[peak] - NEIGHBORHOOD_MS[0]))
            & (t < t[peak] + NEIGHBORHOOD_MS[1])
            & (abs(t - t[peak]) >= NEIGHBOR_SEPARATION_MS)
        )
        other = local[np.argmax(rms[local])]
        background_rms = float(np.quantile(rms[background], 0.95))
        contrast = float(rms[peak] / background_rms)
        competitor = float(rms[other] / rms[peak])
        lo, hi = [anchor + peak + round(offset * fs / 1000) for offset in CROP_MS]
        reasons = []
        if contrast < MIN_BACKGROUND_RATIO:
            reasons.append("weak_burst_against_background")
        if competitor > MAX_NEIGHBOR_RATIO:
            reasons.append("competing_nearby_activity")
        rows.append({
            "id": f"{label}_cycle_{event['cycle']:02d}", "surface": label,
            "source_run": source["run_id"], "source_cycle": event["cycle"],
            "down_command_sample": anchor, "burst_peak_sample": anchor + int(peak),
            "burst_peak_ms_after_command": float(t[peak]),
            "first_sample": lo, "end_sample_exclusive": hi,
            "start_s_after_first_sample": lo / fs, "end_s_exclusive_after_first_sample": hi / fs,
            "sample_rate_hz": fs, "adc_stored_bits": source["adc_stored_bits"],
            "num_samples": hi-lo, "burst_band_rms_adc": float(rms[peak]),
            "background_p95_band_rms_adc": background_rms, "peak_to_background_rms_ratio": contrast,
            "neighbor_ms_after_command": float(t[other]),
            "neighbor_to_peak_rms_ratio": competitor,
            "passes_quality_checks": not reasons,
            "selection_status": "|".join(reasons),
            "relative_path": "",
        })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(output, labels, recordings, audited, selected, sources):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    colors = {"table": "#14647a", "ceramic": "#a14c2d"}
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), layout="constrained")
    for col, label in enumerate(labels):
        color = colors[label]
        rows = [row for row in selected if row["surface"] == label]
        example = min(rows, key=lambda row: abs(
            row["peak_to_background_rms_ratio"] - np.median([r["peak_to_background_rms_ratio"] for r in rows])))
        raw = recordings[label]
        fs = sources[label]["sample_rate_hz"]
        anchor = example["down_command_sample"]
        ix = np.arange(anchor + round(.140 * fs), anchor + round(.300 * fs))
        x = raw[ix].astype(float)
        t = (ix - anchor) / fs * 1000
        ax = axes[0, col]
        ax.plot(t, x - np.median(x), lw=.65, color=color)
        start, stop = [(example[k] - anchor) / fs * 1000 for k in ("first_sample", "end_sample_exclusive")]
        ax.axvspan(start, stop, color=color, alpha=.14, label="Saved clip")
        ax.axvline(example["burst_peak_ms_after_command"], lw=1, ls="--", color=color, label="Burst anchor")
        ax.set(title=f"{label.capitalize()} · example cycle {example['source_cycle']}",
               ylabel="ADC counts about median", xlabel="Time after downward command (ms)",
               xlim=(140, 300), ylim=(-250, 250))
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax = axes[1, col]
        for ok in [False, True]:
            samples = [row for row in audited if row["surface"] == label and (row["selection_status"] == "selected") == ok]
            ax.scatter([s["source_cycle"] for s in samples],
                       [s["peak_to_background_rms_ratio"] for s in samples],
                       s=32, color=color if ok else "#a4a4a4", label="Selected" if ok else "Other cycles")
        ax.axhline(MIN_BACKGROUND_RATIO, c="#666666", ls=":", lw=1)
        ax.set(title=f"{len(rows)} of {sources[label]['commanded_cycles']} cycles selected",
               xlabel="Recorder cycle", ylabel="Burst RMS / pre-burst RMS reference",
               xlim=(0, 31), ylim=(.8, 5))
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(output / "Waveform_Review.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Senior 2 project folder")
    parser.add_argument("output", type=Path, help="Empty output folder")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "Hits").exists():
        raise FileExistsError("Use a new output directory for a rebuild.")

    sources, recordings, audits, ranked = {}, {}, {}, {}
    for label, run_id in RUNS.items():
        raw, commands, source = read_run(args.project / "Runs" / run_id)
        recordings[label] = raw
        sources[label] = source
        audits[label] = assess(label, raw, commands, source)
        ranked[label] = sorted(
            [row for row in audits[label] if row["passes_quality_checks"]],
            key=lambda row: (-row["peak_to_background_rms_ratio"],
                             row["neighbor_to_peak_rms_ratio"], row["source_cycle"]),
        )
    if len({s["sample_rate_hz"] for s in sources.values()}) != 1:
        raise ValueError("These captures must have the same sample rate.")
    count = min(MAX_PER_SURFACE, *(len(rows) for rows in ranked.values()))
    if not count:
        raise ValueError("No balanced set survives the quality checks.")

    for label, candidates in ranked.items():
        folder = output / "Hits" / label
        folder.mkdir(parents=True)
        for rank, row in enumerate(candidates, 1):
            if rank > count:
                row["selection_status"] = "quality_pass_balanced_out"
                continue
            lo, hi = row["first_sample"], row["end_sample_exclusive"]
            raw = recordings[label][lo:hi]
            assert len(raw) == hi-lo and (raw > 0).all() and (raw < 1023).all()
            destination = folder / (row["id"] + ".npz")
            np.savez_compressed(destination, adc_u10=raw,
                                sample_index=np.arange(lo, hi, dtype="uint32"),
                                sample_rate_hz=row["sample_rate_hz"], adc_stored_bits=row["adc_stored_bits"])
            row["selection_status"] = "selected"
            row["relative_path"] = destination.relative_to(output).as_posix()
    audited = [row for rows in audits.values() for row in rows]
    selected = [row for row in audited if row["selection_status"] == "selected"]
    write_csv(output / "manifest.csv", selected)
    write_csv(output / "cycle_quality.csv", audited)
    settings = {
        "use": "Initial training / development candidates. One acquisition run per class.",
        "runs": sources,
        "quality_pass_by_surface": {label: len(rows) for label, rows in ranked.items()},
        "selected_per_surface": count, "selected_total": len(selected),
        "diagnostic_band_hz": DIAGNOSTIC_BAND_HZ, "diagnostic_rms_ms": RMS_MS,
        "peak_search_ms_after_command": SEARCH_MS, "background_ms_after_command": BACKGROUND_MS,
        "background_rms_percentile": 95, "min_peak_to_background_ratio": MIN_BACKGROUND_RATIO,
        "neighbor_window_ms_relative_to_peak": [-NEIGHBORHOOD_MS[0], NEIGHBORHOOD_MS[1]],
        "neighbor_min_ms_after_command": 150,
        "neighbor_min_separation_ms": NEIGHBOR_SEPARATION_MS,
        "max_neighbor_to_peak_ratio": MAX_NEIGHBOR_RATIO,
        "crop_ms_relative_to_burst_peak": CROP_MS,
        "adc_payload": "source ADC codes copied exactly",
        "anchor_meaning": "5 ms band RMS maximum in the search gate, an estimated burst marker",
    }
    (output / "selection.json").write_text(json.dumps(settings, indent=2) + "\n")
    make_plot(output, RUNS, recordings, audited, selected, sources)
    print(f"Selected {len(selected)} clips ({count} per surface).")
    for label in RUNS:
        times = [row["burst_peak_ms_after_command"] for row in selected if row["surface"] == label]
        print(label, f"{len(ranked[label])} passed", f"peaks {min(times):.2f}–{max(times):.2f} ms",
              [r["source_cycle"] for r in selected if r["surface"] == label])


if __name__ == "__main__":
    main()
