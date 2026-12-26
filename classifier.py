"""Small two-surface classifier with class-specific acceptance limits.

The model learns scaled spectrogram features, class centers and distance limits.
No neural-network weights or externally trained models are used.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json

import numpy as np
from scipy import signal

SAMPLE_RATE_HZ = 19230.76923076923
SAMPLE_COUNT = 962
BASELINE_SAMPLES = round(0.010 * SAMPLE_RATE_HZ)
ANCHOR_SAMPLE = 385
SURFACES = ("table", "ceramic")
DISPLAY_NAMES = {"table": "Surface 1 · table", "ceramic": "Surface 2 · ceramic"}
BAND_EDGES_HZ = (200, 600, 1200, 1600, 2000, 3500, 6000, 8500)
FRAME_LENGTH = 256
FRAME_HOP = 64
PHASE_EDGES_MS = (15, 30)
CANDIDATES = tuple(json.loads((Path(__file__).parent / "filter_candidates.json").read_text()))
THRESHOLD_MULTIPLIER = 1.10
MIN_SEPARATION = 0.10
MODEL_FORMAT = "surface-centroid-v2-filtered"


def read_hit(path):
    """Load a single 50 ms ADC crop and validate its acquisition metadata."""
    with np.load(path, allow_pickle=False) as data:
        required = {"adc_u10", "sample_rate_hz", "adc_stored_bits"}
        if not required.issubset(data.files):
            raise ValueError("Select a saved single-hit NPZ containing adc_u10 and its sample rate.")
        values = np.asarray(data["adc_u10"])
        fs = float(data["sample_rate_hz"])
        bits = int(data["adc_stored_bits"])
        if "sample_index" in data:
            indices = data["sample_index"]
            if indices.shape != values.shape or not np.all(np.diff(indices.astype(np.int64)) == 1):
                raise ValueError("The hit contains missing or unordered samples.")
    if values.shape != (SAMPLE_COUNT,):
        raise ValueError(f"Expected one {SAMPLE_COUNT}-sample crop. For a full run, use the run/cycle selector.")
    if abs(fs - SAMPLE_RATE_HZ) > SAMPLE_RATE_HZ * 1e-8 or bits != 10:
        raise ValueError("This model uses the project's 10-bit, 19230.77 Hz recordings.")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1023):
        raise ValueError("ADC codes must be finite values from 0 to 1023.")
    if np.any(values == 0) or np.any(values == 1023):
        raise ValueError("This clip reaches an ADC rail. Record another tap.")
    return values.astype(np.float64)


def prepare_filter(candidate):
    """Use the exact saved, already compared FIR/IIR coefficients."""
    result = dict(candidate)
    if result.get('family')=='Wavelet':
        import pywt
        wavelet=pywt.Wavelet(result['wavelet'])
        if not 1 <= result['level'] <= pywt.dwt_max_level(SAMPLE_COUNT,wavelet.dec_len):
            raise ValueError('Unsupported wavelet decomposition level for this crop.')
        if result['threshold_multiplier']<0:
            raise ValueError('Wavelet threshold must be nonnegative.')
        return result
    if not result.get("passband_hz") or not (result.get("b") or result.get("sos")):
        raise ValueError("This classifier requires a saved digital band-pass filter.")
    if abs(result['sample_rate_hz']-SAMPLE_RATE_HZ)>1e-6:
        raise ValueError("Filter sample rate differs from the acquisition rate.")
    return result


def wavelet_denoise(centered,settings):
    """Independent db4 block denoising; no band-pass or FFT mask is cascaded."""
    import pywt
    coeffs=pywt.wavedec(centered,settings['wavelet'],mode=settings['mode'],level=settings['level'])
    finest=coeffs[-1]
    sigma=float(np.median(abs(finest-np.median(finest)))/0.6744897501960817)
    threshold=settings['threshold_multiplier']*sigma*np.sqrt(2*np.log(len(centered)))
    # Explicit formula avoids a 0/0 library edge case at a zero threshold.
    details=[np.sign(c)*np.maximum(abs(c)-threshold,0) for c in coeffs[1:]]
    result=pywt.waverec([coeffs[0]]+details,settings['wavelet'],mode=settings['mode'])[:len(centered)]
    return result,{'sigma_hat':sigma,'threshold':float(threshold),
                   'coefficients_total':sum(c.size for c in coeffs),
                   'details_zeroed':sum(int(np.count_nonzero(abs(c)<=threshold)) for c in coeffs[1:])}


def preprocess(raw, preprocessing):
    """Subtract the crop's first-10-ms median, then apply a causal crop filter."""
    baseline = float(np.median(raw[:BASELINE_SAMPLES]))
    centered = np.asarray(raw, dtype=float) - baseline
    if preprocessing.get('family')=='Wavelet':
        filtered,_=wavelet_denoise(centered,preprocessing)
    elif preprocessing.get("sos"):
        filtered = signal.sosfilt(np.asarray(preprocessing["sos"]), centered)
    elif preprocessing.get("b"):
        filtered = signal.lfilter(np.asarray(preprocessing["b"]), [1.0], centered)
    else:
        raise ValueError("The saved model has no digital filter. Use the filtered model.")
    return filtered, baseline, float(np.sqrt(np.mean(centered**2)))


def spectrogram_features(raw, preprocessing):
    """Summarize the unpadded STFT in seven frequency bands and three time spans."""
    filtered, baseline, raw_rms = preprocess(raw, preprocessing)
    frames = np.lib.stride_tricks.sliding_window_view(filtered, FRAME_LENGTH)[::FRAME_HOP]
    window = signal.windows.hann(FRAME_LENGTH, sym=False)
    spectrum = np.fft.rfft(frames * window, axis=1)
    power = abs(spectrum)**2 / window.sum()**2
    frequencies = np.fft.rfftfreq(FRAME_LENGTH, 1 / SAMPLE_RATE_HZ)
    times_ms = (np.arange(len(frames)) * FRAME_HOP + FRAME_LENGTH / 2) / SAMPLE_RATE_HZ * 1000
    phase_indices = np.digitize(times_ms, PHASE_EDGES_MS)
    total_power = max(float(np.mean(power.sum(axis=1))), 1e-20)
    bands = np.stack([
        power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
        for low, high in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:])
    ], axis=1)
    features = []
    names = []
    for phase in range(3):
        section = bands[phase_indices == phase].mean(axis=0) / total_power
        features.extend((10 * np.log10(np.maximum(section, 1e-6))).tolist())
        names.extend(f"phase_{phase + 1}_{lo}_{hi}_Hz_db" for lo, hi in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:]))
    diagnostics = {
        "baseline_adc": baseline, "raw_rms_adc": raw_rms,
        "filtered": filtered, "power": power, "frequencies_hz": frequencies,
        "frame_center_ms_after_crop_start": times_ms,
    }
    return np.asarray(features), names, diagnostics


def fit_geometry(features, labels):
    """Fit a regularized diagonal distance model using the supplied training set."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    mean = x.mean(axis=0)
    # One dB floor limits amplification of almost constant features.
    scale = np.maximum(x.std(axis=0, ddof=1), 1.0)
    z = (x - mean) / scale
    centers = np.stack([z[y == label].mean(axis=0) for label in SURFACES])
    residuals = z - np.stack([centers[SURFACES.index(label)] for label in y])
    pooled_variance = (residuals**2).mean(axis=0)
    # Shrink toward unit variance to keep small-sample distances stable.
    metric_variance = 0.75 + 0.25 * pooled_variance
    return {"mean": mean.tolist(), "scale": scale.tolist(), "centers": centers.tolist(),
            "metric_variance": metric_variance.tolist()}


def class_distances(features, geometry):
    z = (np.asarray(features) - geometry["mean"]) / geometry["scale"]
    residuals = z - np.asarray(geometry["centers"])
    return np.sqrt(np.mean(residuals**2 / geometry["metric_variance"], axis=1))


def training_cv(features, labels):
    """Leave one training hit out, refitting feature scaling and class centers."""
    y = np.asarray(labels)
    folds = []
    for index, truth in enumerate(y):
        keep = np.arange(len(y)) != index
        geometry = fit_geometry(features[keep], y[keep])
        distances = class_distances(features[index], geometry)
        folds.append({"training_row": index, "true_surface": truth,
                      "nearest_surface": SURFACES[int(np.argmin(distances))],
                      "distances": distances.tolist(),
                      "own_distance": float(distances[SURFACES.index(truth)])})
    correct = sum(fold["true_surface"] == fold["nearest_surface"] for fold in folds)
    thresholds = {
        label: THRESHOLD_MULTIPLIER * max(fold["own_distance"] for fold in folds
                                         if fold["true_surface"] == label)
        for label in SURFACES
    }
    return {"correct": correct, "total": len(y), "folds": folds, "thresholds": thresholds}


def decision(features, model, raw_rms):
    """Accept only a supported class with a sufficiently clear relative lead."""
    distances = class_distances(features, model["geometry"])
    thresholds = np.array([model["thresholds"][label] for label in SURFACES])
    ratios = distances / thresholds
    # Distances share one metric; class radii only control acceptance.
    order = np.argsort(distances)
    best, second = map(int, order)
    separation = float((distances[second] - distances[best]) / max(distances[second], 1e-12))
    per_surface = {
        label: {"distance": float(distances[i]), "limit": float(thresholds[i]),
                "distance_over_limit": float(ratios[i]), "inside_limit": bool(ratios[i] <= 1)}
        for i, label in enumerate(SURFACES)
    }
    result = {"prediction": "unknown", "reason": "outside_both_class_limits",
              "nearest_surface": SURFACES[best], "surfaces": per_surface,
              "separation": separation, "minimum_separation": model["minimum_separation"],
              "raw_rms_adc": raw_rms}
    if raw_rms < model["minimum_raw_rms_adc"]:
        result["reason"] = "too_little_signal"
    elif raw_rms > model["maximum_raw_rms_adc"]:
        result["reason"] = "signal_level_outside_training_range"
    elif ratios[best] > 1 and ratios[second] <= 1:
        result["prediction"] = "uncertain"
        result["reason"] = "nearest_class_outside_its_limit"
    elif ratios[best] <= 1:
        if separation < model["minimum_separation"]:
            result["prediction"] = "uncertain"
            result["reason"] = "classes_too_close"
        else:
            result["prediction"] = SURFACES[best]
            result["reason"] = "within_class_limit_and_clear_lead"
    return result


def predict(raw, model):
    features, _, diagnostics = spectrogram_features(raw, model["preprocessing"])
    result = decision(features, model, diagnostics["raw_rms_adc"])
    result["baseline_adc"] = diagnostics["baseline_adc"]
    return result, diagnostics


def train_model(raw_hits, labels, ids):
    """Select preprocessing using the twenty training hits, then freeze a model."""
    comparisons = []
    candidates = []
    for definition in CANDIDATES:
        preprocessing = prepare_filter(definition)
        features = np.stack([spectrogram_features(raw, preprocessing)[0] for raw in raw_hits])
        cv = training_cv(features, labels)
        comparisons.append({
            "preprocessing": preprocessing["name"], "correct": cv["correct"], "total": cv["total"],
            "family": preprocessing["family"], "design_method": preprocessing["method"],
            "passband_hz": preprocessing["passband_hz"],
            "multiplies_per_sample": preprocessing["multiplies_per_sample"],
            "method": "leave-one-out within the twenty training clips",
        })
        candidates.append((preprocessing, features, cv))
    # Wavelet extension declared before evaluation in Wavelet_Selection_Plan.json.
    # Test clips never enter this function. All candidates include filtering.
    best=max(c[2]['correct'] for c in candidates)
    tied=[i for i,c in enumerate(candidates) if c[2]['correct']==best]
    incumbent=next((i for i in tied if candidates[i][0]['name']=='broad_iir_chebyshev2'),None)
    if incumbent is not None:
        selected=incumbent
    else:
        # LTI operation counts do not describe adaptive wavelet block costs.
        selected=min(tied,key=lambda i:(candidates[i][0]['multiplies_per_sample']
                     if candidates[i][0]['multiplies_per_sample'] is not None else float('inf'),i))
    preprocessing, features, cv = candidates[selected]
    rms = np.array([np.std(raw) for raw in raw_hits])
    model = {
        "format": MODEL_FORMAT, "surfaces": list(SURFACES), "preprocessing": preprocessing,
        "geometry": fit_geometry(features, labels), "thresholds": cv["thresholds"],
        "minimum_separation": MIN_SEPARATION,
        "minimum_raw_rms_adc": float(max(0.5, 0.25 * rms.min())),
        "maximum_raw_rms_adc": float(4 * rms.max()),
        "training_ids": list(ids), "training_labels": list(labels),
        "sample_rate_hz": SAMPLE_RATE_HZ, "sample_count": SAMPLE_COUNT,
        "feature_names": spectrogram_features(raw_hits[0], preprocessing)[1],
        "pipeline": "original ADC crop -> first-10-ms median subtraction -> saved causal digital band-pass -> numerical STFT -> 21 features -> class distances and rejection",
        "selection_rule": "Highest training-only LOO nearest-class correct count; on a tie retain the current Chebyshev II incumbent if tied best. Otherwise lower saved direct cost among LTI candidates, then fixed order. Wavelet block cost is not equated with LTI cost.",
        "threshold_method": "1.10 times the largest own-class training leave-one-out distance",
        "preprocessing_selection": comparisons,
        "validation_scope": "One recording per surface. Class rejection thresholds are provisional.",
    }
    return model, cv


def load_model(path):
    model = json.loads(Path(path).read_text())
    if model.get("format") != MODEL_FORMAT:
        raise ValueError("Unsupported classifier model format.")
    prepare_filter(model['preprocessing'])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hit", type=Path, help="One 962-sample hit NPZ")
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "model.json")
    args = parser.parse_args()
    result, _ = predict(read_hit(args.hit), load_model(args.model))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
