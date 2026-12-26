"""Local file-selection demo for the two-surface classifier."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen
from urllib.error import URLError
import argparse
import csv
import errno
import io
import json
import webbrowser
import subprocess
import sys
from hashlib import sha256

import classifier
import numpy as np

APP = Path(__file__).resolve().parent
DATASET = APP.parent / "2026-11-11_Office_Tap_Dataset"
PROJECT = APP.parents[2]
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


def extract_run_hit(project, dataset, name, cycle):
    """Reuse the dataset's extraction and quality rules for new recorder runs."""
    run = project / "Runs" / name
    if run.parent.resolve() != (project / "Runs").resolve() or not run.is_dir():
        raise ValueError("Select an existing recorder run.")
    spec = spec_from_file_location("tap_dataset_builder", dataset / "build_dataset.py")
    builder = module_from_spec(spec)
    spec.loader.exec_module(builder)
    raw, events, source = builder.read_run(run)
    chosen = [event for event in events if event["cycle"] == cycle]
    if len(chosen) != 1:
        raise ValueError("This numbered cycle is absent from the recording.")
    row = builder.assess("unlabeled", raw, chosen, source)[0]
    row = {key: value.item() if isinstance(value, np.generic) else value
           for key, value in row.items()}
    if not row["passes_quality_checks"]:
        return None, row
    start = row["first_sample"]
    stop = row["end_sample_exclusive"]
    if stop - start != classifier.SAMPLE_COUNT:
        raise ValueError("This run's sample rate or crop differs from the model.")
    return raw[start:stop].astype(float), row


def figure_data(diagnostics):
    step = 2
    frequency_mask = diagnostics["frequencies_hz"] <= 8500
    power = diagnostics["power"][:, frequency_mask]
    import numpy as np
    db = 10 * np.log10(np.maximum(power, 1e-12))
    # A fixed ADC-based scale supports comparisons between files.
    return {
        "time_ms": (np.arange(0, classifier.SAMPLE_COUNT, step) / classifier.SAMPLE_RATE_HZ * 1000 - 20).tolist(),
        "waveform": diagnostics["filtered"][::step].tolist(),
        "frame_ms": (diagnostics["frame_center_ms_after_crop_start"] - 20).tolist(),
        "frequency_hz": diagnostics["frequencies_hz"][frequency_mask].tolist(),
        "spectrogram_db": db.tolist(),
        "colour_limits_db_adc_power": [-20, 25],
    }


def create_handler(project=PROJECT, dataset=DATASET, app=APP):
    model = classifier.load_model(app / "model.json")
    evaluation = json.loads((app / "evaluation.json").read_text())
    split = list(csv.DictReader((app / "split.csv").open()))
    split_by_id = {row["id"]: row for row in split}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def reply(self, value, status=200, content_type="application/json"):
            body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlparse(self.path)
            try:
                if route.path == "/":
                    self.reply((app / "index.html").read_text(), content_type="text/html")
                elif route.path == "/api/info":
                    runs = []
                    for path in sorted((project / "Runs").iterdir(), reverse=True):
                        settings_path = path / "Setup/run_settings.json"
                        if not settings_path.exists():
                            continue
                        settings = json.loads(settings_path.read_text())
                        firmware = settings.get("firmware", {})
                        if firmware.get("stored_bits") == 10 and not settings.get("simulated"):
                            runs.append(path.name)
                    self.reply({
                        "application": "surface-classifier-demo",
                        "model_format": model['format'],
                        "model_sha256": sha256((app/'model.json').read_bytes()).hexdigest(),
                        "surfaces": classifier.DISPLAY_NAMES, "preprocessing": model["preprocessing"],
                        "thresholds": model["thresholds"], "minimum_separation": model["minimum_separation"],
                        "evaluation": evaluation, "examples": split, "runs": runs,
                    })
                elif route.path == "/api/cycles":
                    name = parse_qs(route.query).get("run", [""])[0]
                    run = project / "Runs" / name
                    if run.parent.resolve() != (project / "Runs").resolve():
                        raise ValueError("Invalid run name.")
                    events = json.loads((run / "Raw/events.json").read_text())
                    self.reply({"cycles": sorted({e["cycle"] for e in events if e["code"] == 3 and e["cycle"] > 0})})
                else:
                    self.reply({"error": "Page not found."}, 404)
            except (ValueError, KeyError, OSError) as error:
                self.reply({"error": str(error)}, 400)

        def do_POST(self):
            route = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    raise ValueError("Select a hit file smaller than 8 MB.")
                body = self.rfile.read(length)
                if route.path == "/api/upload":
                    raw = classifier.read_hit(io.BytesIO(body))
                    result, diagnostics = classifier.predict(raw, model)
                    source = {"kind": "uploaded_hit", "split": "external"}
                elif route.path == "/api/example":
                    payload = json.loads(body)
                    row = split_by_id[payload["id"]]
                    raw = classifier.read_hit(dataset / row["relative_path"])
                    result, diagnostics = classifier.predict(raw, model)
                    source = {"kind": "saved_hit", "id": row["id"], "split": row["split"],
                              "true_surface": row["surface"], "source_cycle": row["source_cycle"]}
                elif route.path == "/api/run":
                    payload = json.loads(body)
                    raw, metadata = extract_run_hit(project, dataset, payload["run"], int(payload["cycle"]))
                    if raw is None:
                        self.reply({"result": {"prediction": "review_input", "reason": metadata["selection_status"]},
                                    "source": metadata, "figure": None})
                        return
                    result, diagnostics = classifier.predict(raw, model)
                    source = {"kind": "recorder_cycle", **metadata}
                else:
                    self.reply({"error": "Action not found."}, 404)
                    return
                self.reply({"result": result, "source": source, "figure": figure_data(diagnostics)})
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.reply({"error": str(error)}, 400)

    return Handler


def existing_classifier(address):
    """Recognize a compatible running demo, including the first released version."""
    try:
        with urlopen(address + "/api/info", timeout=2) as response:
            info = json.load(response)
    except (OSError, URLError, ValueError):
        return False
    if not isinstance(info, dict):
        return False
    return (info.get("application") == "surface-classifier-demo"
            and info.get('model_format') == classifier.MODEL_FORMAT
            and info.get('model_sha256') == sha256((APP/'model.json').read_bytes()).hexdigest())


def open_demo(address):
    """Use the Mac's normal URL opener, with the address printed for manual use."""
    try:
        if sys.platform == "darwin":
            subprocess.run(["/usr/bin/open", address], check=True, timeout=10)
            return
        if webbrowser.open(address):
            return
    except (OSError, subprocess.SubprocessError):
        pass
    print(f"Open this address in your browser: {address}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), create_handler())
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        if existing_classifier(address):
            print(f"The updated classifier is already running at {address}.", flush=True)
            if not args.no_browser:open_demo(address)
            return
        # Keep another/older server intact and open this model on a free port.
        server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler())
    with server:
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"Surface classifier ready at {address}. Press Control+C to stop.", flush=True)
        if not args.no_browser:
            open_demo(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
