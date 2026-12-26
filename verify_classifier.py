"""Regression checks for training isolation, rejection rules and the local demo."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
import csv
import io
import json
import os
import sys

import numpy as np
from scipy import signal
import classifier
import train
import demo

APP = Path(__file__).parent


def check(dataset, project):
    rows = list(csv.DictReader((APP / "split.csv").open()))
    training = [row for row in rows if row["split"] == "train"]
    testing = [row for row in rows if row["split"] == "test"]
    raw = [classifier.read_hit(dataset / row["relative_path"]) for row in training]
    model = classifier.load_model(APP / "model.json")
    rebuilt, _ = classifier.train_model(raw, [row["surface"] for row in training],
                                         [row["id"] for row in training])
    assert model == rebuilt, "Saved model must reproduce using only the training split."
    assert set(model["training_ids"]).isdisjoint(row["id"] for row in testing)

    # Verify the actual signal path independently of preprocess(): a manual
    # cascade of biquad recurrences (or direct FIR convolution) must match.
    maximum_error = 0.0
    for samples in raw:
        actual, _, _ = classifier.preprocess(samples, model['preprocessing'])
        expected = samples - np.median(samples[:classifier.BASELINE_SAMPLES])
        if model['preprocessing'].get('sos'):
            for b0,b1,b2,a0,a1,a2 in model['preprocessing']['sos']:
                x1=x2=y1=y2=0.0
                out=[]
                for x in expected:
                    y=(b0*x+b1*x1+b2*x2-a1*y1-a2*y2)/a0
                    out.append(y); x2=x1; x1=x; y2=y1; y1=y
                expected=np.asarray(out)
        else:
            expected=np.convolve(expected,model['preprocessing']['b'])[:classifier.SAMPLE_COUNT]
        error=float(np.max(abs(actual-expected))); maximum_error=max(maximum_error,error)
        assert error<1e-8
        assert not np.allclose(actual,samples-np.median(samples[:classifier.BASELINE_SAMPLES]))
        assert np.array_equal(classifier.predict(samples,model)[1]['filtered'],actual)
    assert model['preprocessing']['passband_hz']==[500.0,8000.0]
    assert model['preprocessing']['name']=='broad_iir_chebyshev2'
    # Recheck response/stability for every compared saved candidate.
    for definition in classifier.CANDIDATES:
        f=classifier.prepare_filter(definition)
        if f['family']=='Wavelet':
            import pywt
            for samples in raw:
                centered=samples-np.median(samples[:classifier.BASELINE_SAMPLES])
                zero=dict(f,threshold_multiplier=0.0)
                recovered,detail=classifier.wavelet_denoise(centered,zero)
                assert recovered.shape==centered.shape
                assert np.max(abs(recovered-centered))<1e-9
                coeffs=pywt.wavedec(centered,'db4',level=5,mode='symmetric')
                sigma=np.median(abs(coeffs[-1]-np.median(coeffs[-1])))/0.6744897501960817
                threshold=sigma*np.sqrt(2*np.log(len(centered)))
                thresholded=[coeffs[0]]+[pywt.threshold(c,threshold,mode='soft') if threshold>0 else c for c in coeffs[1:]]
                reference=pywt.waverec(thresholded,'db4',mode='symmetric')[:len(centered)]
                actual,detail=classifier.wavelet_denoise(centered,f)
                assert np.isfinite(actual).all() and np.allclose(actual,reference,atol=1e-10)
                shifted,_,_=classifier.preprocess(samples+20,f)
                assert np.array_equal(actual,shifted)
                assert np.any(abs(actual-centered)>1e-6)
                assert detail['threshold']>=0
            constant=np.zeros(classifier.SAMPLE_COUNT)
            assert np.array_equal(classifier.wavelet_denoise(constant,f)[0],constant)
            continue
        hz=np.linspace(0,classifier.SAMPLE_RATE_HZ/2,131073)
        if f.get('sos'):
            _,h=signal.sosfreqz(f['sos'],worN=hz,fs=classifier.SAMPLE_RATE_HZ)
            assert all(np.max(abs(np.roots(s[3:])))<1 for s in f['sos'])
        else:
            _,h=signal.freqz(f['b'],worN=hz,fs=classifier.SAMPLE_RATE_HZ)
        db=20*np.log10(np.maximum(abs(h),1e-20))
        p=(hz>=f['passband_hz'][0])&(hz<=f['passband_hz'][1])
        s=(hz<=f['stopband_hz'][0])|(hz>=f['stopband_hz'][1])
        assert db[p].min()>=-1.01 and db[s].max()<=-39.99

    # A common distance metric decides between classes. Larger rejection limits
    # must not make one class more attractive just by being less restrictive.
    simple = {"geometry": {"mean": [0], "scale": [1], "centers": [[0], [4]],
                          "metric_variance": [1]},
              "thresholds": {"table": 1.5, "ceramic": 20},
              "minimum_separation": .1, "minimum_raw_rms_adc": .1,
              "maximum_raw_rms_adc": 100}
    assert classifier.decision([.5], simple, 10)["prediction"] == "table"
    assert classifier.decision([2], simple, 10)["prediction"] == "uncertain"
    assert classifier.decision([30], simple, 10)["prediction"] == "unknown"
    assert classifier.decision([0], simple, 0)["reason"] == "too_little_signal"
    assert classifier.decision([0], simple, 500)["reason"] == "signal_level_outside_training_range"

    checks = []
    t = np.arange(classifier.SAMPLE_COUNT) / classifier.SAMPLE_RATE_HZ
    synthetic = {
        "silence": np.full(classifier.SAMPLE_COUNT, 560.0),
        "white_noise": 560 + np.random.default_rng(73).normal(0, 20, classifier.SAMPLE_COUNT),
    }
    for hz in (100, 500, 1800, 3000, 7000):
        synthetic[f"sine_{hz}_Hz"] = 560 + 25 * np.sin(2 * np.pi * hz * t)
    for name, samples in synthetic.items():
        result, _ = classifier.predict(samples, model)
        assert result["prediction"] == "unknown", (name, result)
        checks.append({"kind": "synthetic", "name": name, **result})
    (APP / "synthetic_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    # Invalid clips must be rejected before feature extraction.
    with TemporaryDirectory() as tmp:
        invalid = Path(tmp) / "bad.npz"
        np.savez(invalid, adc_u10=np.full(100, 560), sample_rate_hz=classifier.SAMPLE_RATE_HZ,
                 adc_stored_bits=10)
        try:
            classifier.read_hit(invalid)
            raise AssertionError("A wrong-length crop was accepted.")
        except ValueError:
            pass

    # The same geometry should be invariant to a harmless constant ADC offset.
    for samples in raw:
        a, _ = classifier.predict(samples, model)
        b, _ = classifier.predict(samples + 20, model)
        assert a["prediction"] == b["prediction"]
        assert a["surfaces"] == b["surfaces"]

    handler = demo.create_handler(project, dataset, APP)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        address = f"http://127.0.0.1:{server.server_port}"
        assert b"Surface classifier" in urlopen(address).read()
        info = json.load(urlopen(address + "/api/info"))
        assert len(info["examples"]) == 22
        assert info['model_format']==classifier.MODEL_FORMAT
        assert info['preprocessing']['name']=='broad_iir_chebyshev2'
        for row in testing:
            request = Request(address + "/api/example",
                              data=json.dumps({"id": row["id"]}).encode(), method="POST")
            result = json.load(urlopen(request))
            assert result["result"]["prediction"] == row["surface"]
            assert result["source"]["split"] == "test"
            assert len(result["figure"]["spectrogram_db"]) > 0
        upload = Request(address + "/api/upload",
                         data=(dataset / testing[0]["relative_path"]).read_bytes(), method="POST")
        assert json.load(urlopen(upload))["result"]["prediction"] == testing[0]["surface"]
        selected = training[0]
        # Re-extract a training hit from the original run, validating the normal
        # UI entry point against the saved source clip.
        request = Request(address + "/api/run", data=json.dumps(
            {"run": selected["source_run"], "cycle": int(selected["source_cycle"])}
        ).encode(), method="POST")
        saved = json.load(urlopen(request))
        direct, _ = classifier.predict(classifier.read_hit(dataset / selected["relative_path"]), model)
        assert saved["result"] == direct
        try:
            urlopen(Request(address + "/api/upload", data=b"not an npz", method="POST"))
            raise AssertionError("Invalid upload succeeded.")
        except HTTPError as error:
            assert error.code == 400
        server.shutdown()
        thread.join(timeout=2)

    # Validate the same-run extraction for all 22 clips, with original-value match.
    for row in rows:
        values, metadata = demo.extract_run_hit(project, dataset, row["source_run"], int(row["source_cycle"]))
        assert values is not None, row["id"]
        assert np.array_equal(values, classifier.read_hit(dataset / row["relative_path"]))
    evidence={'passed':True,'selected_filter':model['preprocessing']['name'],
              'training_only_correct':rebuilt['preprocessing_selection'][2]['correct'],
              'manual_filter_max_error_adc':maximum_error,
              'checks':['20-only deterministic retraining','reserved IDs excluded from fitting/selection',
                        'independent manual biquad recurrence matches all training waveforms',
                        'digital filter changes waveform and is used by prediction',
                        'eight FIR/IIR response and stability checks',
                        'wavelet zero-threshold reconstruction on 20 training clips',
                        'wavelet soft-threshold output agrees with independent library thresholding',
                        'wavelet shape, finite output, constant input and DC invariance',
                        'seven synthetic unknown inputs','DC invariance','input validation',
                        'HTTP saved/upload/run predictions','22 source extraction matches']}
    (APP/'Verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print("Passed training isolation, reproducibility, class gating, seven synthetic checks,")
    print("DC invariance, malformed input checks, HTTP example/upload/run paths, and 22 extraction matches.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    check(args.dataset, args.project)
