"""Render the measured examples and write the classifier's user guide."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import classifier

APP = Path(__file__).parent


def generate(dataset):
    evaluation = json.loads((APP / "evaluation.json").read_text())
    model = classifier.load_model(APP / "model.json")
    rows = [row for row in csv.DictReader((APP / "split.csv").open()) if row["split"] == "test"]
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"table": "#14647a", "ceramic": "#a14c2d"}
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.8), layout="constrained")
    for column, row in enumerate(rows):
        raw = classifier.read_hit(dataset / row["relative_path"])
        result, diag = classifier.predict(raw, model)
        ax = axes[0, column]
        times = np.arange(len(raw)) / classifier.SAMPLE_RATE_HZ * 1000 - 20
        ax.plot(times, diag["filtered"], color=colors[row["surface"]], linewidth=.8)
        ax.axvline(0, color="#777777", linestyle=":", linewidth=.8)
        ax.set(xlabel="Time relative to burst (ms)", ylabel="ADC counts",
               title=f"{classifier.DISPLAY_NAMES[row['surface']]}\nFiltered reserved cycle {row['source_cycle']}",
               xlim=(-20, 30), ylim=(-140, 140))
        ax = axes[1, column]
        mask = diag["frequencies_hz"] <= 8500
        raster = ax.pcolormesh(diag["frame_center_ms_after_crop_start"] - 20,
                      diag["frequencies_hz"][mask],
                      10 * np.log10(np.maximum(diag["power"][:, mask].T, 1e-12)),
                      shading="nearest", cmap="magma", vmin=-20, vmax=25)
        ax.set(xlabel="Time relative to burst (ms)", ylabel="Frequency (Hz)", ylim=(0, 8500), xlim=(-20, 30))
        ax = axes[2, column]
        values = [result["surfaces"][label]["distance"] for label in classifier.SURFACES]
        limits = [result["surfaces"][label]["limit"] for label in classifier.SURFACES]
        ax.bar([0, 1], values, width=.42, color=[colors[label] for label in classifier.SURFACES])
        for i, limit in enumerate(limits):
            ax.plot([i-.28, i+.28], [limit, limit], color="#202020", linewidth=2)
        ax.set(xticks=[0, 1], xticklabels=["Table", "Ceramic"], ylabel="Feature distance",
               ylim=(0, 2.5), title=f"Prediction · {result['prediction']}")
        ax.text(.02, .96, "Black lines show acceptance limits", transform=ax.transAxes,
                va="top", fontsize=9)
    fig.colorbar(raster, ax=list(axes[1, :]), shrink=.88,
                 label="STFT power (dB re 1 ADC²)")
    fig.savefig(APP / "Classifier_Results.png", dpi=180)
    plt.close(fig)

    write_updated_guide(evaluation, model)
    make_comparison(evaluation)
    make_result_panel(evaluation, model)


def write_updated_guide(evaluation, model):
    rows = "\n".join(f"| {r['preprocessing']} | {r['correct']}/{r['total']} | {r['multiplies_per_sample'] if r['multiplies_per_sample'] is not None else 'Block method; not comparable'} |" for r in evaluation['preprocessing_comparison'])
    text = f"""# Surface classifier with digital filtering

The active classifier was updated on 20 November 2026 at the user's request. Its complete signal path is:

Original 50 ms ADC crop → subtract the median of the first 10 ms → causal Chebyshev II band-pass → STFT → 21 numerical features → learned class distances and rejection.

## Selected filter

Chebyshev II, passband **500–8,000 Hz**, stopbands through **200 Hz** and from **8,500 Hz**, maximum passband loss **1 dB**, minimum stopband attenuation **40 dB**. The saved original coefficients are used unchanged: 14th-order band-pass, seven biquads, estimated 35 multiplications per sample. Zero state starts at the crop boundary; filter delay is retained. The same function and stored coefficients are used for training, saved examples, uploaded hits and recorder cycles.

The recorder's separate waveform comparison bank remains 250–1,750 Hz. That earlier display setting was chosen for a different bench objective. This classifier uses the broader bank after the training-only classification comparison below. No firmware or acquisition setting changed.

## Filter comparison and choice

The wavelet method and comparison rule were saved in Wavelet_Selection_Plan.json before evaluating it. Highest training-only leave-one-out correct count wins; a tied wavelet does not displace the existing selected filter. Operation counts are not equated across nonlinear block wavelet processing and causal FIR/IIR filters. Only the twenty training clips enter selection.

| Candidate | Internal correct | Multiplications/sample |
|---|---:|---:|
{rows}

The broad Chebyshev II and Butterworth tied at **18/20**. Chebyshev II was selected because its saved calculation cost is 35 rather than 70 multiplications per sample. The other six FIR/IIR configurations and wavelet denoising scored 17/20. All eight FIR/IIR responses met the 1 dB/40 dB targets. Those LTI gain specifications do not apply to nonlinear wavelet denoising. These are development scores used for selection; 18/20 is not independent accuracy.

## Test results and limits

The same fixed split is preserved: ten table and ten ceramic training hits, with table cycle 25 and ceramic cycle 27 reserved. Both reserved examples remain correctly accepted (**{evaluation['test_correct']}/2**). They have been viewed before and share source sessions with training, so they are demonstration checks, not a fresh blind test or independent accuracy estimate.

Seven synthetic checks—silence, white noise and tones at 100, 500, 1,800, 3,000 and 7,000 Hz—are rejected as unknown. No real third surface or solid-versus-hollow condition has been validated. No new recordings were collected.

## Start and use

1. Double-click START_CLASSIFIER.command in this folder.
2. Use the newly opened page, normally http://127.0.0.1:8767. Confirm the top says **Digital filter: IIR Chebyshev II · 500–8,000 Hz**. The old page on port 8766 may still show the previous model.
3. Choose a saved test hit and click Classify selected hit, or select a saved recorder run and cycle. Upload accepts a single 962-sample hit NPZ with original ADC data and metadata.
4. The waveform and spectrogram now show the digitally filtered input actually used by the model. Every input route applies the same filter automatically.
5. Stop the server with Control+C in its Terminal. The launcher reuses only a server with the identical filtered model; if the default port holds an older model or another service, it opens a free port.

Choosing a file or run performs prediction, not retraining. Training data remain fixed. No Arduino upload is needed.

## Model explanation

DC baseline is the median of the first 192 samples. The 962-sample crop lasts 50.024 ms at 19,230.769 samples/s. The filter runs before a 256-sample periodic Hann STFT with 64-sample hops. Seven frequency bands and three time groups produce 21 normalized log-power features. Training refits scales, two class centers and a shared regularized diagonal distance metric. Class radii are recalculated from the filtered training features: table **{model['thresholds']['table']:.6f}**, ceramic **{model['thresholds']['ceramic']:.6f}**.

Acceptance requires the nearest class to pass its distance limit and lead the other by at least 10%. Otherwise the result is unknown or uncertain. Low/high raw signal levels and extraction checks can request review. Similarity is 100 × exp(−distance²/2), calculated separately for each class; it is not a calibrated probability, accuracy or defect score.

The four-count FFT threshold/inverse reconstruction remains a separate illustration and is not inserted into classification. The fifth method is standalone wavelet denoising: Daubechies db4, five levels, symmetric boundaries, soft threshold on D1–D5, A5 retained. Sigma is estimated per clip from the median absolute deviation of D1 divided by 0.6744897501960817; the threshold is sigma × sqrt(2 ln 962). It obtained 17/20 training-only checks. No band-pass or four-count FFT mask is cascaded with it. It processes the full saved crop and has no single fixed passband or causal sample delay. Its scale estimate may include useful high-frequency sound; the removed component is not proven pure noise. All settings were fixed before evaluation. Actual wavelet outputs and thresholds are saved in Wavelet_Outputs.npz and Wavelet_Evaluation.json, with plots in Wavelet_vs_Selected.png and Five_Method_Waveforms.png.

## Files and reproducibility

classifier.py contains the complete shared processing path. filter_candidates.json stores exact coefficients and source-bank hashes. model.json stores the selected coefficients, learned parameters and updated rejection limits. train.py reproduces the fit from split.csv without moving any reserved clip into training. evaluation.json, training_cv.json, synthetic_checks.json and Verification.json record actual checks. Classifier_Results.png, Filter_Comparison.png and Similarity_Result.png show the updated results.

The original model, code, evaluation and figures are preserved in the dated authoring archive referenced by Update_Record.json. Existing raw recordings and the dataset remain unchanged.
"""
    (APP/'README.md').write_text(text)


def make_comparison(evaluation):
    fig,ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    entries=evaluation['preprocessing_comparison']
    labels=[r['preprocessing'].replace('broad_','500–8000 Hz · ').replace('tuned_','250–1750 Hz · ').replace('_',' ') for r in entries]
    values=[r['correct'] for r in entries]
    colors=['#14647a' if r['preprocessing']==evaluation['preprocessing'] else '#9caab1' for r in entries]
    ax.barh(range(len(entries)),values,color=colors);ax.set_yticks(range(len(entries)),labels);ax.invert_yaxis()
    ax.set(xlim=(0,20),xlabel='Correct nearest-class decisions out of 20 training-only checks',title='Digital-filter comparison on the fixed training split')
    for i,v in enumerate(values):ax.text(v+.12,i,f'{v}/20',va='center',fontsize=9)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(APP/'Filter_Comparison.png',dpi=180);plt.close(fig)


def make_result_panel(evaluation,model):
    r=evaluation['test_results'][0]
    fig,ax=plt.subplots(figsize=(10,3),layout='constrained');ax.axis('off')
    ax.text(0,.98,'Surface 1 · table',transform=ax.transAxes,va='top',fontsize=18,weight='bold',color='#14647a')
    ax.text(0,.78,'DC removal + Chebyshev II 500–8,000 Hz · reserved table cycle 25',transform=ax.transAxes,fontsize=11)
    cells=[]
    for label in classifier.SURFACES:
        s=r['surfaces'][label];cells.append([label.title(),f"{100*np.exp(-s['distance']**2/2):.1f}%",f"{s['distance']:.3f}",f"{s['limit']:.3f}",'Yes' if s['inside_limit'] else 'No'])
    tab=ax.table(cellText=cells,colLabels=['Surface','Similarity score','Distance','Acceptance limit','Within limit'],bbox=[0,.22,1,.42],cellLoc='left',colLoc='left')
    tab.auto_set_font_size(False);tab.set_fontsize(11)
    for (i,j),c in tab.get_celld().items():c.set_edgecolor('#d4dadd');c.set_linewidth(.5);c.set_facecolor('#e9eff2' if i==0 else 'white')
    ax.text(0,.07,'Indicative distance-based scores; acceptance also requires a clear lead between classes.',transform=ax.transAxes,fontsize=10)
    fig.savefig(APP/'Similarity_Result.png',dpi=180);plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('dataset',type=Path)
    generate(parser.parse_args().dataset)
