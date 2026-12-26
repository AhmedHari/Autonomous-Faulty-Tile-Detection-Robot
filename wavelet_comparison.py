"""Reproduce the fixed wavelet comparison from original saved ADC clips."""
from pathlib import Path
from copy import deepcopy
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pywt
import classifier

APP=Path(__file__).parent
def generate(dataset):
    rows=list(csv.DictReader((APP/'split.csv').open()))
    training=[r for r in rows if r['split']=='train']
    raw=[classifier.read_hit(dataset/r['relative_path']) for r in rows]
    for r in rows:assert hashlib.sha256((dataset/r['relative_path']).read_bytes()).hexdigest()==r['sha256']
    settings=classifier.prepare_filter(classifier.CANDIDATES[-1])
    labels=[r['surface'] for r in training]
    inputs=[classifier.read_hit(dataset/r['relative_path']) for r in training]
    features=np.stack([classifier.spectrogram_features(x,settings)[0] for x in inputs])
    cv=classifier.training_cv(features,labels)
    reference=deepcopy(classifier.load_model(APP/'model.json'))
    reference['preprocessing']=settings
    reference['geometry']=classifier.fit_geometry(features,labels)
    reference['thresholds']=cv['thresholds']
    reference['pipeline']='ADC crop -> DC median removal -> db4 wavelet soft denoising -> STFT -> 21 features -> class distance and rejection'
    (APP/'wavelet_reference_model.json').write_text(json.dumps(reference,indent=2)+'\n')
    (APP/'wavelet_training_cv.json').write_text(json.dumps(cv,indent=2)+'\n')
    outputs={'ids':np.array([r['id'] for r in rows]),'time_ms':np.arange(classifier.SAMPLE_COUNT)/classifier.SAMPLE_RATE_HZ*1000-20,
             'raw_adc':np.stack(raw),'centered_adc':np.stack([x-np.median(x[:classifier.BASELINE_SAMPLES]) for x in raw])}
    for candidate in classifier.CANDIDATES:
        f=classifier.prepare_filter(candidate)
        outputs[f['name']]=np.stack([classifier.preprocess(x,f)[0] for x in raw])
    diagnostics=[]
    for row,x in zip(rows,raw):
        centered=x-np.median(x[:classifier.BASELINE_SAMPLES]);y,d=classifier.wavelet_denoise(centered,settings)
        diagnostics.append({'id':row['id'],'split':row['split'],'surface':row['surface'],**d,
                            'raw_ac_rms':float(np.sqrt(np.mean(centered**2))),
                            'wavelet_rms':float(np.sqrt(np.mean(y**2))),
                            'residual_rms':float(np.sqrt(np.mean((centered-y)**2)))})
    tests=[]
    for row,x in zip(rows,raw):
        if row['split']=='test':
            result,_=classifier.predict(x,reference);tests.append({'id':row['id'],'true_surface':row['surface'],**result})
    summary={'method':settings,'library_version':pywt.__version__,'training_loo_correct':cv['correct'],'training_count':20,
             'reserved_predictions':tests,'reserved_correct':sum(t['prediction']==t['true_surface'] for t in tests),
             'selection':'Fixed db4/5-level/universal-soft settings; no threshold/family tuning on test clips.',
             'selected_classifier':'broad_iir_chebyshev2','scope':'Existing same-session data; reserved examples previously viewed. No clean signal ground truth or calibrated noise-removal metric.',
             'clip_diagnostics':diagnostics}
    (APP/'Wavelet_Evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(APP/'Wavelet_Outputs.npz',**outputs)
    plt.rcParams.update({'font.family':'Helvetica Neue','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    chosen=[next(r for r in training if r['surface']==s) for s in classifier.SURFACES]
    fig,axes=plt.subplots(3,2,figsize=(11,8),layout='constrained',sharex=True,sharey=True)
    colors=['#14647a','#a14c2d'];t=outputs['time_ms']
    for j,row in enumerate(chosen):
        index=next(i for i,r in enumerate(rows) if r['id']==row['id'])
        for i,(key,title) in enumerate([('centered_adc','Original crop after DC removal'),('broad_iir_chebyshev2','Chebyshev II 500–8,000 Hz'),('wavelet_db4_soft','Wavelet db4 · five levels · soft threshold')]):
            ax=axes[i,j];ax.plot(t,outputs[key][index],color=colors[j],lw=.75)
            ax.axvline(0,color='#888888',ls=':',lw=.7);ax.set(xlim=(-20,30),title=title,ylabel='ADC counts')
            if i==0:ax.set_title(f"Surface {j+1} · {row['id']}\n{title}")
            if i==2:ax.set_xlabel('Time relative to estimated burst (ms)')
    fig.savefig(APP/'Wavelet_vs_Selected.png',dpi=200);fig.savefig(APP/'Wavelet_vs_Selected.svg');plt.close(fig)
    index=next(i for i,r in enumerate(rows) if r['id']==chosen[0]['id'])
    methods=[('centered_adc','Original crop after DC removal')]+[(c['name'],c['title']) for c in classifier.CANDIDATES if c['name'].startswith('broad_') or c['family']=='Wavelet']
    fig,axes=plt.subplots(6,1,figsize=(10,11),sharex=True,sharey=True,layout='constrained')
    for ax,(key,title) in zip(axes,methods):
        ax.plot(t,outputs[key][index],color='#14647a' if key!='wavelet_db4_soft' else '#9a6718',lw=.8)
        ax.axvline(0,color='#888888',ls=':',lw=.7);ax.set(title=title,ylabel='ADC counts',xlim=(-20,30))
    axes[-1].set_xlabel('Time relative to estimated burst (ms)')
    fig.suptitle(f"Same recorded training hit · {chosen[0]['id']}\nFIR/IIR passband 500–8,000 Hz; wavelet uses adaptive coefficient shrinkage",fontsize=13)
    fig.savefig(APP/'Five_Method_Waveforms.png',dpi=200);fig.savefig(APP/'Five_Method_Waveforms.svg');plt.close(fig)
    print(json.dumps({'wavelet_training':cv['correct'],'wavelet_reserved':summary['reserved_correct'],'library':pywt.__version__,'chosen_example_ids':[r['id'] for r in chosen]},indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('dataset',type=Path)
    generate(parser.parse_args().dataset)
