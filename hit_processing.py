"""Causal processing of a validated cropped hit. No serial or servo operations."""
from pathlib import Path
from functools import lru_cache
import csv,hashlib,json,time
import numpy as np
from scipy import signal

APP=Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def bank():
    path=APP/'filter_bank.json';raw=path.read_bytes();b=json.loads(raw)
    b['sha256']=hashlib.sha256(raw).hexdigest()
    if len(b['filters'])!=4 or sum(f['family']=='FIR' for f in b['filters'])!=2:
        raise ValueError('A bank must contain two FIR and two IIR alternatives.')
    for f in b['filters']:
        if f['family']=='FIR':
            coef=np.asarray(f['b']);assert np.isfinite(coef).all() and np.allclose(coef,coef[::-1])
        else:
            sos=np.asarray(f['sos']);assert np.isfinite(sos).all() and np.all(sos[:,3]==1)
            assert max(abs(p) for row in sos for p in np.roots(row[3:]))<1
    return b

@lru_cache(maxsize=1)
def reference_bank():
    """Original broad comparison; never silently substitute another input."""
    name=bank().get('reference_bank_file')
    if name is None:return None
    if name!='filter_bank_broad_reference.json':raise ValueError('Unknown reference bank file.')
    raw=(APP/name).read_bytes();b=json.loads(raw);b['sha256']=hashlib.sha256(raw).hexdigest()
    if bank().get('reference_bank_sha256')!=b['sha256']:raise ValueError('The original broad reference bank changed.')
    if b['sample_rate_hz']!=bank()['sample_rate_hz'] or b['window_ms_after_B']!=bank()['window_ms_after_B']:
        raise ValueError('The comparison bank must use the same rate and crop.')
    if {f['key'] for f in b['filters']}!={f['key'] for f in bank()['filters']}:
        raise ValueError('The comparison needs the same four filter methods.')
    return b

def apply_filter(f,x):
    return signal.lfilter(f['b'],[1.],x) if f['family']=='FIR' else signal.sosfilt(np.asarray(f['sos']),x)

def possible_cycles(events):
    starts={e['cycle'] for e in events if e['code']==2 and e['cycle']>0}
    return sorted({e['cycle'] for e in events if e['code']==3 and e['cycle'] in starts})

def process_hit(indices,adc,events,fs,cycle,stored_bits=10):
    """Crop FIRST, subtract a DC baseline, then run four zero-state causal filters.

    No full-cycle filtering, future samples, filtfilt, retiming or gain matching.
    All four alternatives receive the exact same cropped input.
    """
    started=time.perf_counter();b=bank()
    if abs(fs-b['sample_rate_hz'])>fs*1e-8:
        raise ValueError('This filter bank is designed for the current19,231/s recorder.')
    indices=np.asarray(indices,dtype=np.int64);adc=np.asarray(adc)
    if len(indices)!=len(adc):raise ValueError('Input indices and values differ in length.')
    if len(indices)<2 or np.any(np.diff(indices)<=0):raise ValueError('Input sample indices must increase uniquely.')
    a=[e for e in events if e['code']==2 and e['cycle']==cycle]
    down=[e for e in events if e['code']==3 and e['cycle']==cycle]
    if len(a)!=1 or len(down)!=1:raise ValueError('This cycle needs one A and one B command.')
    start=a[0]['sample'];anchor=down[0]['sample']
    lo=anchor+round(b['window_ms_after_B'][0]*fs/1000)
    hi=anchor+round(b['window_ms_after_B'][1]*fs/1000)
    mask=(indices>=lo)&(indices<hi);ix=indices[mask];raw=adc[mask].copy()
    if len(ix)!=hi-lo or not np.array_equal(ix,np.arange(lo,hi)):
        raise ValueError('The selected hit window is incomplete or contains missing samples.')
    if not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw>=(1<<stored_bits)):
        raise ValueError('ADC values are outside the declared acquisition range.')
    baseline_count=min(len(raw),max(1,round(b['baseline_ms_at_crop_start']*fs/1000)))
    baseline=float(np.median(raw[:baseline_count]));x=raw.astype(np.float64)-baseline
    outputs={}
    for f in b['filters']:
        outputs[f['key']]=apply_filter(f,x)
        if not np.isfinite(outputs[f['key']]).all():raise ValueError('Non-finite filter output')
    ref=reference_bank()
    broad_outputs={f['key']:apply_filter(f,x) for f in ref['filters']} if ref else {}
    if any(not np.isfinite(y).all() for y in broad_outputs.values()):raise ValueError('Non-finite reference output')
    next_a=[e['sample'] for e in events if e['code']==2 and e['cycle']>cycle]
    expected_stop=anchor+round(2.*fs)
    stop=min(next_a) if next_a else min(int(indices[-1])+1,expected_stop)
    whole=(indices>=start)&(indices<stop)
    return {'cycle':cycle,'fs':fs,'stored_bits':stored_bits,'A_sample':start,'B_sample':anchor,
            'first_sample':lo,'end_sample_exclusive':hi,'indices':ix,'raw_adc':raw,'input_centered':x,
            'baseline_codes':baseline,'baseline_samples':baseline_count,'outputs':outputs,
            'time_ms_after_B':(ix-anchor)/fs*1000,
            'cycle_indices':indices[whole],'cycle_adc':adc[whole],
            'cycle_complete':bool(next_a or int(indices[-1])+1>=expected_stop),
            'bank_sha256':b['sha256'],'broad_outputs':broad_outputs,
            'reference_bank_sha256':ref['sha256'] if ref else None,
            'processing_ms':(time.perf_counter()-started)*1000}

def latest_hit(indices,adc,events,fs,requested_cycle=0,stored_bits=10):
    candidates=[requested_cycle] if requested_cycle else possible_cycles(events)[::-1]
    last='Waiting for a complete80–200ms window after a numbered0° command.'
    skipped=[]
    for cycle in candidates:
        try:return process_hit(indices,adc,events,fs,cycle,stored_bits),skipped
        except ValueError as e:
            last=str(e);skipped.append(cycle)
            if requested_cycle:break
    raise ValueError(last)

def view(result,run_name,recording=False,checks_pending=False,simulated=False):
    from analysis import decimate_for_display
    b=bank();r=result;fs=r['fs']
    filters=[{k:f[k] for k in ['key','title','family','order','taps','sos_sections','linear_phase_delay_ms']} for f in b['filters']]
    def pts(values):
        return decimate_for_display(r['indices'],values,fs,1400,r['B_sample'])
    # decimate_for_display is integer-ADC-specific; filtered values must keep decimals.
    def float_pts(values):
        return [[float(t),float(y)] for t,y in zip(r['time_ms_after_B'],values)]
    return {'available':True,'run':run_name,'cycle':r['cycle'],'recording':recording,'checks_pending':checks_pending,
            'simulated':simulated,'bank_version':b['version'],'bank_sha256':b['sha256'],
            'default_filter':b['default_filter'],'filters':filters,'window_ms_after_B':b['window_ms_after_B'],
            'passband_hz':b['passband_hz'],'baseline_codes':r['baseline_codes'],
            'full_cycle':{'points':decimate_for_display(r['cycle_indices'],r['cycle_adc'],fs,1800,r['A_sample']),
                          'B_ms':(r['B_sample']-r['A_sample'])/fs*1000,
                          'crop_ms_after_A':[(r['first_sample']-r['A_sample'])/fs*1000,(r['end_sample_exclusive']-r['A_sample'])/fs*1000],
                          'duration_ms':(int(r['cycle_indices'][-1])-r['A_sample']+1)/fs*1000,
                          'complete':r['cycle_complete']},
            'crop':{'points':float_pts(r['input_centered']),'sample_count':len(r['indices'])},
            'filtered':{key:{'points':float_pts(y),'AC_RMS_codes':float(np.std(y))} for key,y in r['outputs'].items()},
            'input_AC_RMS_codes':float(np.std(r['input_centered'])),
            'reference':({'passband_hz':reference_bank()['passband_hz'],'bank_sha256':r['reference_bank_sha256'],
                          'filtered':{key:{'points':float_pts(y),'AC_RMS_codes':float(np.std(y))} for key,y in r['broad_outputs'].items()}}
                         if r['broad_outputs'] else None),
            'tuning_note':('Exploratory band selected from one contact/no-contact bench pair; it is not a validated material signature.'
                           if b.get('tuning') else ''),
            'processing_ms':r['processing_ms'],
            'note':'Each filter acts independently on the same cropped, DC-centred signal. Zero initial state; causal delays remain visible.'}

def save_result(result,run_path,source_transport_ok=None,simulated=False):
    b=bank();r=result;run_path=Path(run_path)
    bank_bytes=(APP/'filter_bank.json').read_bytes()
    reference_bytes=(APP/'filter_bank_broad_reference.json').read_bytes() if r['broad_outputs'] else None
    if hashlib.sha256(bank_bytes).hexdigest()!=r['bank_sha256']:
        raise ValueError('Filter settings changed; restart the recorder before saving processed results.')
    if reference_bytes is not None and hashlib.sha256(reference_bytes).hexdigest()!=r['reference_bank_sha256']:
        raise ValueError('Broad reference changed; restart the recorder before saving processed results.')
    folder=run_path/'Processed_Hits'/b['version']/f"cycle_{r['cycle']:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'processed_hit.npz',sample_index=r['indices'],raw_adc=r['raw_adc'],
                        input_centered=r['input_centered'],time_ms_after_B=r['time_ms_after_B'],
                        baseline_codes=r['baseline_codes'],sample_rate_hz=r['fs'],stored_bits=r['stored_bits'],
                        **r['outputs'],**{'broad_'+k:v for k,v in r['broad_outputs'].items()})
    with (folder/'processed_hit.csv').open('w',newline='') as f:
        w=csv.writer(f);keys=list(r['outputs']);broadkeys=list(r['broad_outputs'])
        w.writerow(['original_sample_index','time_ms_after_B','original_ADC_code','DC_removed_input',*keys,*['broad_'+k for k in broadkeys]])
        w.writerows((int(ix),float(t),int(raw),float(x),*[float(r['outputs'][k][j]) for k in keys],*[float(r['broad_outputs'][k][j]) for k in broadkeys])
                    for j,(ix,t,raw,x) in enumerate(zip(r['indices'],r['time_ms_after_B'],r['raw_adc'],r['input_centered'])))
    meta={k:r[k] for k in ['cycle','fs','stored_bits','A_sample','B_sample','first_sample','end_sample_exclusive','baseline_codes','baseline_samples','bank_sha256','processing_ms']}
    meta.update(source_run=run_path.name,source='Raw/samples.npz',source_adc_sha256=hashlib.sha256(r['raw_adc'].tobytes()).hexdigest(),
                selected_window_contiguous=True,missing_samples_interpolated=False,simulated=simulated,
                source_run_transport_ok=source_transport_ok,window_ms_after_B=b['window_ms_after_B'],
                passband_hz=b['passband_hz'],reference_bank_sha256=r['reference_bank_sha256'],
                reference_passband_hz=reference_bank()['passband_hz'] if r['broad_outputs'] else None,
                comparison_note='Broad reference and tuned alternatives receive exactly the same DC-centred crop; no gain matching or alignment.',
                method='Crop first; subtract median of first10ms; filter crop with zero initial state using four independent causal alternatives. No output gain normalization or delay correction.',
                output_statistics={key:{'AC_RMS_codes':float(np.std(y)),'peak_abs_codes':float(np.max(abs(y)))} for key,y in r['outputs'].items()})
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    (folder/'filter_bank.json').write_bytes(bank_bytes)
    if reference_bytes is not None:(folder/'filter_bank_broad_reference.json').write_bytes(reference_bytes)
    return folder

def render_three_rows(result,path,all_four=True,filter_key=None,source_name='',simulated=False):
    from analysis import plt,PLOT_LOCK
    b=bank();r=result;selected=filter_key or b['default_filter'];selected_filters=b['filters'] if all_four else [next(f for f in b['filters'] if f['key']==selected)]
    cols=len(selected_filters)
    with PLOT_LOCK:
        fig=plt.figure(figsize=(15.5,10.2),layout='constrained');grid=fig.add_gridspec(3,cols,height_ratios=[1.15,1,1])
        ax1=fig.add_subplot(grid[0,:]);ax2=fig.add_subplot(grid[1,:]);axs=[fig.add_subplot(grid[2,j]) for j in range(cols)]
        t=(r['cycle_indices']-r['A_sample'])/r['fs']*1000;bt=(r['B_sample']-r['A_sample'])/r['fs']*1000
        ax1.plot(t,r['cycle_adc'],lw=.55,color='#3c6475')
        ax1.axvspan(bt+80,bt+200,color='#a5d5d3',alpha=.6,label='Selected 80–200 ms after 0°')
        ax1.axvline(bt,color='#b16c34',lw=1,label='0° command')
        ax1.set(title='1. Full recorded cycle — movements, strike and idle sound',xlabel='Time after 90° command (ms)',ylabel='Original ADC code')
        ax1.legend(loc='upper right',fontsize=9)
        ax2.plot(r['time_ms_after_B'],r['input_centered'],lw=.7,color='#1c7880')
        ax2.set(title='2. Cropped 120 ms window — DC offset removed',xlabel='Time after 0° command (ms)',ylabel='ADC counts about baseline',xlim=(80,200))
        peak=max(1.5,float(np.max(abs(r['input_centered']))),max(float(np.max(abs(r['outputs'][f['key']]))) for f in selected_filters))*1.12
        for ax,f in zip(axs,selected_filters):
            ax.plot(r['time_ms_after_B'],r['outputs'][f['key']],lw=.8,color='#a85c38')
            ax.set(title='3. '+f['title'].split(' (')[0].replace('weighted ',''),xlabel='After 0° command (ms)',ylabel='Filtered ADC counts',xlim=(80,200),ylim=(-peak,peak))
            if f['linear_phase_delay_ms'] is not None:ax.text(.98,.96,f"Delay {f['linear_phase_delay_ms']:.2f} ms",transform=ax.transAxes,ha='right',va='top',fontsize=8)
        ax2.set_ylim(-peak,peak)
        for ax in [ax1,ax2,*axs]:ax.grid(alpha=.17)
        fig.suptitle(f"Actual recording: {source_name} · cycle {r['cycle']}\nFull cycle → crop → four independent filters" if all_four else f"Actual recording: {source_name} · cycle {r['cycle']}\nFull cycle → crop → {selected_filters[0]['title']}",fontsize=15)
        band='–'.join(str(int(v)) for v in b['passband_hz'])
        fig.supxlabel(f'Passband {band} Hz · 80–200 ms gate after 0° · first 10 ms median removed · causal delays retained · no output gain matching.',fontsize=9)
        if simulated:fig.text(.5,.48,'SIMULATED TEST DATA',ha='center',fontsize=30,alpha=.2,rotation=14)
        fig.savefig(path,dpi=190)
        if str(path).endswith('.png'):fig.savefig(Path(path).with_suffix('.svg'))
        plt.close(fig)
