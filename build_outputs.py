"""Prepare actual-data artifacts and a portable future-embedded reference."""
from pathlib import Path
import sys,json,csv,hashlib,shutil,time
import numpy as np
HERE=Path(__file__).parent
sys.path.insert(0,'/Users/moaaz/Desktop/University/4th Year (2025 - 2026)/Senior Project/Senior 2/Analysis/Hammer Recorder')
import hit_processing as hp
from scipy import signal
ROOT=Path('/Users/moaaz/Desktop/University/4th Year (2025 - 2026)/Senior Project/Senior 2')
OUT=HERE/'results';SOURCE=ROOT/'Runs/2026-11-09_02-35-31_demo_check'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
originals={str(p.relative_to(SOURCE)):sha(p) for sub in ['Raw','Setup'] for p in (SOURCE/sub).iterdir() if p.is_file()}
with np.load(SOURCE/'Raw/samples.npz') as z:ii=z['sample_index'];adc=z['adc_u10'];fs=float(z['sample_rate_hz'])
events=json.loads((SOURCE/'Raw/events.json').read_text());bank=hp.bank();processed=[];results={}
for cycle in hp.possible_cycles(events):
    r=hp.process_hit(ii,adc,events,fs,cycle,10);results[cycle]=r
    folder=OUT/'Actual_Data'/f'cycle_{cycle:02d}';folder.mkdir(parents=True,exist_ok=True)
    temp=OUT/'Processing_Record'
    made=hp.save_result(r,temp,True,False)
    for file in made.iterdir():shutil.copy2(file,folder/file.name)
    meta=json.loads((folder/'metadata.json').read_text());meta['source_run']=SOURCE.name;meta['source']='Raw/samples.npz'
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    raw=r['input_centered'];peak=int(np.argmax(abs(raw)))
    # Compare crop-only zero-state processing with real context only as an edge
    # diagnostic; the published/live outputs remain strictly crop-then-filter.
    checks={}
    prefix=adc[:r['end_sample_exclusive']].astype(float)-r['baseline_codes']
    start=r['first_sample'];mask=r['time_ms_after_B']>=100
    for f in bank['filters']:
        full=signal.lfilter(f['b'],[1.],prefix) if f['family']=='FIR' else signal.sosfilt(f['sos'],prefix)
        err=abs(full[start:r['end_sample_exclusive']]-r['outputs'][f['key']])
        checks[f['key']]={'context_difference_after_B100ms_max_codes':float(np.max(err[mask]))}
    processed.append({'cycle':cycle,'samples':len(raw),'peak_ms_after_B':float(r['time_ms_after_B'][peak]),
                      'AC_RMS_codes':float(np.std(raw)),'peak_to_peak_codes':int(np.ptp(raw)),
                      'processing_ms':r['processing_ms'],'edge_diagnostic':checks})
example=results[5]
hp.render_three_rows(example,OUT/'01_Full_Cycle_Crop_Four_Filters.png',True,source_name=SOURCE.name)
hp.render_three_rows(example,OUT/'02_Full_Cycle_Crop_Default_Filter.png',False,source_name=SOURCE.name)
np.asarray(example['input_centered'],dtype='<f4').tofile(OUT/'portable_input_f32.bin')
np.savez_compressed(OUT/'Example_Cycle_05.npz',source_cycle_index=example['cycle_indices'],source_cycle_ADC=example['cycle_adc'],
                   original_sample_index=example['indices'],time_ms_after_B=example['time_ms_after_B'],raw_ADC=example['raw_adc'],
                   DC_removed_input=example['input_centered'],sample_rate_hz=fs,baseline_codes=example['baseline_codes'],**example['outputs'])
(OUT/'Processed_Hit_Review.json').write_text(json.dumps({'source_run':SOURCE.name,'example_cycle':5,
        'selection_reason':'The middle numbered trial; not selected by largest amplitude.',
        'window_ms_after_B':[80,200],'nearest_sample_grid':True,'samples_per_window':2308,
        'rows':processed,'source_Raw_and_Setup_sha256':originals,'originals_unchanged':True,
        'method':'Strict crop -> DC centering -> four independent causal zero-state filters. No pre-roll filtering used in published outputs.',
        'actual_peak_time_range_B_ms':[min(r['peak_ms_after_B'] for r in processed),max(r['peak_ms_after_B'] for r in processed)],
        'initial_state_note':'The first few milliseconds of each crop can include filter startup. The measured hit peaks are more than24ms after the crop begins.',
        'physical_scope_note':'Not impact-only proof, material identification or calibrated SNR.'},indent=2)+'\n')

# Scientific comparison figures: same target, native phases, no gain matching.
from analysis import plt,PLOT_LOCK
from scipy import signal
ranking=json.loads((OUT/'Filter_Ranking.json').read_text())
freq=np.unique(np.r_[np.linspace(0,fs/2,32769),bank['passband_hz'],bank['stopband_hz']])
with PLOT_LOCK:
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained',sharex=True)
    for ax,family in zip(axes,['FIR','IIR']):
        for row in ranking['rows']:
            if row['family']!=family:continue
            h=signal.freqz(row['b'],worN=freq,fs=fs)[1] if family=='FIR' else signal.sosfreqz(row['sos'],worN=freq,fs=fs)[1]
            ax.plot(freq,20*np.log10(np.maximum(abs(h),1e-10)),lw=1.6 if row['selected'] else .8,alpha=1 if row['selected'] else .5,
                    label=f"#{row['rank']} {row['title']}"+(' — selected' if row['selected'] else ''))
        ax.axhline(-40,color='#789',lw=.7,ls='--');ax.axvspan(500,8000,color='#beded9',alpha=.2)
        ax.set(title=family+' candidates under the same frequency target',ylabel='Gain (dB)',ylim=(-90,3));ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower center',ncol=2)
    axes[-1].set(xlabel='Frequency (Hz)',xlim=(0,fs/2))
    fig.savefig(OUT/'03_Filter_Frequency_Responses.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(5,1,figsize=(12,9),layout='constrained',sharex=True,sharey=True)
    keys=['input_centered',*[f['key'] for f in bank['filters']]]
    for ax,key in zip(axs,keys):
        y=example['input_centered'] if key=='input_centered' else example['outputs'][key]
        ax.plot(example['time_ms_after_B'],y,lw=.75)
        title='Cropped original, DC removed' if key=='input_centered' else next(f['title'] for f in bank['filters'] if f['key']==key)
        ax.set(title=title,ylabel='ADC counts',ylim=(-8,8));ax.grid(alpha=.16)
    axs[-1].set(xlabel='Time after0° command (ms)',xlim=(80,200));fig.suptitle('Actual cycle5 — four independent cropped-input alternatives')
    fig.savefig(OUT/'04_Individual_Filter_Outputs.png',dpi=160);plt.close(fig)

# Portable float32 reference for a later MCU implementation. This is NOT loaded
# into the current Uno sketch, and no MCU timing claim is inferred from Mac tests.
header=['/* Generated from the selected bank. Causal, zero state after crop/DC removal.\n   Future R4/ARM reference only; not installed Arduino firmware.\n   SOS uses SciPy feedback subtraction; CMSIS needs opposite feedback signs. */',
        '#ifndef HIT_FILTER_REFERENCE_H','#define HIT_FILTER_REFERENCE_H','#include <stddef.h>','#include <string.h>',
        '#define HIT_FILTER_SAMPLE_RATE_HZ 19230.76923076923f',
        'typedef enum { HIT_FIR_EQUIRIPPLE, HIT_FIR_LEAST_SQUARES, HIT_IIR_CHEBYSHEV2, HIT_IIR_BUTTERWORTH } HitFilterId;']
for f in bank['filters']:
    key=f['key'];coeff=np.asarray(f['b'] if f['family']=='FIR' else [[*s[:3],s[4],s[5]] for s in f['sos']],dtype=np.float32)
    values=','.join(f'{float(v):.9e}f' for v in coeff.ravel())
    header.append(f'static const float hit_{key}_coeff[{coeff.size}] = {{{values}}};')
header.append('typedef struct {')
for f in bank['filters']:
    count=f['taps']-1 if f['family']=='FIR' else f['sos_sections']*2
    header.append(f'  float {f["key"]}[{count}];')
header.extend(['} HitFilterState;','static inline void hit_filter_reset(HitFilterState *s){memset(s,0,sizeof(*s));}',
'''static inline float hit_fir_sample(const float *b,float *z,size_t n,float x){
  float y=b[0]*x+z[0];
  for(size_t j=0;j+2<n;++j)z[j]=b[j+1]*x+z[j+1];
  z[n-2]=b[n-1]*x;return y;
}''',
'''static inline float hit_sos_sample(const float *c,float *z,size_t n,float x){
  for(size_t j=0;j<n;++j){const float *b=c+5*j;float *s=z+2*j;
    float y=b[0]*x+s[0];s[0]=b[1]*x-b[3]*y+s[1];s[1]=b[2]*x-b[4]*y;x=y;
  }return x;
}''','static inline float hit_filter_sample(HitFilterState *s,HitFilterId id,float x){switch(id){'])
for f,enum in zip(bank['filters'],['HIT_FIR_EQUIRIPPLE','HIT_FIR_LEAST_SQUARES','HIT_IIR_CHEBYSHEV2','HIT_IIR_BUTTERWORTH']):
    fn='hit_fir_sample' if f['family']=='FIR' else 'hit_sos_sample';n=f['taps'] if f['family']=='FIR' else f['sos_sections']
    header.append(f'case {enum}:return {fn}(hit_{f["key"]}_coeff,s->{f["key"]},{n},x);')
header.extend(['default:return x;}}','#endif'])
(OUT/'Portable_Embedded_Filter_Reference.h').write_text('\n'.join(header)+'\n')
(OUT/'CMSIS_SOS_Coefficients.json').write_text(json.dumps({f['key']:{'ordering':'b0,b1,b2,-a1,-a2 (CMSIS positive feedback convention)',
    'coefficients':[[*s[:3],-s[4],-s[5]] for s in f['sos']]} for f in bank['filters'] if f['family']=='IIR'},indent=2)+'\n')
assert all(sha(SOURCE/rel)==digest for rel,digest in originals.items())
print('Prepared ten real windows, actual three-row images, ranking plots, and portable reference. Source files unchanged.')
