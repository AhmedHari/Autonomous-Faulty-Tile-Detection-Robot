"""Rank a declared set of classical causal designs against one shared target."""
from pathlib import Path
import sys,json,hashlib,time,warnings
import numpy as np
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE/'vendor'))
import scipy
from scipy import signal,optimize

ROOT=Path('/Users/moaaz/Desktop/University/4th Year (2025 - 2026)/Senior Project/Senior 2')
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
FS=16000000/64/13
WP=[500.,8000.];WS=[200.,8500.];AP=1.;AS=40.
F=np.unique(np.r_[np.linspace(0,FS/2,65537),WP,WS,1000.,1500.,2000.])
FC=np.unique(np.r_[np.linspace(0,FS/2,4097),WP,WS])
SOURCE=ROOT/'Runs/2026-11-09_02-35-31_demo_check'
with np.load(SOURCE/'Raw/samples.npz') as z:ADC=z['adc_u10'];INDEX=z['sample_index']
EVENTS=json.loads((SOURCE/'Raw/events.json').read_text())
assert np.all(np.diff(INDEX.astype(np.int64))==1)
GATES=[];IDLES=[]
for e in EVENTS:
    if e['code']==3 and e['cycle']>0:
        start=e['sample']+round(.080*FS);end=e['sample']+round(.200*FS)
        gate=ADC[start:end].astype(float);gate-=np.median(gate[:round(.010*FS)])
        idle_start=e['sample']+round(.800*FS)
        idle=ADC[idle_start:idle_start+len(gate)].astype(float)
        idle-=np.median(idle[:round(.010*FS)])
        assert len(gate)==len(idle)==2308
        GATES.append(gate);IDLES.append(idle)

def response(d,f):
    return signal.freqz(d['b'],worN=f,fs=FS)[1] if d['family']=='FIR' else signal.sosfreqz(d['sos'],worN=f,fs=FS)[1]

def bounds(h,f):
    db=20*np.log10(np.maximum(abs(h),1e-15));p=(f>=WP[0])&(f<=WP[1]);s=(f<=WS[0])|(f>=WS[1])
    return float(db[p].min()),float(db[p].max()),float(-db[s].max())

def apply(d,x,dtype=np.float64):
    return signal.lfilter(np.asarray(d['b'],dtype=dtype),np.ones(1,dtype=dtype),np.asarray(x,dtype=dtype)) if d['family']=='FIR' else signal.sosfilt(np.asarray(d['sos'],dtype=dtype),np.asarray(x,dtype=dtype))

def inspect(d):
    h=response(d,F);lo,hi,att=bounds(h,F)
    p=(F>=WP[0])&(F<=WP[1]);gd=-np.gradient(np.unwrap(np.angle(h)),F)/(2*np.pi)*1000
    impulse=np.r_[1.,np.zeros(8191)];ir=apply(d,impulse);energy=np.cumsum(ir*ir)
    d.update(passband_min_db=lo,passband_max_db=hi,stopband_attenuation_db=att,
             meets_target=bool(lo>=-AP-1e-5 and hi<=.001 and att>=AS-1e-5),
             passband_delay_median_ms=float(np.median(gd[p])),
             passband_delay_range_ms=[float(gd[p].min()),float(gd[p].max())],
             impulse_999_energy_time_ms=float(np.searchsorted(energy,.999*energy[-1])/FS*1000))
    if d['family']=='FIR':
        n=len(d['b']);d.update(order=n-1,taps=n,sos_sections=0,multiplies_per_sample=n,
                              coefficient_float32_bytes=n*4,state_float32_bytes=(n-1)*4,
                              linear_phase_delay_ms=(n-1)/2/FS*1000,max_float32_pole_radius=0.)
    else:
        sos=np.asarray(d['sos']);poles=np.concatenate([np.roots(s[3:].astype(np.float32).astype(float)) for s in sos])
        d.update(order=2*len(sos),taps=0,sos_sections=len(sos),multiplies_per_sample=len(sos)*5,
                 coefficient_float32_bytes=len(sos)*5*4,state_float32_bytes=len(sos)*2*4,
                 linear_phase_delay_ms=None,max_float32_pole_radius=float(max(abs(poles))))
        assert d['max_float32_pole_radius']<1
    diff=[];ratios=[];retentions=[]
    for x,idle in zip(GATES,IDLES):
        y=apply(d,x);yf=apply(d,x,np.float32);noise=apply(d,idle)
        diff.append(float(np.max(abs(y-yf))))
        ratios.append(float(10*np.log10(np.mean(y*y)/np.mean(noise*noise))))
        retentions.append(float(np.std(y)/np.std(x)))
    d.update(max_float32_output_error_codes=max(diff),
             event_to_idle_energy_ratio_db_median=float(np.median(ratios)),
             AC_RMS_retention_median=float(np.median(retentions)),
             estimated_multiplies_per_120ms_window=d['multiplies_per_sample']*2308)
    return d

rows=[];rejections=[]
dp=(1-10**(-AP/20))/(1+10**(-AP/20));ds=10**(-AS/20)
fir_options=[('fir_equiripple','FIR equiripple (Parks–McClellan)','remez'),
             ('fir_kaiser','FIR Kaiser window','kaiser'),
             ('fir_least_squares','FIR weighted least squares','least_squares'),
             ('fir_hamming','FIR Hamming window','hamming'),
             ('fir_blackman','FIR Blackman window','blackman')]
for key,title,method in fir_options:
    found=None
    for taps in range(31,402,2):
        try:
            if method=='remez':b=signal.remez(taps,[0,*[WS[0],WP[0],WP[1],WS[1]],FS/2],[0,1,0],weight=[dp/ds,1,dp/ds],fs=FS,maxiter=100,grid_density=32)
            elif method=='least_squares':b=signal.firls(taps,[0,WS[0],WP[0],WP[1],WS[1],FS/2],[0,0,1,1,0,0],weight=[(dp/ds)**2,1,(dp/ds)**2],fs=FS)
            else:b=signal.firwin(taps,[(WS[0]+WP[0])/2,(WP[1]+WS[1])/2],window=('kaiser',signal.kaiser_beta(45)) if method=='kaiser' else method,pass_zero=False,fs=FS)
            d={'key':key,'title':title,'family':'FIR','method':method,'b':b,'sos':None,'monotonic_passband':False}
            hc=response(d,FC);b=b/np.max(abs(hc[(FC>=WP[0])&(FC<=WP[1])]))
            d['b']=b;lo,hi,att=bounds(response(d,FC),FC)
            if lo>=-AP and hi<=.001 and att>=AS:
                h=response(d,F);b=b/np.max(abs(h[(F>=WP[0])&(F<=WP[1])]))
                d['b']=b;lo,hi,att=bounds(response(d,F),F)
                if lo>=-AP and att>=AS:
                    found=inspect(d);break
        except (ValueError,np.linalg.LinAlgError) as e:
            rejections.append({'filter':key,'taps':taps,'error':str(e)[:100]})
    if found is None:raise RuntimeError('No passing FIR in searched lengths: '+key)
    rows.append(found);print(key,found['taps'],'taps',round(found['stopband_attenuation_db'],2),'dB',flush=True)

for key,title,kind,monotonic in [
    ('iir_chebyshev2','IIR Chebyshev II','cheby2',True),
    ('iir_butterworth','IIR Butterworth','butter',True),
    ('iir_elliptic','IIR elliptic','ellip',False),
    ('iir_chebyshev1','IIR Chebyshev I','cheby1',False)]:
    sos=signal.iirdesign(WP,WS,AP,AS,ftype=kind,output='sos',fs=FS)
    d=inspect({'key':key,'title':title,'family':'IIR','method':kind,'b':None,'sos':sos,'monotonic_passband':monotonic})
    assert d['meets_target'];rows.append(d);print(key,d['sos_sections'],'SOS',flush=True)

# Bessel reference: tune its two edge gains to the same1dB loss over a stated
# bounded search. Do not pretend it has a minimum-order sharp-edge solution.
bessel=[]
for order in range(2,17):
    def edge_error(wn):
        sos=signal.bessel(order,wn,btype='bandpass',norm='mag',output='sos',fs=FS)
        _,h=signal.sosfreqz(sos,worN=WP,fs=FS)
        return 20*np.log10(np.maximum(abs(h),1e-15))+AP
    result=optimize.least_squares(edge_error,[300.,8500.],bounds=([1.,8001.],[499.,FS/2-1]),max_nfev=120)
    sos=signal.bessel(order,result.x,btype='bandpass',norm='mag',output='sos',fs=FS)
    d=inspect({'key':'iir_bessel','title':'IIR Bessel (best bounded reference)','family':'IIR','method':'bessel','b':None,'sos':sos,'monotonic_passband':True})
    bessel.append(d)
best=max(bessel,key=lambda d:d['stopband_attenuation_db']);rows.append(best)

firs=sorted([d for d in rows if d['family']=='FIR'],key=lambda d:(not d['meets_target'],d['multiplies_per_sample'],-d['stopband_attenuation_db']))
# Explicit application priority: meet target, preserve a ripple-free passband,
# then minimize compute. Thus elliptic can be cheapest without being first here.
iirs=sorted([d for d in rows if d['family']=='IIR'],key=lambda d:(not d['meets_target'],not d['monotonic_passband'],d['multiplies_per_sample'],d['passband_delay_median_ms']))
for group in [firs,iirs]:
    for rank,d in enumerate(group,1):d['rank']=rank;d['selected']=rank<=2 and d['meets_target']
selected=[d for d in [*firs,*iirs] if d['selected']]
assert len(selected)==4
def serializable(d):return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in d.items()}
bank={'version':'hit-filter-bank-1.0','sample_rate_hz':FS,'window_ms_after_B':[80,200],
      'baseline_ms_at_crop_start':10,'state_initialization':'zero state AFTER cropping and baseline removal; four independent causal alternatives',
      'passband_hz':WP,'stopband_hz':WS,'passband_loss_db':AP,'minimum_stopband_attenuation_db':AS,
      'default_filter':iirs[0]['key'],'example_run':SOURCE.name,'example_cycle':5,
      'filters':[serializable(d) for d in selected]}
(OUT/'filter_bank.json').write_text(json.dumps(bank,indent=2,allow_nan=False)+'\n')
ranking={'scope':'Five classical FIR design methods and five IIR families; not an exhaustive list of all digital filters.',
         'shared_target':{'fs':FS,'passband_hz':WP,'stopbands_hz':[[0,WS[0]],[WS[1],FS/2]],'max_passband_loss_db':AP,'min_stopband_attenuation_db':AS},
         'ranking_rule_FIR':'Passing the same target first, then fewer multiplies/state/delay (all symmetric linear-phase); stopband margin breaks ties.',
         'ranking_rule_IIR':'Passing the same target first; prefer a monotonic ripple-free passband for spectral-feature preservation; then fewer biquads. This is a project preference, not a universal ranking.',
         'FIR_search':'Odd lengths31..401, first passing dense-grid design; window cutoff mid-transitions; Kaiser beta from45dB design. FIR gains scaled to a maximum passband gain of1. Remez and least-squares use ripple-derived weights.',
         'Bessel_search':'Prototype orders2..16, cutoffs numerically fitted to1dB edge losses. Best tested stopband reference reported; not a proof over all possible Bessel designs.',
         'empirical_data':'Ten real demo_check hit crops versus equal-length settled idle windows from the same run. Event-to-idle energy is descriptive, not measured true SNR or a material score.',
         'rows':[serializable(d) for d in [*firs,*iirs]],'scipy_version':scipy.__version__,'rejected_design_attempts':len(rejections)}
(OUT/'Filter_Ranking.json').write_text(json.dumps(ranking,indent=2,allow_nan=False)+'\n')
print('SELECTED',[(d['key'],d['order']) for d in selected],'DEFAULT',bank['default_filter'])
