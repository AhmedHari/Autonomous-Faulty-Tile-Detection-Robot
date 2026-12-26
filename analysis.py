"""Waveform and STFT outputs. All levels are relative to ADC full scale."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).parent/'.cache'/'matplotlib'))
import threading
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NFFT=256
HOP=64
DB_MIN=-80
DB_MAX=0
PLOT_LOCK=threading.Lock()

def stft_db(adc,fs,stored_bits=8):
    half_scale=float(1 << (stored_bits-1))
    x=(np.asarray(adc,dtype=np.float64)-half_scale)/half_scale
    if len(x)<NFFT: raise ValueError('The selected window is too short for this analysis.')
    frames=np.lib.stride_tricks.sliding_window_view(x,NFFT)[::HOP]
    frames=frames-frames.mean(axis=1,keepdims=True)
    window=.5-.5*np.cos(2*np.pi*np.arange(NFFT)/NFFT)
    amplitude=np.abs(np.fft.rfft(frames*window,axis=1))/window.sum()
    amplitude[:,1:-1]*=2
    db=20*np.log10(np.maximum(amplitude,1e-6))
    times=(np.arange(len(frames))*HOP+NFFT/2)/fs
    return np.fft.rfftfreq(NFFT,1/fs),times,db.T

def pooled_stft_db(adc,fs,max_columns=1600,stored_bits=8):
    """Exact maxima over adjacent native STFT frames with bounded FFT memory."""
    adc=np.asarray(adc)
    if len(adc)<NFFT:raise ValueError('The selected window is too short for this analysis.')
    if max_columns<1:raise ValueError('The display needs at least one time column.')
    frames=1+(len(adc)-NFFT)//HOP
    columns=min(frames,max_columns)
    edges=np.linspace(0,frames,columns+1,dtype=np.int64)
    pooled=np.full((NFFT//2+1,columns),-np.inf)
    for start in range(0,frames,2048):
        stop=min(start+2048,frames)
        f,_,db=stft_db(adc[start*HOP:(stop-1)*HOP+NFFT],fs,stored_bits)
        groups=np.searchsorted(edges[1:],np.arange(start,stop),side='right')
        starts=np.r_[0,np.flatnonzero(np.diff(groups))+1]
        cols=groups[starts]
        values=np.maximum.reduceat(db,starts,axis=1)
        pooled[:,cols]=np.maximum(pooled[:,cols],values)
    times=((edges[:-1]+edges[1:]-1)/2*HOP+NFFT/2)/fs
    return f,times,pooled,edges

def decimate_for_display(indices,adc,fs,limit=1600,origin=0):
    """Min/max envelope only for screen drawing; raw data are kept separately."""
    indices=np.asarray(indices);adc=np.asarray(adc)
    if len(adc)==0:return []
    stride=max(1,int(np.ceil(len(adc)/limit)))
    points=[];previous=None
    boundaries=np.r_[0,np.flatnonzero(np.diff(indices.astype(np.int64))!=1)+1,len(adc)]
    for start,stop in zip(boundaries[:-1],boundaries[1:]):
        if points:points.append(None)
        for j in range(start,stop,stride):
            ii=indices[j:min(j+stride,stop)];aa=adc[j:min(j+stride,stop)]
            lo=int(np.argmin(aa));hi=int(np.argmax(aa))
            for k in sorted(set([lo,hi])):
                points.append([(float(ii[k])-origin)/fs*1000,int(aa[k])])
    return points

def waveform_plot(path,indices,adc,fs,events,title,origin=0,simulated=False,stored_bits=8):
    pts=decimate_for_display(indices,adc,fs,4000,origin)
    xy=np.array([[np.nan,np.nan] if p is None else p for p in pts],dtype=float)
    with PLOT_LOCK:
        fig,ax=plt.subplots(figsize=(11,3.8),layout='constrained')
        if len(xy):ax.plot(xy[:,0],xy[:,1],lw=.7,color='#146b72')
        for e in events:
            if e['code']==4:continue
            x=(e['sample']-origin)/fs*1000
            ax.axvline(x,color='#b35f23' if e['code']==3 else '#375780',alpha=.75,lw=1)
            short=('Arm A' if e['code']==1 else ('A 90°' if e['code']==2 else 'B 0°'))
            ax.text(x,.98 if e['code']!=3 else .90,short,rotation=0,ha='left',va='top',fontsize=8,
                    transform=ax.get_xaxis_transform())
        margin=max(4,float(np.ptp(adc))*.08)
        low=max(0,float(np.min(adc))-margin); high=min((1<<stored_bits)-1,float(np.max(adc))+margin)
        ax.set(xlabel='Time (ms)',ylabel=f'ADC code ({stored_bits} bit; zoomed)',ylim=(low,high),title=title)
        ax.grid(alpha=.15)
        if simulated:fig.text(.5,.48,'SIMULATED TEST DATA',ha='center',alpha=.18,fontsize=28,rotation=12)
        fig.savefig(path,dpi=160);plt.close(fig)

def spectrogram_plot(path,adc,fs,title,simulated=False,stored_bits=8):
    freqs,times,db,edges=pooled_stft_db(adc,fs,stored_bits=stored_bits)
    with PLOT_LOCK:
        fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
        im=ax.pcolormesh(times*1000,freqs,db,shading='nearest',cmap='magma',vmin=DB_MIN,vmax=DB_MAX)
        ax.set(xlabel='Time within recording (ms)',ylabel='Frequency (Hz)',title=title)
        fig.colorbar(im,ax=ax,label='Relative level (dBFS; not sound pressure)')
        if simulated:fig.text(.5,.48,'SIMULATED TEST DATA',ha='center',alpha=.22,fontsize=28,rotation=12)
        fig.savefig(path,dpi=160);plt.close(fig)
    return {'window':'periodic Hann','nperseg':NFFT,'hop_samples':HOP,
            'sample_rate_hz':fs,'adc_stored_bits':stored_bits,'colour_limits_dbfs':[DB_MIN,DB_MAX],
            'display_columns':len(times),'native_stft_frames':int(edges[-1]),
            'time_pooling':'maximum within adjacent STFT frames; display only',
            'frequency_bin_hz':fs/NFFT,'hop_ms':1000*HOP/fs}

def consecutive(indices):
    a=np.asarray(indices)
    return bool(len(a)>0 and (len(a)==1 or np.all(np.diff(a.astype(np.int64))==1)))
