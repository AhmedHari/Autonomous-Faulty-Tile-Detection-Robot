"""Bounded, gap-aware spectrogram previews. Original samples are never changed."""
import base64

import numpy as np
from analysis import NFFT, HOP, consecutive, pooled_stft_db, plt

DISPLAY_MIN_DBFS=-80
DISPLAY_MAX_DBFS=-35
MAX_COLUMNS=1000
PALETTE=(plt.get_cmap('magma')(np.linspace(0,1,256))[:,:3]*255).round().astype(np.uint8).tolist()


def _continuous_preview(indices,adc,fs,origin=0,max_columns=MAX_COLUMNS,stored_bits=8):
    """Compute outside the serial-reader lock; max pooling is for display only."""
    indices=np.asarray(indices)
    adc=np.asarray(adc)
    if max_columns<1:raise ValueError('The display needs at least one time column.')
    empty={'columns':0,'frequency_bins':NFFT//2+1,'levels_b64':'',
           'time_edges_ms':[],'display_dbfs':[DISPLAY_MIN_DBFS,DISPLAY_MAX_DBFS],
           'frequency_max_hz':fs/2,'sample_rate_hz':fs,
           'window_samples':NFFT,'hop_samples':HOP,'message':''}
    if len(indices)!=len(adc):raise ValueError('Sample values and indices must have equal length.')
    if len(adc)<NFFT:
        return dict(empty,message='Waiting for enough samples to draw the spectrogram.')
    if not consecutive(indices):
        return dict(empty,message='A sample gap was detected. Spectral preview is paused; the raw recording is still saved.')
    freqs,times,display,edges=pooled_stft_db(adc,fs,max_columns,stored_bits)
    frame_count=int(edges[-1]);column_count=len(times)
    levels=np.rint(np.clip((display-DISPLAY_MIN_DBFS)/(DISPLAY_MAX_DBFS-DISPLAY_MIN_DBFS),0,1)*255).astype(np.uint8)
    # Exact group boundaries in sample time; initial/trailing incomplete windows stay blank.
    time_edges=((float(indices[0])-origin+NFFT/2-HOP/2)+edges*HOP)/fs*1000
    return dict(empty,columns=column_count,levels_b64=base64.b64encode(levels.T.tobytes()).decode('ascii'),
                time_edges_ms=time_edges.tolist(),palette=PALETTE,
                stft_frames=frame_count,time_pooling='maximum within adjacent STFT frames; display only',
                message='Recorded signal including servo-related content; not an isolated floor impact.')


def preview(indices,adc,fs,origin=0,max_columns=MAX_COLUMNS,stored_bits=8):
    """Draw each uninterrupted section independently; never FFT across a gap."""
    indices=np.asarray(indices);adc=np.asarray(adc)
    if len(indices)!=len(adc):raise ValueError('Sample indices and values differ in length.')
    if max_columns<1:raise ValueError('At least one display column is required.')
    if len(indices)<2 or consecutive(indices):
        return dict(_continuous_preview(indices,adc,fs,origin,max_columns,stored_bits),
                    has_gaps=False,gaps=[],gap_count=0,missing_samples=0)
    delta=np.diff(indices.astype(np.int64))
    if np.any(delta<=0):raise ValueError('Spectral preview requires increasing unique sample indices.')
    breaks=np.flatnonzero(delta!=1)
    gaps=[{'start_ms':(int(indices[j])+1-origin)/fs*1000,
           'end_ms':(int(indices[j+1])-origin)/fs*1000,
           'missing_samples':int(delta[j]-1)} for j in breaks]
    boundaries=np.r_[0,breaks+1,len(indices)]
    sections=[(int(a),int(b)) for a,b in zip(boundaries[:-1],boundaries[1:]) if b-a>=NFFT]
    # Bound work even in an unusually fragmented or long recording.
    if len(sections)>max_columns:
        sections=sorted(sorted(sections,key=lambda ab:ab[1]-ab[0],reverse=True)[:max_columns])
    if not sections:
        out=_continuous_preview(indices[:0],adc[:0],fs,origin,max_columns,stored_bits)
        return dict(out,has_gaps=True,gaps=gaps,gap_count=len(gaps),
                    missing_samples=sum(g['missing_samples'] for g in gaps),
                    message='No uninterrupted section is long enough for an FFT yet.')
    counts=np.array([1+(b-a-NFFT)//HOP for a,b in sections],dtype=np.int64)
    remaining=max_columns-len(sections);extra=remaining*counts/counts.sum()
    budgets=np.ones(len(sections),dtype=np.int64)+np.floor(extra).astype(np.int64)
    for j in np.argsort(-(extra-np.floor(extra)))[:max_columns-int(budgets.sum())]:budgets[j]+=1
    strips=[]
    for (a,b),budget in zip(sections,budgets):
        strip=_continuous_preview(indices[a:b],adc[a:b],fs,origin,int(budget),stored_bits)
        strips.append({k:strip[k] for k in ['columns','levels_b64','time_edges_ms','stft_frames']})
    out=dict(_continuous_preview(indices[:0],adc[:0],fs,origin,max_columns,stored_bits))
    return dict(out,columns=sum(s['columns'] for s in strips),segments=strips,palette=PALETTE,
                has_gaps=True,gaps=gaps,gap_count=len(gaps),missing_samples=sum(g['missing_samples'] for g in gaps),
                stft_frames=sum(s['stft_frames'] for s in strips),
                message='Valid sections shown. Grey bands mark missing data; no gap is filled or crossed by an FFT.')
