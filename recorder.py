"""Local Mac capture dashboard for the Uno R3 Hammer_Raw_Capture_Test sketch."""
import argparse
from array import array
import csv
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from zoneinfo import ZoneInfo

import numpy as np
import serial
from serial.tools import list_ports
from protocol import (Parser,parse_info,EVENT,STATS,END,EVENT_V2,STATS_V2,END_V2,
                      TIMING,DATA_PREFIX,EVENT_NAMES,decode_samples)
from analysis import (NFFT,HOP,consecutive,decimate_for_display,
                      waveform_plot,spectrogram_plot)
from quality import assess_timing
import hit_processing
from live_spectrum import preview as spectrum_preview

APP=Path(__file__).resolve().parent
ROOT=APP.parents[1]
SKETCH=ROOT/'Arduino'/'Hammer_Raw_Capture_Test'/'Hammer_Raw_Capture_Test.ino'

def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def view_span_ms(info,cycle,duration):
    period=info.get('a_interval_ms',250)+info.get('b_interval_ms',2000)
    if not cycle and info.get('cycles',5)==0:return max(15000,duration)
    expected=period if cycle else (info.get('settle_a_ms',1000)+info.get('b_interval_ms',2000)+info.get('cycles',5)*period)
    return max(duration,expected)

def capture_deadline_s(info):
    """Finite-test watchdog only; continuous mode ends on the user's Stop."""
    cycles=info.get('cycles',5)
    if cycles==0:return None
    expected=(info.get('settle_a_ms',1000)+info.get('b_interval_ms',2000)+
              cycles*(info.get('a_interval_ms',250)+info.get('b_interval_ms',2000)))/1000
    return expected+max(5,expected*.2)

class Run:
    def __init__(self,base,info,description,material,simulated=False):
        now=datetime.now(ZoneInfo('Asia/Qatar'))
        slug=re.sub(r'[^A-Za-z0-9_-]+','_',description.strip()).strip('_')[:45] or 'bench_test'
        name=now.strftime('%Y-%m-%d_%H-%M-%S')+'_'+slug
        self.path=base/name
        suffix=1
        while self.path.exists():suffix+=1;self.path=base/(name+'_'+str(suffix))
        for name in ['Raw','Cropped_Hits','Plots','Setup']:(self.path/name).mkdir(parents=True)
        self.info=dict(info);self.fs=info['nominal_sample_rate_hz'];self.simulated=simulated
        self.bits=int(info['stored_bits']);self.adc_key='adc_u10' if self.bits==10 else 'adc_u8'
        self.dtype=np.dtype('<u2') if self.bits==10 else np.dtype('u1')
        self.indices=array('I');self.samples=bytearray()
        self.events=[];self.device_id=None;self.received=0;self.last_rx=time.monotonic()
        self.end=None;self.timing=None;self.summary=None;self.crc_start=0;self.state='recording';self.error=''
        self.plot_names=[];self.crop_names=[];self.agreed_names=[];self.raw_offset=0;self.stats={};self.crop_revision=0
        self.binary=(self.path/'Raw'/'serial_stream.bin').open('wb')
        self.raw=(self.path/'Raw'/('samples_u10le.bin' if self.bits==10 else 'samples_u8.bin')).open('wb')
        self.block_log=(self.path/'Raw'/'blocks.csv').open('w',newline='')
        self.block_writer=csv.writer(self.block_log);self.block_writer.writerow(['first_sample_index','count','raw_byte_offset'])
        self.settings={'run_id':self.path.name,'started_at':now.isoformat(),
            'timezone':'Asia/Qatar','description':description,'material':material,
            'known_floor_condition':None,'simulated':simulated,'firmware':info,
            'board':'Uno R3','signal_pin':'A0','servo_signal_pin':9,
            'sampling_note':f'{self.bits} stored ADC bits; 250 kHz ADC clock; maximum 10-bit analogue accuracy is not guaranteed',
            'raw_sample_encoding':'uint16 little-endian, values0..1023' if self.bits==10 else 'uint8, values0..255',
            'agreed_window_ms_after_B':[80,200],
            'filter_band_from_drawing_hz':[4520,5530],
            'filter_band_measured':False,'contact_window_selected':False,
            'event_note':'Servo-command markers are not measured contact times.',
            'rate_note':'Rate consistency uses sample ISR counts and the same MCU clock; not an external calibration.'}
        save_json(self.path/'Setup'/'run_settings.json',self.settings)
        (self.path/'Setup'/'notes.txt').write_text('Microphone location and distance:\nHammer mounting:\nSurface / material:\nGain changes:\nWhich burst was actual contact?\nAnything unusual:\n')
        if SKETCH.exists():shutil.copy2(SKETCH,self.path/'Setup'/SKETCH.name)
        for name in ['recorder.py','protocol.py','analysis.py','quality.py','live_spectrum.py','hit_processing.py','filter_bank.json','filter_bank_broad_reference.json','processing_panel.js','dashboard.html','requirements.txt','requirements-lock.txt']:
            p=APP/name
            if p.exists():shutil.copy2(p,self.path/'Setup'/name)

    def accept(self,kind,payload):
        if kind=='E':
            fmt=EVENT_V2 if self.info.get('protocol') in (2,3,4) else EVENT
            rid,idx,us,cycle,code,angle=fmt.unpack(payload)
            if code==1 and self.device_id is None:self.device_id=rid
            if rid!=self.device_id:return
            label=(f'{angle}° command' if code in (2,3,4) else EVENT_NAMES.get(code,str(code)))
            self.events.append({'run':rid,'sample':idx,'elapsed_us':us,'cycle':cycle,
                                'code':code,'angle':angle,'label':label})
        elif kind=='D':
            if len(payload)<DATA_PREFIX.size:raise ValueError('Short data packet')
            rid,first,n=DATA_PREFIX.unpack_from(payload)
            if rid!=self.device_id:return
            values=decode_samples(payload[DATA_PREFIX.size:],n,self.info)
            data=values.astype(self.dtype,copy=False).tobytes()
            self.indices.extend(range(first,first+n));self.samples.extend(data);self.received+=n
            self.raw.write(data);self.block_writer.writerow([first,n,self.raw_offset]);self.raw_offset+=len(data)
        elif kind=='T':
            fmt=STATS_V2 if self.info.get('protocol') in (2,3,4) else STATS
            rid,total,dropped,us,high,phase,cycle=fmt.unpack(payload)
            if rid==self.device_id:self.stats={'total':total,'dropped':dropped,'elapsed_us':us,'cycle':cycle,'phase':phase}
        elif kind=='J':
            rid,late,max_gap=TIMING.unpack(payload)
            if rid==self.device_id:self.timing={'late_callbacks':late,'max_callback_gap_us':max_gap}
        elif kind=='Z':
            fmt=END_V2 if self.info.get('protocol') in (2,3,4) else END
            rid,total,dropped,duration,first_delay,high,cycles,reason=fmt.unpack(payload)
            if rid!=self.device_id:return
            self.end={'run':rid,'total':total,'dropped':dropped,'duration_us':duration,
                      'first_delay_us':first_delay,'high_water_blocks':high,'cycles_commanded':cycles,
                      'reason':reason}

    def arrays(self):
        if hasattr(self,'loaded_arrays'):return self.loaded_arrays
        # Immutable copies release the serial lock quickly, even after many cycles.
        return (np.frombuffer(self.indices.tobytes(),dtype=np.uint32),
                np.frombuffer(bytes(self.samples),dtype=self.dtype))

    def preview_cycles(self):
        cycles=sorted({e['cycle'] for e in self.events if e['code']==2})
        # Avoid hundreds of automatic PNGs after a long meeting demonstration.
        # Every cycle's data remain saved and older previews can be made on demand.
        return cycles[-5:] if self.info.get('cycles',5)==0 else cycles

    def cycle_bounds(self,cycle,indices):
        starts=[e for e in self.events if e['code']==2 and e['cycle']==cycle]
        if not starts:raise ValueError('No A command for this cycle.')
        start=starts[0]['sample']
        following=[e['sample'] for e in self.events if e['code']==2 and e['cycle']>cycle]
        stop=min(following) if following else (int(indices[-1])+1 if len(indices) else start)
        return start,stop

    def close_files(self):
        for f in [self.binary,self.raw,self.block_log]:
            if f is not None and not f.closed:f.close()

    @classmethod
    def load(cls,path):
        r=cls.__new__(cls);r.path=path
        r.settings=json.loads((path/'Setup'/'run_settings.json').read_text())
        r.summary=json.loads((path/'Setup'/'summary.json').read_text())
        r.info=r.settings['firmware'];r.fs=r.info['nominal_sample_rate_hz']
        r.bits=int(r.info['stored_bits']);r.adc_key='adc_u10' if r.bits==10 else 'adc_u8'
        r.dtype=np.dtype('<u2') if r.bits==10 else np.dtype('u1')
        r.simulated=r.settings.get('simulated',False)
        with np.load(path/'Raw'/'samples.npz',allow_pickle=False) as d:
            r.loaded_arrays=(d['sample_index'].copy(),d[r.adc_key].copy())
        r.received=len(r.loaded_arrays[1]);r.parts=[]
        r.events=json.loads((path/'Raw'/'events.json').read_text())
        r.end=r.summary.get('end_record');r.device_id=r.end.get('run') if r.end else None
        r.state='complete' if r.summary.get('usable_for_initial_spectral_review') else 'needs_review'
        r.error=r.summary.get('error','');r.stats={};r.crc_start=0;r.last_rx=time.monotonic()
        r.binary=r.raw=r.block_log=None
        names=[p.name for p in sorted((path/'Plots').glob('*.png'))]
        r.plot_names=[n for n in names if '_impact_crop_' not in n]
        r.crop_names=[n for n in names if '_impact_crop_' in n]
        manifest=path/'Cropped_Hits'/'agreed_windows.json'
        r.agreed_names=[w[k] for w in json.loads(manifest.read_text())['windows'] for k in ('waveform','spectrogram')] if manifest.exists() else []
        revisions=[int(m.group(1)) for n in r.crop_names if (m:=re.search(r'_crop_(\d+)',n))]
        r.crop_revision=max(revisions,default=0)
        r.reassess_saved_timing()
        return r

    def window_review_allowed(self):
        """A gap outside a selected window does not invalidate its intact samples.

        Never relax end/rate/conversion-timing checks. Every selected range must
        additionally pass exact coverage and contiguity checks before any FFT.
        """
        q=self.summary or {};ii,aa=self.arrays()
        return bool(q.get('complete_end_record') and q.get('rate_check_ok')
                    and q.get('capture_timing_check_ok') and self.end
                    and self.end.get('dropped')==0 and len(ii)>=NFFT
                    and len(ii)==len(aa) and np.all(np.diff(ii.astype(np.int64))>0)
                    and int(ii[0])>=0 and int(ii[-1])<self.end['total']
                    and np.all(aa<(1<<self.bits)))

    def reassess_saved_timing(self):
        """Save a derived assessment, without rewriting recorded summary/raw files."""
        recorded=dict(self.summary)
        timing=self.summary.get('callback_timing')
        assessed=assess_timing(self.info,self.end,timing)
        self.summary['timing_assessment']=assessed
        self.summary['capture_timing_check_ok']=assessed['capture_timing_check_ok']
        valid=bool(self.summary.get('transport_ok') and self.summary.get('rate_check_ok')
                   and assessed['capture_timing_check_ok'])
        self.summary['usable_for_initial_spectral_review']=valid
        self.summary['warning']=assessed['warning']
        if valid:self.summary['error']='';self.error='';self.state='complete'
        else:self.state='needs_review'
        self.summary['usable_for_window_review']=self.window_review_allowed()
        if not valid and self.summary['usable_for_window_review']:
            self.error+=' Intact individual windows can still be reviewed; missing intervals are excluded.'
            self.summary['error']=self.error
        review=self.path/'Review';review.mkdir(exist_ok=True)
        save_json(review/'timing_reassessment.json',{
            'original_summary_sha256':hashlib.sha256((self.path/'Setup'/'summary.json').read_bytes()).hexdigest(),
            'original_callback_check_ok':recorded.get('callback_timing_check_ok'),
            'original_summary_not_modified':True,'assessment':assessed,
            'view_usable_for_initial_spectral_review':valid,
            'view_usable_for_window_review':self.summary['usable_for_window_review'],
            'note':'A revised software interpretation; not a new hardware measurement.'})
        if valid or self.summary['usable_for_window_review']:
            ii,aa=self.arrays()
            name='session_spectrogram.png'
            if name not in self.plot_names and consecutive(ii) and len(aa)>=NFFT:
                spectrogram_plot(self.path/'Plots'/name,aa,self.fs,
                    'Full recorded session including warm-up and servo signal',self.simulated,stored_bits=self.bits)
                self.plot_names.append(name)
            for cycle in self.preview_cycles():
                name=f'cycle_{cycle:02d}_full_spectrogram.png'
                if name in self.plot_names:continue
                lo,hi=self.cycle_bounds(cycle,ii);mask=(ii>=lo)&(ii<hi);ci,ca=ii[mask],aa[mask]
                if consecutive(ci) and len(ca)>=NFFT:
                    cfg=spectrogram_plot(self.path/'Plots'/name,ca,self.fs,
                        f'Cycle {cycle} — full cycle preview, NOT an isolated impact',self.simulated,stored_bits=self.bits)
                    self.plot_names.append(name)
                    save_json(review/'reassessed_spectrogram_settings.json',cfg)

        if self.bits==10 and self.summary['usable_for_window_review'] and not self.agreed_names:
            self.save_agreed_windows()

    def finish(self,crc_errors=0,error=''):
        self.close_files();self.error=error
        ii,aa=self.arrays();end=self.end
        in_order=consecutive(ii)
        covers=bool(end and len(ii)==end['total'] and (not len(ii) or (ii[0]==0 and ii[-1]==end['total']-1)))
        observed=((end['total']-1)*1e6/end['duration_us']) if end and end['duration_us'] and end['total']>1 else None
        rate_error=abs(observed/self.fs-1) if observed is not None else None
        transport=bool(end and covers and in_order and end['dropped']==0 and crc_errors==0 and not error)
        rate_ok=bool(rate_error is not None and rate_error<.005)
        callback_alarm_clear=bool(self.timing and self.timing['late_callbacks']==0)
        timing_assessment=assess_timing(self.info,end,self.timing)
        timing_ok=timing_assessment['capture_timing_check_ok']
        issues=[error] if error else []
        if not transport:
            issues.append('Recording delivery was incomplete or damaged; keep this run for review.')
        if not rate_ok:
            issues.append('The sample-rate consistency check did not pass.')
        if not timing_ok:
            issues.append(timing_assessment['reason']+' See Setup/summary.json.')
        self.error=' '.join(issues)
        self.summary={'simulated':self.simulated,'complete_end_record':bool(end),
            'normal_completion':bool(end and end['reason']==0),'received_samples':len(aa),
            'nominal_sample_rate_hz':self.fs,'observed_sample_rate_hz':observed,
            'rate_relative_error':rate_error,'rate_check_ok':rate_ok,
            'crc_errors':crc_errors,'ordered_contiguous_samples':in_order,
            'firmware_dropped_samples':end['dropped'] if end else None,
            'host_missing_samples':max(0,end['total']-len(aa)) if end else None,
            'transport_ok':transport,'callback_timing_check_ok':callback_alarm_clear,'callback_timing':self.timing,
            'capture_timing_check_ok':timing_ok,'timing_assessment':timing_assessment,
            'warning':timing_assessment['warning'],
            'usable_for_initial_spectral_review':transport and rate_ok and timing_ok,
            'adc_rail_samples':int(np.count_nonzero((aa<=1)|(aa>=((1<<self.bits)-2)))),
            'peak_to_peak_adc_codes':int(np.ptp(aa)) if len(aa) else 0,
            'adc_stored_bits':self.bits,'error':self.error,'end_record':end,
            'note':'No motor torque, actual contact times, analogue filter response or floor condition is measured by these checks.'}
        self.summary['usable_for_window_review']=self.window_review_allowed()
        if not transport and self.summary['usable_for_window_review']:
            self.error+=' Intact individual windows can still be reviewed; missing intervals are excluded.'
            self.summary['error']=self.error
        np.savez_compressed(self.path/'Raw'/'samples.npz',sample_index=ii,sample_rate_hz=self.fs,adc_stored_bits=self.bits,**{self.adc_key:aa})
        with (self.path/'Raw'/'samples.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['sample_index','time_from_first_sample_s',self.adc_key])
            w.writerows((int(i),format(float(i)/self.fs,'.8f'),int(v)) for i,v in zip(ii,aa))
        save_json(self.path/'Raw'/'events.json',self.events)
        save_json(self.path/'Setup'/'summary.json',self.summary)
        if len(aa):
            title='Full session including warm-up — command markers are not contact times'
            waveform_plot(self.path/'Plots'/'session_waveform.png',ii,aa,self.fs,self.events,title,simulated=self.simulated,stored_bits=self.bits)
            self.plot_names.append('session_waveform.png')
        if self.summary['usable_for_initial_spectral_review'] and len(aa)>=NFFT:
            name='session_spectrogram.png'
            spectrogram_plot(self.path/'Plots'/name,aa,self.fs,
                'Full recorded session including warm-up and servo signal',self.simulated,stored_bits=self.bits)
            self.plot_names.append(name)
        for cycle in self.preview_cycles():
            lo,hi=self.cycle_bounds(cycle,ii);mask=(ii>=lo)&(ii<hi)
            ci,ca=ii[mask],aa[mask]
            if not len(ca):continue
            events=[e for e in self.events if lo<=e['sample']<hi]
            name=f'cycle_{cycle:02d}_waveform.png'
            waveform_plot(self.path/'Plots'/name,ci,ca,self.fs,events,
                          f'Cycle {cycle} — full cycle, movement sounds included',lo,self.simulated,stored_bits=self.bits)
            self.plot_names.append(name)
            if self.window_review_allowed() and consecutive(ci) and len(ca)>=NFFT:
                name=f'cycle_{cycle:02d}_full_spectrogram.png'
                settings=spectrogram_plot(self.path/'Plots'/name,ca,self.fs,
                    f'Cycle {cycle} — full cycle preview, NOT an isolated impact',self.simulated,stored_bits=self.bits)
                self.plot_names.append(name)
                save_json(self.path/'Setup'/'spectrogram_settings.json',settings)
        self.state='complete' if transport and rate_ok and timing_ok else 'needs_review'
        if self.window_review_allowed() and self.bits==10:
            self.save_agreed_windows()
        self.make_report()
        if self.window_review_allowed():
            try:self.save_processing()
            except Exception as e:
                traceback.print_exc()
                self.processing_error=str(e)
                review=self.path/'Review';review.mkdir(exist_ok=True)
                save_json(review/'processing_error.json',{'error':str(e),'raw_capture_quality_unchanged':True})

    def ensure_preview(self,cycle):
        if self.state not in ('complete','needs_review'):
            raise ValueError('Stop and save the run before opening saved plots.')
        if not cycle:return [n for n in self.plot_names if n.startswith('session_')]
        ii,aa=self.arrays();lo,hi=self.cycle_bounds(cycle,ii)
        mask=(ii>=lo)&(ii<hi);ci,ca=ii[mask],aa[mask]
        if not len(ca):raise ValueError('This cycle has no recorded samples.')
        names=[]
        name=f'cycle_{cycle:02d}_waveform.png'
        if name not in self.plot_names:
            events=[e for e in self.events if lo<=e['sample']<hi]
            waveform_plot(self.path/'Plots'/name,ci,ca,self.fs,events,
                          f'Cycle {cycle} — full cycle, movement sounds included',lo,self.simulated,stored_bits=self.bits)
            self.plot_names.append(name)
        names.append(name)
        name=f'cycle_{cycle:02d}_full_spectrogram.png'
        if self.window_review_allowed() and consecutive(ci) and len(ca)>=NFFT:
            if name not in self.plot_names:
                spectrogram_plot(self.path/'Plots'/name,ca,self.fs,
                    f'Cycle {cycle} — full cycle preview, NOT an isolated impact',self.simulated,stored_bits=self.bits)
                self.plot_names.append(name)
            names.append(name)
        return names

    def crop(self,cycle,start_ms,end_ms,all_cycles=False,anchor='A'):
        if not self.window_review_allowed():
            raise ValueError('Resolve the capture quality errors before creating impact spectrograms.')
        if not (np.isfinite(start_ms) and np.isfinite(end_ms) and 0<=start_ms<end_ms):
            raise ValueError('Select a start and end time inside the cycle.')
        ii,aa=self.arrays();self.crop_revision+=1
        cycles=sorted({e['cycle'] for e in self.events if e['code']==2}) if all_cycles else [cycle]
        results=[]
        # Validate all requested windows before writing any files.
        windows=[]
        for c in cycles:
            origin,limit=self.cycle_bounds(c,ii)
            if anchor=='B':
                commands=[e for e in self.events if e['code']==3 and e['cycle']==c]
                if len(commands)!=1:raise ValueError(f'Cycle {c} lacks one downward command.')
                origin=commands[0]['sample']
            elif anchor!='A':raise ValueError('Unknown window anchor')
            lo=origin+int(round(start_ms*self.fs/1000));hi=origin+int(round(end_ms*self.fs/1000))
            if hi>limit:raise ValueError(f'The selection extends beyond cycle {c}.')
            mask=(ii>=lo)&(ii<hi);ci,ca=ii[mask],aa[mask]
            if len(ca)<NFFT:raise ValueError(f'Select at least {1000*NFFT/self.fs:.1f} ms for the current STFT settings.')
            if not consecutive(ci) or len(ca)!=hi-lo:raise ValueError('The selected recording contains missing samples.')
            windows.append((c,origin,lo,hi,ci,ca))
        for c,origin,lo,hi,ci,ca in windows:
            stem=f'cycle_{c:02d}_impact_crop_{self.crop_revision:03d}'
            np.savez_compressed(self.path/'Cropped_Hits'/(stem+'.npz'),sample_index=ci,sample_rate_hz=self.fs,adc_stored_bits=self.bits,**{self.adc_key:ca})
            with (self.path/'Cropped_Hits'/(stem+'.csv')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['sample_index','time_within_crop_s',self.adc_key])
                w.writerows((int(i),format((int(i)-lo)/self.fs,'.8f'),int(v)) for i,v in zip(ci,ca))
            wave=stem+'_waveform.png';spec=stem+'_spectrogram.png'
            waveform_plot(self.path/'Plots'/wave,ci,ca,self.fs,[],f'Cycle {c} — selected impact window',lo,self.simulated,stored_bits=self.bits)
            config=spectrogram_plot(self.path/'Plots'/spec,ca,self.fs,f'Cycle {c} — selected impact window',self.simulated,stored_bits=self.bits)
            meta={'cycle':c,'selection_ms_after_'+anchor:[start_ms,end_ms],'anchor_command':anchor,'adc_stored_bits':self.bits,'first_sample':lo,'end_sample_exclusive':hi,
                  'source':'Raw/samples.npz','sample_rate_hz':self.fs,'known_floor_condition':None,
                  'selected_by':'user timing selection, not automatic third-peak counting',
                  'simulated':self.simulated,'analysis':config,
                  'selected_window_contiguous':True,'source_run_transport_ok':self.summary.get('transport_ok'),
                  'source_run_missing_samples':self.summary.get('host_missing_samples'),
                  'missing_data_interpolated':False}
            save_json(self.path/'Cropped_Hits'/(stem+'.json'),meta)
            self.crop_names.extend([wave,spec]);results.append({'cycle':c,'waveform':wave,'spectrogram':spec})
        self.settings['contact_window_selected']=True
        if hasattr(self,'loaded_arrays'):
            review=self.path/'Review';review.mkdir(exist_ok=True)
            save_json(review/'window_selection_settings.json',self.settings)
        else:save_json(self.path/'Setup'/'run_settings.json',self.settings)
        self.make_report();return results

    def save_agreed_windows(self):
        """Use the accepted B-relative gate, excluding warm-up and truncated returns."""
        ii,_=self.arrays();results=[];skipped=[];missing=[]
        for c in sorted({e['cycle'] for e in self.events if e['code']==2}):
            bs=[e for e in self.events if e['code']==3 and e['cycle']==c]
            _,limit=self.cycle_bounds(c,ii)
            if len(bs)!=1 or bs[0]['sample']+round(.200*self.fs)>limit:
                skipped.append(c);continue
            lo=bs[0]['sample']+round(.080*self.fs);hi=bs[0]['sample']+round(.200*self.fs)
            segment=ii[(ii>=lo)&(ii<hi)]
            if len(segment)!=hi-lo or not consecutive(segment):
                missing.append(c);continue
            results.extend(self.crop(c,80,200,anchor='B'))
        self.agreed_names=[w[k] for w in results for k in ('waveform','spectrogram')]
        save_json(self.path/'Cropped_Hits'/'agreed_windows.json',{
            'window_ms_after_B':[80,200],'duration_ms':120,
            'adc_stored_bits':self.bits,'windows':results,'skipped_incomplete_cycles':skipped,'skipped_missing_data_cycles':missing,
            'source_run_transport_ok':self.summary.get('transport_ok'),'missing_data_interpolated':False,
            'note':'Fixed command-relative selection, not proof of impact-only content.'})
        return results

    def save_processing(self,example_cycle=None):
        if not self.window_review_allowed():raise ValueError('Sampling checks must pass before filtering saved data.')
        ii,aa=self.arrays();saved=[];results={};skipped=[]
        for c in hit_processing.possible_cycles(self.events):
            try:result=hit_processing.process_hit(ii,aa,self.events,self.fs,c,self.bits)
            except ValueError as e:
                skipped.append({'cycle':c,'reason':str(e)});continue
            folder=hit_processing.save_result(result,self.path,self.summary.get('transport_ok'),self.simulated)
            saved.append({'cycle':c,'folder':str(folder.relative_to(self.path))});results[c]=result
        if not results:raise ValueError('No complete gap-free hit window is ready to filter.')
        # Middle trial is reproducible and avoids picking the largest response.
        chosen=example_cycle if example_cycle in results else sorted(results)[(len(results)-1)//2]
        result=results[chosen];names=[]
        for all_four,suffix in [(True,'all_four'),(False,'default')]:
            tag='_tuned' if hit_processing.bank().get('tuning') else ''
            name=f'cycle_{chosen:02d}_processing{tag}_{suffix}.png'
            hit_processing.render_three_rows(result,self.path/'Plots'/name,all_four=all_four,
                                             source_name=self.path.name,simulated=self.simulated)
            if name not in self.plot_names:self.plot_names.append(name)
            names.append(name)
        folder=self.path/'Processed_Hits';folder.mkdir(exist_ok=True)
        save_json(folder/'processing_manifest.json',{'bank_sha256':hit_processing.bank()['sha256'],
            'windows':saved,'skipped_windows':skipped,'example_cycle':chosen,'figures':names,
            'source_raw_unchanged':True,'method':'Crop then DC removal then four independent causal filters on the Mac.'})
        version_folder=folder/hit_processing.bank()['version'];version_folder.mkdir(exist_ok=True)
        shutil.copy2(folder/'processing_manifest.json',version_folder/'processing_manifest.json')
        return {'plots':names,'cycle':chosen,'processed_windows':len(saved),'skipped_windows':skipped}

    def make_report(self):
        summary=self.summary or {}
        lines=['HAMMER RECORDING REVIEW',self.path.name,'',
            'SIMULATED TEST DATA — NOT A HARDWARE RESULT' if self.simulated else 'Hardware run',
            f"Received samples: {summary.get('received_samples',self.received)}",
            f"Configured rate: {self.fs:.3f} samples/s",
            f"Observed rate: {summary.get('observed_sample_rate_hz')}",
            f"Transport checks passed: {summary.get('transport_ok',False)}",
            f"Sample-rate consistency passed: {summary.get('rate_check_ok',False)}",'',
            f"Capture timing assessment passed: {summary.get('capture_timing_check_ok',False)}",
            f"Callback service note: {summary.get('warning','')}",
            'First review the full cycle plots. A/B markers identify commands, not the actual impact.',
            'Full cycle spectrograms include motor sounds. Selected impact crops are saved separately.',
            'The original sample values and serial stream remain in Raw.',
            f'{self.bits}-bit values preserved. At250kHz ADC clock maximum analogue accuracy is not guaranteed. Display zoom does not amplify raw samples.',
            'No condition classifier or automatic third-event selector is implemented in this initial calibration test.','',
            'PLOTS',*self.plot_names,*self.crop_names]
        (self.path/'RUN_REVIEW.txt').write_text('\n'.join(lines)+'\n')

class App:
    def __init__(self,demo=False,demo_continuous=False):
        self.demo=demo;self.lock=threading.RLock();self.write_lock=threading.Lock()
        self.demo_continuous=demo_continuous
        self.port=None;self.parser=Parser();self.info=None;self.run=None;self.error=''
        self.processing=False;self.connected=False;self.running=True;self.connect_time=0
        self.spectrum_cache=None
        self.base=(ROOT/'Reference Archive'/'Software Tests'/'Hammer Recorder'/'DemoRuns') if demo else ROOT/'Runs'
        threading.Thread(target=self.reader,daemon=True).start()

    def ports(self):
        if self.demo:return [{'device':'SIMULATED','description':'SIMULATED protocol test — no hardware'}]
        return [{'device':p.device,'description':p.description} for p in list_ports.comports()
                if p.device.startswith('/dev/cu.usb') or p.vid is not None]

    def saved_runs(self):
        if not self.base.exists():return []
        return [{'name':p.name} for p in sorted(self.base.iterdir(),reverse=True)
                if p.is_dir() and (p/'Setup'/'summary.json').is_file() and (p/'Raw'/'samples.npz').is_file()]

    def review(self,name):
        with self.lock:
            if self.processing or (self.run and self.run.state=='recording'):raise ValueError('Finish the active run first.')
            if name not in {p['name'] for p in self.saved_runs()}:raise ValueError('Choose a saved run from the list.')
            path=(self.base/name).resolve()
            if path.parent!=self.base.resolve():raise ValueError('Invalid run location.')
            self.run=Run.load(path);self.error=''

    def connect(self,name):
        with self.lock:
            if self.connected:raise ValueError('Already connected. Close the recorder before changing boards.')
            if name not in {p['device'] for p in self.ports()}:raise ValueError('Choose a currently listed Arduino port.')
            if self.demo:
                from simulate import DemoSerial
                self.port=DemoSerial(continuous=self.demo_continuous)
            else:self.port=serial.Serial(name,500000,timeout=.08,write_timeout=1)
            self.parser=Parser();self.info=None;self.error='';self.connected=True;self.connect_time=time.monotonic()
        # Opening a real port resets an Uno; ask again after boot, without moving servo.
        def handshake():
            time.sleep(2)
            try:self.send(b'?')
            except Exception as e:self.error=str(e)
        threading.Thread(target=handshake,daemon=True).start()

    def send(self,data):
        with self.write_lock:
            if self.port is None:raise ValueError('Connect the Arduino first.')
            self.port.write(data)

    def start(self,description,material):
        with self.lock:
            if not self.connected or not self.info:raise ValueError('Wait for the correct firmware to be detected.')
            if self.processing or (self.run and self.run.state=='recording'):raise ValueError('The current run is still busy.')
            self.run=Run(self.base,self.info,description,material,self.demo)
            self.run.crc_start=self.parser.bad_crc;self.error=''
            try:self.send(b'r')
            except Exception as e:
                self.run.close_files();self.run.state='needs_review';self.error=str(e);raise

    def stop(self):
        self.send(b's')

    def finish_async(self,run,error=''):
        with self.lock:
            if run.state!='recording':return
            run.state='processing';self.processing=True
            crc=self.parser.bad_crc-run.crc_start
        def work():
            try:
                run.finish(crc,error)
                if run.error:self.error=run.error
            except Exception as e:
                traceback.print_exc();run.state='needs_review';run.error=str(e);self.error='Could not finish analysis: '+str(e)
            finally:self.processing=False
        threading.Thread(target=work,daemon=True).start()

    def reader(self):
        while self.running:
            port=self.port
            if port is None:time.sleep(.05);continue
            try:
                data=port.read(4096)
                with self.lock:
                    run=self.run
                    active=run is not None and run.state=='recording'
                    if data and active:run.binary.write(data);run.last_rx=time.monotonic()
                    for kind,payload in self.parser.feed(data):
                        if kind=='I':self.info=parse_info(payload)
                        elif active:
                            run.accept(kind,payload)
                            if kind=='Z' and run.end:
                                self.finish_async(run);active=False
                    if self.connected and self.info is None and time.monotonic()-self.connect_time>8:
                        self.error='No matching firmware detected. Upload Hammer_Raw_Capture_Test and close Serial Monitor / Plotter.'
                    if active and time.monotonic()-run.last_rx>5:
                        self.finish_async(run,'No serial data for five seconds. Recording is incomplete.')
                    elif active:
                        deadline=capture_deadline_s(run.info)
                        if deadline is not None and run.received/run.fs>deadline:
                            self.send(b's');self.finish_async(run,'Capture exceeded the expected test duration.')
            except Exception as e:
                with self.lock:
                    self.error='Serial connection lost: '+str(e);self.connected=False;self.port=None
                    if self.run and self.run.state=='recording':self.finish_async(self.run,self.error)
                try:port.close()
                except Exception:pass

    def snapshot(self):
        with self.lock:
            r=self.run
            notice=(r.summary or {}).get('warning','') if r else ''
            display_error=self.error or (r.error if r else '') or notice
            q=(r.summary or {}) if r else {}
            if r and q.get('host_missing_samples') and r.window_review_allowed():
                n=q['host_missing_samples']
                display_error=f'Recording saved with {n} missing samples ({n/r.fs*1000:.1f} ms). Valid sections remain visible; grey bands mark the gaps. Original data and delivery diagnostics are retained.'
            return {'demo':self.demo,'connected':self.connected,'info':self.info,
                'error':display_error,'warning':notice,
                'processing':self.processing,'run':None if r is None else {
                'name':r.path.name,'path':str(r.path),'state':r.state,'received':r.received,
                'seconds':r.received/r.fs,
                'cycle':max(r.stats.get('cycle',0),max((e['cycle'] for e in r.events if e['code']==2),default=0)),
                'continuous':r.info.get('cycles',5)==0,'configured_cycles':r.info.get('cycles',5),
                'summary':r.summary,'error':r.error,'window_review_allowed':r.window_review_allowed() if r.summary else False,'plots':r.plot_names,'crops':r.crop_names,'agreed_crops':r.agreed_names,
                'cycles':sorted({e['cycle'] for e in r.events if e['code']==2})}}

    def waveform(self,cycle):
        with self.lock:
            r=self.run
            if r is None:return {'points':[],'events':[],'duration_ms':0}
            ii,aa=r.arrays();origin=0
            if cycle:
                origin,hi=r.cycle_bounds(cycle,ii);m=(ii>=origin)&(ii<hi);ii,aa=ii[m],aa[m]
            if not len(ii):return {'points':[],'events':[],'duration_ms':0}
            ev=[dict(e,time_ms=(e['sample']-origin)/r.fs*1000) for e in r.events
                if ii[0]<=e['sample']<=ii[-1] and e['code']!=4]
            duration=(int(ii[-1])-origin+1)/r.fs*1000
            return {'points':decimate_for_display(ii,aa,r.fs,1200,origin),'events':ev,
                    'duration_ms':duration,'view_span_ms':view_span_ms(r.info,cycle,duration),'sample_rate_hz':r.fs,'adc_stored_bits':r.bits,'adc_max':(1<<r.bits)-1}

    def spectrogram(self,cycle):
        # Copy current samples under the lock, then release it before FFT/encoding.
        # The serial reader remains free to drain incoming USB data while we draw.
        with self.lock:
            r=self.run
            if r is None:return {'run':None,'cycle':cycle,'columns':0,'message':'Start a recording to see live frequency content.'}
            quality=(r.summary or {}).get('usable_for_initial_spectral_review')
            key=(str(r.path),r.received,cycle,r.state,quality)
            if self.spectrum_cache and self.spectrum_cache[0]==key:return self.spectrum_cache[1]
            base={'run':r.path.name,'cycle':cycle,'received':r.received,
                  'recording':r.state=='recording','checks_pending':r.state in ('recording','processing'),
                  'checks_passed':quality is True,'simulated':r.simulated}
            if quality is False and not r.window_review_allowed():
                return dict(base,columns=0,message='Recording checks need review. Original samples are saved.')
            ii,aa=r.arrays();origin=0
            if cycle:
                origin,hi=r.cycle_bounds(cycle,ii);mask=(ii>=origin)&(ii<hi);ii,aa=ii[mask],aa[mask]
            if quality is False:
                base.update(whole_run_checks_passed=False,segment_integrity_checked=True)
            info=dict(r.info);fs=r.fs
        result=spectrum_preview(ii,aa,fs,origin,stored_bits=info['stored_bits'])
        duration=(int(ii[-1])-origin+1)/fs*1000 if len(ii) else 0
        result.update(base,duration_ms=duration,view_span_ms=view_span_ms(info,cycle,duration))
        with self.lock:
            # An old request must not replace the cache for a newly started/loaded run.
            if self.run is r:self.spectrum_cache=(key,result)
        return result

    def hit_view(self,cycle=0):
        # Capture immutable snapshots quickly; all DSP/JSON preparation is outside
        # the serial-reader lock. No PNG is generated while recording.
        with self.lock:
            r=self.run
            if r is None:return {'available':False,'message':'Start a run or load a saved recording.'}
            q=r.summary
            if q and not q.get('usable_for_window_review',q.get('usable_for_initial_spectral_review',False)):
                return {'available':False,'message':'Sampling checks need review before filtering.'}
            ii,aa=r.arrays();events=list(r.events);fs=r.fs;bits=r.bits
            name=r.path.name;recording=r.state=='recording';pending=r.state in ('recording','processing');sim=r.simulated
        try:
            result,skipped=hit_processing.latest_hit(ii,aa,events,fs,cycle,bits)
            result=hit_processing.view(result,name,recording,pending,sim)
            result['skipped_latest_cycles']=skipped
            return result
        except ValueError as e:return {'available':False,'message':str(e),'run':name}

    def close(self):
        try:
            if self.port:
                self.send(b's');time.sleep(.3)
        except Exception:pass
        if self.run and self.run.state=='recording':self.finish_async(self.run,'Recorder closed before a complete end record.')
        deadline=time.monotonic()+10
        while self.processing and time.monotonic()<deadline:time.sleep(.1)
        self.running=False
        if self.port:self.port.close()

def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def json_reply(self,obj,status=200):
            data=json.dumps(obj,allow_nan=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            try:
                u=urlparse(self.path);q=parse_qs(u.query)
                if u.path=='/api/status':return self.json_reply(app.snapshot())
                if u.path=='/api/ports':return self.json_reply(app.ports())
                if u.path=='/api/runs':return self.json_reply(app.saved_runs())
                if u.path=='/api/waveform':return self.json_reply(app.waveform(int(q.get('cycle',['0'])[0])))
                if u.path=='/api/spectrogram':return self.json_reply(app.spectrogram(int(q.get('cycle',['0'])[0])))
                if u.path=='/api/hit-processing':return self.json_reply(app.hit_view(int(q.get('cycle',['0'])[0])))
                if u.path=='/api/plot':
                    name=q.get('name',[''])[0]
                    run_name=q.get('run',[app.run.path.name if app.run else ''])[0]
                    if not re.fullmatch(r'[A-Za-z0-9_]+\.png',name):raise ValueError('Invalid plot')
                    folder=(app.base/run_name).resolve()
                    if folder.parent!=app.base.resolve() or not (folder/'Setup'/'run_settings.json').is_file():
                        raise ValueError('Invalid run')
                    p=folder/'Plots'/name
                    if not p.is_file():raise ValueError('Plot not found')
                    data=p.read_bytes();ctype='image/png'
                elif u.path=='/processing_panel.js':data=(APP/'processing_panel.js').read_bytes();ctype='text/javascript; charset=utf-8'
                elif u.path=='/':data=(APP/'dashboard.html').read_bytes();ctype='text/html; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            except (ValueError,OSError) as e:self.json_reply({'error':str(e)},400)
        def do_POST(self):
            try:
                size=int(self.headers.get('Content-Length','0'))
                if size>8192:raise ValueError('Request too large')
                if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                    raise ValueError('Only this local dashboard may control the recorder.')
                body=json.loads(self.rfile.read(size) or b'{}')
                if self.path=='/api/connect':app.connect(body.get('port',''));out={'ok':True}
                elif self.path=='/api/start':app.start(body.get('description','bench_test'),body.get('material',''));out={'ok':True}
                elif self.path=='/api/stop':app.stop();out={'ok':True}
                elif self.path=='/api/review':app.review(body.get('name',''));out={'ok':True}
                elif self.path=='/api/preview':
                    if app.processing:raise ValueError('Wait for analysis to finish.')
                    if app.run is None:raise ValueError('No saved run selected.')
                    app.processing=True
                    try:out={'plots':app.run.ensure_preview(int(body.get('cycle',0)))}
                    finally:app.processing=False
                elif self.path=='/api/crop':
                    if app.processing:raise ValueError('Wait for analysis to finish.')
                    if app.run is None or app.run.state not in ('complete','needs_review'):raise ValueError('Complete a run first.')
                    app.processing=True
                    try:out={'results':app.run.crop(int(body['cycle']),float(body['start_ms']),float(body['end_ms']),bool(body.get('all_cycles')))}
                    finally:app.processing=False
                elif self.path=='/api/export-processing':
                    if app.processing or app.run is None or app.run.state=='recording':raise ValueError('Stop and save before exporting figures.')
                    app.processing=True
                    try:out=app.run.save_processing(int(body.get('cycle',0)) or None)
                    finally:app.processing=False
                elif self.path=='/api/open-folder':
                    if app.run is None:raise ValueError('No run folder yet.')
                    subprocess.Popen(['open',str(app.run.path)]);out={'ok':True}
                else:raise ValueError('Unknown action')
                self.json_reply(out)
            except (ValueError,KeyError,TypeError,OSError,serial.SerialException) as e:self.json_reply({'error':str(e)},400)
            except Exception as e:traceback.print_exc();self.json_reply({'error':str(e)},500)
    return Handler

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',action='store_true',help='Synthetic protocol test; never opens a physical serial port.')
    parser.add_argument('--demo-continuous',action='store_true',help='With --demo, simulate continuous firmware until Stop.')
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--port',type=int,default=0,help='Local dashboard port; default selects a free port.')
    args=parser.parse_args()
    if args.demo_continuous and not args.demo:parser.error('--demo-continuous requires --demo; no real hardware is used.')
    app=App(args.demo,args.demo_continuous)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(app));url=f'http://127.0.0.1:{server.server_port}'
    print('\nHammer recorder: '+url,flush=True)
    print('Keep this Terminal window open. Press Control+C here to close the recorder.',flush=True)
    if args.demo:print('SIMULATED DATA MODE: real hardware cannot be selected.',flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:print('\nStopping recorder...',flush=True)
    finally:app.close();server.server_close()

if __name__=='__main__':main()
