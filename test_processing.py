"""Numerical and integration checks. Never opens real hardware."""
from pathlib import Path
import sys,json,time,tempfile,unittest
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).parent
sys.path.insert(0,'/Users/moaaz/Desktop/University/4th Year (2025 - 2026)/Senior Project/Senior 2/Analysis/Hammer Recorder')
from scipy import signal
import hit_processing as hp
from recorder import App,Run
from simulate import INFO,FS,fixture
from protocol import parse_info,EVENT,DATA_PREFIX,END,TIMING

SOURCE=Path('/Users/moaaz/Desktop/University/4th Year (2025 - 2026)/Senior Project/Senior 2/Runs/2026-11-09_02-35-31_demo_check')
with np.load(SOURCE/'Raw/samples.npz') as z:II=z['sample_index'];ADC=z['adc_u10']
EVENTS=json.loads((SOURCE/'Raw/events.json').read_text())

class ProcessingTests(unittest.TestCase):
    def test_shared_frequency_target_and_float32_stability(self):
        b=hp.bank();freq=np.unique(np.r_[np.linspace(0,FS/2,100001),500,8000,200,8500])
        self.assertEqual(len(b['filters']),4);self.assertEqual(sum(f['family']=='FIR' for f in b['filters']),2)
        for f in b['filters']:
            if f['family']=='FIR':_,h=signal.freqz(np.asarray(f['b'],dtype=np.float32),worN=freq,fs=FS)
            else:
                sos=np.asarray(f['sos'],dtype=np.float32)
                self.assertLess(max(abs(p) for row in sos for p in np.roots(row[3:].astype(float))),1)
                _,h=signal.sosfreqz(sos,worN=freq,fs=FS)
            db=20*np.log10(np.maximum(abs(h),1e-15));p=(freq>=500)&(freq<=8000);s=(freq<=200)|(freq>=8500)
            self.assertGreaterEqual(float(db[p].min()),-1.01)
            self.assertLessEqual(float(db[p].max()),.01)
            self.assertLessEqual(float(db[s].max()),-39.99)

    def test_exact_source_crop_and_no_outside_sample_influence(self):
        a=hp.process_hit(II,ADC,EVENTS,FS,5,10)
        lo,hi=a['first_sample'],a['end_sample_exclusive']
        self.assertEqual(len(a['indices']),2308)
        self.assertTrue(np.array_equal(a['raw_adc'],ADC[lo:hi]))
        self.assertEqual(a['baseline_codes'],float(np.median(ADC[lo:lo+round(.01*FS)])))
        changed=ADC.copy();changed[:lo]=1023;changed[hi:]=0
        b=hp.process_hit(II,changed,EVENTS,FS,5,10)
        self.assertTrue(np.array_equal(a['input_centered'],b['input_centered']))
        for key in a['outputs']:self.assertTrue(np.array_equal(a['outputs'][key],b['outputs'][key]))
        for f in hp.bank()['filters']:
            x=a['input_centered'];expected=signal.lfilter(f['b'],[1],x) if f['family']=='FIR' else signal.sosfilt(f['sos'],x)
            self.assertTrue(np.array_equal(a['outputs'][f['key']],expected))

    def test_gap_inside_rejected_outside_allowed(self):
        base=hp.process_hit(II,ADC,EVENTS,FS,5,10);lo=base['first_sample']
        outside=II!=10;inside=II!=lo+10
        self.assertTrue(np.array_equal(hp.process_hit(II[outside],ADC[outside],EVENTS,FS,5,10)['raw_adc'],base['raw_adc']))
        with self.assertRaises(ValueError):hp.process_hit(II[inside],ADC[inside],EVENTS,FS,5,10)

    def test_incomplete_latest_hit_uses_previous_valid_one(self):
        b=next(e['sample'] for e in EVENTS if e['cycle']==10 and e['code']==3)
        hi=b+round(.1*FS);events=[e for e in EVENTS if e['sample']<hi]
        result,skipped=hp.latest_hit(II[:hi],ADC[:hi],events,FS,0,10)
        self.assertEqual(result['cycle'],9);self.assertIn(10,skipped)
        with self.assertRaises(ValueError):hp.latest_hit(II[:hi],ADC[:hi],events,FS,10,10)

    def test_warmup_excluded_and_wrong_rate_rejected(self):
        events=[e for e in EVENTS if e['cycle']==0]
        self.assertEqual(hp.possible_cycles(events),[])
        with self.assertRaises(ValueError):hp.latest_hit(II,ADC,events,FS)
        with self.assertRaises(ValueError):hp.process_hit(II,ADC,EVENTS,9600,5,10)

    def test_float_output_not_rounded_for_browser(self):
        r=hp.process_hit(II,ADC,EVENTS,FS,5,10);v=hp.view(r,SOURCE.name)
        self.assertEqual(v['crop']['sample_count'],2308)
        self.assertTrue(v['full_cycle']['complete'])
        for key in r['outputs']:
            shown=np.array(v['filtered'][key]['points'])[:,1]
            self.assertTrue(np.array_equal(shown,r['outputs'][key]))
            self.assertTrue(np.any(abs(shown-np.round(shown))>1e-4))

    def test_blockwise_and_batch_causal_processing_agree(self):
        r=hp.process_hit(II,ADC,EVENTS,FS,5,10);x=r['input_centered']
        for f in hp.bank()['filters']:
            state=np.zeros(len(f['b'])-1) if f['family']=='FIR' else np.zeros((f['sos_sections'],2))
            parts=[]
            for j in range(0,len(x),64):
                if f['family']=='FIR':y,state=signal.lfilter(f['b'],[1.],x[j:j+64],zi=state)
                else:y,state=signal.sosfilt(f['sos'],x[j:j+64],zi=state)
                parts.append(y)
            self.assertTrue(np.allclose(np.concatenate(parts),r['outputs'][f['key']],atol=1e-11,rtol=0))

    def test_saved_values_and_metadata_preserve_original(self):
        r=hp.process_hit(II,ADC,EVENTS,FS,5,10)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder=hp.save_result(r,tmp,True,False)
            with np.load(folder/'processed_hit.npz') as z:
                self.assertTrue(np.array_equal(z['raw_adc'],r['raw_adc']))
                self.assertTrue(np.array_equal(z['input_centered'],r['input_centered']))
            meta=json.loads((folder/'metadata.json').read_text())
            self.assertFalse(meta['missing_samples_interpolated']);self.assertTrue(meta['selected_window_contiguous'])
            self.assertIn('Crop first',meta['method'])

    def test_live_math_runs_outside_serial_lock(self):
        app=App(demo=True)
        class DummyRun:
            path=SOURCE;summary=None;events=EVENTS;fs=FS;bits=10;state='recording';simulated=False
            def arrays(self):return II.copy(),ADC.copy()
        app.run=DummyRun()
        original=hp.latest_hit
        def checked(*args,**kw):
            self.assertFalse(app.lock._is_owned())
            return original(*args,**kw)
        try:
            with patch.object(hp,'latest_hit',side_effect=checked):v=app.hit_view(5)
            self.assertTrue(v['available']);self.assertTrue(v['checks_pending'])
        finally:app.run=None;app.close()

    def test_live_recording_with_processing_and_stop(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            app=App(demo=True,demo_continuous=True);app.base=Path(tmp)
            try:
                app.connect('SIMULATED');deadline=time.monotonic()+5
                while app.info is None and time.monotonic()<deadline:time.sleep(.02)
                app.start('SIMULATED_filter_integration','generated')
                viewed=set();deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    view=app.hit_view(0)
                    if view.get('available'):viewed.add(view['cycle'])
                    if len(viewed)>=3:break
                    time.sleep(.05)
                self.assertGreaterEqual(len(viewed),3);self.assertEqual(app.run.state,'recording')
                app.stop();deadline=time.monotonic()+45
                while (app.run.state in ('recording','processing') or app.processing) and time.monotonic()<deadline:time.sleep(.05)
                self.assertEqual(app.run.state,'complete',app.error)
                self.assertTrue(app.run.summary['transport_ok'])
                self.assertTrue((app.run.path/'Processed_Hits/processing_manifest.json').exists())
            finally:app.close()

if __name__=='__main__':unittest.main(verbosity=2)
