"""Explicit synthetic fixture for tests/demo. Never opens real serial hardware."""
import json
import queue
import threading
import time
import numpy as np
from protocol import encode,EVENT,STATS,END,EVENT_V2,STATS_V2,END_V2,TIMING,DATA_PREFIX,encode_samples

INFO={'protocol':1,'fw':'hmr-1.0','cpu_hz':16000000,'adc_prescaler':64,'adc_cycles':13,
      'stored_bits':8,'baud':500000,'adc_channel':0,'servo_pin':9,'angle_a':90,'angle_b':0,
      'a_interval_ms':250,'b_interval_ms':2000,'settle_a_ms':1000,'cycles':5,'block':64,'timing_gap_limit_us':80}
FS=INFO['cpu_hz']/64/13

def fixture(cycles=5,stored_bits=8):
    duration=3+cycles*2.25;n=int(round(duration*FS))
    t=np.arange(n)/FS;rng=np.random.default_rng(96);x=128+rng.normal(0,.5,n)
    events=[(0,0,1,90),(1,0,3,0)]
    for c in range(1,cycles+1):
        a=3+(c-1)*2.25;b=a+.25
        events.extend([(a,c,2,90),(b,c,3,0)])
        for when,freq,amp,decay in [(a+.04,1000,5,.025),(b+.02,1800,6,.025),(b+.09,5000,22,.05)]:
            dt=t-when;mask=(dt>=0)&(dt<.4)
            x[mask]+=amp*np.exp(-dt[mask]/decay)*np.sin(2*np.pi*freq*dt[mask])
    events.append((duration,cycles,4,255))
    scale=1<<(stored_bits-8)
    return np.clip(np.rint(x*scale),0,(1<<stored_bits)-1).astype(np.uint16 if stored_bits==10 else np.uint8),events

class DemoSerial:
    def __init__(self,continuous=False,stored_bits=10):
        self.q=queue.Queue();self.closed=False;self.abort=False;self.active=False;self.run=0;self.pending=bytearray()
        self.continuous=continuous
        self.info=dict(INFO,protocol=2,fw='hmr-2.0',cycles=0) if continuous else dict(INFO)
        if stored_bits==10:self.info.update(protocol=4,fw='hmr-4.0',stored_bits=10,sample_encoding='adaptive10')
        self.q.put(encode('I',json.dumps(self.info).encode()))
    def write(self,data):
        if b'?' in data:self.q.put(encode('I',json.dumps(self.info).encode()))
        if b's' in data:self.abort=True
        if b'r' in data and not self.active:
            self.abort=False;self.active=True;self.run+=1
            threading.Thread(target=self.produce,daemon=True).start()
        return len(data)
    def produce(self):
        if self.continuous:return self.produce_continuous()
        aa,events=fixture(stored_bits=self.info['stored_bits']);rid=self.run;ev=0;actual=0
        event_fmt=EVENT_V2 if self.info['protocol']>=2 else EVENT
        stats_fmt=STATS_V2 if self.info['protocol']>=2 else STATS
        end_fmt=END_V2 if self.info['protocol']>=2 else END
        self.q.put(encode('I',json.dumps(self.info).encode()))
        for first in range(0,len(aa),64):
            if self.abort:break
            while ev<len(events) and round(events[ev][0]*FS)<=first:
                sec,c,code,ang=events[ev]
                self.q.put(encode('E',event_fmt.pack(rid,int(round(sec*FS)),int(sec*1e6),c,code,ang)));ev+=1
            values=aa[first:first+64];data=encode_samples(values,self.info['stored_bits'],self.info['protocol']==4);self.q.put(encode('D',DATA_PREFIX.pack(rid,first,len(values))+data));actual=first+len(values)
            if first%1024==0:
                cycle=max(0,min(5,int((first/FS-3)//2.25+1)))
                self.q.put(encode('T',stats_fmt.pack(rid,actual,0,int(actual/FS*1e6),1,4,cycle)))
            time.sleep(.0006)
        while ev<len(events) and events[ev][0]<=actual/FS:
            sec,c,code,ang=events[ev];self.q.put(encode('E',event_fmt.pack(rid,int(round(sec*FS)),int(sec*1e6),c,code,ang)));ev+=1
        duration=int(round(max(0,actual-1)/FS*1e6))
        cycles=max(0,min(5,int((actual/FS-3-.25)//2.25+1)))
        self.q.put(encode('J',TIMING.pack(rid,0,56)))
        self.q.put(encode('Z',end_fmt.pack(rid,actual,0,duration,52,1,cycles,1 if self.abort else 0)))
        self.active=False

    def produce_continuous(self):
        """Accelerated, unbounded synthetic source; stops ONLY on the stop command."""
        rid=self.run;actual=0;completed=0;last_cycle=0
        source,_=fixture(cycles=1,stored_bits=self.info['stored_bits'])
        warmup=source[:round(3*FS)]
        cycle_data=source[round(3*FS):]
        self.q.put(encode('I',json.dumps(self.info).encode()))
        def emit(data,events,cycle):
            nonlocal actual,completed
            origin=actual;event_pos=0
            for local in range(0,len(data),64):
                if self.abort or self.closed:return False
                while event_pos<len(events) and events[event_pos][0]<=local:
                    offset,code,angle=events[event_pos];index=origin+offset
                    self.q.put(encode('E',EVENT_V2.pack(rid,index,(index*52)&0xffffffff,cycle,code,angle)))
                    if code==3 and cycle:completed=cycle
                    event_pos+=1
                values=data[local:local+64];chunk=encode_samples(values,self.info['stored_bits'],self.info['protocol']==4)
                self.q.put(encode('D',DATA_PREFIX.pack(rid,actual,len(values))+chunk));actual+=len(values)
                if local%1024==0:
                    self.q.put(encode('T',STATS_V2.pack(rid,actual,0,(actual*52)&0xffffffff,1,4,cycle)))
                time.sleep(.0006)
            return True
        try:
            self.q.put(encode('I',json.dumps(self.info).encode()))
            if emit(warmup,[(0,1,90),(round(FS),3,0)],0):
                while not self.abort and not self.closed:
                    last_cycle+=1
                    if not emit(cycle_data,[(0,2,90),(round(.25*FS),3,0)],last_cycle):break
            self.q.put(encode('E',EVENT_V2.pack(rid,actual,(actual*52)&0xffffffff,last_cycle,4,255)))
            self.q.put(encode('J',TIMING.pack(rid,0,56)))
            self.q.put(encode('Z',END_V2.pack(rid,actual,0,max(0,actual-1)*52,52,1,completed,1)))
        finally:self.active=False
    def read(self,n):
        if self.closed:raise OSError('Demo port closed')
        try:
            item=self.q.get(timeout=.08);self.pending.extend(item)
            while len(self.pending)<n:
                try:self.pending.extend(self.q.get_nowait())
                except queue.Empty:break
        except queue.Empty:pass
        result=bytes(self.pending[:n]);del self.pending[:n];return result
    def close(self):self.closed=True;self.abort=True
