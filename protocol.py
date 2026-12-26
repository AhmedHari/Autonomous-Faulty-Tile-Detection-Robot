"""CRC-framed HMR1 serial protocol. No serial port is opened by this module."""
import binascii
import json
import struct
import numpy as np

MAGIC = b'HMR1'
HEADER = struct.Struct('<4sBH')
EVENT = struct.Struct('<HIIHBB')
STATS = struct.Struct('<HIIIHBB')
END = struct.Struct('<HIIIIHBB')
# Protocol 2 widens the cycle count and final duration for continuous demos.
# Protocol 1 remains readable for the preserved finite-test firmware.
EVENT_V2 = struct.Struct('<HIIIBB')
STATS_V2 = struct.Struct('<HIIIHBI')
END_V2 = struct.Struct('<HIIQIHIB')
TIMING = struct.Struct('<HII')
DATA_PREFIX = struct.Struct('<HIB')
EVENT_NAMES = {1: 'Arm at A', 2: 'A command', 3: 'B command', 4: 'Stop requested'}

def encode(kind, payload):
    if isinstance(kind, str): kind=kind.encode('ascii')
    body=kind+struct.pack('<H',len(payload))+payload
    return MAGIC+body+struct.pack('<H',binascii.crc_hqx(body,0))

class Parser:
    def __init__(self):
        self.buffer=bytearray(); self.bad_crc=0; self.discarded=0

    def feed(self, data):
        self.buffer.extend(data); output=[]
        while True:
            pos=self.buffer.find(MAGIC)
            if pos<0:
                n=max(0,len(self.buffer)-3)
                self.discarded+=n; del self.buffer[:n]; break
            if pos:
                self.discarded+=pos; del self.buffer[:pos]
            if len(self.buffer)<HEADER.size: break
            _,kind,size=HEADER.unpack_from(self.buffer)
            if size>512:
                self.discarded+=1; del self.buffer[0]; continue
            total=HEADER.size+size+2
            if len(self.buffer)<total: break
            expected=struct.unpack_from('<H',self.buffer,HEADER.size+size)[0]
            actual=binascii.crc_hqx(bytes(self.buffer[4:HEADER.size+size]),0)
            if actual!=expected:
                self.bad_crc+=1;self.discarded+=1;del self.buffer[0];continue
            output.append((chr(kind),bytes(self.buffer[HEADER.size:HEADER.size+size])))
            del self.buffer[:total]
        return output

def parse_info(payload):
    result=json.loads(payload.decode('utf8'))
    if not ((result.get('protocol') in (1,2) and result.get('stored_bits')==8) or
            (result.get('protocol')==3 and result.get('stored_bits')==10 and
             result.get('sample_encoding')=='packed10x4') or
            (result.get('protocol')==4 and result.get('stored_bits')==10 and
             result.get('sample_encoding')=='adaptive10')):
        raise ValueError('The uploaded firmware does not match this recorder.')
    result['nominal_sample_rate_hz']=result['cpu_hz']/result['adc_prescaler']/result['adc_cycles']
    return result


def decode_samples(data, count, info):
    """Return exact ADC values; reject inconsistent lengths and invalid tail bits."""
    if not 1 <= count <= 64:
        raise ValueError('Invalid sample count')
    if info['stored_bits'] == 8:
        if len(data) != count: raise ValueError('Invalid 8-bit sample block')
        return np.frombuffer(data, dtype=np.uint8).copy()
    if info.get('protocol')==4:
        if not data:raise ValueError('Missing adaptive encoding tag')
        if data[0]==1:
            if len(data)!=3+(count+1)//2:raise ValueError('Invalid narrow-range block length')
            base=data[1] | (data[2]<<8)
            if base>1023:raise ValueError('Invalid narrow-range base')
            if count%2 and data[-1]&240:raise ValueError('Invalid narrow-range padding')
            out=np.array([base+((data[3+j//2]>>(4*(j%2)))&15) for j in range(count)],dtype='<u2')
            if np.any(out>1023):raise ValueError('Adaptive values outside10-bit range')
            return out
        if data[0]!=0:raise ValueError('Unknown adaptive encoding tag')
        data=data[1:]
    if len(data) != count + (count + 3)//4:
        raise ValueError('Invalid packed 10-bit sample block')
    out=np.empty(count, dtype='<u2'); offset=0
    for first in range(0,count,4):
        n=min(4,count-first); high=data[offset+n]
        if high >> (2*n): raise ValueError('Invalid packed 10-bit padding')
        for j in range(n): out[first+j]=data[offset+j] | (((high>>(2*j))&3)<<8)
        offset+=n+1
    return out

def encode_samples(values, bits, adaptive=False):
    """Synthetic fixtures only; production encoding runs on the Uno."""
    a=np.asarray(values)
    if not 1 <= len(a) <= 64 or np.any(a<0) or np.any(a>=(1<<bits)):
        raise ValueError('Invalid ADC sample values')
    if bits==8: return a.astype(np.uint8).tobytes()
    if bits!=10: raise ValueError('Unsupported ADC depth')
    if adaptive:
        base=int(a.min())
        if int(a.max())-base<=15:
            result=bytearray([1,base&255,base>>8])
            for j in range(0,len(a),2):
                pair=int(a[j])-base
                if j+1<len(a):pair|=(int(a[j+1])-base)<<4
                result.append(pair)
            return bytes(result)
        return b'\0'+encode_samples(a,bits)
    out=bytearray()
    for first in range(0,len(a),4):
        group=a[first:first+4]; high=0
        for j,v in enumerate(group):
            out.append(int(v)&255); high|=(int(v)>>8)<<(2*j)
        out.append(high)
    return bytes(out)
