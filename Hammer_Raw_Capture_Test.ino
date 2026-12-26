/*
  Uno R3 only. A0 = existing circuit output; D9 = MG90S signal.
  Use the accompanying Mac recorder, NOT Serial Plotter / Monitor.
  Idle after boot: servo is NOT attached until 'r' is received.
  'r': warm-up followed by continuous A/B cycles; 's': stop further commands.
  Set TEST_CYCLES to 5 for a finite development run, or 0 for continuous.
  Stop holds the last commanded position; it does not cut motor power.

  ADC free running: 16 MHz / 64 / 13 = about 19230.77 samples/s.
  Preserves all 10 ADC result bits (0..1023), losslessly packed for USB.
  The 250 kHz ADC clock is above the 50..200 kHz maximum-resolution range;
  storing 10 bits is NOT a guarantee of 10-bit analogue accuracy. The rate
  is retained to cover the intended 5 kHz analogue band; validate on hardware.
  Timer1 belongs to Servo; ADC auto-conversion does not use Timer1.
  AVcc reference, A0, no internal pull-up. No analogRead() during capture.

  CRC-framed binary stream includes sample indices, command markers,
  dropped-sample counts and an end record. Do not add Serial.print().
*/
#include <Servo.h>
#include <avr/interrupt.h>
#include <avr/pgmspace.h>
#include <util/atomic.h>
#include <util/crc16.h>

#if !defined(__AVR_ATmega328P__) || F_CPU != 16000000UL
#error "Select Arduino Uno (R3 / ATmega328P at 16 MHz), not Uno R4."
#endif

const uint32_t SERIAL_BAUD = 500000UL;
const uint8_t SERVO_PIN = 9;
const uint8_t ANGLE_A = 90;
const uint8_t ANGLE_B = 0;
const uint16_t A_INTERVAL_MS = 250;   // Normal sequence; use 1500 for the later timing diagnostic.
const uint16_t B_INTERVAL_MS = 2000;  // Interval from the B command.
const uint16_t SETTLE_A_MS = 1000;
const uint16_t TEST_CYCLES = 0;       // 0 = continuous until Stop; 5 = five-cycle test.
const uint8_t BLOCK_SIZE = 64;
const uint8_t BLOCK_COUNT = 8;        // Power of two; 1024 sample bytes.
const uint16_t CALLBACK_GAP_LIMIT_US = 80; // Expected conversion spacing ~52 us.

struct SampleBlock {
  uint32_t firstIndex;
  uint8_t count;
  uint16_t data[BLOCK_SIZE];
};
volatile SampleBlock blocks[BLOCK_COUNT];
volatile uint8_t readyBlocks = 0;
volatile uint8_t writeSlot = 0;
volatile uint8_t writeCount = 0;
volatile uint8_t maxReadyBlocks = 0;
volatile uint32_t sampleCount = 0;
volatile uint32_t droppedSamples = 0;
volatile uint32_t firstSampleUs = 0;
volatile uint32_t lastSampleUs = 0;
volatile uint32_t lastCallbackUs = 0;
volatile uint32_t lateCallbacks = 0;
volatile uint32_t maxCallbackGapUs = 0;
volatile uint16_t callbackClockWraps = 0; // Extend micros() across long demos.
volatile bool capturing = false;
volatile bool stopRequested = false;
uint8_t readSlot = 0;

Servo hammer;
bool servoAttached = false;
bool sessionOpen = false;
uint16_t runId = 0;
uint32_t cycleNumber = 0;
uint32_t cyclesCommanded = 0;
uint8_t stopReason = 0;                // 0 normal, 1 requested stop.
uint32_t captureStartUs = 0;
uint32_t phaseStartMs = 0;
uint32_t lastStatsMs = 0;
enum Phase : uint8_t { IDLE, SETTLING_A, WARMUP_B, AT_A, AT_B, STOPPING };
Phase phase = IDLE;

struct __attribute__((packed)) EventPayload {
  uint16_t run;
  uint32_t sample;
  uint32_t elapsedUs;
  uint32_t cycle;
  uint8_t code;                       // 1 arm A, 2 A, 3 B, 4 stop requested.
  uint8_t angle;
};
struct __attribute__((packed)) StatsPayload {
  uint16_t run;
  uint32_t total;
  uint32_t dropped;
  uint32_t elapsedUs;
  uint16_t highWater;
  uint8_t currentPhase;
  uint32_t cycle;
};
struct __attribute__((packed)) EndPayload {
  uint16_t run;
  uint32_t total;
  uint32_t dropped;
  uint64_t durationUs;                // First ISR sample to final ISR sample.
  uint32_t firstDelayUs;
  uint16_t highWater;
  uint32_t cycles;
  uint8_t reason;
};
struct __attribute__((packed)) TimingPayload {
  uint16_t run;
  uint32_t late;
  uint32_t maxGapUs;
};
static_assert(sizeof(EventPayload) == 16, "Event wire format changed");
static_assert(sizeof(StatsPayload) == 21, "Stats wire format changed");
static_assert(sizeof(EndPayload) == 29, "End wire format changed");

void sendPacket(uint8_t type, const uint8_t* payload, uint16_t size) {
  const uint8_t header[7] = {'H','M','R','1',type,
                           uint8_t(size),uint8_t(size >> 8)};
  uint16_t crc = 0;
  for (uint8_t i = 4; i < 7; ++i) crc = _crc_xmodem_update(crc,header[i]);
  for (uint16_t i = 0; i < size; ++i) crc = _crc_xmodem_update(crc,payload[i]);
  Serial.write(header,sizeof(header));
  Serial.write(payload,size);
  Serial.write(uint8_t(crc));
  Serial.write(uint8_t(crc >> 8));
}

void sendInfo() {
  char info[384];
  const int n = snprintf_P(info,sizeof(info),PSTR(
    "{\"protocol\":4,\"fw\":\"hmr-4.0\",\"cpu_hz\":16000000,"
    "\"adc_prescaler\":64,\"adc_cycles\":13,\"stored_bits\":10,\"sample_encoding\":\"adaptive10\","
    "\"baud\":%lu,\"adc_channel\":0,\"servo_pin\":%u,"
    "\"angle_a\":%u,\"angle_b\":%u,\"a_interval_ms\":%u,"
    "\"b_interval_ms\":%u,\"settle_a_ms\":%u,\"cycles\":%u,\"block\":64,"
    "\"timing_gap_limit_us\":%u}"),
    (unsigned long)SERIAL_BAUD,SERVO_PIN,ANGLE_A,ANGLE_B,A_INTERVAL_MS,B_INTERVAL_MS,
    SETTLE_A_MS,TEST_CYCLES,CALLBACK_GAP_LIMIT_US);
  if (n > 0 && n < int(sizeof(info))) sendPacket('I',(uint8_t*)info,n);
}

ISR(ADC_vect) {
  const uint8_t low = ADCL;          // Read low FIRST to latch the matching high byte.
  const uint16_t value = uint16_t(low) | (uint16_t(ADCH & 3) << 8);
  const uint32_t callbackUs = micros();
  const uint32_t index = sampleCount++;
  if (index == 0) firstSampleUs = callbackUs;
  else {
    const uint32_t gap=callbackUs-lastCallbackUs;
    if (callbackUs<lastCallbackUs) ++callbackClockWraps;
    if(gap>maxCallbackGapUs) maxCallbackGapUs=gap;
    if(gap>CALLBACK_GAP_LIMIT_US) ++lateCallbacks;
  }
  lastCallbackUs=callbackUs;
  if (readyBlocks >= BLOCK_COUNT) {
    ++droppedSamples;
  } else {
    if (writeCount == 0) blocks[writeSlot].firstIndex = index;
    blocks[writeSlot].data[writeCount++] = value;
    if (writeCount == BLOCK_SIZE) {
      blocks[writeSlot].count = writeCount;
      ++readyBlocks;
      if (readyBlocks > maxReadyBlocks) maxReadyBlocks = readyBlocks;
      writeSlot = (writeSlot + 1) & (BLOCK_COUNT - 1);
      writeCount = 0;
    }
  }
  if (stopRequested) {
    lastSampleUs = callbackUs;
    ADCSRA = 0;
    if (writeCount) {
      blocks[writeSlot].count = writeCount;
      ++readyBlocks;
      if (readyBlocks > maxReadyBlocks) maxReadyBlocks = readyBlocks;
      writeCount = 0;
    }
    capturing = false;
  }
}

void beginCapture() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    readyBlocks=0; writeSlot=0; readSlot=0; writeCount=0;
    maxReadyBlocks=0; sampleCount=0; droppedSamples=0;
    firstSampleUs=0; lastSampleUs=0; stopRequested=false;
    lastCallbackUs=0; lateCallbacks=0; maxCallbackGapUs=0;
    callbackClockWraps=0;
  }
  ADMUX = _BV(REFS0);                 // AVcc, right-aligned full 10-bit result, A0.
  ADCSRB = 0;                        // Free running trigger source.
  DIDR0 |= _BV(ADC0D);
  ADCSRA = _BV(ADEN) | _BV(ADPS2) | _BV(ADPS1); // Prescale 64.
  ADCSRA |= _BV(ADSC);                // Discard initial, longer conversion.
  while (ADCSRA & _BV(ADSC)) {}
  (void)ADCL; (void)ADCH;             // Read both registers after discarded conversion.
  capturing=true;
  captureStartUs=micros();
  ADCSRA = _BV(ADEN)|_BV(ADATE)|_BV(ADIE)|_BV(ADIF)|
            _BV(ADPS2)|_BV(ADPS1)|_BV(ADSC);
}

void markEvent(uint8_t code, uint8_t angle) {
  EventPayload e;
  e.run=runId; e.cycle=cycleNumber; e.code=code; e.angle=angle;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    e.sample=sampleCount;
    e.elapsedUs=micros()-captureStartUs;
  }
  sendPacket('E',(uint8_t*)&e,sizeof(e));
}

void commandAngle(uint8_t angle, uint8_t eventCode) {
  hammer.write(angle);
  phaseStartMs=millis();
  markEvent(eventCode,angle);          // Command marker, not contact sensor.
}

void startRun() {
  if (sessionOpen) return;
  ++runId; cycleNumber=0; cyclesCommanded=0; stopReason=0;
  sendInfo();
  sessionOpen=true;
  beginCapture();
  hammer.write(ANGLE_A);
  if (!servoAttached) { hammer.attach(SERVO_PIN); servoAttached=true; }
  phase=SETTLING_A;
  phaseStartMs=millis(); lastStatsMs=phaseStartMs;
  markEvent(1,ANGLE_A);
  digitalWrite(LED_BUILTIN,HIGH);
}

void requestStop(uint8_t reason) {
  if (!sessionOpen || phase==STOPPING) return;
  stopReason=reason; phase=STOPPING;
  markEvent(4,255);
  stopRequested=true;
}

void updateSequence() {
  const uint32_t elapsed=millis()-phaseStartMs;
  switch (phase) {
    case SETTLING_A:
      if (elapsed>=SETTLE_A_MS) { commandAngle(ANGLE_B,3); phase=WARMUP_B; }
      break;
    case WARMUP_B:
      if (elapsed>=B_INTERVAL_MS) {
        cycleNumber=1; commandAngle(ANGLE_A,2); phase=AT_A;
      }
      break;
    case AT_A:
      if (elapsed>=A_INTERVAL_MS) {
        commandAngle(ANGLE_B,3); cyclesCommanded=cycleNumber; phase=AT_B;
      }
      break;
    case AT_B:
      if (elapsed>=B_INTERVAL_MS) {
        if (TEST_CYCLES && cycleNumber>=TEST_CYCLES) requestStop(0);
        else { ++cycleNumber; commandAngle(ANGLE_A,2); phase=AT_A; }
      }
      break;
    default: break;
  }
}

void sendOneBlock() {
  if (!readyBlocks) return;
  uint8_t payload[8+BLOCK_SIZE+((BLOCK_SIZE+3)/4)];
  const uint32_t first=blocks[readSlot].firstIndex;
  const uint8_t n=blocks[readSlot].count;
  payload[0]=uint8_t(runId);payload[1]=uint8_t(runId>>8);
  for(uint8_t i=0;i<4;++i)payload[2+i]=uint8_t(first>>(8*i));
  payload[6]=n;
  // Lossless adaptive encoding. Small ranges use base + 4-bit offsets;
  // loud/wide signals fall back to all 10 result bits. No clipping/quantization.
  uint16_t minimum=1023,maximum=0;
  for(uint8_t i=0;i<n;++i) {
    const uint16_t v=blocks[readSlot].data[i];
    if(v<minimum)minimum=v;
    if(v>maximum)maximum=v;
  }
  uint8_t used=7;
  if(maximum-minimum<=15) {
    payload[used++]=1;
    payload[used++]=uint8_t(minimum);payload[used++]=uint8_t(minimum>>8);
    for(uint8_t i=0;i<n;i+=2) {
      uint8_t pair=uint8_t(blocks[readSlot].data[i]-minimum);
      if(i+1<n)pair|=uint8_t((blocks[readSlot].data[i+1]-minimum)<<4);
      payload[used++]=pair;
    }
  } else {
  payload[used++]=0;
  // Groups of up to four low bytes followed by their high two bits.
  for(uint8_t i=0;i<n;) {
    uint8_t high=0;
    for(uint8_t j=0;j<4 && i<n;++j,++i) {
      const uint16_t value=blocks[readSlot].data[i];
      payload[used++]=uint8_t(value);
      high |= uint8_t((value >> 8) << (2*j));
    }
    payload[used++]=high;
  }
  }
  sendPacket('D',payload,used);
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    --readyBlocks;
    readSlot=(readSlot+1)&(BLOCK_COUNT-1);
  }
}

void sendStats() {
  StatsPayload p;
  p.run=runId;p.currentPhase=phase;p.cycle=cycleNumber;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    p.total=sampleCount;p.dropped=droppedSamples;p.highWater=maxReadyBlocks;
    p.elapsedUs=micros()-captureStartUs;
  }
  sendPacket('T',(uint8_t*)&p,sizeof(p));
}

void finishRun() {
  TimingPayload timing;
  timing.run=runId;timing.late=lateCallbacks;timing.maxGapUs=maxCallbackGapUs;
  sendPacket('J',(uint8_t*)&timing,sizeof(timing));
  EndPayload p;
  p.run=runId;p.total=sampleCount;p.dropped=droppedSamples;
  p.durationUs=(uint64_t(callbackClockWraps)<<32)+lastSampleUs-firstSampleUs;
  p.firstDelayUs=firstSampleUs-captureStartUs;
  p.highWater=maxReadyBlocks;p.cycles=cyclesCommanded;p.reason=stopReason;
  sendPacket('Z',(uint8_t*)&p,sizeof(p));
  sessionOpen=false;phase=IDLE;digitalWrite(LED_BUILTIN,LOW);
}

void setup() {
  pinMode(LED_BUILTIN,OUTPUT);digitalWrite(LED_BUILTIN,LOW);
  pinMode(SERVO_PIN,OUTPUT);digitalWrite(SERVO_PIN,LOW);
  pinMode(A0,INPUT);digitalWrite(A0,LOW);
  Serial.begin(SERIAL_BAUD);
  sendInfo();
}

void loop() {
  while(Serial.available()) {
    const char c=Serial.read();
    if(c=='r'||c=='R') startRun();
    else if(c=='s'||c=='S') requestStop(1);
    else if(c=='?') sendInfo();
  }
  if(sessionOpen && capturing && phase!=STOPPING) updateSequence();
  if(sessionOpen) {
    sendOneBlock();
    if(capturing && millis()-lastStatsMs>=1000UL) {
      lastStatsMs=millis();sendStats();
    }
    if(!capturing && !readyBlocks) finishRun();
  }
}
