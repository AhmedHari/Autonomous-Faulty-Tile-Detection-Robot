#include <Wire.h>
#include <VL53L0X.h>

struct My_Data
{
  int16_t L1;
  int16_t L2;
  int16_t L3;
  int16_t L4;

  int16_t S1;
  int16_t S2;
  int16_t S3;
  int16_t S4;

  int16_t R1;
  int16_t R2;
  int16_t R3;
  int16_t R4;
};

My_Data D;

// Infrared distance sensors (VL53L0X)
VL53L0X frontSensor;
VL53L0X sideSensor;

const int FRONT_XSHUT = 5;
const int SIDE_XSHUT  = 4;

const uint8_t FRONT_ADDRESS = 0x30;
const uint8_t SIDE_ADDRESS  = 0x31;

const uint16_t FRONT_STOP_DISTANCE = 400;



// Shaft encoders

const int LEFT_ENCODER_PIN  = 2;
const int RIGHT_ENCODER_PIN = 3;

volatile long leftEncoderTotal  = 0;
volatile long rightEncoderTotal = 0;


// Reject impossible very-fast electrical noise.
// 2000 us = maximum accepted rate around 500 pulses/sec.

const unsigned long ENCODER_MIN_INTERVAL_US = 6000;

volatile unsigned long lastLeftPulseUs  = 0;
volatile unsigned long lastRightPulseUs = 0;


long lastSentLeft  = 0;
long lastSentRight = 0;


// Used for automatic 90-degree turn

long turnStartLeft  = 0;
long turnStartRight = 0;

long moveStartLeft  = 0;
long moveStartRight = 0;

// Turn and forward movement calibration

const long TURN_PULSES_90 = 110;
const long MOVE_PULSES_250 = 165;


// Shaft encoder interrupts

void leftEncoderISR()
{
  unsigned long now = micros();
  if ((unsigned long) (now - lastLeftPulseUs) >= ENCODER_MIN_INTERVAL_US) {
    leftEncoderTotal++;
    lastLeftPulseUs = now;
  }
}


void rightEncoderISR()
{
  unsigned long now = micros();
  if ((unsigned long) (now - lastRightPulseUs) >= ENCODER_MIN_INTERVAL_US) {
    rightEncoderTotal++;
    lastRightPulseUs = now;
  }
}


void readEncoderTotals(
  long &leftValue,
  long &rightValue
)
{
  noInterrupts();

  leftValue =
      leftEncoderTotal;

  rightValue =
      rightEncoderTotal;

  interrupts();
}


// Motor pins

const int IN1 = 8;
const int IN2 = 9;
const int IN3 = 10;
const int IN4 = 11;

void moveForward()
{
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);

  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void turnRight()
{
  // Left wheel forward
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);

  // Right wheel backward
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void turnLeft()
{
  // Left wheel backward
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);

  // Right wheel forward
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
}

void stopRobot()
{
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);

  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}


const int16_t STATE_STOPPED =
    0;

const int16_t STATE_FORWARD =
    1;

const int16_t STATE_TURN_RIGHT =
    2;

const int16_t STATE_TURN_LEFT =
    3;

bool intermediate = 0;
bool secondTurn = 0;
bool rightTurn = 1;


int16_t robotState =
    STATE_STOPPED;

int16_t currentCommand =
    0;


// Sensor values

int16_t frontDistanceValue =
    -1;

int16_t leftDistanceValue =
    -1;

int16_t frontSensorValid =
    0;

int16_t leftSensorValid =
    0;

void beginTurn()
{

  long leftNow;
  long rightNow;

  readEncoderTotals(
      leftNow,
      rightNow
  );


  turnStartLeft =
      leftNow;

  turnStartRight =
      rightNow;

  if (rightTurn) {
    robotState =
      STATE_TURN_RIGHT;
    turnRight();
  } else {
    robotState =
      STATE_TURN_LEFT;
    turnLeft();
  }

  if (secondTurn) {
    rightTurn = !rightTurn;
  }

  secondTurn = !secondTurn;
}

void beginIntermediate()
{

  long leftNow;
  long rightNow;

  readEncoderTotals(
      leftNow,
      rightNow
  );


  moveStartLeft =
      leftNow;

  moveStartRight =
      rightNow;

  intermediate = 1;
}

bool turnFinished()
{
  long leftNow;
  long rightNow;


  readEncoderTotals(
      leftNow,
      rightNow
  );


  long leftTurnPulses =
      leftNow -
      turnStartLeft;


  long rightTurnPulses =
      rightNow -
      turnStartRight;


  long averagePulses =
      (
          leftTurnPulses +
          rightTurnPulses
      )
      / 2;

  return averagePulses > TURN_PULSES_90;
}

bool intermediateFinished()
{
  if (!intermediate) {
    return 0;
  }

  long leftNow;
  long rightNow;


  readEncoderTotals(
      leftNow,
      rightNow
  );


  long leftMovePulses =
      leftNow -
      moveStartLeft;


  long rightMovePulses =
      rightNow -
      moveStartRight;


  long averagePulses =
      (
          leftMovePulses +
          rightMovePulses
      )
      / 2;
  return averagePulses > MOVE_PULSES_250;
}


int16_t readInt16()
{
  uint8_t lowByte =
      (uint8_t)
      Serial.read();


  uint8_t highByte =
      (uint8_t)
      Serial.read();


  uint16_t value =
      (uint16_t)lowByte |
      (
          (uint16_t)highByte
          << 8
      );


  return
      (int16_t)value;
}

void writeInt16(
  int16_t value
)
{
  uint16_t v =
      (uint16_t)value;


  Serial.write(
      (uint8_t)
      (v & 0xFF)
  );


  Serial.write(
      (uint8_t)
      (
          (v >> 8)
          &
          0xFF
      )
  );
}

void Receive_Data()
{
  if (
      Serial.available() <
      24
     )
  {
    return;
  }


  D.L1 = readInt16();
  D.L2 = readInt16();
  D.L3 = readInt16();
  D.L4 = readInt16();

  D.S1 = readInt16();
  D.S2 = readInt16();
  D.S3 = readInt16();
  D.S4 = readInt16();

  D.R1 = readInt16();
  D.R2 = readInt16();
  D.R3 = readInt16();
  D.R4 = readInt16();
}

void Send_Data()
{
  writeInt16(D.L1);
  writeInt16(D.L2);
  writeInt16(D.L3);
  writeInt16(D.L4);

  writeInt16(D.S1);
  writeInt16(D.S2);
  writeInt16(D.S3);
  writeInt16(D.S4);

  writeInt16(D.R1);
  writeInt16(D.R2);
  writeInt16(D.R3);
  writeInt16(D.R4);
}

void initializeSensors()
{
  pinMode(FRONT_XSHUT, OUTPUT);
  pinMode(SIDE_XSHUT, OUTPUT);

  // turn both sensors off
  digitalWrite(FRONT_XSHUT, LOW);
  digitalWrite(SIDE_XSHUT, LOW);
  delay(100);

  digitalWrite(FRONT_XSHUT, HIGH);
  delay(100);
  frontSensor.setTimeout(300);

  if (!frontSensor.init())
  {
    while (true)
    {
      digitalWrite(LED_BUILTIN, HIGH);
    }
  }

  frontSensor.setAddress(FRONT_ADDRESS);

  digitalWrite(SIDE_XSHUT, HIGH);
  delay(100);
  sideSensor.setTimeout(300);

  if (!sideSensor.init())
  {
    while (true)
    {
      digitalWrite(LED_BUILTIN, HIGH);
      delay(200);

      digitalWrite(LED_BUILTIN, LOW);
      delay(200);
    }
  }

  sideSensor.setAddress(SIDE_ADDRESS);

}

void setup()
{
  Serial.begin(
      115200
  );


  Wire.begin();


  // Built-in LED

  pinMode(
      LED_BUILTIN,
      OUTPUT
  );


  digitalWrite(
      LED_BUILTIN,
      LOW
  );


  // Motors

  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);


  stopRobot();

  pinMode(
      LEFT_ENCODER_PIN,
      INPUT
  );


  pinMode(
      RIGHT_ENCODER_PIN,
      INPUT
  );


  attachInterrupt(
      digitalPinToInterrupt(
          LEFT_ENCODER_PIN
      ),
      leftEncoderISR,
      RISING
  );


  attachInterrupt(
      digitalPinToInterrupt(
          RIGHT_ENCODER_PIN
      ),
      rightEncoderISR,
      RISING
  );


  // Sensors

  initializeSensors();


  // Initial packet values
  D.L1 = 0;
  D.L2 = 0;
  D.L3 = 0;
  D.L4 = 0;

  D.S1 = STATE_STOPPED;
  D.S2 = 0;
  D.S3 = 1;
  D.S4 = 1;

  D.R1 = 0;
  D.R2 = 0;
  D.R3 = 0;
  D.R4 = 0;
}

void readDistanceSensors()
{ 
  uint16_t frontDistance =
      frontSensor.readRangeSingleMillimeters();


  if (
      frontSensor.timeoutOccurred()
      ||
      frontDistance == 65535
     )
  {
    frontDistanceValue = -1;
    frontSensorValid = 0;
  }
  else
  {
    frontDistanceValue =
        (int16_t)frontDistance;

    frontSensorValid = 1;
  }

  uint16_t leftDistance =
      sideSensor.readRangeSingleMillimeters();


  if (
      sideSensor.timeoutOccurred()
      ||
      leftDistance == 65535
     )
  {
    leftDistanceValue = -1;
    leftSensorValid = 0;
  }
  else
  {
    leftDistanceValue =
        (int16_t)leftDistance;

    leftSensorValid = 1;
  }
}

void updateMotion()
{

  if (
      currentCommand ==
      0
     )
  {
    stopRobot();

    robotState =
        STATE_STOPPED;

    return;
  }


  if (
      frontSensorValid != 1
      ||
      leftSensorValid != 1
     )
  {
    stopRobot();

    robotState =
        STATE_STOPPED;

    return;
  }

  if (
      robotState ==
      STATE_TURN_RIGHT
      ||
      robotState ==
      STATE_TURN_LEFT
     )
  {
    if (
        turnFinished()
       )
    {
      if (secondTurn) {
        beginIntermediate();
      }

      robotState =
          STATE_FORWARD;

      moveForward();
    }


    return;
  }


  // front obstacle detection
  bool frontObstacle =
      frontDistanceValue > 0
      &&
      frontDistanceValue
      <=
      FRONT_STOP_DISTANCE;


  if (frontObstacle || intermediateFinished()) {
    // Automatically rotate right/left
    intermediate = 0;
    beginTurn();
  } else {

    robotState = STATE_FORWARD;
    moveForward();
  }
}

void loop()
{
  // Check turn completion often
  updateMotion();


  // SharpDevelop packet received
  if (Serial.available() >= 24)
  {
    // receive data from PC and begin robot motion sequence
    Receive_Data();
    currentCommand = D.R1;
    readDistanceSensors();
    updateMotion();

    // read encoder pulses to send to PC
    long leftNow;
    long rightNow;
    readEncoderTotals(leftNow, rightNow);

    long leftDelta = leftNow - lastSentLeft;
    long rightDelta = rightNow - lastSentRight;
    lastSentLeft = leftNow;
    lastSentRight = rightNow;

    // reject noisy values
    if (leftDelta < 0 || leftDelta > 50) {
      leftDelta = 0;
    }

    if (rightDelta < 0 || rightDelta > 50) {
      rightDelta = 0;
    }


    // update data before sending to PC
    D.L1 = frontDistanceValue;
    D.L2 = leftDistanceValue;
    D.L3 = (int16_t) leftDelta;
    D.L4 = (int16_t) rightDelta;
    D.S1 = robotState;
    D.S2 = (robotState == STATE_STOPPED) ? 0 : 1;
    D.S3 = frontSensorValid;
    D.S4 = leftSensorValid;
    D.R1 = currentCommand;
    D.R2 = 0; // Reserved; no IMU data
    D.R3 = 0; // Reserved; no IMU data

    // L LED ON when robot is active
    digitalWrite(LED_BUILTIN, (robotState == STATE_STOPPED) ? LOW : HIGH);

    // Send state updates to PC
    Send_Data();
  }
}
