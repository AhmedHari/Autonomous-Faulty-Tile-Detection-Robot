# Autonomous Faulty Tile Detection Robot

**Senior Design / Graduation Project · Qatar University · Computer Engineering · 2026**

A one-year team capstone investigating a mobile robotic platform for assisting indoor floor-tile inspection during construction finishing and maintenance. The prototype combines autonomous movement, camera-based inspection and acoustic surface analysis. It aims to make observations available for engineering review, not to replace a qualified inspector.

![Three prototype subsystems: mobile base, acoustic hardware and camera](02-Robot-and-Hardware.png)

## Project at a glance

| Subsystem | Implementation | Purpose |
| --- | --- | --- |
| Movement and mapping | Arduino motor control, wheel encoders, front/left range sensing and C# Windows Forms | Move the robot, avoid obstacles and update a local grid map |
| Visual inspection | Raspberry Pi 4, Logitech Brio 100, C++/OpenCV and MobileNetV3-Small | Extract tiles and classify visible appearance |
| Acoustic inspection | Servo-driven tapper, microphone conditioning circuit, Arduino Uno R3 and Python | Acquire surface response and compare signal-processing methods |

```mermaid
flowchart LR
    A[Mobile robot: wheel encoders and distance sensors] --> B[Local occupancy map]
    C[Camera and Raspberry Pi] --> D[Visual observations]
    E[Servo tapper and microphone] --> F[Arduino ADC]
    F --> G[Python signal processing and classification]
    B -. Future registration .-> H[Pose-linked inspection map]
    D -. Future integration .-> H
    G -. Future integration .-> H
```

## Acoustic inspection

The servo-driven mechanism taps a surface while the microphone and analogue conditioning circuit capture its response. The Arduino records ADC samples, transports them via a framed serial protocol, and the host application checks data integrity before analyzing individual impacts. The research compared FIR and IIR filtering, wavelet denoising and frequency-domain reconstruction. A prototype surface classifier uses numerical time-frequency features and a regularized nearest-centroid method with rejection thresholds.

![Acoustic tapping and microphone acquisition setup](03-Acoustic-Inspection-Hardware.png)

## Movement and mapping

The motion firmware and C# desktop interface implement an encoder-based local map. Wheel pulses update position or heading, while front and left distance readings update free-space and obstacle cells. The demonstrated grid is 40 × 40 cells at 25 cm per cell.

![Live encoder-based mapping display](04-Live-Mapping.png)

## What the team demonstrated

These are results recorded in the senior-project report, not results of a new test run.

- **Movement:** local encoder-based pose and obstacle mapping on the prototype.
- **Camera:** 15/15 correct decisions on reserved images; six controlled digital scenes passed their expected tile-count and label checks. A four-region marker demo highlighted a marked tile and cleared the indication after the mark was erased.
- **Acoustics:** 22 selected clips from two surface categories, 20 used for training and two reserved examples correctly classified. The examples shared recording sessions with training data, so this is a bounded demonstration rather than evidence of independent generalization.

**Limitations:** Solid-versus-hollow tile detection was not validated. A complete pose-linked visual/acoustic map remains an integration objective. Real-site readiness, independent-session accuracy and economic savings were not established.

## Source archive

Download the [complete structured source archive](Original-Source-Archive.zip) for the original folder layout and offline tests. Source files are also mirrored individually at repository root for easy review. The archive is organized by subsystem:

- `acoustic/Arduino/` — tapping and raw acquisition firmware.
- `acoustic/Analysis/` — recorder, wire protocol, signal processing, dashboard, classifier, dataset scripts and comparison experiments.
- `navigation/` — original C# mapping form and Arduino movement firmware from Appendix E.
- `docs/images/` — screenshots and hardware images from the original project presentation.
- `source-manifest.csv` — file-level provenance and integrity checks.
- `tests/` — offline archive verification checks added for portfolio packaging.

The camera subsystem is documented above; its separate electronic archive, trained models, recorded data, sound configuration files and full C# Windows Forms project resources are **not included** in this recovered snapshot. Some original analysis scripts reference local data paths. This repository is a source and documentation archive, not a complete one-command deployment. Do not energize the motor/servo circuits or flash hardware without reviewing the wiring, ratings and physical safety controls.

## Verify the archive locally

Extract the structured source archive first. With Python 3 and NumPy installed, run from the extracted folder:

```bash
python -m unittest discover -s tests -v
```

The tests check Python syntax, recorded source hashes and the synthetic serial protocol. They do not test physical hardware or establish classifier accuracy.

## Project team and contribution

Qatar University, Department of Computer Science and Engineering. Senior design project S262616, Group 16, supervised by Dr. Ihab Elaff.

- Moaaz Mohamed
- Ahmed Hari
- Albaraa Samak
- Khalid Almohannadi
- Ali Zaghmout

Ahmed Hari's portfolio records his participation in the team capstone, including prototype motion testing, motor direction and stability work described in his project reflection. The acoustic, camera and mapping subsystems are attributed to the project team rather than claimed as individually authored.

This is an academic project archive. No open-source license is implied. Obtain the appropriate team and university permissions before redistribution.
