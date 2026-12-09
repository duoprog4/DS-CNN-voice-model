# VoiceGuard Dashboard

A real-time monitoring and control dashboard for the DS-CNN
keyword spotting and speaker verification system running on
the Seeed Studio XIAO ESP32-S3 Sense.

## Features

- Real-time keyword spotting confidence
- Speaker verification and cosine similarity monitoring
- Authentication history
- Voice enrollment and voiceprint management
- Model inference latency monitoring
- Hardware diagnostics
- Live serial communication logs
- CSV export of authentication results
- Simulated threshold testing

## System Architecture

```text
XIAO ESP32-S3 Sense
        |
        | USB Serial
        v
FastAPI Backend (Port 8000)
        |
        | REST API + WebSocket
        v
Next.js Frontend (Port 3000)
```

All keyword spotting and speaker verification inference is
performed on the ESP32. The dashboard receives telemetry,
visualizes results, and sends supported control commands.

## 1. Prerequisites

Make sure the following are installed:

- Python 3.9 or newer
- Node.js 20.9 or newer (Node.js 22 recommended)
- npm
- PlatformIO
- Git
- USB data cable
- Seeed Studio XIAO ESP32-S3 Sense

Download links:

- Python: https://www.python.org/downloads/
- Node.js: https://nodejs.org/
- PlatformIO: https://platformio.org/install

## 2. Clone the Repository

```bash
git clone https://github.com/duoprog4/DS-CNN-voice-model.git
cd DS-CNN-voice-model
git switch feature/voiceguard-dashboard
```

If the dashboard branch has already been merged into main,
the branch-switching command is unnecessary.

## 3. Upload the ESP32 Firmware

Connect the ESP32 to your computer using a USB data cable.

From the repository root:

```bash
cd firmware
pio device list
```

Identify the serial port associated with your ESP32.

Example ports:

- macOS: `/dev/cu.usbmodem3101`
- Windows: `COM5`
- Linux: `/dev/ttyACM0`

Upload the combined keyword spotting and speaker
verification firmware:

```bash
pio run -e kws_embed -t upload
```

If PlatformIO cannot automatically identify the port,
specify it manually:

```bash
pio run -e kws_embed -t upload --upload-port YOUR_PORT
```

### Firmware Environments

| Environment | Description |
|---|---|
| `seeed_xiao_esp32s3` | Raw microphone audio capture |
| `kws_detect` | Keyword spotting only |
| `kws_embed` | Keyword spotting and speaker verification |

The dashboard is designed for the `kws_embed` environment.

Do not leave the PlatformIO serial monitor running while
using the dashboard.

## 4. Backend Setup

Open a new terminal from the repository root.

```bash
cd dashboard/backend
```

### Create a Python Virtual Environment

```bash
python3 -m venv .venv
```

On Windows, use `python` instead of `python3` if necessary.

### Activate the Virtual Environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

### Install Backend Dependencies

All required Python dependencies are listed in
`requirements.txt`. Install them using:

```bash
pip install -r requirements.txt
```

There is no need to install the Python packages individually.

### Start the Backend

```bash
python -m uvicorn main:app --reload --port 8000
```

The backend will be available at:

- Backend API: http://localhost:8000
- API documentation: http://localhost:8000/docs

Keep this terminal running while using the dashboard.

Dependency installation is only required during initial
setup or whenever requirements.txt is updated.

## 5. Frontend Setup

Open a second terminal from the repository root.

```bash
cd dashboard/frontend
npm ci
npm run dev
```

If the lockfile is unavailable, use `npm install` instead
of `npm ci`.

Open the dashboard in your browser:

http://localhost:3000

Keep both the frontend and backend terminals running.

## 6. Connecting the ESP32

1. Open the VoiceGuard dashboard.
2. Navigate to the Overview page.
3. Click Scan to discover available serial ports.
4. Select the ESP32 serial port.
5. Use a baud rate of 115200.
6. Click Connect.
7. Confirm that the device is connected and predictions
   are appearing.

The ESP32 should now stream inference telemetry to
the dashboard.

## 7. Dashboard Pages

### Overview

Provides a summary of the entire system, including:

- Device connection status
- Total keyword predictions
- Accepted and rejected authentication attempts
- Average inference latency
- Keyword confidence history
- System processing pipeline

### Live Monitor

Displays real-time model activity:

- Keyword spotting confidence
- Keyword trigger status
- Speaker similarity score
- Speaker verification decision
- Inference latency
- Authentication history
- Virtual LED visualization

The virtual LED represents reported authentication
activity. It is not an independent measurement of
the physical LED.

### Voice Enrollment

Allows users to register a new voiceprint on the ESP32.

1. Connect the ESP32.
2. Navigate to Voice Enrollment.
3. Click Start Enrollment.
4. Follow the recording instructions.
5. Say "banana bread" when prompted.
6. Complete the five requested recordings.
7. Wait for enrollment confirmation.
8. Return to Live Monitor and test authentication.

The intended firmware behavior is to replace the default
voiceprint with the newly enrolled voiceprint.

Do not overwrite another teammate's voiceprint without
their permission.

Voice enrollment and persistence are still being validated.

### Model Performance

Displays observed model performance statistics:

- Keyword prediction count
- Authentication acceptance rate
- Authentication rejection rate
- Inference latency
- Authentication history

Acceptance rate is not equivalent to model accuracy.
Accuracy requires labeled test samples.

### Hardware Diagnostics

Provides hardware and firmware information when reported
by the device:

- Serial connection information
- Device uptime
- Audio sampling rate
- Model memory usage
- Model information
- Raw serial logs

Some information may only be transmitted during firmware
startup.

### Testing Lab

Provides simulated threshold experiments for exploring
keyword detection and speaker verification behavior.

Threshold changes in the Testing Lab do not automatically
modify the ESP32 firmware.

## 8. Authentication Pipeline

The system uses two stages.

### Stage 1: Keyword Spotting

The DS-CNN model determines whether the spoken phrase
is "banana bread".

This stage is intended to be speaker-independent.

### Stage 2: Speaker Verification

When Stage 1 triggers, the speaker embedding model
generates a 64-dimensional voice embedding.

The embedding is compared against the registered
voiceprint using cosine similarity.

Authentication succeeds when both stages pass.

```text
Microphone Audio
       |
Audio Preprocessing
       |
DS-CNN Keyword Spotting
       |
Correct Phrase?
   |        |
  No       Yes
   |        |
Reject   Speaker Verification
            |
       Authorized Speaker?
          |        |
         No       Yes
          |        |
       Reject    LED ON
```

## 9. Default Voiceprint

The intended default firmware configuration uses
Liam's voiceprint until another user is enrolled.

A previously enrolled voiceprint may persist across
firmware uploads.

Expected behavior before registering a new voiceprint:

| Speaker | Phrase | Expected LED |
|---|---|---|
| Liam | Banana bread | ON |
| Other speaker | Banana bread | OFF |
| Liam | Incorrect phrase | OFF |
| Other speaker | Incorrect phrase | OFF |

These are expected results, not guaranteed measured
performance.

## 10. Firmware Thresholds

The keyword spotting threshold is configured in:

```text
firmware/include/model_data.h
```

Relevant parameters:

- `kTriggerThreshold`
- `kTriggerMinHits`
- `kTriggerWindowSize`

The original keyword detection configuration uses:

- Confidence threshold: 0.78
- Minimum hits: 2
- Window size: 3

Experimental thresholds may differ.

Changing these parameters requires rebuilding and
uploading the firmware.

Dashboard threshold indicators should match the firmware
configuration. Do not assume simulated threshold settings
change the physical device.

## 11. Troubleshooting

### ESP32 Does Not Appear

- Confirm that the USB cable supports data transfer.
- Disconnect and reconnect the ESP32.
- Run `pio device list`.
- Refresh the available ports in the dashboard.

### Serial Port Already in Use

Only one application should access the ESP32 serial
port at a time.

Close any active:

- PlatformIO serial monitors
- Arduino serial monitors
- Python audio capture scripts
- Other dashboard backend instances

On macOS or Linux, check the port using:

```bash
lsof YOUR_PORT
```

### Dashboard Cannot Connect to Backend

Confirm the backend is running at:

http://localhost:8000

Restart the backend if necessary:

```bash
python -m uvicorn main:app --reload --port 8000
```

### No Predictions Appearing

- Confirm that `kws_embed` firmware is uploaded.
- Verify that the correct serial port is selected.
- Verify that the baud rate is 115200.
- Disconnect and reconnect the device.
- Check the Hardware Diagnostics serial logs.

### Keyword Detection Is Inconsistent

Possible causes include:

- Microphone distance
- Background noise
- Audio clipping or low microphone volume
- Keyword detection threshold
- Training dataset limitations
- Embedded preprocessing or inference timing

Avoid lowering the detection threshold permanently
without evaluating false positives.

### Firmware Upload Fails

Disconnect the dashboard before uploading firmware.

If necessary, stop the backend, unplug the ESP32,
reconnect it, and check whether its serial port changed.

### PlatformIO Command Not Found

On macOS, if PlatformIO is installed but unavailable
from the terminal:

```bash
export PATH="$HOME/.platformio/penv/bin:$PATH"
```

Alternatively, use the PlatformIO extension in VS Code.

## 12. Running the Dashboard After Initial Setup

After installing all dependencies, only two terminals
are required for normal dashboard operation.

### Terminal 1 — Backend

```bash
cd dashboard/backend
source .venv/bin/activate
python -m uvicorn main:app --reload --port 8000
```

### Terminal 2 — Frontend

```bash
cd dashboard/frontend
npm run dev
```

Open http://localhost:3000 and connect the ESP32.

Firmware does not need to be uploaded again unless it
has changed or a different firmware environment is
currently installed.

## 13. Technology Stack

### Frontend

- Next.js
- React
- TypeScript
- Tailwind CSS
- Recharts
- Lucide React

### Backend

- Python
- FastAPI
- Uvicorn
- PySerial
- WebSockets

### Embedded System

- Seeed Studio XIAO ESP32-S3 Sense
- PlatformIO
- DS-CNN keyword spotting
- INT8 model inference
- Speaker embedding model
- Cosine similarity verification

## 14. Development Status

- [x] Dashboard frontend
- [x] FastAPI backend
- [x] Serial communication
- [x] Real-time keyword confidence monitoring
- [x] Speaker verification telemetry
- [x] Authentication history
- [x] Hardware diagnostics interface
- [x] Voice enrollment interface
- [ ] End-to-end voice enrollment validation
- [ ] Voiceprint persistence validation
- [ ] Keyword threshold calibration
- [ ] Speaker verification threshold calibration
- [ ] False acceptance and rejection evaluation
- [ ] Physical LED and dashboard synchronization testing

## Course

EECS 635 — Embedded Machine Learning

University of Kansas

Fall 2026
