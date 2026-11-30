# StreamSwitch - Edge AI Ad Detector & TV Input Switch
A real-time, multimodal ad-detection and HDMI-CEC TV input-switching system running on a Raspberry Pi 5. It monitors a streaming device's HDMI feed using a neural network that combines MobileNetV3Small (for video) & YAMNet (for audio), and automatically switches a TV between the streaming device output and the Raspberry Pi's display output during commercials.  Additional services supporting **StreamSwitch** are **KronosCast** background services for secure device provisioning, remote management, and custom media playback.

---

## Architecture & Signal Flow

![System Architecture Diagram](docs/architecture.jpg)

1. **Streaming Device:** The streaming device (e.g., Amazon Fire TV Stick 4K) outputs combined audio and video (`Content + Ads`) via a single HDMI connection into an HDCP-compliant **1x2 HDMI Splitter**.
2. **Dual-Path Splitting:**
   * **Output A (Capture Path):** Routes a mirrored HDMI signal into a **USB 3.0 HDMI Capture Card** connected directly to a USB port on the **Raspberry Pi 5**.
   * **Output B (Direct Viewing Path):** Routes the unaltered HDMI signal directly into **HDMI Input 1** on the TV.
3. **Multimodal Edge AI Inference:**
   * **Visual Pipeline:** `OpenCV` extracts frames for visual feature extraction.
   * **Audio Pipeline:** `PyAudio` captures live audio segments for acoustic feature extraction.
   * **Ad Detection:** Fused audio-visual features are evaluated locally in real-time on the Raspberry Pi 5 to detect commercial breaks with zero cloud inference cost.
4. **Automated HDMI-CEC Switching & Custom Playback:**
   * **During Ads:** The **Decision & CEC Command Service** sends an HDMI-CEC command over the Pi's microHDMI connection to switch the TV to **HDMI Input 2**, while the **MPV Service** renders custom videos or the RPi desktop/dashboard on screen.
   * **When Content Resumes:** The TV switches back to **HDMI Input 1** to resume normal viewing.

---

## KronosCast Device Management Services

Raspberry Pi 5 runs a suite of **KronosCast** background services to handle onboarding, private mesh networking, remote control, and ad-break media rendering:

* **BLE Service (Provisioning & Onboarding):** Handles initial Bluetooth Low Energy discovery and provisioning so the edge device can come online, receive credentials, and join the private network for management via the companion mobile app.
* **MQTT Service (Remote Control & Telemetry):** Maintains a persistent messaging channel for receiving remote control commands from the user/server and publishing real-time device health, status, and inference telemetry.
* **MPV Service (Custom Ad-Break Playback):** Drives local hardware-accelerated video playback (`mpv`) over the Raspberry Pi's microHDMI output (`HDMI Input 2`), rendering custom videos, playlists, or dashboards whenever an ad break is detected.
* **Geolocation Service (Location Reporting):** Periodically collects and transmits the device's geolocation data back to the management server securely over the private network.

---

## Hardware & Core Components

| Component / Module | Role |
| :--- | :--- |
| **Raspberry Pi 5** | Edge compute host running real-time A/V capture, AI inference, HDMI-CEC control, and KronosCast services. |
| **1x2 HDMI Splitter (HDCP Compliant)** | Duplicates the streaming stick's HDMI output to feed both the TV (`HDMI 1`) and the USB Capture Card simultaneously. |
| **USB Capture Card** | Ingests the mirrored HDMI audio/video signal into the Raspberry Pi 5 over USB 3.0. |
| **OpenCV & PyAudio** | Captures and preprocesses synchronized video frames and audio buffers for local inference. |
| **Decision & CEC Command Service** | Triggers TV input switching (`HDMI 1` $\leftrightarrow$ `HDMI 2`) via the HDMI-CEC controller upon ad state changes. |
| **YubiKey (`FIDO/PKCS#11`)** | Provides hardware-backed cryptographic identity and security for device authentication. |

---

## Quick Start

### 1. Hardware Wiring
1. Connect the **Streaming Device** (e.g., Fire TV Stick 4K) to the **Input** port of the **1x2 HDMI Splitter**.
2. Connect **Splitter Output A** to the **USB Capture Card**, then plug the capture card into a **USB 3.0 port** on the Raspberry Pi 5.
3. Connect **Splitter Output B** to **HDMI Input 1** on the TV.
4. Connect the Raspberry Pi 5's **microHDMI output** to **HDMI Input 2** on the TV.
5. Enable **HDMI-CEC** in your TV's system settings.

### 2. Provisioning & Runtime
1. Power on the Raspberry Pi 5. **KronosCast BLE Service** will advertise the device for initial onboarding via the mobile app so it can join your private network.
2. Once connected, the **MQTT** and **Geolocation** services automatically register telemetry and location updates with the server.
3. StreamSwitch service will automatically start and can be stopped/restarted by the user via mobile app MQTT commands after registering the device over BLE.
4. MPV service starts automatically on boot and provides real-time MQTT telemetry of current custom video to be displayed and whether it's paused/playing.