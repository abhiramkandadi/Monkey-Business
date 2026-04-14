# Kinect Game Project

This repository contains two separate applications that communicate over UDP on localhost:

- `Tracking_Server/`: Python MediaPipe tracking microservice
- `Unity_Game_Client/`: Unity game client that receives tracking data

## Networking Defaults

- Protocol: UDP
- Host: `127.0.0.1`
- Tracking data port: `5052`

## Project Layout

- `Tracking_Server/`
  - `venv/` (local virtual environment, ignored by Git)
  - `requirements.txt`
  - `main_tracker.py`
  - `debug_client.py`
- `Unity_Game_Client/`
  - `Assets/Scripts/UDPReceiver.cs`
  - `Assets/Scenes/`
  - `Assets/Prefabs/`
  - `Packages/`
  - `ProjectSettings/`

## Setup

1. Initialize Git at repo root.
2. Create and activate Python virtual environment in `Tracking_Server/`.
3. Install Python dependencies and lock `requirements.txt`.
4. Open `Unity_Game_Client/` in Unity Hub and let Unity generate runtime folders.

## Notes

Keep `Tracking_Server` and `Unity_Game_Client` independent to simplify development and debugging.
