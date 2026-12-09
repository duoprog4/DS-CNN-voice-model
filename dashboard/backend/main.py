
import asyncio

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)

from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from serial_manager import serial_manager


# ------------------------------------------------------
# Application lifecycle
# ------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("[SERVER] VoiceGuard backend started")

    yield

    serial_manager.disconnect()

    print("[SERVER] VoiceGuard backend stopped")


# ------------------------------------------------------
# FastAPI application
# ------------------------------------------------------

app = FastAPI(
    title="VoiceGuard API",
    description=(
        "Real-time embedded keyword spotting "
        "and speaker verification dashboard"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------
# CORS configuration
# ------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------
# Request models
# ------------------------------------------------------

class ConnectionRequest(BaseModel):

    port: str
    baudrate: int = Field(
        default=115200,
        gt=0,
    )


# ------------------------------------------------------
# General endpoints
# ------------------------------------------------------

@app.get("/")
def root():

    return {
        "name": "VoiceGuard API",
        "version": "2.0.0",
        "status": "running",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "device": serial_manager.status(),
    }


# ------------------------------------------------------
# Available serial ports
# ------------------------------------------------------

@app.get("/api/ports")
def get_ports():

    return {
        "ports": serial_manager.available_ports()
    }


# ------------------------------------------------------
# Device connection status
# ------------------------------------------------------

@app.get("/api/device/status")
def get_device_status():

    return serial_manager.status()


# ------------------------------------------------------
# Connect to ESP32
# ------------------------------------------------------

@app.post("/api/device/connect")
def connect_device(request: ConnectionRequest):

    try:

        return serial_manager.connect(
            port=request.port,
            baudrate=request.baudrate,
        )

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


# ------------------------------------------------------
# Disconnect ESP32
# ------------------------------------------------------

@app.post("/api/device/disconnect")
def disconnect_device():

    return serial_manager.disconnect()


# ------------------------------------------------------
# Retrieve serial messages
# ------------------------------------------------------

@app.get("/api/device/messages")
def get_messages(after: int = 0):

    return {
        "messages": serial_manager.get_messages(after)
    }


# ------------------------------------------------------
# Start live microphone enrollment
# ------------------------------------------------------

@app.post("/api/device/enroll")
def enroll_speaker():

    try:

        return serial_manager.send_command("M")

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


# ------------------------------------------------------
# Reset stored voiceprint
# ------------------------------------------------------

@app.post("/api/device/reset-voiceprint")
def reset_voiceprint():

    try:

        return serial_manager.send_command("R")

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


# ------------------------------------------------------
# Real-time WebSocket telemetry
# ------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):

    await websocket.accept()

    print("[WEBSOCKET] Client connected")

    last_id = 0
    last_status = None

    try:

        while True:

            # Send connection status when it changes
            current_status = serial_manager.status()

            if current_status != last_status:

                await websocket.send_json({
                    "type": "device_status",
                    "data": current_status,
                })

                last_status = current_status

            # Retrieve new serial messages
            messages = serial_manager.get_messages(
                after=last_id
            )

            # Send structured telemetry to frontend
            for message in messages:

                await websocket.send_json(message)

                last_id = message["id"]

            # Poll every 50 milliseconds
            await asyncio.sleep(0.05)

    except WebSocketDisconnect:

        print("[WEBSOCKET] Client disconnected")

    except Exception as error:

        print(f"[WEBSOCKET ERROR] {error}")

    finally:

        try:
            await websocket.close()
        except Exception:
            pass
