
import threading
import time
import serial

from collections import deque
from datetime import datetime
from serial.tools import list_ports

from telemetry_parser import parse_telemetry


class SerialManager:

    def __init__(self):

        self.connection = None
        self.running = False
        self.thread = None

        self.port = None
        self.baudrate = 115200
        self.error = None

        self.messages = deque(maxlen=1000)
        self.sequence = 0

        self.lock = threading.RLock()
        self.lifecycle_lock = threading.RLock()

    # --------------------------------------------------
    # List available serial ports
    # --------------------------------------------------

    def available_ports(self):

        ports = []

        for port in list_ports.comports():

            ports.append({
                "port": port.device,
                "description": port.description,
                "manufacturer": port.manufacturer,
            })

        return ports

    # --------------------------------------------------
    # Connect to ESP32
    # --------------------------------------------------

    def connect(self, port, baudrate=115200):

        with self.lifecycle_lock:

            self.disconnect()

            try:

                connection = serial.Serial(
                    port=port,
                    baudrate=baudrate,
                    timeout=0.5,
                    write_timeout=2,
                )

                with self.lock:

                    self.connection = connection
                    self.port = port
                    self.baudrate = baudrate
                    self.error = None

                    self.messages.clear()

                    self.running = True

                    self.thread = threading.Thread(
                        target=self.read_loop,
                        args=(connection,),
                        daemon=True,
                    )

                    self.thread.start()

                print(f"[SERIAL] Connected to {port}")

                return self.status()

            except Exception as error:

                with self.lock:
                    self.error = str(error)
                    self.running = False
                    self.connection = None

                raise

    # --------------------------------------------------
    # Continuously read serial data
    # --------------------------------------------------

    def read_loop(self, connection):

        buffer = bytearray()

        while True:

            with self.lock:
                active = (
                    self.running
                    and self.connection is connection
                )

            if not active:
                break

            try:

                waiting = connection.in_waiting

                chunk = connection.read(
                    waiting if waiting > 0 else 1
                )

                if not chunk:
                    continue

                buffer.extend(chunk)

                # Process complete newline-separated messages
                while b"\n" in buffer:

                    raw_line, remainder = buffer.split(
                        b"\n", 1
                    )

                    buffer = bytearray(remainder)

                    line = raw_line.decode(
                        "utf-8",
                        errors="replace",
                    ).strip()

                    if not line:
                        continue

                    telemetry = parse_telemetry(line)

                    with self.lock:

                        if (
                            not self.running
                            or self.connection is not connection
                        ):
                            return

                        self.sequence += 1

                        message = {
                            "id": self.sequence,
                            "type": "serial_message",
                            "timestamp": (
                                datetime.now().isoformat()
                            ),
                            "message": line,
                            "telemetry": telemetry,
                        }

                        self.messages.append(message)

                    # Avoid flooding terminal with KWS messages
                    if telemetry["type"] != "kws":
                        print(f"[ESP32] {line}")

                # Prevent unbounded buffer growth
                if len(buffer) > 65536:
                    buffer.clear()

            except Exception as error:

                with self.lock:

                    if (
                        self.running
                        and self.connection is connection
                    ):
                        self.error = str(error)
                        self.running = False

                        print(
                            f"[SERIAL ERROR] {error}"
                        )

                break

        print("[SERIAL] Reader stopped")

    # --------------------------------------------------
    # Retrieve stored messages
    # --------------------------------------------------

    def get_messages(self, after=0):

        with self.lock:

            return [
                message
                for message in self.messages
                if message["id"] > after
            ]

    # --------------------------------------------------
    # Send a command to ESP32
    # --------------------------------------------------

    def send_command(self, command):

        allowed_commands = {"M", "R"}

        if command not in allowed_commands:
            raise ValueError(
                f"Unsupported command: {command}"
            )

        with self.lock:

            if not self.running or not self.connection:
                raise RuntimeError(
                    "ESP32 is not connected"
                )

            if not self.connection.is_open:
                raise RuntimeError(
                    "Serial port is closed"
                )

            self.connection.write(
                command.encode("ascii")
            )

        print(f"[COMMAND] Sent {command}")

        return {
            "sent": True,
            "command": command,
        }

    # --------------------------------------------------
    # Disconnect ESP32
    # --------------------------------------------------

    def disconnect(self):

        with self.lifecycle_lock:

            with self.lock:

                self.running = False

                connection = self.connection
                thread = self.thread

                self.connection = None
                self.thread = None
                self.port = None

            if connection:

                try:

                    if connection.is_open:
                        connection.close()

                except Exception as error:

                    print(
                        f"[DISCONNECT ERROR] {error}"
                    )

            if (
                thread
                and thread.is_alive()
                and thread is not threading.current_thread()
            ):
                thread.join(timeout=2)

            print("[SERIAL] Disconnected")

            return self.status()

    # --------------------------------------------------
    # Current connection status
    # --------------------------------------------------

    def status(self):

        with self.lock:

            connected = bool(
                self.running
                and self.connection
                and self.connection.is_open
            )

            return {
                "connected": connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "error": self.error,
            }


serial_manager = SerialManager()
