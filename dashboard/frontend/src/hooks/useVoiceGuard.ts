
"use client";

import {
  useState,
  useEffect,
  useRef,
  useCallback,
} from "react";

const API_URL = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/ws";

// --------------------------------------------------
// Types
// --------------------------------------------------

export interface SerialPort {
  port: string;
  description: string;
  manufacturer: string | null;
}

export interface DeviceStatus {
  connected: boolean;
  port: string | null;
  baudrate: number;
  error: string | null;
}

export interface KWSPrediction {
  id: number;
  timestamp: string;
  uptime_ms: number;
  probability: number;
  triggered: boolean;
  feature_ms: number;
  inference_ms: number;
}

export interface Verification {
  uptime_ms: number;
  probability: number;
  similarity: number;
  verified: boolean;
  inference_ms: number;
}

export interface AuthenticationEvent {
  id: number;
  timestamp: string;
  probability: number;
  similarity: number;
  accepted: boolean;
  keyword_latency_ms: number | null;
  speaker_latency_ms: number;
  feature_latency_ms: number | null;
  total_latency_ms: number | null;
}

export interface EnrollmentStatus {
  status: string;
  clip: number;
  total_clips: number;
  rms?: number | null;
  inference_ms?: number | null;
  threshold?: number | null;
  message: string;
}

export interface Voiceprint {
  source: string;
  num_clips: number;
  threshold: number;
}

export interface MemoryInfo {
  kws_used_bytes: number;
  kws_total_bytes: number;
  embedder_used_bytes: number;
  embedder_total_bytes: number;
}

export interface ModelInfo {
  kws?: string;
  embedder?: string;
  sha?: string;
}

export interface SerialLog {
  id: number;
  timestamp: string;
  message: string;
  type: string;
}

// --------------------------------------------------
// Initial state
// --------------------------------------------------

const INITIAL_DEVICE: DeviceStatus = {
  connected: false,
  port: null,
  baudrate: 115200,
  error: null,
};

const INITIAL_ENROLLMENT: EnrollmentStatus = {
  status: "idle",
  clip: 0,
  total_clips: 5,
  message: "Ready to enroll",
};

// --------------------------------------------------
// API helper
// --------------------------------------------------

async function apiRequest(
  path: string,
  method = "GET",
  body?: object
) {
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers: {
      "Content-Type": "application/json",
    },
    ...(body ? { body: JSON.stringify(body) } : {}),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(
      data.detail || "Request failed"
    );
  }

  return data;
}

// --------------------------------------------------
// Main hook
// --------------------------------------------------

export function useVoiceGuard() {
  const [serverConnected, setServerConnected] =
    useState(false);

  const [device, setDevice] =
    useState<DeviceStatus>(INITIAL_DEVICE);

  const [ports, setPorts] =
    useState<SerialPort[]>([]);

  const [predictions, setPredictions] =
    useState<KWSPrediction[]>([]);

  const [latestKWS, setLatestKWS] =
    useState<KWSPrediction | null>(null);

  const [latestVerification, setLatestVerification] =
    useState<Verification | null>(null);

  const [history, setHistory] =
    useState<AuthenticationEvent[]>([]);

  const [enrollment, setEnrollment] =
    useState<EnrollmentStatus>(INITIAL_ENROLLMENT);

  const [voiceprint, setVoiceprint] =
    useState<Voiceprint | null>(null);

  const [memory, setMemory] =
    useState<MemoryInfo | null>(null);

  const [models, setModels] =
    useState<ModelInfo>({});

  const [logs, setLogs] =
    useState<SerialLog[]>([]);

  const [ledOn, setLedOn] = useState(false);

  const [deviceReady, setDeviceReady] =
    useState(false);

  const [busy, setBusy] = useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const [predictionCount, setPredictionCount] =
    useState(0);

  const socketRef = useRef<WebSocket | null>(null);

  const reconnectRef =
    useRef<ReturnType<typeof setTimeout> | null>(
      null
    );

  const ledTimerRef =
    useRef<ReturnType<typeof setTimeout> | null>(
      null
    );

  const latestKWSRef =
    useRef<KWSPrediction | null>(null);

  const triggeredKWSRef =
    useRef<KWSPrediction | null>(null);

  const lastMessageIdRef = useRef(0);

  // --------------------------------------------------
  // LED visualization
  // --------------------------------------------------

  const pulseLED = useCallback(
    (duration = 300) => {
      if (ledTimerRef.current) {
        clearTimeout(ledTimerRef.current);
      }

      setLedOn(true);

      ledTimerRef.current = setTimeout(() => {
        setLedOn(false);
      }, duration);
    },
    []
  );

  // --------------------------------------------------
  // Reset live measurements
  // --------------------------------------------------

  const resetMeasurements = useCallback(() => {
    setPredictions([]);
    setLatestKWS(null);
    setLatestVerification(null);
    setPredictionCount(0);
    setDeviceReady(false);
    setLedOn(false);

    latestKWSRef.current = null;
    triggeredKWSRef.current = null;

    if (ledTimerRef.current) {
      clearTimeout(ledTimerRef.current);
    }
  }, []);

  // --------------------------------------------------
  // WebSocket connection
  // --------------------------------------------------

  useEffect(() => {
    let active = true;

    function connectWebSocket() {
      if (!active) return;

      const socket = new WebSocket(WS_URL);

      socketRef.current = socket;

      // Backend replays buffered messages on reconnect.
      // Reset measurements to avoid duplicate graphs.
      lastMessageIdRef.current = 0;
      resetMeasurements();
      setHistory([]);
      setLogs([]);

      socket.onopen = () => {
        if (!active) return;

        setServerConnected(true);
        setError(null);
      };

      socket.onmessage = (event) => {
        if (!active) return;

        try {
          const message = JSON.parse(event.data);

          // ------------------------------------------
          // Device status
          // ------------------------------------------

          if (message.type === "device_status") {
            setDevice(message.data);

            if (!message.data.connected) {
              resetMeasurements();
            }

            return;
          }

          if (
            message.type !== "serial_message" ||
            !message.telemetry
          ) {
            return;
          }

          if (
            message.id <= lastMessageIdRef.current
          ) {
            return;
          }

          lastMessageIdRef.current = message.id;

          const telemetry = message.telemetry;

          // ------------------------------------------
          // Serial logs
          // ------------------------------------------

          setLogs((previous) =>
            [
              ...previous,
              {
                id: message.id,
                timestamp: message.timestamp,
                message: message.message,
                type: telemetry.type,
              },
            ].slice(-200)
          );

          // ------------------------------------------
          // Stage 1: Keyword spotting
          // ------------------------------------------

          if (telemetry.type === "kws") {
            const prediction: KWSPrediction = {
              id: message.id,
              timestamp: message.timestamp,
              uptime_ms: telemetry.uptime_ms,
              probability: telemetry.probability,
              triggered: telemetry.triggered,
              feature_ms: telemetry.feature_ms,
              inference_ms: telemetry.inference_ms,
            };

            latestKWSRef.current = prediction;

            if (prediction.triggered) {
              triggeredKWSRef.current = prediction;
            }

            setLatestKWS(prediction);
            setDeviceReady(true);

            setPredictionCount(
              (previous) => previous + 1
            );

            setPredictions((previous) =>
              [...previous, prediction].slice(-150)
            );
          }

          // ------------------------------------------
          // Stage 2: Speaker verification
          // ------------------------------------------

          else if (
            telemetry.type === "verification"
          ) {
            const verification: Verification = {
              uptime_ms: telemetry.uptime_ms,
              probability: telemetry.probability,
              similarity: telemetry.similarity,
              verified: telemetry.verified,
              inference_ms: telemetry.inference_ms,
            };

            setLatestVerification(verification);

            const kws = triggeredKWSRef.current;

            const totalLatency = kws
              ? kws.feature_ms +
                kws.inference_ms +
                verification.inference_ms
              : null;

            const authentication: AuthenticationEvent =
              {
                id: message.id,
                timestamp: message.timestamp,
                probability: verification.probability,
                similarity: verification.similarity,
                accepted: verification.verified,
                keyword_latency_ms:
                  kws?.inference_ms ?? null,
                speaker_latency_ms:
                  verification.inference_ms,
                feature_latency_ms:
                  kws?.feature_ms ?? null,
                total_latency_ms: totalLatency,
              };

            setHistory((previous) =>
              [authentication, ...previous].slice(
                0,
                500
              )
            );

            triggeredKWSRef.current = null;
          }

          // ------------------------------------------
          // Authentication and LED
          // ------------------------------------------

          else if (
            telemetry.type === "authentication"
          ) {
            const age =
              Date.now() -
              new Date(message.timestamp).getTime();

            // Avoid replaying old LED pulses.
            if (
              telemetry.accepted &&
              age >= 0 &&
              age < telemetry.led_pulse_ms
            ) {
              pulseLED(
                telemetry.led_pulse_ms - age
              );
            }
          }

          // ------------------------------------------
          // Enrollment
          // ------------------------------------------

          else if (
            telemetry.type === "enrollment"
          ) {
            setEnrollment((previous) => ({
              ...previous,
              ...telemetry,
              clip:
                telemetry.status === "started"
                  ? 0
                  : telemetry.status === "completed"
                  ? telemetry.total_clips ?? 5
                  : telemetry.clip ?? previous.clip,
            }));

            if (
              telemetry.status === "completed"
            ) {
              setVoiceprint((previous) => ({
                source: "NVS",
                num_clips:
                  telemetry.total_clips ?? 5,
                threshold:
                  telemetry.threshold ??
                  previous?.threshold ??
                  0.65,
              }));
            }

            if (
              telemetry.status ===
              "completed_ram_only"
            ) {
              setVoiceprint(null);
            }
          }

          // ------------------------------------------
          // Voiceprint
          // ------------------------------------------

          else if (
            telemetry.type === "voiceprint"
          ) {
            setVoiceprint({
              source: telemetry.source,
              num_clips: telemetry.num_clips,
              threshold: telemetry.threshold,
            });
          }

          // ------------------------------------------
          // Memory information
          // ------------------------------------------

          else if (telemetry.type === "memory") {
            setMemory({
              kws_used_bytes:
                telemetry.kws_used_bytes,
              kws_total_bytes:
                telemetry.kws_total_bytes,
              embedder_used_bytes:
                telemetry.embedder_used_bytes,
              embedder_total_bytes:
                telemetry.embedder_total_bytes,
            });
          }

          // ------------------------------------------
          // Model information
          // ------------------------------------------

          else if (
            telemetry.type === "model_info"
          ) {
            setModels((previous) => ({
              ...previous,
              [telemetry.model]: telemetry.version,
              ...(telemetry.sha
                ? { sha: telemetry.sha }
                : {}),
            }));
          }

          // ------------------------------------------
          // Device ready
          // ------------------------------------------

          else if (
            telemetry.type === "device_ready"
          ) {
            setDeviceReady(true);
          }
        } catch (err) {
          console.error(
            "Telemetry processing error:",
            err
          );
        }
      };

      socket.onerror = () => {
        if (!active) return;

        setServerConnected(false);
        setError("Unable to reach backend");
      };

      socket.onclose = () => {
        if (!active) return;

        setServerConnected(false);
        setDevice(INITIAL_DEVICE);
        resetMeasurements();

        reconnectRef.current = setTimeout(
          connectWebSocket,
          2000
        );
      };
    }

    connectWebSocket();

    return () => {
      active = false;

      if (reconnectRef.current) {
        clearTimeout(reconnectRef.current);
      }

      if (ledTimerRef.current) {
        clearTimeout(ledTimerRef.current);
      }

      socketRef.current?.close();
    };
  }, [pulseLED, resetMeasurements]);

  // --------------------------------------------------
  // Scan serial ports
  // --------------------------------------------------

  const refreshPorts = useCallback(async () => {
    try {
      const data = await apiRequest("/api/ports");

      setPorts(data.ports);

      return data.ports as SerialPort[];
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to scan ports"
      );

      return [];
    }
  }, []);

  useEffect(() => {
    if (serverConnected) {
      refreshPorts();
    }
  }, [serverConnected, refreshPorts]);

  // --------------------------------------------------
  // Connect device
  // --------------------------------------------------

  const connectDevice = useCallback(
    async (port: string) => {
      setBusy(true);
      setError(null);

      try {
        resetMeasurements();

        setVoiceprint(null);
        setMemory(null);
        setModels({});

        const status = await apiRequest(
          "/api/device/connect",
          "POST",
          {
            port,
            baudrate: 115200,
          }
        );

        setDevice(status);

        return true;
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Connection failed"
        );

        return false;
      } finally {
        setBusy(false);
      }
    },
    [resetMeasurements]
  );

  // --------------------------------------------------
  // Disconnect device
  // --------------------------------------------------

  const disconnectDevice = useCallback(
    async () => {
      setBusy(true);

      try {
        const status = await apiRequest(
          "/api/device/disconnect",
          "POST"
        );

        setDevice(status);
        resetMeasurements();

        return true;
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Disconnect failed"
        );

        return false;
      } finally {
        setBusy(false);
      }
    },
    [resetMeasurements]
  );

  // --------------------------------------------------
  // Start owner enrollment
  // --------------------------------------------------

  const startEnrollment = useCallback(
    async () => {
      setError(null);

      setEnrollment({
        status: "starting",
        clip: 0,
        total_clips: 5,
        message: "Waiting for ESP32...",
      });

      try {
        await apiRequest(
          "/api/device/enroll",
          "POST"
        );

        return true;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Enrollment failed";

        setError(message);

        setEnrollment({
          status: "error",
          clip: 0,
          total_clips: 5,
          message,
        });

        return false;
      }
    },
    []
  );

  // --------------------------------------------------
  // Reset owner voiceprint
  // --------------------------------------------------

  const resetVoiceprint = useCallback(
    async () => {
      try {
        await apiRequest(
          "/api/device/reset-voiceprint",
          "POST"
        );

        // Wait for firmware confirmation before
        // claiming the stored voiceprint was reset.
        setVoiceprint(null);

        setEnrollment({
          ...INITIAL_ENROLLMENT,
          message: "Reset command sent",
        });

        return true;
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Reset failed"
        );

        return false;
      }
    },
    []
  );

  // --------------------------------------------------
  // Derived metrics
  // --------------------------------------------------

  const acceptedCount = history.filter(
    (event) => event.accepted
  ).length;

  const rejectedCount = history.filter(
    (event) => !event.accepted
  ).length;

  const averageKWSLatency =
    predictions.length > 0
      ? predictions.reduce(
          (sum, item) =>
            sum + item.inference_ms,
          0
        ) / predictions.length
      : null;

  const averageFeatureLatency =
    predictions.length > 0
      ? predictions.reduce(
          (sum, item) =>
            sum + item.feature_ms,
          0
        ) / predictions.length
      : null;

  const averageSpeakerLatency =
    history.length > 0
      ? history.reduce(
          (sum, item) =>
            sum + item.speaker_latency_ms,
          0
        ) / history.length
      : null;

  const predictionFrequency =
    predictions.length > 1
      ? (() => {
          const duration =
            predictions[
              predictions.length - 1
            ].uptime_ms -
            predictions[0].uptime_ms;

          return duration > 0
            ? ((predictions.length - 1) *
                1000) /
                duration
            : null;
        })()
      : null;

  // --------------------------------------------------
  // Clear authentication history
  // --------------------------------------------------

  const clearHistory = useCallback(() => {
    setHistory([]);
  }, []);

  // --------------------------------------------------
  // Export authentication history
  // --------------------------------------------------

  const exportHistory = useCallback(() => {
    const headers = [
      "Timestamp",
      "Keyword Probability",
      "Speaker Similarity",
      "Accepted",
      "Feature Latency (ms)",
      "KWS Latency (ms)",
      "Speaker Latency (ms)",
      "Total Compute Latency (ms)",
    ];

    const rows = history.map((event) => [
      event.timestamp,
      event.probability,
      event.similarity,
      event.accepted,
      event.feature_latency_ms ?? "",
      event.keyword_latency_ms ?? "",
      event.speaker_latency_ms,
      event.total_latency_ms ?? "",
    ]);

    const csv = [
      headers.join(","),
      ...rows.map((row) => row.join(",")),
    ].join("\n");

    const blob = new Blob([csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "voiceguard-authentication.csv";

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
  }, [history]);

  // --------------------------------------------------
  // Public hook interface
  // --------------------------------------------------

  return {
    serverConnected,
    device,
    ports,
    deviceReady,
    busy,
    error,

    predictions,
    latestKWS,
    latestVerification,
    predictionCount,

    history,
    acceptedCount,
    rejectedCount,

    enrollment,
    voiceprint,

    memory,
    models,
    logs,

    ledOn,

    averageKWSLatency,
    averageFeatureLatency,
    averageSpeakerLatency,
    predictionFrequency,

    refreshPorts,
    connectDevice,
    disconnectDevice,

    startEnrollment,
    resetVoiceprint,

    clearHistory,
    exportHistory,
  };
}
