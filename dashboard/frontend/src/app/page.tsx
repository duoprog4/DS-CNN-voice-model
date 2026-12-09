
"use client";

import { useEffect, useState } from "react";

import {
  Activity,
  AudioLines,
  LayoutDashboard,
  Mic,
  Cpu,
  FlaskConical,
  ShieldCheck,
  ShieldX,
  Radio,
  RefreshCw,
  Download,
  Trash2,
  Plug,
  Unplug,
  CheckCircle2,
  Clock,
  Terminal,
  Zap,
  Menu,
} from "lucide-react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  BarChart,
  Bar,
} from "recharts";

import { useVoiceGuard } from "../hooks/useVoiceGuard";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Live Monitor", icon: Activity },
  { name: "Voice Enrollment", icon: Mic },
  { name: "Model Performance", icon: AudioLines },
  { name: "Hardware Diagnostics", icon: Cpu },
  { name: "Testing Lab", icon: FlaskConical },
];

const scenarios = [
  {
    name: "Owner · Correct phrase",
    predictions: [0.42, 0.91, 0.96],
    similarity: 0.87,
    expected: true,
  },
  {
    name: "Impostor · Correct phrase",
    predictions: [0.35, 0.88, 0.93],
    similarity: 0.32,
    expected: false,
  },
  {
    name: "Owner · Incorrect phrase",
    predictions: [0.12, 0.21, 0.16],
    similarity: 0.89,
    expected: false,
  },
  {
    name: "Background noise",
    predictions: [0.01, 0.03, 0.02],
    similarity: 0.1,
    expected: false,
  },
  {
    name: "Borderline speaker",
    predictions: [0.42, 0.76, 0.83],
    similarity: 0.64,
    expected: false,
  },
];

const chartTooltip = {
  backgroundColor: "#111c2c",
  border: "1px solid #263448",
  borderRadius: "10px",
  color: "#e2e8f0",
};

function formatNumber(
  value: number | null | undefined,
  decimals = 2
) {
  return value == null
    ? "—"
    : value.toFixed(decimals);
}

function Metric({
  label,
  value,
  detail,
  color = "",
}: {
  label: string;
  value: string | number;
  detail?: string;
  color?: string;
}) {
  return (
    <div className="panel metric">
      <span className="muted">{label}</span>
      <strong className={`metric-value ${color}`}>
        {value}
      </strong>
      {detail && (
        <span className="small muted">{detail}</span>
      )}
    </div>
  );
}

function Panel({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h3>{title}</h3>
        {subtitle && (
          <p className="muted small">{subtitle}</p>
        )}
      </div>
      {children}
    </section>
  );
}

function ProgressBar({
  value,
  color = "#60a5fa",
}: {
  value: number;
  color?: string;
}) {
  return (
    <div className="progress-track">
      <div
        className="progress-fill"
        style={{
          width: `${Math.max(
            0,
            Math.min(100, value * 100)
          )}%`,
          backgroundColor: color,
        }}
      />
    </div>
  );
}

function Board({
  ledOn,
}: {
  ledOn: boolean;
}) {
  return (
    <div className="board-container">
      <svg viewBox="0 0 200 250" className="board">
        <rect
          x="35"
          y="10"
          width="130"
          height="220"
          rx="12"
          fill="#174c3a"
          stroke="#397a60"
          strokeWidth="2"
        />

        {Array.from({ length: 7 }).map((_, i) => (
          <g key={i}>
            <rect
              x="40"
              y={25 + i * 28}
              width="15"
              height="12"
              rx="2"
              fill="#d2b575"
            />
            <rect
              x="145"
              y={25 + i * 28}
              width="15"
              height="12"
              rx="2"
              fill="#d2b575"
            />
          </g>
        ))}

        <rect
          x="65"
          y="30"
          width="70"
          height="80"
          rx="5"
          fill="#a4adb7"
        />

        <text
          x="100"
          y="58"
          textAnchor="middle"
          fill="#263448"
          fontSize="12"
          fontWeight="bold"
        >
          ESP32-S3
        </text>

        <text
          x="100"
          y="75"
          textAnchor="middle"
          fill="#475569"
          fontSize="9"
        >
          XIAO SENSE
        </text>

        <rect
          x="78"
          y="128"
          width="44"
          height="32"
          rx="4"
          fill="#0d211b"
        />

        <circle
          cx="100"
          cy="144"
          r="7"
          fill="#64748b"
        />

        <text
          x="100"
          y="174"
          textAnchor="middle"
          fill="#b7d4c6"
          fontSize="9"
        >
          PDM MIC
        </text>

        {ledOn && (
          <circle
            cx="132"
            cy="190"
            r="24"
            fill="#4ade80"
            opacity=".15"
          />
        )}

        <circle
          cx="132"
          cy="190"
          r="8"
          fill={ledOn ? "#4ade80" : "#344b42"}
          className={ledOn ? "led-glow" : ""}
        />

        <rect
          x="72"
          y="205"
          width="56"
          height="36"
          rx="4"
          fill="#a4adb7"
        />

        <rect
          x="80"
          y="214"
          width="40"
          height="18"
          rx="3"
          fill="#334155"
        />
      </svg>

      <div className={`led-label ${ledOn ? "green" : ""}`}>
        <span className={`status-dot ${ledOn ? "on" : ""}`} />
        LED indicator {ledOn ? "ON" : "OFF"}
      </div>
    </div>
  );
}

export default function Home() {
  const vg = useVoiceGuard();

  const [page, setPage] = useState("Overview");
  const [selectedPort, setSelectedPort] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [scenarioIndex, setScenarioIndex] = useState(0);
  const [keywordThreshold, setKeywordThreshold] = useState(0.6);
  const [speakerThreshold, setSpeakerThreshold] = useState(0.65);

  const [simRunning, setSimRunning] = useState(false);
  const [simStage, setSimStage] = useState("Ready");
  const [simResult, setSimResult] = useState<{
    triggered: boolean;
    accepted: boolean;
    similarity: number | null;
    probability: number;
    correct: boolean;
  } | null>(null);

  useEffect(() => {
    if (vg.ports.length && !selectedPort) {
      const usbPort = vg.ports.find(
        (port) =>
          port.port.includes("usbmodem") ||
          port.port.includes("usbserial")
      );

      setSelectedPort(
        usbPort?.port ?? vg.ports[0].port
      );
    }
  }, [vg.ports, selectedPort]);

  const connected =
    vg.serverConnected && vg.device.connected;

  const ready = connected && vg.deviceReady;

  const probability = vg.latestKWS?.probability ?? 0;
  const verification = vg.latestVerification;

  const enrollmentActive = [
    "starting",
    "started",
    "preparing",
    "recording",
    "captured",
    "retry",
    "waiting",
  ].includes(vg.enrollment.status);

  const chartData = vg.predictions.map((item) => ({
    time: Number((item.uptime_ms / 1000).toFixed(2)),
    confidence: item.probability * 100,
    inference: item.inference_ms,
    feature: item.feature_ms,
    triggered: item.triggered,
  }));

  const acceptedRate = vg.history.length
    ? (vg.acceptedCount / vg.history.length) * 100
    : null;

  const scenario = scenarios[scenarioIndex];

  const capturedClips =
    vg.enrollment.status === "completed" ||
    vg.enrollment.status === "completed_ram_only"
      ? vg.enrollment.total_clips
      : vg.enrollment.status === "captured"
      ? vg.enrollment.clip
      : Math.max(0, vg.enrollment.clip - 1);

  async function runSimulation() {
    setSimRunning(true);
    setSimResult(null);

    const wait = (ms: number) =>
      new Promise((resolve) => setTimeout(resolve, ms));

    try {
      setSimStage("Capturing audio...");
      await wait(500);

      setSimStage("Extracting Log-Mel features...");
      await wait(400);

      setSimStage("Running keyword spotting...");
      await wait(500);

      const triggered =
        scenario.predictions.filter(
          (p) => p >= keywordThreshold
        ).length >= 2;

      let accepted = false;

      if (triggered) {
        setSimStage("Running speaker verification...");
        await wait(600);

        accepted =
          scenario.similarity >= speakerThreshold;
      }

      setSimResult({
        triggered,
        accepted,
        similarity: triggered
          ? scenario.similarity
          : null,
        probability: Math.max(...scenario.predictions),
        correct: accepted === scenario.expected,
      });

      setSimStage(
        accepted
          ? "Access granted"
          : triggered
          ? "Speaker rejected"
          : "Keyword not detected"
      );
    } finally {
      setSimRunning(false);
    }
  }

  function ConnectionPanel() {
    return (
      <Panel
        title="Device connection"
        subtitle="USB serial communication with the ESP32"
      >
        <div className="connection-controls">
          <select
            value={selectedPort}
            onChange={(e) => setSelectedPort(e.target.value)}
            disabled={connected || vg.busy}
          >
            <option value="">Select serial port</option>

            {vg.ports.map((port) => (
              <option key={port.port} value={port.port}>
                {port.port}
              </option>
            ))}
          </select>

          <button
            className="secondary-button"
            onClick={vg.refreshPorts}
            disabled={!vg.serverConnected}
          >
            <RefreshCw size={16} />
            Scan
          </button>

          {connected ? (
            <button
              className="secondary-button"
              disabled={vg.busy}
              onClick={vg.disconnectDevice}
            >
              <Unplug size={16} />
              Disconnect
            </button>
          ) : (
            <button
              className="primary-button"
              disabled={
                !selectedPort ||
                !vg.serverConnected ||
                vg.busy
              }
              onClick={() => vg.connectDevice(selectedPort)}
            >
              <Plug size={16} />
              Connect
            </button>
          )}
        </div>

        <div className="connection-details">
          <span>
            Backend:{" "}
            <b className={vg.serverConnected ? "green" : "red"}>
              {vg.serverConnected ? "Online" : "Offline"}
            </b>
          </span>

          <span>
            Device:{" "}
            <b className={connected ? "green" : "muted"}>
              {connected ? "Connected" : "Disconnected"}
            </b>
          </span>

          <span>Baud rate: 115200</span>
        </div>

        {(vg.error || vg.device.error) && (
          <div className="error-message">
            {vg.error || vg.device.error}
          </div>
        )}
      </Panel>
    );
  }

  function ConfidenceChart() {
    return (
      <Panel
        title="Keyword confidence"
        subtitle="Latest 150 on-device predictions"
      >
        <div className="chart-container">
          {chartData.length ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient
                    id="confidenceFill"
                    x1="0"
                    y1="0"
                    x2="0"
                    y2="1"
                  >
                    <stop
                      offset="0%"
                      stopColor="#60a5fa"
                      stopOpacity={0.35}
                    />
                    <stop
                      offset="100%"
                      stopColor="#60a5fa"
                      stopOpacity={0}
                    />
                  </linearGradient>
                </defs>

                <CartesianGrid
                  stroke="#263448"
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="time"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v) => `${v}s`}
                  minTickGap={35}
                />

                <YAxis
                  domain={[0, 100]}
                  stroke="#64748b"
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11 }}
                  width={45}
                />

                <Tooltip
                  contentStyle={chartTooltip}
                  formatter={(v) => [
                    `${Number(v).toFixed(2)}%`,
                    "Confidence",
                  ]}
                />

                <ReferenceLine
                  y={60}
                  stroke="#fbbf24"
                  strokeDasharray="5 5"
                  label={{
                    value: "Reference: 20%",
                    fill: "#fbbf24",
                    fontSize: 11,
                    position: "insideTopRight",
                  }}
                />

                <Area
                  type="linear"
                  dataKey="confidence"
                  stroke="#60a5fa"
                  strokeWidth={2}
                  fill="url(#confidenceFill)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">
              <Activity size={30} />
              Waiting for device telemetry
            </div>
          )}
        </div>
      </Panel>
    );
  }

  function LatencyChart() {
    return (
      <Panel
        title="Inference latency"
        subtitle="Measured processing time on the ESP32"
      >
        <div className="chart-container">
          {chartData.length ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid
                  stroke="#263448"
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="time"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  minTickGap={35}
                />

                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v) => `${v}ms`}
                  width={55}
                />

                <Tooltip contentStyle={chartTooltip} />

                <Line
                  dataKey="inference"
                  name="KWS inference (ms)"
                  stroke="#60a5fa"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />

                <Line
                  dataKey="feature"
                  name="Feature extraction (ms)"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">
              Waiting for latency measurements
            </div>
          )}
        </div>

        <div className="chart-legend">
          <span className="blue">● KWS inference</span>
          <span className="green">● Feature extraction</span>
        </div>
      </Panel>
    );
  }

  function AuthenticationHistory() {
    return (
      <section className="panel">
        <div className="section-toolbar">
          <div>
            <h3>Authentication history</h3>
            <p className="muted small">
              Actual speaker verification events
            </p>
          </div>

          <div className="button-group">
            <button
              className="secondary-button"
              onClick={vg.exportHistory}
              disabled={!vg.history.length}
            >
              <Download size={15} />
              CSV
            </button>

            <button
              className="secondary-button"
              onClick={vg.clearHistory}
              disabled={!vg.history.length}
            >
              <Trash2 size={15} />
              Clear
            </button>
          </div>
        </div>

        {vg.history.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Keyword</th>
                  <th>Similarity</th>
                  <th>Result</th>
                  <th>Compute time</th>
                </tr>
              </thead>

              <tbody>
                {vg.history.slice(0, 50).map((event) => (
                  <tr key={event.id}>
                    <td>
                      {new Date(
                        event.timestamp
                      ).toLocaleTimeString()}
                    </td>
                    <td>
                      {(event.probability * 100).toFixed(1)}%
                    </td>
                    <td>{event.similarity.toFixed(4)}</td>
                    <td>
                      <span
                        className={`status-pill ${
                          event.accepted
                            ? "success-pill"
                            : "danger-pill"
                        }`}
                      >
                        {event.accepted
                          ? "Accepted"
                          : "Rejected"}
                      </span>
                    </td>
                    <td>
                      {formatNumber(event.total_latency_ms)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">
            <ShieldCheck size={32} />
            <strong>No authentication attempts yet</strong>
            <span>Say “banana bread” to trigger verification.</span>
          </div>
        )}
      </section>
    );
  }

  function Overview() {
    return (
      <>
        <div className="hero-panel">
          <div>
            <div className="eyebrow">EMBEDDED MACHINE LEARNING</div>
            <h2>Voice Authentication System</h2>
            <p>
              Two-stage keyword spotting and speaker
              verification running entirely on the ESP32.
            </p>

            <div className="hero-status">
              <span className={`status-dot ${ready ? "on" : ""}`} />
              {ready
                ? "System operational"
                : connected
                ? "Waiting for inference"
                : "Device disconnected"}
            </div>
          </div>

          <AudioLines size={88} className="hero-icon" />
        </div>

        <div className="metrics-grid">
          <Metric
            label="Predictions received"
            value={vg.predictionCount.toLocaleString()}
            detail="Current telemetry session"
          />

          <Metric
            label="Accepted"
            value={vg.acceptedCount}
            detail="Verified speaker"
            color="green"
          />

          <Metric
            label="Rejected"
            value={vg.rejectedCount}
            detail="Speaker verification failed"
            color="red"
          />

          <Metric
            label="Average KWS latency"
            value={
              vg.averageKWSLatency == null
                ? "—"
                : `${vg.averageKWSLatency.toFixed(1)} ms`
            }
            detail="On-device inference"
            color="blue"
          />
        </div>

        <ConnectionPanel />

        <Panel
          title="Authentication pipeline"
          subtitle="All ML inference executes on the embedded device"
        >
          <div className="pipeline">
            {[
              ["01", "Audio capture", "16 kHz microphone"],
              ["02", "Feature extraction", "Log-Mel features"],
              ["03", "Keyword spotting", "DS-CNN"],
              ["04", "Speaker verification", "Voice embedding"],
              ["05", "Authentication", "LED output"],
            ].map(([number, title, detail]) => (
              <div className="pipeline-step" key={number}>
                <span className="step-number">{number}</span>
                <strong>{title}</strong>
                <span className="small muted">{detail}</span>
              </div>
            ))}
          </div>
        </Panel>

        <ConfidenceChart />
        <AuthenticationHistory />
      </>
    );
  }

  function LiveMonitor() {
    return (
      <>
        <div className="metrics-grid">
          <Metric
            label="Keyword confidence"
            value={
              vg.latestKWS
                ? `${(probability * 100).toFixed(2)}%`
                : "—"
            }
            detail="Current prediction"
            color="blue"
          />

          <Metric
            label="Speaker similarity"
            value={formatNumber(verification?.similarity, 4)}
            detail="Last verification"
            color="purple"
          />

          <Metric
            label="KWS inference"
            value={
              vg.latestKWS
                ? `${vg.latestKWS.inference_ms.toFixed(2)} ms`
                : "—"
            }
          />

          <Metric
            label="Prediction frequency"
            value={
              vg.predictionFrequency == null
                ? "—"
                : `${vg.predictionFrequency.toFixed(2)} Hz`
            }
          />
        </div>

        <div className="split-grid">
          <ConfidenceChart />

          <Panel
            title="Hardware output"
            subtitle="Firmware-reported LED pulse"
          >
            <Board ledOn={connected && vg.ledOn} />

            <div className="center-text">
              <strong
                className={
                  vg.ledOn && connected ? "green" : "muted"
                }
              >
                {!connected
                  ? "Disconnected"
                  : enrollmentActive
                  ? "Enrollment in progress"
                  : vg.ledOn
                  ? "Access granted"
                  : "Listening"}
              </strong>
              <p className="small muted">
                Authentication pulse: 300 ms
              </p>
            </div>
          </Panel>
        </div>

        <div className="two-grid">
          <Panel title="Stage 1 · Keyword spotting">
            <div className="confidence-value blue">
              {vg.latestKWS
                ? `${(probability * 100).toFixed(2)}%`
                : "—"}
            </div>

            <ProgressBar value={probability} />

            <div className="detail-row">
              <span className="muted">Target phrase</span>
              <strong>banana bread</strong>
            </div>

            <div className="detail-row">
              <span className="muted">Latest trigger</span>
              <strong>
                {vg.latestKWS?.triggered ? "Yes" : "No"}
              </strong>
            </div>
          </Panel>

          <Panel title="Stage 2 · Speaker verification">
            <div className="confidence-value purple">
              {formatNumber(verification?.similarity, 4)}
            </div>

            <ProgressBar
              value={verification?.similarity ?? 0}
              color="#a78bfa"
            />

            <div className="detail-row">
              <span className="muted">Speaker threshold</span>
              <strong>
                {vg.voiceprint
                  ? vg.voiceprint.threshold.toFixed(2)
                  : "Not reported"}
              </strong>
            </div>

            <div className="detail-row">
              <span className="muted">Last decision</span>
              <strong
                className={
                  verification
                    ? verification.verified
                      ? "green"
                      : "red"
                    : "muted"
                }
              >
                {verification
                  ? verification.verified
                    ? "Verified"
                    : "Rejected"
                  : "Awaiting trigger"}
              </strong>
            </div>
          </Panel>
        </div>

        <LatencyChart />
        <AuthenticationHistory />
      </>
    );
  }

  function VoiceEnrollment() {
    return (
      <>
        <div className="two-grid">
          <Panel
            title="Owner voiceprint"
            subtitle="Speaker identity stored on the ESP32"
          >
            <div className="voiceprint-icon">
              <ShieldCheck size={40} />
            </div>

            <div className="detail-row">
              <span className="muted">Voiceprint source</span>
              <strong>{vg.voiceprint?.source ?? "Unknown"}</strong>
            </div>

            <div className="detail-row">
              <span className="muted">Enrollment clips</span>
              <strong>{vg.voiceprint?.num_clips ?? "—"}</strong>
            </div>

            <div className="detail-row">
              <span className="muted">Verification threshold</span>
              <strong>
                {formatNumber(vg.voiceprint?.threshold, 4)}
              </strong>
            </div>

            <button
              className="danger-button full-width"
              disabled={!ready || enrollmentActive}
              onClick={() => {
                if (
                  window.confirm(
                    "Reset the stored owner voiceprint? This may restore the firmware's default voiceprint."
                  )
                ) {
                  vg.resetVoiceprint();
                }
              }}
            >
              <Trash2 size={16} />
              Reset stored voiceprint
            </button>
          </Panel>

          <Panel
            title="Enrollment instructions"
            subtitle="Five live microphone recordings"
          >
            <div className="instruction-list">
              <p><b>01.</b> Connect your ESP32.</p>
              <p><b>02.</b> Find a quiet environment.</p>
              <p><b>03.</b> Start owner enrollment.</p>
              <p><b>04.</b> Say “banana bread” when prompted.</p>
              <p><b>05.</b> Repeat until all five clips are captured.</p>
            </div>

            <div className="notice">
              Enrollment replaces the current owner voiceprint.
              Only enroll the intended authorized speaker.
            </div>
          </Panel>
        </div>

        <Panel
          title="Live microphone enrollment"
          subtitle="Recording and embedding extraction happen on the device"
        >
          <div className="enrollment-center">
            <div
              className={`mic-circle ${
                vg.enrollment.status === "recording"
                  ? "recording"
                  : ""
              }`}
            >
              <Mic size={44} />
            </div>

            <h2>
              {vg.enrollment.status === "recording"
                ? "Speak now"
                : vg.enrollment.status === "preparing"
                ? "Get ready"
                : vg.enrollment.status === "retry"
                ? "Speak louder and try again"
                : vg.enrollment.status === "completed"
                ? "Enrollment complete"
                : vg.enrollment.status === "completed_ram_only"
                ? "Enrolled in RAM only"
                : enrollmentActive
                ? "Enrollment in progress"
                : "Ready to enroll"}
            </h2>

            <p className="muted">
              {vg.enrollment.message}
            </p>

            <div className="clip-indicators">
              {Array.from({ length: 5 }).map((_, i) => (
                <div
                  key={i}
                  className={`clip-indicator ${
                    i < capturedClips
                      ? "complete"
                      : enrollmentActive &&
                        i + 1 === vg.enrollment.clip
                      ? "active"
                      : ""
                  }`}
                >
                  {i < capturedClips
                    ? <CheckCircle2 size={22} />
                    : i + 1}
                </div>
              ))}
            </div>

            <p className="small muted">
              {capturedClips} of 5 clips captured
            </p>

            <button
              className="primary-button"
              disabled={!ready || enrollmentActive}
              onClick={() => {
                if (
                  window.confirm(
                    "Start enrollment and replace the current owner voiceprint?"
                  )
                ) {
                  vg.startEnrollment();
                }
              }}
            >
              <Mic size={17} />
              {enrollmentActive
                ? "Enrollment running"
                : "Start enrollment"}
            </button>
          </div>
        </Panel>

        <div className="two-grid">
          <Metric
            label="Recording RMS"
            value={formatNumber(vg.enrollment.rms, 4)}
            detail="Latest reported clip amplitude"
          />

          <Metric
            label="Embedding inference"
            value={
              vg.enrollment.inference_ms == null
                ? "—"
                : `${vg.enrollment.inference_ms} ms`
            }
          />
        </div>
      </>
    );
  }

  function ModelPerformance() {
    const outcomes = [
      { name: "Accepted", count: vg.acceptedCount },
      { name: "Rejected", count: vg.rejectedCount },
    ];

    const latencies = [
      {
        name: "DSP",
        latency: vg.averageFeatureLatency,
      },
      {
        name: "KWS",
        latency: vg.averageKWSLatency,
      },
      {
        name: "Speaker",
        latency: vg.averageSpeakerLatency,
      },
    ];

    return (
      <>
        <div className="metrics-grid">
          <Metric
            label="Feature extraction"
            value={
              vg.averageFeatureLatency == null
                ? "—"
                : `${vg.averageFeatureLatency.toFixed(2)} ms`
            }
          />

          <Metric
            label="Keyword inference"
            value={
              vg.averageKWSLatency == null
                ? "—"
                : `${vg.averageKWSLatency.toFixed(2)} ms`
            }
            color="blue"
          />

          <Metric
            label="Speaker inference"
            value={
              vg.averageSpeakerLatency == null
                ? "—"
                : `${vg.averageSpeakerLatency.toFixed(2)} ms`
            }
            color="purple"
          />

          <Metric
            label="Acceptance rate"
            value={
              acceptedRate == null
                ? "—"
                : `${acceptedRate.toFixed(1)}%`
            }
            detail="Not classification accuracy"
          />
        </div>

        <div className="two-grid">
          <Panel title="Authentication outcomes">
            <div className="chart-container">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={outcomes}>
                  <CartesianGrid
                    stroke="#263448"
                    vertical={false}
                    strokeDasharray="3 3"
                  />
                  <XAxis dataKey="name" stroke="#64748b" />
                  <YAxis
                    stroke="#64748b"
                    allowDecimals={false}
                  />
                  <Tooltip contentStyle={chartTooltip} />
                  <Bar
                    dataKey="count"
                    fill="#34d399"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          <Panel title="Average processing latency">
            <div className="chart-container">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={latencies}>
                  <CartesianGrid
                    stroke="#263448"
                    vertical={false}
                    strokeDasharray="3 3"
                  />
                  <XAxis dataKey="name" stroke="#64748b" />
                  <YAxis
                    stroke="#64748b"
                    tickFormatter={(v) => `${v}ms`}
                  />
                  <Tooltip contentStyle={chartTooltip} />
                  <Bar
                    dataKey="latency"
                    fill="#60a5fa"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>
        </div>

        <LatencyChart />

        <div className="notice">
          Live acceptance rate is not model accuracy.
          Accuracy, FAR, FRR, EER and confusion matrices
          require labeled evaluation trials.
        </div>

        <AuthenticationHistory />
      </>
    );
  }

  function HardwareDiagnostics() {
    return (
      <>
        <ConnectionPanel />

        <div className="metrics-grid">
          <Metric
            label="Device uptime"
            value={
              vg.latestKWS
                ? `${(vg.latestKWS.uptime_ms / 1000).toFixed(1)} s`
                : "—"
            }
          />

          <Metric
            label="Sample rate"
            value="16 kHz"
            detail="Firmware configuration"
          />

          <Metric
            label="Serial baud rate"
            value={vg.device.baudrate}
          />

          <Metric
            label="Prediction frequency"
            value={
              vg.predictionFrequency == null
                ? "—"
                : `${vg.predictionFrequency.toFixed(2)} Hz`
            }
          />
        </div>

        <div className="two-grid">
          <Panel title="Device specifications">
            {[
              ["Board", "XIAO ESP32-S3 Sense"],
              ["Microphone", "Onboard PDM"],
              ["Runtime", "TensorFlow Lite Micro"],
              ["Communication", "USB CDC"],
              ["Architecture", "Two-stage inference"],
              ["KWS model", vg.models.kws ?? "Not reported"],
              ["Embedder", vg.models.embedder ?? "Not reported"],
            ].map(([label, value]) => (
              <div className="detail-row" key={label}>
                <span className="muted">{label}</span>
                <strong>{value}</strong>
              </div>
            ))}
          </Panel>

          <Panel
            title="Tensor arena memory"
            subtitle="Memory reported by firmware at startup"
          >
            {vg.memory ? (
              <>
                <div className="memory-block">
                  <div className="detail-row">
                    <strong>KWS arena</strong>
                    <span>
                      {(vg.memory.kws_used_bytes / 1024).toFixed(1)}
                      {" / "}
                      {(vg.memory.kws_total_bytes / 1024).toFixed(1)}
                      {" KiB"}
                    </span>
                  </div>

                  <ProgressBar
                    value={
                      vg.memory.kws_used_bytes /
                      vg.memory.kws_total_bytes
                    }
                  />
                </div>

                <div className="memory-block">
                  <div className="detail-row">
                    <strong>Embedder arena</strong>
                    <span>
                      {(vg.memory.embedder_used_bytes / 1024).toFixed(1)}
                      {" / "}
                      {(vg.memory.embedder_total_bytes / 1024).toFixed(1)}
                      {" KiB"}
                    </span>
                  </div>

                  <ProgressBar
                    value={
                      vg.memory.embedder_used_bytes /
                      vg.memory.embedder_total_bytes
                    }
                    color="#a78bfa"
                  />
                </div>
              </>
            ) : (
              <div className="empty-state">
                <Cpu size={32} />
                Memory information not received.
                <span>
                  The startup banner may have been sent
                  before the serial connection opened.
                </span>
              </div>
            )}
          </Panel>
        </div>

        <Panel
          title="Serial console"
          subtitle="Latest 200 raw firmware messages"
        >
          <div className="serial-console">
            <div className="console-header">
              <Terminal size={16} />
              ESP32 serial output
            </div>

            {vg.logs.length ? (
              [...vg.logs].reverse().map((log) => (
                <div className="log-line" key={log.id}>
                  <span className="log-time">
                    {new Date(log.timestamp).toLocaleTimeString()}
                  </span>

                  <span
                    className={
                      log.type === "verification"
                        ? "purple"
                        : log.type === "authentication"
                        ? "blue"
                        : log.type === "enrollment"
                        ? "yellow"
                        : "green"
                    }
                  >
                    {log.message}
                  </span>
                </div>
              ))
            ) : (
              <div className="muted">
                Waiting for serial messages...
              </div>
            )}
          </div>
        </Panel>
      </>
    );
  }

  function TestingLab() {
    return (
      <>
        <div className="notice">
          <FlaskConical size={18} />
          Simulation mode. These synthetic scenarios do not
          execute the ML models or control the physical ESP32.
        </div>

        <div className="two-grid">
          <Panel title="Test configuration">
            <label className="field-label">Test scenario</label>

            <select
              className="full-width"
              value={scenarioIndex}
              disabled={simRunning}
              onChange={(e) => {
                setScenarioIndex(Number(e.target.value));
                setSimResult(null);
                setSimStage("Ready");
              }}
            >
              {scenarios.map((item, index) => (
                <option key={item.name} value={index}>
                  {item.name}
                </option>
              ))}
            </select>

            <div className="slider-field">
              <div className="detail-row">
                <label>Keyword threshold</label>
                <strong>{keywordThreshold.toFixed(2)}</strong>
              </div>

              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={keywordThreshold}
                disabled={simRunning}
                onChange={(e) =>
                  setKeywordThreshold(Number(e.target.value))
                }
              />
            </div>

            <div className="slider-field">
              <div className="detail-row">
                <label>Speaker threshold</label>
                <strong>{speakerThreshold.toFixed(2)}</strong>
              </div>

              <input
                type="range"
                min="-1"
                max="1"
                step="0.01"
                value={speakerThreshold}
                disabled={simRunning}
                onChange={(e) =>
                  setSpeakerThreshold(Number(e.target.value))
                }
              />
            </div>

            <button
              className="primary-button full-width"
              disabled={simRunning}
              onClick={runSimulation}
            >
              <Zap size={16} />
              {simRunning ? "Running test..." : "Run simulation"}
            </button>
          </Panel>

          <Panel title="Simulated hardware output">
            <Board ledOn={simResult?.accepted ?? false} />
            <div className="center-text">
              <h3
                className={
                  simResult
                    ? simResult.accepted
                      ? "green"
                      : "red"
                    : "muted"
                }
              >
                {simStage}
              </h3>
            </div>
          </Panel>
        </div>

        <Panel
          title="Keyword prediction window"
          subtitle="Synthetic 2-of-3 trigger demonstration"
        >
          <div className="three-grid">
            {scenario.predictions.map((value, i) => (
              <div className="prediction-card" key={i}>
                <span className="muted small">
                  Prediction {i + 1}
                </span>

                <strong
                  className={
                    value >= keywordThreshold ? "green" : "muted"
                  }
                >
                  {(value * 100).toFixed(1)}%
                </strong>

                <ProgressBar
                  value={value}
                  color={
                    value >= keywordThreshold
                      ? "#34d399"
                      : "#64748b"
                  }
                />

                <span className="small">
                  {value >= keywordThreshold
                    ? "Above threshold"
                    : "Below threshold"}
                </span>
              </div>
            ))}
          </div>
        </Panel>

        {simResult && (
          <Panel title="Simulation result">
            <div className="detail-row">
              <span>Keyword triggered</span>
              <strong>{simResult.triggered ? "Yes" : "No"}</strong>
            </div>

            <div className="detail-row">
              <span>Speaker similarity</span>
              <strong>
                {formatNumber(simResult.similarity, 4)}
              </strong>
            </div>

            <div className="detail-row">
              <span>Expected outcome</span>
              <strong>
                {scenario.expected ? "Accept" : "Reject"}
              </strong>
            </div>

            <div className="detail-row">
              <span>Actual simulated outcome</span>
              <strong className={simResult.accepted ? "green" : "red"}>
                {simResult.accepted ? "Accepted" : "Rejected"}
              </strong>
            </div>

            <div className="detail-row">
              <span>Test result</span>
              <strong className={simResult.correct ? "green" : "red"}>
                {simResult.correct ? "PASS" : "FAIL"}
              </strong>
            </div>
          </Panel>
        )}
      </>
    );
  }

  return (
    <div className="dashboard">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <AudioLines size={25} />
          </div>

          <div>
            <h2>VoiceGuard</h2>
            <span>Embedded ML System</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  page === item.name ? "nav-active" : ""
                }`}
                onClick={() => {
                  setPage(item.name);
                  setSidebarOpen(false);
                }}
              >
                <Icon size={19} />
                {item.name}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-device">
            <Cpu size={20} />
            <div>
              <strong>ESP32-S3 Sense</strong>
              <span>
                {connected ? "Device connected" : "Not connected"}
              </span>
            </div>
            <span className={`status-dot ${connected ? "on" : ""}`} />
          </div>

          <div className="project-label">
            EECS 635 · Final Project
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-title">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              <Menu size={22} />
            </button>

            <div>
              <h1>{page}</h1>
              <p className="muted small">
                Embedded voice authentication dashboard
              </p>
            </div>
          </div>

          <div className="header-status">
            <span className="status-pill">
              <span
                className={`status-dot ${
                  vg.serverConnected ? "on" : ""
                }`}
              />
              Backend {vg.serverConnected ? "online" : "offline"}
            </span>

            <span
              className={`status-pill ${
                connected ? "success-pill" : ""
              }`}
            >
              <Radio size={14} />
              {connected ? "Hardware connected" : "No hardware"}
            </span>
          </div>
        </header>

        <div className="page-content">
          {page === "Overview" && Overview()}
          {page === "Live Monitor" && LiveMonitor()}
          {page === "Voice Enrollment" && VoiceEnrollment()}
          {page === "Model Performance" && ModelPerformance()}
          {page === "Hardware Diagnostics" && HardwareDiagnostics()}
          {page === "Testing Lab" && TestingLab()}
        </div>

        <footer>
          VoiceGuard · EECS 635 Embedded Machine Learning
        </footer>
      </main>
    </div>
  );
}
