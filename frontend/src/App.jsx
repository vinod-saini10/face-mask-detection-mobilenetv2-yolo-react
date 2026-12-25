import { useEffect, useRef, useState } from "react";

const API_URL = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

const SECTIONS = [
  "Dashboard",
  "Image Detection",
  "Live Webcam",
  "Model Comparison",
  "Dataset Analytics",
  "Model Evaluation",
  "Reports",
  "About Project",
];

const CLASS_INFO = {
  with_mask: { label: "With Mask", color: "#16a34a" },
  without_mask: { label: "Without Mask", color: "#dc2626" },
  incorrect_mask: { label: "Incorrect Mask", color: "#f97316" },
};

const MODEL_LABELS = {
  yolo: "YOLO11n (recommended)",
  mobilenet: "YuNet + MobileNetV2",
};

function DetectionCanvas({ imageUrl, detections, title }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!imageUrl) return;
    const image = new Image();
    image.onload = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(image, 0, 0);
      const lineWidth = Math.max(2, image.naturalWidth / 300);
      const fontSize = Math.max(12, image.naturalWidth / 40);
      ctx.lineWidth = lineWidth;
      ctx.font = `bold ${fontSize}px sans-serif`;
      for (const d of detections) {
        const info = CLASS_INFO[d.class];
        ctx.strokeStyle = info.color;
        ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
        const text = `${info.label} ${(d.confidence * 100).toFixed(0)}%`;
        const textWidth = ctx.measureText(text).width + 8;
        const labelY = Math.max(0, d.y1 - fontSize - 6);
        ctx.fillStyle = info.color;
        ctx.fillRect(d.x1, labelY, textWidth, fontSize + 6);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, d.x1 + 4, labelY + fontSize);
      }
    };
    image.src = imageUrl;
  }, [imageUrl, detections]);

  return (
    <figure className="result-figure">
      <figcaption>{title}</figcaption>
      <canvas ref={canvasRef} className="result-canvas" />
    </figure>
  );
}

function ImageDetection() {
  const [file, setFile] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [model, setModel] = useState("both");
  const [confidence, setConfidence] = useState(0.25);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  function onFileChange(event) {
    const chosen = event.target.files[0];
    setFile(chosen ?? null);
    setResult(null);
    setError(null);
    if (chosen) setImageUrl(URL.createObjectURL(chosen));
  }

  async function runDetection() {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(
        `${API_URL}/api/detect/image?model=${model}` +
          `&confidence=${confidence}`,
        { method: "POST", body: form },
      );
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body.detail ?? `Backend returned ${response.status}`);
      }
      setResult(body);
    } catch (err) {
      setError(
        err.message.includes("fetch")
          ? "Backend not reachable. Start it on port 8000, then try again."
          : err.message,
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <div className="controls">
        <label>
          Choose image
          <input type="file" accept="image/*" onChange={onFileChange} />
        </label>
        <label>
          Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="both">Both models (compare)</option>
            <option value="yolo">YOLO11n (recommended)</option>
            <option value="mobilenet">YuNet + MobileNetV2</option>
          </select>
        </label>
        <label>
          Confidence: {confidence.toFixed(2)}
          <input
            type="range"
            min="0.05"
            max="0.95"
            step="0.05"
            value={confidence}
            onChange={(e) => setConfidence(Number(e.target.value))}
          />
        </label>
        <button
          className="primary"
          disabled={!file || busy}
          onClick={runDetection}
        >
          {busy ? "Detecting..." : "Detect faces"}
        </button>
      </div>

      {error && <p className="notice error">{error}</p>}
      {imageUrl && !result && (
        <img className="preview" src={imageUrl} alt="Selected upload" />
      )}

      {result && (
        <>
          <div className="results-grid">
            {Object.entries(result.results).map(([key, info]) => (
              <DetectionCanvas
                key={key}
                imageUrl={imageUrl}
                detections={info.detections}
                title={`${MODEL_LABELS[key]} — ${info.total_faces} faces, ` +
                  `${info.latency_ms} ms`}
              />
            ))}
          </div>
          <div className="cards">
            {Object.entries(result.results).map(([key, info]) => (
              <div className="card" key={key}>
                <strong>{MODEL_LABELS[key]}</strong>
                {Object.entries(info.counts).map(([name, count]) => (
                  <span key={name}>
                    <span
                      className="dot"
                      style={{ background: CLASS_INFO[name].color }}
                    />{" "}
                    {CLASS_INFO[name].label}: {count}
                  </span>
                ))}
                <span>Latency: {info.latency_ms} ms</span>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}


function LiveWebcam() {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);
  const timerRef = useRef(null);
  const waitingRef = useRef(false);
  const [running, setRunning] = useState(false);
  const [model, setModel] = useState("yolo");
  const [confidence, setConfidence] = useState(0.25);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState(null);

  function drawBoxes(message) {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas) return;
    canvas.width = video.clientWidth;
    canvas.height = video.clientHeight;
    const scaleX = canvas.width / message.frame_width;
    const scaleY = canvas.height / message.frame_height;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 3;
    ctx.font = "bold 15px sans-serif";
    for (const d of message.detections) {
      const info = CLASS_INFO[d.class];
      const x = d.x1 * scaleX, y = d.y1 * scaleY;
      const w = (d.x2 - d.x1) * scaleX, h = (d.y2 - d.y1) * scaleY;
      ctx.strokeStyle = info.color;
      ctx.strokeRect(x, y, w, h);
      const text = `${info.label} ${(d.confidence * 100).toFixed(0)}%`;
      ctx.fillStyle = info.color;
      ctx.fillRect(x, Math.max(0, y - 22), ctx.measureText(text).width + 8, 22);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, x + 4, Math.max(15, y - 6));
    }
  }

  async function start() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }, audio: false,
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();

      const socket = new WebSocket(
        `${API_URL.replace("http", "ws")}/ws/detect?model=${model}` +
          `&confidence=${confidence}`);
      socketRef.current = socket;
      socket.onmessage = (event) => {
        waitingRef.current = false;
        const message = JSON.parse(event.data);
        if (message.error) { setError(message.error); return; }
        drawBoxes(message);
        setStats(message);
      };
      socket.onerror = () =>
        setError("WebSocket failed. Is the backend running on port 8000?");

      const capture = document.createElement("canvas");
      timerRef.current = setInterval(() => {
        const video = videoRef.current;
        if (!video || socket.readyState !== WebSocket.OPEN ||
            waitingRef.current || video.videoWidth === 0) return;
        capture.width = video.videoWidth;
        capture.height = video.videoHeight;
        capture.getContext("2d").drawImage(video, 0, 0);
        capture.toBlob((blob) => {
          if (blob && socket.readyState === WebSocket.OPEN) {
            waitingRef.current = true;
            socket.send(blob);
          }
        }, "image/jpeg", 0.7);
      }, 120);
      setRunning(true);
    } catch (err) {
      setError(`Camera error: ${err.message}. Allow camera permission ` +
        "in the browser, then try again.");
    }
  }

  function stop() {
    clearInterval(timerRef.current);
    socketRef.current?.close();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    setRunning(false);
    setStats(null);
    const canvas = overlayRef.current;
    canvas?.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  }

  useEffect(() => stop, []);

  return (
    <section>
      <div className="controls">
        <label>
          Model
          <select value={model} disabled={running}
                  onChange={(e) => setModel(e.target.value)}>
            <option value="yolo">YOLO11n (recommended)</option>
            <option value="mobilenet">YuNet + MobileNetV2</option>
          </select>
        </label>
        <label>
          Confidence: {confidence.toFixed(2)}
          <input type="range" min="0.05" max="0.60" step="0.05"
                 value={confidence} disabled={running}
                 onChange={(e) => setConfidence(Number(e.target.value))} />
        </label>
        {running ? (
          <button className="primary" onClick={stop}>Stop camera</button>
        ) : (
          <button className="primary" onClick={start}>Start camera</button>
        )}
        {stats && (
          <span>
            {stats.total_faces} faces · {stats.latency_ms} ms/frame ·{" "}
            {Object.entries(stats.counts)
              .map(([name, n]) => `${CLASS_INFO[name].label}: ${n}`)
              .join(" · ")}
          </span>
        )}
      </div>
      {error && <p className="notice error">{error}</p>}
      <div className="webcam-wrap">
        <video ref={videoRef} playsInline muted />
        <canvas ref={overlayRef} className="webcam-overlay" />
      </div>
      <p>Frames go only to your local backend (127.0.0.1:8000).
         Nothing is recorded or uploaded.</p>
    </section>
  );
}


function Dashboard({ status, goTo }) {
  const [ping, setPing] = useState(null);
  const [checking, setChecking] = useState(false);

  async function checkBackend() {
    setChecking(true);
    const started = performance.now();
    try {
      const response = await fetch(`${API_URL}/health`);
      setPing(response.ok ? Math.round(performance.now() - started) : -1);
    } catch {
      setPing(-1);
    } finally {
      setChecking(false);
    }
  }

  useEffect(() => { checkBackend(); }, []);

  const bars = [
    ["YOLO11n macro F1", 72.5, "#22c55e", "0.725"],
    ["MobileNetV2+YuNet macro F1", 33.2, "#3b82f6", "0.332"],
    ["YOLO11n speed", 55.8, "#22c55e", "55.8 FPS"],
    ["MobileNetV2+YuNet speed", 35.4, "#3b82f6", "35.4 FPS"],
  ];
  const dataset = [
    ["With Mask", 3232, "#16a34a"],
    ["Without Mask", 717, "#dc2626"],
    ["Incorrect Mask", 123, "#f97316"],
  ];

  return (
    <>
      <div className="hero">
        <div>
          <h3>YOLO11n is the verified winner ★</h3>
          <p>Macro F1 0.725 · 55.8 FPS · 546 of 605 test faces found</p>
          <div className="hero-actions">
            <button className="primary" onClick={() => goTo("Live Webcam")}>
              ▶ Try live webcam
            </button>
            <button className="ghost"
                    onClick={() => goTo("Image Detection")}>
              Upload an image
            </button>
            <button className="ghost"
                    onClick={() => goTo("Model Comparison")}>
              See comparison
            </button>
          </div>
        </div>
        <div className="health-box">
          <span className={ping !== null && ping >= 0 ? "pulse ok" : "pulse bad"} />
          <strong>
            {ping === null ? "Checking backend..."
              : ping >= 0 ? `Backend online · ${ping} ms`
              : "Backend offline"}
          </strong>
          <button className="ghost small" disabled={checking}
                  onClick={checkBackend}>
            {checking ? "Checking..." : "↻ Check again"}
          </button>
        </div>
      </div>

      <div className="cards">
        {Object.values(CLASS_INFO).map((item) => (
          <button className="card clickable" key={item.label}
                  onClick={() => goTo("Image Detection")}>
            <span>
              <span className="dot" style={{ background: item.color }} />{" "}
              {item.label}
            </span>
            <span className="card-hint">Detect in an image →</span>
          </button>
        ))}
      </div>

      {status && (
        <div className="cards">
          {status.models.map((model) => (
            <button className="card clickable" key={model.id}
                    onClick={() => goTo("Model Comparison")}>
              <strong>{model.name}{model.recommended ? " ★" : ""}</strong>
              <span>{model.available ? "● Ready" :
                "Model not available on this machine"}</span>
              <span className="card-hint">Compare models →</span>
            </button>
          ))}
        </div>
      )}

      <div className="panels">
        <div className="panel">
          <h3>Benchmark at a glance</h3>
          {bars.map(([label, value, color, display]) => (
            <div className="bar-row" key={label}>
              <span>{label}</span>
              <div className="bar-track">
                <div className="bar-fill"
                     style={{ width: `${value}%`, background: color }} />
              </div>
              <strong>{display}</strong>
            </div>
          ))}
        </div>
        <div className="panel">
          <h3>Dataset faces (4,072)</h3>
          {dataset.map(([label, count, color]) => (
            <div className="bar-row" key={label}>
              <span>{label}</span>
              <div className="bar-track">
                <div className="bar-fill"
                     style={{ width: `${(count / 4072) * 100}%`,
                              background: color }} />
              </div>
              <strong>{count.toLocaleString()}</strong>
            </div>
          ))}
          <p className="panel-note">
            Incorrect-mask data is very small — that class is the weakest
            for both models.
          </p>
        </div>
      </div>
    </>
  );
}

const BENCHMARK_ROWS = [
  ["Macro F1", "0.332", "0.725"],
  ["With-mask F1", "0.444", "0.927"],
  ["Without-mask F1", "0.420", "0.749"],
  ["Incorrect-mask F1", "0.132", "0.500"],
  ["Faces matched", "227 / 605", "546 / 605"],
  ["Mean matched IoU", "0.581", "0.834"],
  ["Speed", "35.4 FPS", "55.8 FPS"],
];

export default function App() {
  const [section, setSection] = useState("Dashboard");
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/api/models/status`)
      .then((response) => {
        if (!response.ok) throw new Error(`Backend ${response.status}`);
        return response.json();
      })
      .then(setStatus)
      .catch(() =>
        setError(
          "Backend not reachable. Start it with scripts/run_phase7.ps1, " +
            "then refresh.",
        ),
      );
  }, []);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>FaceMask AI Studio</h1>
        <p>Face Mask Detection &amp; Intelligent Model Benchmarking</p>
        <nav>
          {SECTIONS.map((name) => (
            <button
              key={name}
              className={name === section ? "active" : ""}
              onClick={() => setSection(name)}
            >
              {name}
            </button>
          ))}
        </nav>
      </aside>

      <main>
        <h2>{section}</h2>
        {error && section !== "Image Detection" && (
          <p className="notice error">{error}</p>
        )}

        {section === "Dashboard" && (
          <Dashboard status={status} goTo={setSection} />
        )}

        {section === "Image Detection" && <ImageDetection />}

        {section === "Live Webcam" && <LiveWebcam />}

        {section === "Model Comparison" && (
          <>
            <p>
              Fair benchmark on the same 128 held-out test images (605
              faces), IoU ≥ 0.5 matching, confidence 0.25.
            </p>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>YuNet + MobileNetV2</th>
                  <th>YOLO11n ★</th>
                </tr>
              </thead>
              <tbody>
                {BENCHMARK_ROWS.map(([metric, a, b]) => (
                  <tr key={metric}>
                    <td>{metric}</td>
                    <td>{a}</td>
                    <td>
                      <strong>{b}</strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="notice">
              Recommended: YOLO11n — best accuracy and best speed. The
              two-stage pipeline is limited by face detection on masked
              faces.
            </p>
          </>
        )}

        {section === "Dataset Analytics" && (
          <div className="cards">
            <div className="card">
              <strong>853 images · 4,072 faces</strong>
              <span>Kaggle andrewmvd face-mask dataset (CC0)</span>
            </div>
            <div className="card">
              <strong>With mask: 3,232</strong>
              <span>Without mask: 717 · Incorrect mask: 123</span>
            </div>
            <div className="card">
              <strong>Split 70 / 15 / 15</strong>
              <span>Train 597 · Validation 128 · Test 128 images</span>
            </div>
            <div className="card">
              <strong>Known weakness</strong>
              <span>
                Incorrect-mask data is very small (16 test faces) — more
                data is the highest-value improvement.
              </span>
            </div>
          </div>
        )}

        {section === "Model Evaluation" && (
          <div className="cards">
            <div className="card">
              <strong>MobileNetV2 (face crops)</strong>
              <span>Test accuracy 93.9% · macro F1 0.762</span>
              <span>Incorrect-mask F1 0.423 (support 16)</span>
            </div>
            <div className="card">
              <strong>YOLO11n (full images)</strong>
              <span>Test mAP@50 0.739 · mAP@50-95 0.486</span>
              <span>Incorrect-mask AP@50 0.485 (support 16)</span>
            </div>
          </div>
        )}

        {section === "Reports" && (
          <p className="notice">
            Full benchmark JSON:{" "}
            <a href={`${API_URL}/api/benchmark`} target="_blank"
               rel="noreferrer">
              /api/benchmark
            </a>{" "}
            · API docs:{" "}
            <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">
              /docs (Swagger)
            </a>
          </p>
        )}

        {section === "About Project" && (
          <p>
            FaceMask AI Studio compares two approaches to mask-compliance
            detection — YuNet face detection + MobileNetV2 classification
            vs YOLO11n object detection — trained and benchmarked fairly
            on the same held-out data. It detects mask wearing only; it
            does not identify people. React frontend, FastAPI backend,
            PyTorch + Ultralytics models.
          </p>
        )}
      </main>
    </div>
  );
}
