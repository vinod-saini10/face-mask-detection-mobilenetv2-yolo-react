import { useEffect, useState } from "react";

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

const CLASSES = [
  { name: "With Mask", color: "#16a34a" },
  { name: "Without Mask", color: "#dc2626" },
  { name: "Incorrect Mask", color: "#f97316" },
];

export default function App() {
  const [section, setSection] = useState("Dashboard");
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/api/models/status`)
      .then((response) => {
        if (!response.ok) throw new Error(`Backend returned ${response.status}`);
        return response.json();
      })
      .then(setStatus)
      .catch(() =>
        setError("Backend not reachable. Start it on port 8000, then refresh."),
      );
  }, []);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>FaceMask AI Studio</h1>
        <p>Real-Time Face Mask Detection &amp; Intelligent Model Benchmarking</p>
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

        {section === "Dashboard" && (
          <>
            <div className="cards">
              {CLASSES.map((item) => (
                <div className="card" key={item.name}>
                  <span className="dot" style={{ background: item.color }} />
                  {item.name}
                </div>
              ))}
            </div>

            {error && <p className="notice">{error}</p>}

            {status && (
              <>
                <div className="cards">
                  {status.models.map((model) => (
                    <div className="card" key={model.id}>
                      <strong>{model.name}</strong>
                      <span>
                        {model.available
                          ? "Weights found — ready"
                          : "Model not available yet (not trained)"}
                      </span>
                    </div>
                  ))}
                </div>
                <p className="notice">{status.message}</p>
              </>
            )}
          </>
        )}

        {section !== "Dashboard" && (
          <p className="notice">
            This section is built in its planned phase. Phase 1 delivers the
            project setup, backend status API, and this dashboard shell — no
            fake metrics are shown.
          </p>
        )}
      </main>
    </div>
  );
}
