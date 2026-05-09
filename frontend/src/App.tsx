import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { getIngestStatus } from "./api";
import NavigationShell from "./components/NavigationShell/NavigationShell";
import { POLLING_INTERVAL_MS } from "./constants";
import MetricsPage from "./pages/MetricsPage/MetricsPage";
import QAPage from "./pages/QAPage/QAPage";
import UploadPage from "./pages/UploadPage/UploadPage";
import type { SystemStatus } from "./types";

export default function App() {
  const [systemStatus, setSystemStatus] = useState<SystemStatus>("checking");

  useEffect(() => {
    let isMounted = true;

    async function refreshStatus() {
      try {
        const response = await getIngestStatus();
        if (!isMounted) return;
        setSystemStatus(toSystemStatus(response.status));
      } catch {
        if (isMounted) setSystemStatus("offline");
      }
    }

    void refreshStatus();
    const interval = window.setInterval(refreshStatus, POLLING_INTERVAL_MS);

    return () => {
      isMounted = false;
      window.clearInterval(interval);
    };
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<NavigationShell systemStatus={systemStatus} />}>
          <Route index element={<Navigate to="/upload" replace />} />
          <Route
            path="upload"
            element={<UploadPage onStatusChange={setSystemStatus} />}
          />
          <Route path="knowledge-base" element={<QAPage />} />
          <Route path="qa" element={<Navigate to="/knowledge-base" replace />} />
          <Route path="metrics" element={<MetricsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

function toSystemStatus(status: string): SystemStatus {
  if (status === "ready") return "ready";
  if (status === "ingesting" || status === "indexing") return "indexing";
  if (status === "error") return "error";
  return "idle";
}
