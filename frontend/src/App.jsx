import { useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./api/client";
import InspectPage from "./pages/InspectPage";
import HistoryPage from "./pages/HistoryPage";
import DetailPage from "./pages/DetailPage";
import DashboardPage from "./pages/DashboardPage";
import ModelPage from "./pages/ModelPage";

export default function App() {
  const [online, setOnline] = useState(null);
  useEffect(() => {
    const ping = () => api.health().then(() => setOnline(true)).catch(() => setOnline(false));
    ping();
    const t = setInterval(ping, 15000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">AI</span>
          <div><b>AutoInspect</b><small>Contrôle qualité visuel</small></div>
        </div>
        <nav>
          <NavLink to="/inspect">Inspection</NavLink>
          <NavLink to="/dashboard">Tableau de bord</NavLink>
          <NavLink to="/history">Historique</NavLink>
          <NavLink to="/model">Modèles</NavLink>
        </nav>
        <div className={`status ${online ? "on" : online === false ? "off" : ""}`}>
          <span className="pulse" /> API {online ? "en ligne" : online === false ? "hors ligne" : "…"}
        </div>
      </aside>
      <main>
        <Routes>
          <Route path="/" element={<Navigate to="/inspect" replace />} />
          <Route path="/inspect" element={<InspectPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/inspections/:id" element={<DetailPage />} />
          <Route path="/model" element={<ModelPage />} />
        </Routes>
      </main>
    </div>
  );
}
