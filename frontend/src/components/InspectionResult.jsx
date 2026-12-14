import { useState } from "react";
import VerdictBadge from "./VerdictBadge";
import ImageViewer from "./ImageViewer";
import DefectTable from "./DefectTable";
import { url } from "../api/client";
import { fmtDate } from "../constants";

const TIMING_LABELS = {
  segmentation: "Segmentation (YOLO)",
  anomaly: "Anomalies (PatchCore)",
  xai: "Explicabilité (XAI)",
  total: "Total",
};

export default function InspectionResult({ inspection, children }) {
  const [hovered, setHovered] = useState(null);
  const i = inspection;
  const reasons = i.decision?.reasons || i.reasons || [];
  const t = i.timings_ms || {};

  return (
    <div className="result">
      <div className={`verdict-banner vb-${i.verdict}`}>
        <div>
          <VerdictBadge verdict={i.verdict} large />
          <ul className="reasons">{reasons.map((r, k) => <li key={k}>{r}</li>)}</ul>
          {i.review_status && (
            <p className="review-note">
              Revue opérateur : <VerdictBadge verdict={i.review_status} short />
              {i.review_comment && <> — {i.review_comment}</>}
            </p>
          )}
        </div>
        <a className="btn" href={url(i.report_url)} target="_blank" rel="noreferrer">Fiche PDF ↗</a>
      </div>

      <div className="grid-2">
        <ImageViewer inspection={i} hovered={hovered} onHover={setHovered} />
        <div className="side">
          <div className="card">
            <h3>Synthèse</h3>
            <dl className="kv">
              <dt>Date</dt><dd>{fmtDate(i.created_at)}</dd>
              <dt>Fichier</dt><dd>{i.filename} ({i.width}×{i.height})</dd>
              <dt>Pièce</dt><dd>{i.part_type || "—"} {i.part_reference && `· ${i.part_reference}`}</dd>
              <dt>Opérateur</dt><dd>{i.operator || "—"}</dd>
              <dt>Défauts</dt><dd>{i.num_defects}</dd>
              <dt>Surface défaut</dt>
              <dd>{i.total_defect_area.toLocaleString("fr-FR")} px² ({(i.defect_area_ratio * 100).toFixed(3)} %)
                {i.decision && <span className="muted"> · tolérance {Math.round(i.decision.area_tolerance_px)} px²</span>}
              </dd>
              <dt>PatchCore</dt>
              <dd>{i.anomaly_status}{i.anomaly_score != null && ` (score ${i.anomaly_score.toFixed(3)})`}</dd>
              <dt>Modèle</dt><dd className="mono">{i.model_version?.split(/[\\/]/).pop() || "—"}</dd>
            </dl>
          </div>
          <div className="card">
            <h3>Temps d'inférence</h3>
            <dl className="kv">
              {["segmentation", "anomaly", "xai", "total"].filter((k) => t[k] != null).map((k) => (
                <span key={k} style={{ display: "contents" }}>
                  <dt>{TIMING_LABELS[k]}</dt><dd className="mono">{t[k].toFixed(0)} ms</dd>
                </span>
              ))}
            </dl>
          </div>
          {children}
        </div>
      </div>

      <div className="card">
        <h3>Défauts détectés ({i.detections.length})</h3>
        <DefectTable detections={i.detections} hovered={hovered} onHover={setHovered} />
      </div>
    </div>
  );
}
