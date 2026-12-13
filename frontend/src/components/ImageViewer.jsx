import { useState } from "react";
import { CLASSES } from "../constants";
import { url } from "../api/client";

const TABS = [
  ["interactive", "Segmentation"],
  ["heatmap", "XAI (heatmap)"],
  ["anomaly", "PatchCore"],
  ["original", "Original"],
];

/** Image viewer: interactive SVG mask layer over the original + server-rendered XAI/anomaly overlays. */
export default function ImageViewer({ inspection, hovered, onHover }) {
  const [tab, setTab] = useState("interactive");
  const [opacity, setOpacity] = useState(0.45);
  const { images = {}, detections = [], width, height } = inspection;
  const available = TABS.filter(([k]) => k === "interactive" || images[k]);

  return (
    <div className="viewer">
      <div className="tabs">
        {available.map(([k, label]) => (
          <button key={k} className={tab === k ? "active" : ""} onClick={() => setTab(k)}>
            {label}
          </button>
        ))}
        {tab === "interactive" && (
          <label className="opacity">
            Opacité masques
            <input type="range" min="0" max="1" step="0.05" value={opacity}
              onChange={(e) => setOpacity(+e.target.value)} />
          </label>
        )}
      </div>
      <div className="viewer-frame">
        {tab === "interactive" ? (
          <div className="stack" style={{ aspectRatio: `${width} / ${height}` }}>
            <img src={url(images.original)} alt="pièce inspectée" />
            <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
              {detections.map((d) => {
                const c = CLASSES[d.class_name]?.color || "#fff";
                const active = hovered === d.id;
                const [x1, y1, x2, y2] = d.bbox;
                return (
                  <g key={d.id} onMouseEnter={() => onHover?.(d.id)} onMouseLeave={() => onHover?.(null)}
                    className="det">
                    {d.polygon?.length > 2 && (
                      <polygon points={d.polygon.map((p) => p.join(",")).join(" ")} fill={c}
                        fillOpacity={active ? Math.min(1, opacity + 0.25) : opacity} stroke={c}
                        strokeWidth={Math.max(2, width / 400)} />
                    )}
                    <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={c}
                      strokeDasharray={active ? "none" : "6 4"} strokeWidth={Math.max(2, width / (active ? 250 : 500))} />
                    <title>{`#${d.id} ${CLASSES[d.class_name]?.fr || d.class_name} — ${(d.confidence * 100).toFixed(1)} % — ${d.area_pixels} px²`}</title>
                  </g>
                );
              })}
            </svg>
          </div>
        ) : (
          <img src={url(images[tab])} alt={tab} />
        )}
      </div>
      {tab === "heatmap" && (
        <p className="hint">
          Carte d'activation {inspection.xai_method?.toUpperCase()} : zones rouges = régions ayant le plus
          contribué aux prédictions du modèle.
        </p>
      )}
      {tab === "anomaly" && (
        <p className="hint">Distance au plus proche voisin dans la banque mémoire PatchCore (pièces saines).</p>
      )}
    </div>
  );
}
