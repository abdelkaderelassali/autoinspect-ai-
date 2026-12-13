import { CLASSES } from "../constants";

export default function DefectTable({ detections, hovered, onHover }) {
  if (!detections?.length) return <p className="muted">Aucun défaut détecté.</p>;
  return (
    <table className="table">
      <thead>
        <tr>
          <th>#</th><th>Classe</th><th>Gravité</th><th className="num">Confiance</th>
          <th className="num">Surface (px²)</th><th className="num">% image</th>
        </tr>
      </thead>
      <tbody>
        {detections.map((d) => (
          <tr key={d.id} className={hovered === d.id ? "hl" : ""}
            onMouseEnter={() => onHover?.(d.id)} onMouseLeave={() => onHover?.(null)}>
            <td>{d.id}</td>
            <td>
              <span className="swatch" style={{ background: CLASSES[d.class_name]?.color }} />
              {CLASSES[d.class_name]?.fr || d.class_name} <span className="muted">({d.class_name})</span>
            </td>
            <td><span className={`sev sev-${d.severity}`}>{d.severity}</span></td>
            <td className="num">{(d.confidence * 100).toFixed(1)} %</td>
            <td className="num">{d.area_pixels.toLocaleString("fr-FR")}</td>
            <td className="num">{(d.area_ratio * 100).toFixed(3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
