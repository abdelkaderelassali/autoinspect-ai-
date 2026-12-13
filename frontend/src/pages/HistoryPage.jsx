import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, url } from "../api/client";
import { CLASSES, PART_TYPES, VERDICTS, fmtDate } from "../constants";
import VerdictBadge from "../components/VerdictBadge";

const PAGE = 20;

export default function HistoryPage() {
  const [filters, setFilters] = useState({ verdict: "", part_type: "", defect_class: "", part_reference: "", date_from: "", date_to: "" });
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState({ total: 0, items: [] });
  const [error, setError] = useState(null);

  useEffect(() => {
    api.inspections({ ...filters, limit: PAGE, offset }).then(setData).catch((e) => setError(e.message));
  }, [filters, offset]);

  const set = (k) => (e) => { setOffset(0); setFilters({ ...filters, [k]: e.target.value }); };

  return (
    <div className="page">
      <h1>Historique des inspections</h1>
      <div className="filters card">
        <select value={filters.verdict} onChange={set("verdict")}>
          <option value="">Tous les verdicts</option>
          {Object.entries(VERDICTS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
        </select>
        <select value={filters.part_type} onChange={set("part_type")}>
          <option value="">Toutes les pièces</option>
          {PART_TYPES.map((p) => <option key={p}>{p}</option>)}
        </select>
        <select value={filters.defect_class} onChange={set("defect_class")}>
          <option value="">Tous les défauts</option>
          {Object.entries(CLASSES).map(([k, v]) => <option key={k} value={k}>{v.fr}</option>)}
        </select>
        <input placeholder="Référence…" value={filters.part_reference} onChange={set("part_reference")} />
        <label>du <input type="date" value={filters.date_from} onChange={set("date_from")} /></label>
        <label>au <input type="date" value={filters.date_to} onChange={set("date_to")} /></label>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="card">
        <table className="table">
          <thead>
            <tr><th></th><th>Date</th><th>Pièce</th><th>Référence</th><th>Verdict</th><th className="num">Défauts</th><th>Classes</th><th className="num">Temps</th><th></th></tr>
          </thead>
          <tbody>
            {data.items.map((i) => (
              <tr key={i.id}>
                <td><img className="thumb" src={url(i.images?.overlay || i.images?.original)} alt="" loading="lazy" /></td>
                <td>{fmtDate(i.created_at)}</td>
                <td>{i.part_type || "—"}</td>
                <td className="mono">{i.part_reference || "—"}</td>
                <td>
                  <VerdictBadge verdict={i.review_status || i.verdict} short />
                  {i.review_status && i.review_status !== i.verdict && <span className="muted small"> (auto : {VERDICTS[i.verdict].short})</span>}
                </td>
                <td className="num">{i.num_defects}</td>
                <td>{[...new Set(i.detections.map((d) => d.class_name))].map((c) => (
                  <span key={c} className="chip"><span className="swatch" style={{ background: CLASSES[c]?.color }} />{CLASSES[c]?.fr || c}</span>
                ))}</td>
                <td className="num mono">{i.timings_ms?.total?.toFixed(0)} ms</td>
                <td><Link to={`/inspections/${i.id}`}>Détails →</Link></td>
              </tr>
            ))}
            {!data.items.length && <tr><td colSpan={9} className="muted center">Aucune inspection.</td></tr>}
          </tbody>
        </table>
        <div className="pager">
          <button className="btn" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>← Précédent</button>
          <span>{data.total ? `${offset + 1}–${Math.min(offset + PAGE, data.total)} sur ${data.total}` : "0"}</span>
          <button className="btn" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Suivant →</button>
        </div>
      </div>
    </div>
  );
}
