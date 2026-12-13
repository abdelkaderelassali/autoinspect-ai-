import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api/client";
import { CLASSES, SERIES_1, STATUS_COLORS, VERDICTS, pct } from "../constants";

const INK2 = "#666666";
const GRID = "#e7e7e7";
const ORDER = ["CONFORME", "MANUAL_REVIEW", "NON_CONFORME"];
const RANGES = [["7", "7 jours"], ["30", "30 jours"], ["90", "90 jours"], ["", "Tout"]];

function Tile({ label, value, sub, status }) {
  return (
    <div className="tile">
      <div className="tile-label">
        {status && <span className={`dot dot-${VERDICTS[status].cls}`} aria-hidden>{VERDICTS[status].icon}</span>}
        {label}
      </div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}

function ChartTooltip({ active, payload, label, labelFmt }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tt">
      <div className="tt-title">{labelFmt ? labelFmt(label) : label}</div>
      {payload.slice().reverse().map((p) => (
        <div key={p.dataKey} className="tt-row">
          <span className="swatch" style={{ background: p.color || p.fill }} />
          <span>{VERDICTS[p.dataKey]?.label || p.name}</span>
          <b>{p.value}</b>
        </div>
      ))}
    </div>
  );
}

const isoDaysAgo = (n) => new Date(Date.now() - n * 864e5).toISOString().slice(0, 10);

export default function DashboardPage() {
  const [range, setRange] = useState("30");
  const [s, setS] = useState(null);
  const [error, setError] = useState(null);
  const [showTable, setShowTable] = useState(false);

  useEffect(() => {
    api.statistics(range ? { date_from: isoDaysAgo(+range) } : {}).then(setS).catch((e) => setError(e.message));
  }, [range]);

  if (error) return <div className="page"><p className="error">{error}</p></div>;
  if (!s) return <div className="page"><p className="muted">Chargement…</p></div>;

  const defects = Object.entries(s.defect_distribution).map(([k, v]) => ({ name: CLASSES[k]?.fr || k, key: k, value: v }));
  const fmtDay = (d) => new Date(d).toLocaleDateString("fr-FR", { day: "2-digit", month: "short" });

  return (
    <div className="page">
      <div className="page-head">
        <h1>Tableau de bord qualité</h1>
        <div className="seg">
          {RANGES.map(([k, l]) => (
            <button key={k} className={range === k ? "active" : ""} onClick={() => setRange(k)}>{l}</button>
          ))}
        </div>
      </div>

      <div className="tiles">
        <Tile label="Inspections" value={s.total_inspections.toLocaleString("fr-FR")}
          sub={`${s.avg_defects_per_part.toFixed(2)} défaut(s) / pièce en moyenne`} />
        <Tile status="CONFORME" label="Taux de conformité" value={pct(s.conformity_rate)} sub={`${s.verdicts.CONFORME} pièces`} />
        <Tile status="NON_CONFORME" label="Taux de rejet" value={pct(s.rejection_rate)} sub={`${s.verdicts.NON_CONFORME} pièces`} />
        <Tile status="MANUAL_REVIEW" label="Revue manuelle" value={pct(s.manual_review_rate)} sub={`${s.verdicts.MANUAL_REVIEW} pièces`} />
        <Tile label="Temps d'inférence moyen" value={s.avg_inference_ms != null ? `${Math.round(s.avg_inference_ms)} ms` : "—"}
          sub={s.p95_inference_ms != null ? `p95 ${Math.round(s.p95_inference_ms)} ms · cible < 800 ms CPU` : ""} />
      </div>

      <div className="grid-2 charts">
        <div className="card">
          <h3>Verdicts par jour</h3>
          {s.daily.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={s.daily} margin={{ top: 8, right: 8, left: -16, bottom: 0 }} barCategoryGap="20%">
                <CartesianGrid vertical={false} stroke={GRID} />
                <XAxis dataKey="date" tickFormatter={fmtDay} tick={{ fill: INK2, fontSize: 12 }} axisLine={{ stroke: GRID }} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: INK2, fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip content={<ChartTooltip labelFmt={fmtDay} />} cursor={{ fill: "rgba(0,0,0,0.04)" }} />
                <Legend formatter={(v) => <span style={{ color: INK2 }}>{VERDICTS[v].label}</span>} iconType="square" />
                {ORDER.map((k, idx) => (
                  <Bar key={k} dataKey={k} stackId="v" fill={STATUS_COLORS[k]} stroke="#fff" strokeWidth={2}
                    radius={idx === ORDER.length - 1 ? [4, 4, 0, 0] : 0} maxBarSize={36} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="muted">Pas encore de données.</p>}
        </div>

        <div className="card">
          <h3>Répartition des défauts détectés</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={defects} layout="vertical" margin={{ top: 8, right: 40, left: 8, bottom: 0 }}>
              <CartesianGrid horizontal={false} stroke={GRID} />
              <XAxis type="number" allowDecimals={false} tick={{ fill: INK2, fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" width={84} tick={{ fill: "#191919", fontSize: 13 }} axisLine={{ stroke: GRID }} tickLine={false} />
              <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={({ active, payload }) => active && payload?.length ? (
                <div className="tt"><div className="tt-title">{payload[0].payload.name} ({payload[0].payload.key})</div>
                  <div className="tt-row"><span>Instances</span><b>{payload[0].value}</b></div></div>) : null} />
              <Bar dataKey="value" fill={SERIES_1} radius={[0, 4, 4, 0]} maxBarSize={22}>
                <LabelList dataKey="value" position="right" fill="#191919" fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <div className="row between">
          <h3>Par type de pièce</h3>
          <button className="btn" onClick={() => setShowTable(!showTable)}>{showTable ? "Masquer" : "Voir"} les données journalières</button>
        </div>
        <table className="table">
          <thead><tr><th>Pièce</th><th className="num">Total</th>{ORDER.map((k) => <th key={k} className="num">{VERDICTS[k].short}</th>)}<th className="num">Taux de rejet</th></tr></thead>
          <tbody>
            {s.by_part_type.map((r) => (
              <tr key={r.part_type}><td>{r.part_type}</td><td className="num">{r.total}</td>
                {ORDER.map((k) => <td key={k} className="num">{r[k]}</td>)}
                <td className="num">{pct(r.NON_CONFORME / r.total)}</td></tr>
            ))}
            {!s.by_part_type.length && <tr><td colSpan={6} className="muted center">Aucune donnée.</td></tr>}
          </tbody>
        </table>
        {showTable && (
          <table className="table" style={{ marginTop: 16 }}>
            <thead><tr><th>Date</th><th className="num">Total</th>{ORDER.map((k) => <th key={k} className="num">{VERDICTS[k].short}</th>)}</tr></thead>
            <tbody>{s.daily.map((r) => (
              <tr key={r.date}><td>{r.date}</td><td className="num">{r.total}</td>{ORDER.map((k) => <td key={k} className="num">{r[k]}</td>)}</tr>
            ))}</tbody>
          </table>
        )}
      </div>
    </div>
  );
}
