import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import { VERDICTS } from "../constants";
import InspectionResult from "../components/InspectionResult";

export default function DetailPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const [insp, setInsp] = useState(null);
  const [error, setError] = useState(null);
  const [review, setReview] = useState({ review_status: "CONFORME", review_comment: "" });

  useEffect(() => { api.inspection(id).then(setInsp).catch((e) => setError(e.message)); }, [id]);

  const save = async (e) => {
    e.preventDefault();
    try { setInsp(await api.review(id, review)); } catch (err) { setError(err.message); }
  };
  const del = async () => {
    if (!confirm("Supprimer définitivement cette inspection ?")) return;
    await api.remove(id);
    nav("/history");
  };

  if (error) return <div className="page"><p className="error">{error}</p></div>;
  if (!insp) return <div className="page"><p className="muted">Chargement…</p></div>;
  return (
    <div className="page">
      <h1>Inspection <span className="mono small">{insp.id}</span></h1>
      <InspectionResult inspection={insp}>
        <form className="card" onSubmit={save}>
          <h3>Validation opérateur</h3>
          <p className="muted small">Décision finale après contrôle humain (prioritaire sur le verdict automatique dans les statistiques).</p>
          <select value={review.review_status} onChange={(e) => setReview({ ...review, review_status: e.target.value })}>
            {Object.entries(VERDICTS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
          </select>
          <textarea rows={2} placeholder="Commentaire" value={review.review_comment}
            onChange={(e) => setReview({ ...review, review_comment: e.target.value })} />
          <div className="row">
            <button className="btn primary">Enregistrer</button>
            <button type="button" className="btn danger" onClick={del}>Supprimer</button>
          </div>
        </form>
      </InspectionResult>
    </div>
  );
}
