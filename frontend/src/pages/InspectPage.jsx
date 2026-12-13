import { useCallback, useState } from "react";
import { api } from "../api/client";
import { PART_TYPES } from "../constants";
import InspectionResult from "../components/InspectionResult";

export default function InspectPage() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [meta, setMeta] = useState({ part_type: "", part_reference: "", operator: "", xai_method: "layercam" });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [drag, setDrag] = useState(false);

  const pick = useCallback((f) => {
    if (!f) return;
    setFile(f);
    setResult(null);
    setError(null);
    setPreview((old) => { old && URL.revokeObjectURL(old); return URL.createObjectURL(f); });
  }, []);

  const submit = async (e) => {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await api.inspect(file, meta));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const set = (k) => (e) => setMeta({ ...meta, [k]: e.target.value });

  return (
    <div className="page">
      <h1>Nouvelle inspection</h1>
      <form className="card inspect-form" onSubmit={submit}>
        <label
          className={`dropzone ${drag ? "drag" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
        >
          <input type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files[0])} />
          {preview ? <img src={preview} alt="aperçu" /> : (
            <span>Déposez une image de pièce de carrosserie<br /><small>ou cliquez pour parcourir (JPEG, PNG…)</small></span>
          )}
        </label>
        <div className="fields">
          <label>Type de pièce
            <select value={meta.part_type} onChange={set("part_type")}>
              <option value="">—</option>
              {PART_TYPES.map((p) => <option key={p}>{p}</option>)}
            </select>
          </label>
          <label>Référence pièce<input value={meta.part_reference} onChange={set("part_reference")} placeholder="ex. CAP-2026-0042" /></label>
          <label>Opérateur<input value={meta.operator} onChange={set("operator")} /></label>
          <label>Méthode XAI
            <select value={meta.xai_method} onChange={set("xai_method")}>
              <option value="layercam">LayerCAM</option>
              <option value="gradcam">Grad-CAM</option>
              <option value="eigencam">EigenCAM</option>
            </select>
          </label>
          <button className="btn primary" disabled={!file || loading}>
            {loading ? "Analyse en cours…" : "Lancer l'inspection"}
          </button>
          {error && <p className="error">{error}</p>}
        </div>
      </form>
      {result && <InspectionResult inspection={result} />}
    </div>
  );
}
