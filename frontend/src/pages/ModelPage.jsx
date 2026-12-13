import { useEffect, useState } from "react";
import { api } from "../api/client";

export default function ModelPage() {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.modelInfo().then(setInfo).catch((e) => setError(e.message)); }, []);
  if (error) return <div className="page"><p className="error">{error}</p></div>;
  if (!info) return <div className="page"><p className="muted">Chargement…</p></div>;
  const s = info.segmentation;
  return (
    <div className="page">
      <h1>Modèles & configuration</h1>
      {!s.fine_tuned && (
        <div className="alert">
          ⚠ Aucun modèle fine-tuné trouvé : le modèle COCO générique <code>{s.weights.split("/").pop()}</code> est
          utilisé, il ne détecte pas les classes de défauts. Entraînez le modèle (<code>ml/scripts/train.py</code>) puis
          copiez-le dans <code>weights/autoinspect-seg.pt</code>.
        </div>
      )}
      {!info.patchcore.available && (
        <div className="alert">
          ⚠ Banque mémoire PatchCore absente : module d'anomalies désactivé (<code>ml/scripts/fit_patchcore.py</code>).
        </div>
      )}
      <div className="grid-3">
        <div className="card"><h3>Segmentation YOLO</h3><pre>{JSON.stringify(s, null, 2)}</pre></div>
        <div className="card"><h3>PatchCore</h3><pre>{JSON.stringify(info.patchcore, null, 2)}</pre></div>
        <div className="card"><h3>XAI & moteur de décision</h3><pre>{JSON.stringify({ xai: info.xai, decision: info.decision }, null, 2)}</pre></div>
      </div>
    </div>
  );
}
