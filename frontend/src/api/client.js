// Thin client for the AutoInspect FastAPI backend.
const BASE = (import.meta.env.VITE_API_URL || "") + "/api/v1";

export const url = (path) => (path?.startsWith("http") ? path : (import.meta.env.VITE_API_URL || "") + path);

async function req(path, opts = {}) {
  const r = await fetch(BASE + path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {}
    throw new Error(msg);
  }
  return r.status === 204 ? null : r.json();
}

const qs = (params) => {
  const p = new URLSearchParams();
  Object.entries(params || {}).forEach(([k, v]) => v !== "" && v != null && p.set(k, v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: () => req("/health"),
  modelInfo: () => req("/model/info"),
  inspect: (file, meta = {}) => {
    const fd = new FormData();
    fd.append("file", file);
    Object.entries(meta).forEach(([k, v]) => v !== "" && v != null && fd.append(k, v));
    return req("/inspect", { method: "POST", body: fd });
  },
  inspections: (params) => req("/inspections" + qs(params)),
  inspection: (id) => req(`/inspections/${id}`),
  review: (id, body) =>
    req(`/inspections/${id}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  remove: (id) => req(`/inspections/${id}`, { method: "DELETE" }),
  statistics: (params) => req("/statistics" + qs(params)),
};
