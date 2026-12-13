export const VERDICTS = {
  CONFORME: { label: "Conforme", short: "Accepté", icon: "✓", cls: "good" },
  NON_CONFORME: { label: "Non conforme", short: "Rejeté", icon: "✕", cls: "critical" },
  MANUAL_REVIEW: { label: "Inspection manuelle requise", short: "Revue", icon: "!", cls: "warning" },
};

export const CLASSES = {
  dent: { fr: "Bosse", color: "#2a8ceb" },
  scratch: { fr: "Rayure", color: "#fac83c" },
  crack: { fr: "Fissure", color: "#e62828" },
  paint_flaking: { fr: "Écaillage", color: "#dc5ac8" },
  corrosion: { fr: "Rouille", color: "#be691e" },
};

export const PART_TYPES = ["portière", "capot", "aile", "pare-chocs", "hayon", "toit"];

// Status palette (dataviz reference: good / serious / critical)
export const STATUS_COLORS = { CONFORME: "#0aac23", MANUAL_REVIEW: "#f18a59", NON_CONFORME: "#dc3c3d" };
export const SERIES_1 = "#257de0";

export const fmtDate = (d) =>
  new Date(d.endsWith("Z") ? d : d + "Z").toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "medium" });
export const pct = (v) => `${(v * 100).toFixed(1)} %`;
