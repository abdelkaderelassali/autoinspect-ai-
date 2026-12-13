import { VERDICTS } from "../constants";

export default function VerdictBadge({ verdict, large = false, short = false }) {
  const v = VERDICTS[verdict] || { label: verdict, icon: "?", cls: "neutral" };
  return (
    <span className={`badge badge-${v.cls} ${large ? "badge-lg" : ""}`}>
      <span className="badge-icon" aria-hidden>{v.icon}</span>
      {short ? v.short : v.label}
    </span>
  );
}
