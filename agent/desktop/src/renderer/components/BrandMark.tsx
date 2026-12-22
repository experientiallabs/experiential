import logo from "../../../assets/experiential.svg";

/** The original Experiential logo, shared with the application icon. */
export function BrandMark({ className = "h-5 w-5" }: { className?: string }) {
  return <img src={logo} alt="Experiential" className={`brand-mark shrink-0 ${className}`} />;
}
