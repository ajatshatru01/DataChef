export function CornerMarks({ active = false, colorVar = "var(--sec-ingestion)" }: { active?: boolean; colorVar?: string }) {
  const color = active ? colorVar : "var(--ink-faint)";
  const common =
    "pointer-events-none absolute w-[9px] h-[9px] transition-colors duration-200 z-10";

  const Cross = ({ pos }: { pos: string }) => (
    <span className={`${common} ${pos}`} aria-hidden="true" style={{ color }}>
      <svg width="9" height="9" viewBox="0 0 9 9" fill="none">
        <path d="M4.5 0V9M0 4.5H9" stroke="currentColor" strokeWidth="1" />
      </svg>
    </span>
  );

  return (
    <>
      <Cross pos="-top-[4.5px] -left-[4.5px]" />
      <Cross pos="-top-[4.5px] -right-[4.5px]" />
      <Cross pos="-bottom-[4.5px] -left-[4.5px]" />
      <Cross pos="-bottom-[4.5px] -right-[4.5px]" />
    </>
  );
}
