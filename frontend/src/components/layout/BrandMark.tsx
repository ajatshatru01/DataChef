import { MagnifierIcon3D } from "./MagnifierIcon3D";

export function BrandMark({ hovered = false }: { hovered?: boolean }) {
  return (
    <div className="flex items-center gap-2 select-none">
      <MagnifierIcon3D size={34} hovered={hovered} />
      <span className="font-[family-name:var(--font-serif)] text-[21px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] leading-none">
        DataChef
      </span>
    </div>
  );
}
