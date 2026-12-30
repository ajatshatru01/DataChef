import { lazy, Suspense } from "react";

const MagnifierIcon3D = lazy(() => import("./MagnifierIcon3D").then(module => ({
  default: module.MagnifierIcon3D,
})));

export function BrandMark({ hovered = false }: { hovered?: boolean }) {
  return (
    <div className="flex items-center gap-2 select-none">
      <Suspense fallback={<span className="w-[34px] h-[34px]" />}>
        <MagnifierIcon3D size={34} hovered={hovered} />
      </Suspense>
      <span className="font-[family-name:var(--font-serif)] text-[21px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] leading-none">
        DataChef
      </span>
    </div>
  );
}
