import { lazy, Suspense } from "react";
import { MagnifyingGlass } from "@phosphor-icons/react";
import { ErrorBoundary } from "../ui/ErrorBoundary";

const MagnifierIcon3D = lazy(() => import("./MagnifierIcon3D").then(module => ({
  default: module.MagnifierIcon3D,
})));

export function BrandMark({ hovered = false }: { hovered?: boolean }) {
  const icon = <MagnifyingGlass size={34} aria-hidden="true" />;
  return (
    <div className="flex items-center gap-2 select-none">
      <ErrorBoundary fallback={icon}>
        <Suspense fallback={icon}>
          <MagnifierIcon3D size={34} hovered={hovered} />
        </Suspense>
      </ErrorBoundary>
      <span className="font-[family-name:var(--font-serif)] text-[21px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] leading-none">
        DataChef
      </span>
    </div>
  );
}
