import { FocusTrap } from "focus-trap-react";
import type { ReactNode } from "react";

// Each layer owns Escape. Nested traps pause and restore the previous layer.
export function DialogFocus({ children, close }: { children: ReactNode; close: () => void }) {
  return (
    <FocusTrap focusTrapOptions={{
      escapeDeactivates: false,
      tabbableOptions: import.meta.env.MODE === "test" ? { displayCheck: "none" } : {},
    }}>
      <div onKeyDown={event => {
        if (event.key === "Escape") {
          event.stopPropagation();
          close();
        }
      }}>
        {children}
      </div>
    </FocusTrap>
  );
}
