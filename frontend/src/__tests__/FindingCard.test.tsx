import { describe, expect, it } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { FindingCard } from "../components/finding/FindingCard";
import { createMockConversationalFinding } from "../lib/mockData";
import { useAppStore } from "../store/useAppStore";

describe("FindingCard", () => {
  it("renders serif finding, verified claims chips, and opens evidence drawer on click", () => {
    const finding = createMockConversationalFinding("Compare sales across categories", "sess-1");
    render(<FindingCard finding={finding} figureIndex={1} />);

    expect(screen.getByText("FIG. 01")).toBeInTheDocument();
    expect(screen.getByText("Compare sales across categories")).toBeInTheDocument();

    const chip = screen.getByText(/mean_electronics/i).closest("button");
    expect(chip).not.toBeNull();
    fireEvent.click(chip!);

    const drawerState = useAppStore.getState().evidenceDrawer;
    expect(drawerState.open).toBe(true);
    expect(drawerState.selectedCallId).toBe("call_grp_01");
  });
});
