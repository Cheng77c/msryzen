import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useSkillPicker } from "./use-skill-picker";

function Harness({ workspace = null as string | null, onSend = () => {} }) {
  const [value, setValue] = useState("");
  const picker = useSkillPicker({ value, setValue, workspace });
  return (
    <form className="relative">
      {picker.menu}
      <textarea
        aria-label="message"
        ref={picker.textareaRef}
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          picker.onCaretChange(e);
        }}
        onSelect={picker.onCaretChange}
        onKeyDown={(e) => {
          if (picker.handleKeyDown(e)) return;
          if (e.key === "Enter") onSend();
        }}
      />
    </form>
  );
}

const fetchMock = vi.fn(async () => ({
  ok: true,
  json: async () => ({
    skills: [
      { name: "tool:toppic", description: "TopPIC metrics", scope: "seed", implicit: true },
      { name: "tool:topfd", description: "TopFD", scope: "seed", implicit: true },
      { name: "histone-td", description: "组蛋白", scope: "seed", implicit: true },
    ],
  }),
}));

beforeEach(() => {
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
  fetchMock.mockClear();
});

function type(text: string) {
  const box = screen.getByLabelText("message") as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: text, selectionStart: text.length } });
  return box;
}

describe("useSkillPicker", () => {
  it("asks for the shipped skills, whatever the workspace", async () => {
    render(<Harness workspace="/data/ws1" />);
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith("/api/skills", { cache: "no-store" }),
    );
  });

  it("opens while a /name is typed and filters by it", async () => {
    render(<Harness />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    type("/top");
    const options = await screen.findAllByRole("option");
    expect(options.map((o) => o.textContent)).toEqual([
      expect.stringContaining("/tool:topfd"),
      expect.stringContaining("/tool:toppic"),
    ]);
  });

  it("Enter inserts the highlighted skill instead of sending", async () => {
    const onSend = vi.fn();
    render(<Harness onSend={onSend} />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const box = type("/topp");
    await screen.findByRole("option");
    fireEvent.keyDown(box, { key: "Enter" });
    expect(box.value).toBe("/tool:toppic ");
    expect(onSend).not.toHaveBeenCalled();
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("keeps the list open while typing /tool:<id> and inserts /tool:<id>", async () => {
    render(<Harness />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const box = type("/tool:topf");
    const options = await screen.findAllByRole("option");
    expect(options.map((o) => o.textContent)).toEqual([expect.stringContaining("/tool:topfd")]);
    fireEvent.keyDown(box, { key: "Enter" });
    expect(box.value).toBe("/tool:topfd ");
  });

  it("Esc closes the list and Enter sends again", async () => {
    const onSend = vi.fn();
    render(<Harness onSend={onSend} />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const box = type("/top");
    await screen.findByRole("listbox");
    fireEvent.keyDown(box, { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).toHaveBeenCalledOnce();
  });

  it("stays closed for paths", async () => {
    render(<Harness />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    type("see /data/top");
    expect(screen.queryByRole("listbox")).toBeNull();
  });
});
