import { afterEach, describe, expect, it, vi } from "vitest";
import { copyText } from "./clipboard";

function setClipboard(value: unknown) {
  Object.defineProperty(navigator, "clipboard", { value, configurable: true });
}

function setExecCommand(value: unknown) {
  Object.defineProperty(document, "execCommand", { value, configurable: true });
}

afterEach(() => {
  // @ts-expect-error - the test installs the clipboard itself
  delete navigator.clipboard;
  // @ts-expect-error - the test installs the legacy copy command
  delete document.execCommand;
  document.body.innerHTML = "";
});

describe("copyText", () => {
  it("uses the async clipboard API when it is available", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    setClipboard({ writeText });
    await expect(copyText("hello")).resolves.toBe(true);
    expect(writeText).toHaveBeenCalledWith("hello");
  });

  it("falls back to execCommand when navigator.clipboard is unavailable", async () => {
    setClipboard(undefined);
    let copied = "";
    const execCommand = vi.fn((command: string) => {
      copied = (document.querySelector("textarea") as HTMLTextAreaElement | null)?.value ?? "";
      return command === "copy";
    });
    setExecCommand(execCommand);
    await expect(copyText("raw markdown")).resolves.toBe(true);
    expect(execCommand).toHaveBeenCalledWith("copy");
    expect(copied).toBe("raw markdown");
    expect(document.querySelector("textarea")).toBeNull();
  });

  it("falls back when clipboard.writeText rejects", async () => {
    setClipboard({ writeText: vi.fn().mockRejectedValue(new Error("denied")) });
    const execCommand = vi.fn(() => true);
    setExecCommand(execCommand);
    await expect(copyText("text")).resolves.toBe(true);
    expect(execCommand).toHaveBeenCalledWith("copy");
  });

  it("reports failure when the legacy copy command fails", async () => {
    setClipboard(undefined);
    setExecCommand(vi.fn(() => false));
    await expect(copyText("text")).resolves.toBe(false);
    expect(document.querySelector("textarea")).toBeNull();
  });

  it("reports failure when no copy mechanism exists", async () => {
    setClipboard(undefined);
    setExecCommand(undefined);
    await expect(copyText("text")).resolves.toBe(false);
  });
});
