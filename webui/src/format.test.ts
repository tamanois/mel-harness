import { describe, expect, it } from "vitest";
import { formatDuration, formatElapsed, formatUsage } from "./format";

describe("formatDuration", () => {
  it("formats milliseconds, seconds, minutes and hours", () => {
    expect(formatDuration(0.412)).toBe("412ms");
    expect(formatDuration(4.7)).toBe("4.7s");
    expect(formatDuration(123.5)).toBe("2m04s");
    expect(formatDuration(3900)).toBe("1h05m");
  });
  it("returns ? for invalid input", () => {
    expect(formatDuration(Number.NaN)).toBe("?");
    expect(formatDuration(-1)).toBe("?");
  });
});

describe("formatElapsed", () => {
  it("maps ms to a duration and an empty string for nothing", () => {
    expect(formatElapsed(4700)).toBe("4.7s");
    expect(formatElapsed(null)).toBe("");
    expect(formatElapsed(0)).toBe("");
  });
});

describe("formatUsage", () => {
  it("renders numbers and ? for missing", () => {
    expect(formatUsage({ prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 })).toBe(
      "prompt=10 completion=2 total=12",
    );
    expect(formatUsage({ prompt_tokens: null, completion_tokens: null, total_tokens: null })).toBe(
      "prompt=? completion=? total=?",
    );
  });
});
