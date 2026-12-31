import { describe, expect, it } from "vitest";
import { isImagePath } from "./filePreview";

describe("isImagePath", () => {
  it("recognizes whitelisted raster image extensions case-insensitively", () => {
    expect(isImagePath("photo.png")).toBe(true);
    expect(isImagePath("dir/scan.JPEG")).toBe(true);
    expect(isImagePath("a/b/chart.webp")).toBe(true);
    expect(isImagePath("icon.ico")).toBe(true);
    expect(isImagePath("anim.avif")).toBe(true);
  });

  it("keeps text, svg, and extensionless paths out of inline image preview", () => {
    expect(isImagePath("notes.txt")).toBe(false);
    expect(isImagePath("diagram.svg")).toBe(false);
    expect(isImagePath("README")).toBe(false);
    expect(isImagePath("archive.tar.gz")).toBe(false);
  });
});
