/** Preview classification for workspace files: only whitelisted raster images
 *  are rendered inline by the preview modal; everything else opens as text or
 *  falls back to a download notice. SVG is deliberately excluded (XML/script). */

const IMAGE_EXTENSIONS = new Set([
  "png",
  "jpg",
  "jpeg",
  "gif",
  "webp",
  "bmp",
  "avif",
  "ico",
]);

export function isImagePath(path: string): boolean {
  const name = path.split("/").pop() ?? path;
  const dot = name.lastIndexOf(".");
  if (dot < 0) return false;
  return IMAGE_EXTENSIONS.has(name.slice(dot + 1).toLowerCase());
}
