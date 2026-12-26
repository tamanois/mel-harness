import "@testing-library/jest-dom/vitest";

// jsdom lacks the layout API the chat and logs panels use for auto-scroll.
if (!("scrollIntoView" in Element.prototype)) {
  Object.defineProperty(Element.prototype, "scrollIntoView", {
    value: () => undefined,
    writable: true,
    configurable: true,
  });
}
