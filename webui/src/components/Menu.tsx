/** A positioned popover menu shell: click-outside and Esc close it. */

import { useEffect, useRef, type ReactNode } from "react";

export interface MenuItem {
  label: string;
  onSelect: () => void;
  danger?: boolean;
  disabled?: boolean;
}

export function Menu({
  items,
  onClose,
  testId = "menu",
  placement = "up",
  children,
}: {
  items: MenuItem[];
  onClose: () => void;
  testId?: string;
  /** "up" anchors above the trigger (sidebar footer); "down" below (header). */
  placement?: "up" | "down";
  /** Optional extra content (custom rows) above the plain items. */
  children?: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function onKey(event: globalThis.KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    function onClick(event: MouseEvent) {
      if (ref.current && !ref.current.contains(event.target as Node)) onClose();
    }
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onClick);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onClick);
    };
  }, [onClose]);

  return (
    <div
      ref={ref}
      className={`menu menu-${placement}`}
      role="menu"
      data-testid={testId}
    >
      {children}
      {items.map((item) => (
        <button
          key={item.label}
          type="button"
          role="menuitem"
          className={item.danger ? "menu-item menu-item-danger" : "menu-item"}
          data-testid={`menu-item-${item.label}`}
          disabled={item.disabled}
          onClick={() => {
            onClose();
            item.onSelect();
          }}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}