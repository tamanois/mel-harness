/** Hash routes: `#/tasks/<id>`, `#/settings`, `#/settings?field=<name>`,
 *  `#/health`, `#/dependencies`; a bare `#/` is the new-task draft. Routes live in
 *  the hash so a reload (or a shared deep link) restores the view without any
 *  server-side routing. */

import { useEffect, useState } from "react";

export type Route =
  | { name: "task"; taskId: string }
  | { name: "new" }
  | { name: "settings"; field: string }
  | { name: "health" }
  | { name: "dependencies" }
  | { name: "jobs" };

export function parseHash(hash: string): Route {
  const clean = hash.replace(/^#\/?/, "");
  const [headAndQuery] = clean.split("/");
  const [head, query] = headAndQuery.split("?");
  const params = new URLSearchParams(query ?? "");
  const rest = clean.slice(headAndQuery.length).split("/").filter(Boolean);
  if (head === "settings") {
    return { name: "settings", field: params.get("field") ?? "" };
  }
  if (head === "health") return { name: "health" };
  if (head === "dependencies") return { name: "dependencies" };
  if (head === "jobs") return { name: "jobs" };
  if (head === "tasks" && rest.length > 0 && rest[0]) {
    return { name: "task", taskId: decodeURIComponent(rest[0]) };
  }
  return { name: "new" };
}

export function routeToHash(route: Route): string {
  switch (route.name) {
    case "task":
      return `#/tasks/${encodeURIComponent(route.taskId)}`;
    case "settings":
      return "#/settings";
    case "health":
      return "#/health";
    case "dependencies":
      return "#/dependencies";
    case "jobs":
      return "#/jobs";
    case "new":
      return "#/";
  }
}

export function navigate(route: Route): void {
  const hash = routeToHash(route);
  if (window.location.hash !== hash) window.location.hash = hash;
}

/** Subscribe to hash changes; the returned route always reflects the URL. */
export function useRoute(): [Route, (route: Route) => void] {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return [route, navigate];
}