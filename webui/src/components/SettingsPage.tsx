/** The full-page settings editor (`#/settings`): a left category nav, an
 *  Essential surface with an Advanced toggle, a lightweight search, collapsible
 *  explanation tips per field and per dropdown option, and PATCH-to-overlay
 *  dirty tracking with server-side validation errors inline. Deep links
 *  (`#/settings?field=<name>`) select the field's group, enable Advanced, and
 *  focus its input. Secrets are write-only: the UI shows whether one is set,
 *  never its value. */

import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  getSettingsSurface,
  patchSettings,
  type SettingsField,
  type SettingsSurface,
} from "../api";
import { ToolVisibilityFields } from "./DisplayToggles";

export function SettingsPage({
  onBack,
  focusField = "",
}: {
  onBack: () => void;
  /** Field name from a `#/settings?field=<name>` deep link. */
  focusField?: string;
}) {
  const [surface, setSurface] = useState<SettingsSurface | null>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [advanced, setAdvanced] = useState(false);
  const [group, setGroup] = useState("");
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let live = true;
    getSettingsSurface()
      .then((loaded) => {
        if (!live) return;
        setSurface(loaded);
        setDraft({});
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
    return () => {
      live = false;
    };
  }, []);

  const navGroups = useMemo(() => {
    if (!surface) return [];
    const present = new Set(surface.fields.map((field) => field.group));
    return surface.groups.filter((entry) => present.has(entry));
  }, [surface]);

  // Start on the deep-linked field's group (or the first one).
  useEffect(() => {
    if (!surface || group) return;
    const target = focusField
      ? surface.fields.find((field) => field.name === focusField)
      : undefined;
    setGroup(target?.group ?? navGroups[0] ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [surface, navGroups]);

  /** Land on a deep-linked field: its group, Advanced on if hidden, focus. */
  useEffect(() => {
    if (!surface || !focusField) return;
    const target = surface.fields.find((field) => field.name === focusField);
    if (!target) return;
    setGroup(target.group);
    if (!target.common) setAdvanced(true);
    // Drop the one-shot query from the hash so a reload does not re-steal focus.
    if (window.location.hash.includes("field=")) {
      window.history.replaceState(null, "", "#/settings");
    }
    window.setTimeout(() => {
      const node = document.getElementById(`setting-${focusField}`);
      node?.scrollIntoView({ block: "center" });
      node?.focus();
    }, 50);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [surface, focusField]);

  const query = search.trim().toLowerCase();
  const groupFields = (surface?.fields ?? []).filter((f) => f.group === group);
  const visible = groupFields.filter((field) => {
    if (query) {
      const haystack = `${field.name} ${field.label} ${field.section ?? ""} ${field.help}`.toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return advanced || field.common || Boolean(query);
  });
  // Sub-headings inside the group, in first-seen order (field order preserved).
  const sections: Array<{ section: string; fields: SettingsField[] }> = [];
  for (const field of visible) {
    const key = field.section ?? "";
    const existing = sections.find((entry) => entry.section === key);
    if (existing) existing.fields.push(field);
    else sections.push({ section: key, fields: [field] });
  }
  const hiddenCount =
    query !== ""
      ? groupFields.filter((field) => !fieldMatchesQuery(field, query)).length
      : groupFields.filter((field) => !advanced && !field.common).length;

  const dirty = Object.keys(draft).length > 0;

  function onSearchKey(event: ReactKeyboardEvent<HTMLInputElement>) {
    if (event.key !== "Enter") return;
    event.preventDefault();
    const first = visible[0];
    if (!first) return;
    document.getElementById(`setting-${first.name}`)?.focus();
  }

  async function save() {
    if (!dirty || busy) return;
    setBusy(true);
    setError("");
    setSaved(false);
    try {
      const values: Record<string, unknown> = { ...draft };
      const result = await patchSettings(values);
      setSurface((current) => (current ? { ...current, overlay_active: true } : current));
      setDraft({});
      setSaved(true);
      // Fold the server's echoed values back in as the new baseline.
      if (result.fields) {
        setSurface((current) =>
          current ? { ...current, fields: result.fields } : current,
        );
      }
      window.setTimeout(() => setSaved(false), 2500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  if (!surface) {
    return (
      <div className="settings-page" data-testid="settings-page">
        {error ? (
          <p className="error-banner" data-testid="settings-error">
            {error}
          </p>
        ) : (
          <p>loading settings…</p>
        )}
      </div>
    );
  }

  return (
    <div className="settings-page" data-testid="settings-page">
      <header className="settings-head">
        <button type="button" className="link" data-testid="settings-back" onClick={onBack}>
          ← back
        </button>
        <h2>Settings</h2>
        <input
          type="search"
          className="settings-search"
          placeholder="search settings…"
          aria-label="search settings"
          data-testid="settings-search"
          ref={searchRef}
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          onKeyDown={onSearchKey}
        />
        <label className="settings-advanced-toggle">
          <input
            type="checkbox"
            data-testid="settings-advanced-toggle"
            checked={advanced}
            onChange={(event) => setAdvanced(event.target.checked)}
          />
          show advanced
        </label>
        <span className="settings-overlay-note" data-testid="settings-overlay-note">
          saved to {surface.overlay_path.split("/").pop()}
          {surface.overlay_active ? " (active)" : ""}
        </span>
        <span className="settings-head-actions">
          {saved && (
            <span className="settings-saved" data-testid="settings-saved">
              saved ✓
            </span>
          )}
          {dirty && (
            <button type="button" data-testid="settings-discard" onClick={() => setDraft({})}>
              discard
            </button>
          )}
          <button
            type="button"
            className="primary"
            data-testid="settings-save"
            disabled={!dirty || busy}
            onClick={() => void save()}
          >
            {busy ? "saving…" : "save changes"}
          </button>
        </span>
      </header>
      {error && (
        <p className="error-banner" data-testid="settings-error">
          {error}
        </p>
      )}
      <div className="settings-layout">
        <nav className="settings-nav" aria-label="settings categories">
          <button
            type="button"
            className={group === "" ? "settings-nav-active" : undefined}
            data-testid="settings-nav-Appearance"
            onClick={() => {
              setGroup("");
              setSearch("");
            }}
          >
            Appearance
          </button>
          {navGroups.map((entry) => (
            <button
              key={entry}
              type="button"
              className={group === entry ? "settings-nav-active" : undefined}
              data-testid={`settings-nav-${entry}`}
              onClick={() => {
                setGroup(entry);
                setSearch("");
              }}
            >
              {entry}
            </button>
          ))}
        </nav>
        <div data-testid="settings-group-Appearance" hidden={group !== ""}>
          <div className="settings-group" data-testid="settings-group-Appearance">
            <h3>Appearance</h3>
            <p className="settings-hint">
              Tool activity stays collapsed by default; these toggles open every card globally (per browser).
            </p>
            <ToolVisibilityFields />
          </div>
        </div>
        {navGroups.map((entry) => {
          if (entry !== group) return null;
          return (
            <section
              key={entry}
              className="settings-group"
              data-testid={`settings-group-${entry}`}
            >
              <h3>{entry}</h3>
              {query !== "" && (
                <p className="settings-hint" data-testid="settings-search-count">
                  {visible.length} match{visible.length === 1 ? "" : "es"} in {entry}
                </p>
              )}
              {query === "" && !advanced && hiddenCount > 0 && (
                <p className="settings-hint" data-testid="settings-advanced-count">
                  {hiddenCount} advanced setting{hiddenCount === 1 ? "" : "s"} hidden
                </p>
              )}
              {sections.map(({ section, fields }) => (
                <div className="settings-section-group" key={section || "_"}>
                  {section && (
                    <h4
                      className="settings-section"
                      data-testid={`settings-section-${section}`}
                    >
                      {section}
                    </h4>
                  )}
                  {fields.map((field) => (
                    <FieldEditor
                      key={field.name}
                      field={field}
                      value={draft[field.name]}
                      onChange={(next) =>
                        setDraft((current) => {
                          const updated = { ...current };
                          if (next === null) delete updated[field.name];
                          else updated[field.name] = next;
                          return updated;
                        })
                      }
                    />
                  ))}
                </div>
              ))}
            </section>
          );
        })}
      </div>
    </div>
  );
}

function fieldMatchesQuery(field: SettingsField, query: string): boolean {
  return `${field.name} ${field.label} ${field.section ?? ""} ${field.help}`
    .toLowerCase()
    .includes(query);
}

/** Label for a bool field's current value, including the tri-state wording. */
function boolLabel(field: SettingsField, value: string): string {
  if (field.nullable && value === "") return "provider default";
  if (value === "true") return "on";
  if (value === "false") return "off";
  return String(value ?? "");
}

/** The info icon beside a field's label: an "i" in a circle, with the help
 *  text in a tooltip on hover/focus (click pins it open for touch). */
function FieldTip({ field }: { field: SettingsField }) {
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  if (!field.help) return null;
  const shown = hovered || pinned;
  const tipId = `tip-${field.name}`;
  return (
    <span
      className="settings-tip"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        type="button"
        className="settings-info"
        aria-label={`About ${field.label}`}
        aria-describedby={shown ? tipId : undefined}
        aria-expanded={pinned}
        data-testid={`settings-help-${field.name}`}
        onFocus={() => setHovered(true)}
        onBlur={() => setHovered(false)}
        onClick={() => setPinned((current) => !current)}
        onKeyDown={(event) => {
          if (event.key === "Escape") setPinned(false);
        }}
      >
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false">
          <circle cx="8" cy="8" r="6.6" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <path d="M8 7v4.2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          <circle cx="8" cy="4.8" r="0.9" fill="currentColor" />
        </svg>
      </button>
      {shown && (
        <span
          className="settings-tooltip"
          role="tooltip"
          id={tipId}
          data-testid={`settings-help-body-${field.name}`}
        >
          {field.help}
        </span>
      )}
    </span>
  );
}

const BOOL_OPTION_HELP: Record<string, string> = {
  "": "The setting is not sent; the provider or the built-in default decides.",
  true: "Turned on.",
  false: "Turned off.",
};

/** What the current control value means, plus every option's meaning. */
function OptionHelp({
  field,
  current,
}: {
  field: SettingsField;
  current: string;
}) {
  const meanings: Record<string, string> =
    field.kind === "choice"
      ? field.option_help
      : field.kind === "bool"
        ? field.nullable
          ? BOOL_OPTION_HELP
          : { true: "Turned on.", false: "Turned off." }
        : {};
  const explanation = meanings[current];
  const entries = Object.entries(meanings);
  const [expanded, setExpanded] = useState(false);
  if (!explanation) return null;
  return (
    <div className="settings-option-help">
      <p data-testid={`settings-option-help-${field.name}`}>{explanation}</p>
      {entries.length > 1 && (
        <>
          <button
            type="button"
            className="link"
            aria-expanded={expanded}
            data-testid={`settings-option-help-list-${field.name}`}
            onClick={() => setExpanded((open) => !open)}
          >
            {expanded ? "hide all options" : "all options"}
          </button>
          {expanded && (
            <dl className="settings-option-list">
              {entries.map(([value, text]) => (
                <div key={value}>
                  <dt>{value === "" ? "provider default" : value}</dt>
                  <dd>{text}</dd>
                </div>
              ))}
            </dl>
          )}
        </>
      )}
    </div>
  );
}

function FieldEditor({
  field,
  value,
  onChange,
}: {
  field: SettingsField;
  /** The pending draft value, or undefined when untouched. */
  value: string | undefined;
  onChange: (value: string | null) => void;
}) {
  const edited = value !== undefined;
  const current = edited ? value : field.kind === "secret" ? "" : String(field.value ?? "");

  const numeric = field.kind === "int" || field.kind === "float";
  return (
    <div
      className={`settings-field ${edited ? "settings-field-dirty" : ""}`}
      data-testid="settings-field"
      data-field={field.name}
      data-common={field.common ? "true" : "false"}
      data-source={field.source}
    >
      <label htmlFor={`setting-${field.name}`}>
        <span className="settings-label" data-testid="settings-field-label">
          {field.label}
        </span>
        {field.source === "overlay" && (
          <span className="badge badge-overlay" title="set in the web overlay">
            overlay
          </span>
        )}
        {field.source === "env" && (
          <span className="badge badge-env" title="set by environment / .env">
            env
          </span>
        )}
        {field.restart && (
          <span className="badge badge-restart" title="bind the server again — a full restart is required">
            server restart
          </span>
        )}
      </label>
      <FieldTip field={field} />
      {field.kind === "bool" ? (
        <select
          id={`setting-${field.name}`}
          data-testid={`settings-input-${field.name}`}
          value={current}
          onChange={(event) => {
            const next = event.target.value;
            onChange(next === "" ? null : next);
          }}
        >
          {field.nullable && (
            <option value="">{field.label}: provider default</option>
          )}
          <option value="true">{field.nullable ? "true" : boolLabel(field, "true")}</option>
          <option value="false">{field.nullable ? "false" : boolLabel(field, "false")}</option>
        </select>
      ) : field.kind === "choice" ? (
        <select
          id={`setting-${field.name}`}
          data-testid={`settings-input-${field.name}`}
          value={current}
          onChange={(event) => onChange(event.target.value)}
        >
          {field.options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      ) : field.kind === "secret" ? (
        <span className="settings-secret" data-testid={`settings-secret-${field.name}`}>
          {field.value_set ? (
            <>
              set
              <input
                id={`setting-${field.name}`}
                type="password"
                placeholder="replace…"
                autoComplete="off"
                data-testid={`settings-input-${field.name}`}
                value={current}
                onChange={(event) => onChange(event.target.value)}
              />
            </>
          ) : (
            <>
              not set
              <input
                id={`setting-${field.name}`}
                type="password"
                placeholder="set…"
                autoComplete="off"
                data-testid={`settings-input-${field.name}`}
                value={current}
                onChange={(event) => onChange(event.target.value)}
              />
            </>
          )}
        </span>
      ) : (
        <input
          id={`setting-${field.name}`}
          type={numeric ? "number" : "text"}
          data-testid={`settings-input-${field.name}`}
          value={current}
          min={field.min ?? undefined}
          max={field.max ?? undefined}
          step={field.step ?? (field.kind === "float" ? "any" : undefined)}
          onChange={(event) => onChange(event.target.value)}
        />
      )}
      <OptionHelp field={field} current={current} />
    </div>
  );
}
