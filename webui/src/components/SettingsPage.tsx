/** The full-page settings editor (`#/settings`): grouped descriptors from the
 *  server, common fields expanded / advanced collapsed, dirty tracking,
 *  PATCH to the overlay, server-side validation errors inline. Secrets are
 *  write-only: the UI shows whether one is set, never its value. */

import { useEffect, useMemo, useState } from "react";
import {
  getSettingsSurface,
  patchSettings,
  type SettingsField,
  type SettingsSurface,
} from "../api";
import { ToolVisibilityFields } from "./DisplayToggles";

export function SettingsPage({ onBack }: { onBack: () => void }) {
  const [surface, setSurface] = useState<SettingsSurface | null>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [advanced, setAdvanced] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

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

  const groups = useMemo(() => {
    if (!surface) return [];
    const byGroup = new Map<string, SettingsField[]>();
    for (const field of surface.fields) {
      byGroup.set(field.group, [...(byGroup.get(field.group) ?? []), field]);
    }
    return surface.groups
      .filter((group) => byGroup.has(group))
      .map((group) => ({ group, fields: byGroup.get(group) ?? [] }));
  }, [surface]);

  const dirty = Object.keys(draft).length > 0;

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
      <div className="settings-groups">
        <section className="settings-group" data-testid="settings-group-Appearance">
          <h3>Appearance</h3>
          <p className="settings-hint">
            Tool activity stays collapsed by default; these toggles open every card globally (per browser).
          </p>
          <ToolVisibilityFields />
        </section>
        {groups.map(({ group, fields }) => {
          const visible = fields.filter((field) => advanced || field.common);
          if (visible.length === 0) return null;
          return (
            <section key={group} className="settings-group" data-testid={`settings-group-${group}`}>
              <h3>{group}</h3>
              {visible.map((field) => (
                <FieldEditor
                  key={field.name}
                  field={field}
                  value={draft[field.name]}
                  onChange={(value) =>
                    setDraft((current) => {
                      const next = { ...current };
                      if (value === null) delete next[field.name];
                      else next[field.name] = value;
                      return next;
                    })
                  }
                />
              ))}
            </section>
          );
        })}
      </div>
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

  return (
    <div
      className={`settings-field ${edited ? "settings-field-dirty" : ""}`}
      data-testid="settings-field"
      data-field={field.name}
      data-source={field.source}
    >
      <label htmlFor={`setting-${field.name}`}>
        <span className="settings-label" data-testid="settings-field-label">
          {field.label}
        </span>
        {field.restart && (
          <span className="badge badge-restart" title="applies to the next run">
            next run
          </span>
        )}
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
      </label>
      {field.kind === "bool" ? (
        <select
          id={`setting-${field.name}`}
          data-testid={`settings-input-${field.name}`}
          value={current}
          onChange={(event) => onChange(event.target.value === "" ? null : event.target.value)}
        >
          <option value="" disabled>
            —
          </option>
          <option value="true">true</option>
          <option value="false">false</option>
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
          type={field.kind === "int" || field.kind === "float" ? "number" : "text"}
          data-testid={`settings-input-${field.name}`}
          value={current}
          onChange={(event) => onChange(event.target.value)}
        />
      )}
      {field.help && <p className="settings-help">{field.help}</p>}
    </div>
  );
}