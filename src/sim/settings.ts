// Settings files: the parameters of a lamp without its fields, to start a fresh run from.
// Plain JSON: { format: 'lava-lamp-settings', version: 1, name, notes, params: { ...SimParams } }.
import { DEFAULTS, type SimParams } from './physics';

export const SETTINGS_FORMAT = 'lava-lamp-settings';
export const SETTINGS_VERSION = 1;

export interface LampSettings { name: string; notes?: string; params: Partial<SimParams> }

// parameters a file may set: everything in DEFAULTS, and the wax's own starting temperature
const OPTIONAL: (keyof SimParams)[] = ['TinitWax', 'dropX', 'dropY'];
const known = (key: string): key is keyof SimParams => key in DEFAULTS || (OPTIONAL as string[]).includes(key);

/** The parameters as a settings file (keys with no value are left out). */
export function serializeSettings(p: Partial<SimParams>, name: string, notes?: string): string {
  const params: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(p)) if (known(k) && v !== undefined) params[k] = v;
  return JSON.stringify({ format: SETTINGS_FORMAT, version: SETTINGS_VERSION, name, ...(notes ? { notes } : {}), params }, null, 2) + '\n';
}

/**
 * Reads a settings file. Unknown keys and values of the wrong type are dropped, so a parameter
 * the file does not give keeps its default, except the ones added after the first files were
 * written (zones, film on the glass, blobs): a file without them gets the behaviour it was saved with.
 */
export function parseSettings(text: string | object): LampSettings {
  const o = (typeof text === 'string' ? JSON.parse(text) : text) as Record<string, unknown>;
  if (o?.format !== SETTINGS_FORMAT) throw new Error('not a lava lamp settings file');
  if (o.version !== SETTINGS_VERSION) throw new Error(`settings file version ${String(o.version)} is not supported (expected ${SETTINGS_VERSION})`);
  const raw = (o.params ?? {}) as Record<string, unknown>, params: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (!known(k)) continue;
    const d = (DEFAULTS as unknown as Record<string, unknown>)[k];
    if (d === undefined ? typeof v === 'number' : typeof v === typeof d) params[k] = v;
  }
  // A lamp saved before a parameter existed behaved as that parameter's "off" value, not
  // its later default: give those back, so an old file runs as it did when it was saved.
  const p = params as Partial<SimParams>;
  if (Object.keys(p).length) {
    if (p.heatZone === undefined) p.heatZone = p.baseCover ?? DEFAULTS.baseCover;   // heat in through the base only
    if (p.coolWhole === undefined) p.coolWhole = false;                              // cooling through the glass and the cap
    if (p.wallFilm === undefined) p.wallFilm = 0;                                    // no liquid film held on the glass
    if (p.filmDrainage === undefined) p.filmDrainage = 0;                            // the wax as one field
  }
  return { name: typeof o.name === 'string' ? o.name : 'Settings', notes: typeof o.notes === 'string' ? o.notes : undefined, params: p };
}
