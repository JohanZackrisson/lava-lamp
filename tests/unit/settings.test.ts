// Settings files: parameters without fields (src/sim/settings.ts).
import { describe, expect, it } from 'vitest';
import { DEFAULTS, crossoverTemperature, parseSettings, serializeSettings } from '../../src/sim';
import zetaLamp from '../../presets/zeta-lamp.json';
import zetaLampSwapped from '../../presets/zeta-lamp-swapped.json';

describe('settings files', () => {
  it('round-trips every parameter', () => {
    const p = { ...DEFAULTS, thermalSpeedup: 27, realConduction: true, beta1: 1.5e-3, TinitWax: 48.5, init: 'layers' as const };
    const back = parseSettings(serializeSettings(p, 'test', 'a note'));
    expect(back.name).toBe('test');
    expect(back.notes).toBe('a note');
    expect(back.params).toEqual(p);
  });

  it('ignores unknown keys and values of the wrong type, so they keep their defaults', () => {
    const s = parseSettings({ format: 'lava-lamp-settings', version: 1, name: 'x', params: { hCap: 13, bogus: 1, nx: '128', realConduction: 'yes' } });
    expect(s.params).toMatchObject({ hCap: 13 });
    expect(Object.keys(s.params)).not.toContain('bogus');
    expect(s.params.nx).toBeUndefined();
    expect(s.params.realConduction).toBeUndefined();
  });

  it('runs a file written before the zones, the film on the glass and blobs as it was saved', () => {
    const old = parseSettings({ format: 'lava-lamp-settings', version: 1, name: 'old', params: { hCap: 13, baseCover: 0.1 } });
    expect(old.params).toMatchObject({ heatZone: 0.1, coolWhole: false, wallFilm: 0, filmDrainage: 0 });
    // a file that has them keeps its values
    const now = parseSettings(serializeSettings(DEFAULTS, 'now'));
    expect(now.params).toMatchObject({ heatZone: DEFAULTS.heatZone, coolWhole: DEFAULTS.coolWhole, wallFilm: DEFAULTS.wallFilm, filmDrainage: DEFAULTS.filmDrainage });
  });

  it('refuses other files and versions with a clear message', () => {
    expect(() => parseSettings('{"format":"lava-lamp-state","version":1}')).toThrow('not a lava lamp settings file');
    expect(() => parseSettings('{"format":"lava-lamp-settings","version":2,"params":{}}')).toThrow('version 2');
  });

  it("reads Zeta's two lamps, both crossing at 50.4 °C", () => {
    for (const f of [zetaLamp, zetaLampSwapped]) {
      const s = parseSettings(f);
      for (const k of Object.keys(f.params)) expect(s.params, k).toHaveProperty(k);   // every key is known
      expect(crossoverTemperature({ ...DEFAULTS, ...s.params })).toBeCloseTo(50.4, 1);
    }
    expect(parseSettings(zetaLampSwapped).params.beta1).toBe(0.00175);
  });
});
