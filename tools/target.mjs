import { existsSync, readdirSync, readFileSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const readJson = (url) => JSON.parse(readFileSync(url, 'utf8'));
const folders = (url) => readdirSync(url, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name);

export function loadTarget(version) {
  const known = readdirSync(new URL('targets/', root)).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5));
  if (!known.includes(version)) throw new Error(`No target ${version}; targets: ${known.join(', ')}`);
  return readJson(new URL(`targets/${version}.json`, root));
}

export function listSets() {
  const sets = new URL('sets/', root);
  if (!existsSync(sets)) return [];
  return folders(sets).map((name) => {
    const dir = new URL(`${name}/`, sets);
    return { name, ...readJson(new URL('set.json', dir)), targets: folders(dir) };
  });
}
