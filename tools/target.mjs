import { existsSync, readdirSync, readFileSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const readJson = (url) => JSON.parse(readFileSync(url, 'utf8'));
const folders = (url) => readdirSync(url, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name);

export const targetVersions = () =>
  readdirSync(new URL('targets/', root)).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5));

export const compare = (a, b) => {
  const [x, y] = [a, b].map((v) => v.split('.').map(Number));
  return x.map((n, i) => n - y[i]).find(Boolean) ?? 0;
};

export const newest = (versions) => versions.reduce((a, b) => (compare(a, b) >= 0 ? a : b));

export function loadTarget(version) {
  const known = targetVersions();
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
