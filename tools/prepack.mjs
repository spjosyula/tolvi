import { readFileSync, realpathSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkPins } from './build.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));

// npm runs this before it packs. Every file package.json lists under dist/ must be there and equal to its pin.
// A guard against accidents, not a guarantee: `--ignore-scripts` skips it.
export function checkPackage(root = ROOT) {
  const readJson = (...path) => JSON.parse(readFileSync(join(root, ...path), 'utf8'));
  for (const file of readJson('package.json').files.filter((f) => f.startsWith('dist/'))) {
    const [, version, folder, name] = file.split('/');
    const { engine } = readJson('pins', `${version}.json`);
    checkPins(join(root, 'dist', version), { [folder]: { [name]: engine[folder]?.[name] } });
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    checkPackage();
  } catch (e) {
    console.error(e.message);
    process.exit(1);
  }
}
