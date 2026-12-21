import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const files = execFileSync('git', ['ls-files', '-z'], { cwd: root, encoding: 'utf8' }).split('\0').filter(Boolean);
const read = (file) => readFileSync(new URL(file, root), 'utf8');

const VERSION = /\b1\.(2\d|3\d)\.\d+\b|\b4\.0\.\d+\b|\b[0-9a-f]{40}\b/;
const VERSION_FILES = ['package.json', 'package-lock.json', 'tools/requirements.txt', 'THIRD-PARTY-NOTICES.txt', 'test/target.test.mjs', 'README.md'];
const PRIVATE = /spike\/|superpowers|PREREG|\bH5\b|\bH7[ab]\b|\bA1\b|\bX1\b|\bS[0-3]\b|Stage [12]|Claude|TODO|Ratproof/;
const TOP_LEVEL = [
  'README.md', 'CONTRIBUTING.md', 'LICENSE', 'THIRD-PARTY-NOTICES.txt',
  'package.json', 'package-lock.json', '.gitattributes', '.gitignore',
  'targets', 'sets', 'build', 'tools', 'src', 'pins', 'test', '.github',
];

const refuse = (pattern, file, text) => {
  const hit = text.match(pattern);
  assert.ok(!hit, `${file}: ${hit?.[0]}`);
};

test('versions are written only in targets, pins and the package files', () => {
  for (const file of files) {
    if (/^(targets|pins)\//.test(file) || VERSION_FILES.includes(file)) continue;
    refuse(VERSION, file, file.replace(/^(sets\/[^/]+\/)[^/]+\//, '$1'));
    refuse(VERSION, file, read(file));
  }
});

test('no private names or notes', () => {
  for (const file of files) {
    refuse(PRIVATE, file, file);
    if (file !== 'test/clean.test.mjs') refuse(PRIVATE, file, read(file));
  }
});

test('every tracked file belongs to the file structure', () => {
  for (const file of files) assert.ok(TOP_LEVEL.includes(file.split('/')[0]), file);
});
