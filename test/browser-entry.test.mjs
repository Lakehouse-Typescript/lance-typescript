import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { parse } from '@babel/parser';

test('the browser entry graph has no Node built-in imports', async () => {
  const visited = new Set();
  async function visit(url) {
    if (visited.has(url.href)) return;
    visited.add(url.href);
    const source = await readFile(url, 'utf8');
    const imports = [];
    function collect(node) {
      if (!node || typeof node !== 'object') return;
      if (['ImportDeclaration', 'ExportNamedDeclaration', 'ExportAllDeclaration', 'ImportExpression'].includes(node.type)) {
        if (node.source?.type === 'StringLiteral') imports.push(node.source.value);
      }
      for (const child of Object.values(node)) {
        if (Array.isArray(child)) child.forEach(collect);
        else if (child?.type) collect(child);
      }
    }
    collect(parse(source, { sourceType: 'module', createImportExpressions: true }).program);
    for (const fileName of imports) {
      assert.ok(!fileName.startsWith('node:'), `${url.pathname} imports ${fileName}`);
      if (fileName.startsWith('.')) await visit(new URL(fileName, url));
    }
  }
  await visit(new URL('../dist/index.js', import.meta.url));
  await visit(new URL('../dist/web.js', import.meta.url));
});
