import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildLanceFragmentTreeInteriorNodes } from '../dist/table/fragment-tree-writer.js';
import { parseLanceFragmentTreeNode } from '../dist/table/manifest.js';

function leaves(count) {
  return Array.from({ length: count }, (_, index) => ({
    path: `_bt/leaf/tree-${index}.lance`, ...(index % 2 ? { baseId: 3 } : {}),
    minKey: BigInt(index) * 256n, numKeys: 256n, height: 0, numChildren: 0,
    totalRows: BigInt(index + 1) * 10n, visibleRows: BigInt(index + 1) * 9n,
    objectSize: 4096n, materializedThroughActionSequence: 0n,
  }));
}

test('balances and serializes fragment-tree interior levels at fanout boundaries', () => {
  for (const [count, height, rootCount] of [[128, 0, 128], [129, 1, 2], [16385, 2, 2]]) {
    const input = leaves(count);
    const { children, objects } = buildLanceFragmentTreeInteriorNodes(input, 'tree');
    assert.equal(children.length, rootCount);
    assert.ok(children.every((child) => child.height === height));
    const byPath = new Map(objects.map((object) => [object.path, object.contents]));
    const restored = [];
    const visit = (child) => {
      if (child.height === 0) {
        restored.push(child);
        return;
      }
      const contents = byPath.get(child.path);
      assert.ok(contents);
      assert.equal(child.objectSize, BigInt(contents.byteLength));
      const node = parseLanceFragmentTreeNode(contents);
      assert.equal(node.children.length, child.numChildren);
      assert.ok(node.children.length >= 2 && node.children.length <= 128);
      assert.equal(child.minKey, node.children[0].minKey);
      for (const key of ['numKeys', 'totalRows', 'visibleRows']) {
        assert.equal(child[key], node.children.reduce((sum, entry) => sum + entry[key], 0n));
      }
      for (const next of node.children) {
        assert.equal(next.height, child.height - 1);
        visit(next);
      }
    };
    for (const child of children) visit(child);
    assert.deepEqual(restored, input);
  }
});
