import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceError } from '../dist/errors.js';
import { decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { planarMessages, stableMessages } from './helpers/primitive-encoding-messages.mjs';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const encoder = new TextEncoder();
const field = (id, parentId, name, kind, logicalType, packed = false) => ({
  id, parentId, name, kind, logicalType, nullable: packed,
  metadata: new Map(packed ? [['lance-encoding:packed', encoder.encode('true')]] : []),
});

function checkFields(value, fields) {
  assert.ok(value !== null && typeof value === 'object' && !Array.isArray(value));
  assert.deepEqual(Object.keys(value).sort(), fields.map((field) => field.name).sort());
  for (const field of fields) {
    const child = value[field.name];
    if (child === null) assert.equal(field.nullable, true, field.name);
    else if (field.children !== undefined) checkFields(child, field.children);
  }
}

for (const minor of [1, 2, 3]) test(`validates Lance 2.${minor} packed pages after structured mutations`, async () => {
  const root = field(0, -1, 'packed', 'parent', 'struct', true);
  const fixedFields = [root, field(1, 0, 'id', 'leaf', 'int32'), field(2, 0, 'flag', 'leaf', 'bool')];
  const fixedDescriptors = [
    { name: 'id', logicalType: 'int32', nullable: false },
    { name: 'flag', logicalType: 'bool', nullable: false },
  ];
  if (minor > 1) {
    fixedFields.push(field(3, 0, 'point', 'leaf', 'fixed_size_list:int32:4'));
    fixedDescriptors.push({ name: 'point', logicalType: 'fixed_size_list:int32:4', nullable: false,
      fixedSizeListItemNullability: [true] });
  }
  const cases = [{ fields: fixedFields, descriptors: fixedDescriptors,
    values: Array.from({ length: 32 }, (_, i) => i % 7 === 0 ? null : {
      id: i, flag: i % 2 === 0, ...(minor > 1 ? { point: [i, null, i + 1, i + 2] } : {}),
    }) }];
  if (minor > 1) cases.push({
    fields: [root, field(1, 0, 'text', 'leaf', 'string'), field(2, 0, 'nested', 'parent', 'struct'),
      field(3, 2, 'number', 'leaf', 'int32'), field(4, 2, 'label', 'leaf', 'string')],
    descriptors: [{ name: 'text', logicalType: 'string', nullable: false },
      { name: 'nested', logicalType: 'struct', nullable: false, children: [
        { name: 'number', logicalType: 'int32', nullable: false },
        { name: 'label', logicalType: 'string', nullable: false },
      ] }],
    values: Array.from({ length: 32 }, (_, i) => i % 7 === 0 ? null : {
      text: `value-${i}`, nested: { number: i, label: `label-${i % 3}` },
    }),
  });

  for (const { fields, descriptors, values } of cases) {
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
    const page = (await reader.readColumn(0)).pages[0];
    const buffers = await reader.readPageBuffers(0, 0);
    const decode = (inputPage, inputBuffers) => decodePackedStructPage({ version: reader.version,
      materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
      decompressBuffer: reader.decompressBuffer.bind(reader), readPageBuffers: async () => inputBuffers,
    }, 0, 0, inputPage, descriptors, true, [true]);
    assert.deepEqual(await decode(page, buffers), values);

    async function check(inputPage, inputBuffers) {
      let decoded;
      try {
        decoded = await decode(inputPage, inputBuffers);
      } catch (error) {
        assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
          .includes(error.lanceCode), `${error.name} ${error.message}`);
        return;
      }
      assert.equal(decoded.length, Number(page.numRows));
      for (const row of decoded) if (row !== null) checkFields(row, descriptors);
    }

    for (const layoutPayload of protobufMutations(page.encoding.layoutPayload,
      minor === 3 ? 'PlanarLayout' : 'PageLayout', minor === 3 ? planarMessages : stableMessages)) {
      await check({ ...page, encoding: { ...page.encoding, layoutPayload } }, buffers);
    }
    for (const [index, buffer] of buffers.entries()) {
      if (buffer.length === 0) continue;
      const flipped = buffer.slice();
      flipped[0] ^= 1;
      for (const changed of [new Uint8Array(), buffer.subarray(0, buffer.length - 1), flipped]) {
        const changedBuffers = buffers.slice();
        changedBuffers[index] = changed;
        await check(page, changedBuffers);
      }
    }
  }
});
