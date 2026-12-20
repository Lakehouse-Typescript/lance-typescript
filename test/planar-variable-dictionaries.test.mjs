import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const tag = (data, number) => readProtoFields(data).find((field) => field.number === number);

test('round-trips variable dictionaries with empty, fixed, and uneven value lengths', async () => {
  const sets = [[''], ['abcd', 'éé', 'wxyz'], ['', 'one', 'longer text', 'é', 'last']];
  for (const [logicalType, binary] of [
    ['string', false], ['large_string', false], ['binary', true], ['large_binary', true],
  ]) {
    for (const entries of sets) {
      const values = Array.from({ length: 128 }, (_, index) => {
        if (index % 19 === 0) return null;
        const value = entries[(index * 7) % entries.length];
        return binary ? encoder.encode(value) : value;
      });
      const field = { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: true, logicalType,
        metadata: new Map([['lance-encoding:dict-size-ratio', encoder.encode('1')]]) };
      const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
        schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: 0, values }] });
      const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
      const page = (await reader.readColumn(0)).pages[0];
      const plane = tag(page.encoding.layoutPayload, 2).bytes;
      assert.ok([1, 2, 5].includes(readProtoFields(plane)[0].number));
      const decoded = [];
      for await (const value of reader.streamPrimitiveColumn(0, logicalType)) decoded.push(value);
      assert.deepEqual(decoded, values, logicalType);
    }
  }
});

test('writes variable dictionary blocks with supported encodings', async () => {
  for (const minor of [1, 2, 3]) {
    for (const logicalType of ['string', 'large_string', 'binary', 'large_binary']) {
      const binary = logicalType.includes('binary');
      const values = Array.from({ length: 2051 }, (_, index) => {
        if (index % 31 === 0) return null;
        const value = `category-${String(index % 129).padStart(3, '0')}-shared-value`;
        return binary ? encoder.encode(value) : value;
      });
      const field = { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: true, logicalType,
        metadata: new Map([['lance-encoding:dict-size-ratio', encoder.encode('1')]]) };
      const file = writePrimitiveLanceFile({ version: { major: 2, minor },
        schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: 0, values }] });
      const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
      const layout = (await reader.readColumn(0)).pages[0].encoding.layoutPayload;
      const descriptor = minor === 3
        ? readProtoFields(readProtoFields(tag(layout, 2).bytes)[0].bytes)
        : readProtoFields(tag(layout, 1).bytes);
      const dictionary = descriptor.find((field) => field.number === (minor === 3 ? 3 : 4));
      assert.ok(dictionary);
      const encoding = readProtoFields(dictionary.bytes)[0];
      assert.ok([2, 6].includes(encoding.number));
      if (encoding.number === 6) assert.equal(tag(encoding.bytes, 2).bytes[0] & 7, 2);
      const decoded = [];
      for await (const value of reader.streamPrimitiveColumn(0, logicalType)) decoded.push(value);
      assert.deepEqual(decoded, values);
    }
  }
});
