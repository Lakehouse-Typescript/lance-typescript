import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const tag = (bytes, number) => readProtoFields(bytes).find((field) => field.number === number)?.bytes;
const align = (size) => Math.ceil(size / 8) * 8;

function values(highParts, nullable) {
  const view = new DataView(new ArrayBuffer(8));
  let seed = 123456789n;
  return Array.from({ length: 1057 }, (_, index) => {
    seed = BigInt.asUintN(64, seed ^ (seed << 13n));
    seed = BigInt.asUintN(64, seed ^ (seed >> 7n));
    seed = BigInt.asUintN(64, seed ^ (seed << 17n));
    if (nullable && index % 97 === 0) return null;
    const high = 0x3ff0_0000_0000_0000n + (BigInt(index % highParts) << 40n);
    view.setBigUint64(0, high | (seed & ((1n << 40n) - 1n)), true);
    return view.getFloat64(0, true);
  });
}

test('round-trips ALP-RD float64 chunks with one or several high-part entries', async () => {
  for (const [highParts, nullable] of [[1, false], [2, true]]) {
    const input = values(highParts, nullable);
    const metadata = new Map([
      ['lance-encoding:alp', encoder.encode('on')],
      ['lance-encoding:dict-size-ratio', encoder.encode('0')],
    ]);
    const schema = { metadata: new Map(), fields: [
      { id: 0, parentId: -1, name: 'value', kind: 'leaf', logicalType: 'double', nullable, metadata },
    ] };
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 }, schema,
      columns: [{ fieldId: 0, values: input }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const page = (await reader.readColumn(0)).pages[0];
    const plane = tag(page.encoding.layoutPayload, 2);
    const chunked = tag(plane, 1);
    assert.equal(readProtoFields(tag(chunked, 1))[0].number, 17);
    const buffers = await reader.readPageBuffers(0, 0);
    const data = buffers[1];
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const definitionCount = view.getUint16(0, true);
    const sizeOffset = definitionCount === 0 ? 2 : 4;
    const packedLength = view.getUint32(sizeOffset, true);
    const headerOffset = align(sizeOffset + 16) + align(definitionCount * 2) + align(packedLength);
    assert.equal(data[headerOffset], 4);
    assert.equal(data[headerOffset + 1], 40);
    assert.equal(data[headerOffset + 2], nullable ? 2 : 0);
    const decoded = [];
    for await (const value of reader.streamPrimitiveColumn(0, 'double')) decoded.push(value);
    assert.deepEqual(decoded, input);

    const corrupt = data.slice();
    corrupt[headerOffset + 1] = 0;
    const corruptReader = {
      version: reader.version,
      materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
      readPageBuffers: async () => [buffers[0], corrupt],
    };
    await assert.rejects(() => decodePrimitivePage(corruptReader, 0, 0, page, 'double'), { lanceCode: 'CORRUPT_FILE' });
  }
});
