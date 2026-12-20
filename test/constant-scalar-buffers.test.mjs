import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';
import { encodeLanceJsonText } from '../dist/table/jsonb.js';

function number(value, width = 4) {
  const result = new Uint8Array(width);
  const view = new DataView(result.buffer);
  if (width === 4) view.setUint32(0, value, true);
  else view.setBigUint64(0, BigInt(value), true);
  return result;
}

function arrowBuffers(...buffers) {
  return concatBytes([number(buffers.length), ...buffers.map((buffer) => number(buffer.length)), ...buffers]);
}

async function read(logicalType, buffers, layout = uint(5, 1n)) {
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value',
    kind: 'leaf', logicalType, nullable: true, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: 3n, version: { major: 2, minor: 2 }, columns: [{ pages: [{
    numRows: 3n, priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    encoding: bytes(2, layout), buffers,
  }] }] });
  const reader = await LanceFileReader.open(file);
  const values = [];
  for await (const value of reader.streamPrimitiveColumn(0, logicalType)) values.push(value);
  return values;
}

test('reads buffered Arrow scalars in constant pages', async () => {
  const text = new TextEncoder().encode('café');
  const json = encodeLanceJsonText('{"value":"café"}');
  for (const [type, value, buffer] of [
    ['int32', 42, arrowBuffers(number(42))],
    ['bool', true, arrowBuffers(Uint8Array.of(1))],
    ['string', 'café', arrowBuffers(concatBytes([number(0), number(text.length)]), text)],
    ['large_string', 'café', arrowBuffers(concatBytes([number(0, 8), number(text.length, 8)]), text)],
    ['binary', text, arrowBuffers(concatBytes([number(0), number(text.length)]), text)],
    ['large_binary', text, arrowBuffers(concatBytes([number(0, 8), number(text.length, 8)]), text)],
    ['json', json, arrowBuffers(concatBytes([number(0, 8), number(json.length, 8)]), json)],
  ]) {
    assert.deepEqual(await read(type, [buffer]), [value, value, value]);
  }
});

test('rejects incomplete or inconsistent constant scalar buffers', async () => {
  const offsets = concatBytes([number(0), number(1)]);
  const value = Uint8Array.of(65);
  for (const [type, buffer] of [
    ['int32', new Uint8Array()],
    ['int32', number(0)],
    ['int32', concatBytes([number(1), Uint8Array.of(1)])],
    ['int32', concatBytes([number(1), number(8), value])],
    ['int32', concatBytes([arrowBuffers(number(42)), value])],
    ['int32', arrowBuffers(value)],
    ['string', arrowBuffers(value)],
    ['string', arrowBuffers(value, value)],
    ['string', arrowBuffers(concatBytes([number(1), number(1)]), value)],
    ['string', arrowBuffers(offsets, new Uint8Array())],
  ]) {
    await assert.rejects(() => read(type, [buffer]), { lanceCode: 'CORRUPT_FILE' });
  }
});
