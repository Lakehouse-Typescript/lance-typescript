import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceError, getLanceErrorCode } from 'lance-typescript';

test('Lance codes survive a package boundary and leave getters untouched', () => {
  assert.equal(getLanceErrorCode(new LanceError('IO_FAILURE', 'read')), 'IO_FAILURE');
  assert.equal(getLanceErrorCode({ lanceCode: 'CONFLICT' }), 'CONFLICT');
  assert.equal(getLanceErrorCode({ lanceCode: 'UNKNOWN' }), undefined);
  assert.equal(getLanceErrorCode({ cause: { lanceCode: 'CONFLICT' } }), undefined);
  assert.equal(getLanceErrorCode({ get lanceCode() { assert.fail(); } }), undefined);
  assert.equal(getLanceErrorCode(null), undefined);
});
