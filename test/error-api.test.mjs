import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceError, isLanceError } from 'lance-typescript/errors';

test('LanceError matches by class and lanceCode', () => {
  const error = new LanceError('CORRUPT_FILE', 'Invalid footer');
  assert.equal(isLanceError(error, 'other'), false);
  assert.equal(isLanceError(error, 'other', 'CORRUPT_FILE'), true);
  assert.ok(isLanceError(error, 'CORRUPT_FILE'));
  assert.ok(isLanceError(error));
  assert.equal(isLanceError({ lanceCode: 'CORRUPT_FILE' }), false);
  assert.equal(isLanceError(null), false);
});
