import { prepareTurn, type PrepareTurnInput } from '../core/prepare.js';
import type { PreparedTurn } from '../core/types.js';

export { priorQueryFromHistory } from '../core/prepare.js';

/** Alias of the core gate pipeline: greeting, retrieval floor, grounded prompt. */
export function prepareLocalTurn(input: PrepareTurnInput): Promise<PreparedTurn> {
  return prepareTurn(input);
}
