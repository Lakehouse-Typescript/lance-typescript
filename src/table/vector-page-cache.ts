/** Per-index LRU. Charge decoded allocations, including any retained backing buffer. */
export class VectorPageCache<T> {
  readonly #entries = new Map<number, { value: T; weight: number }>();
  #weight = 0;

  constructor(private readonly capacity: number) {}

  get(key: number): T | undefined {
    const entry = this.#entries.get(key);
    if (!entry) return undefined;
    this.#entries.delete(key);
    this.#entries.set(key, entry);
    return entry.value;
  }

  set(key: number, value: T, weight: number): void {
    if (weight > this.capacity || weight <= 0) return;
    this.#weight -= this.#entries.get(key)?.weight ?? 0;
    this.#entries.delete(key);
    this.#entries.set(key, { value, weight });
    this.#weight += weight;
    while (this.#weight > this.capacity) {
      const oldest = this.#entries.keys().next().value!;
      this.#weight -= this.#entries.get(oldest)!.weight;
      this.#entries.delete(oldest);
    }
  }
}
