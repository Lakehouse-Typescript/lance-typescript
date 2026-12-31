/** Keep the best k values, with the worst retained value at the root. */
export class TopK<T> {
  private readonly heap: T[] = [];

  constructor(readonly k: number, private readonly compare: (left: T, right: T) => number) {}

  protected get limit(): T | undefined {
    return this.heap.length === this.k ? this.heap[0] : undefined;
  }

  add(candidate: T): void {
    if (this.k === 0) {
      return;
    }
    if (this.heap.length < this.k) {
      this.heap.push(candidate);
      this.siftUp(this.heap.length - 1);
      return;
    }
    if (this.compare(candidate, this.heap[0]!) >= 0) {
      return;
    }
    this.heap[0] = candidate;
    this.siftDown(0);
  }

  values(): readonly T[] {
    return [...this.heap].sort(this.compare);
  }

  private siftUp(index: number): void {
    while (index > 0) {
      const parent = Math.floor((index - 1) / 2);
      if (this.compare(this.heap[parent]!, this.heap[index]!) >= 0) {
        break;
      }
      [this.heap[parent], this.heap[index]] = [this.heap[index]!, this.heap[parent]!];
      index = parent;
    }
  }

  private siftDown(index: number): void {
    while (true) {
      const left = index * 2 + 1;
      const right = left + 1;
      let worse = index;
      if (left < this.heap.length && this.compare(this.heap[left]!, this.heap[worse]!) > 0) {
        worse = left;
      }
      if (right < this.heap.length && this.compare(this.heap[right]!, this.heap[worse]!) > 0) {
        worse = right;
      }
      if (worse === index) {
        return;
      }
      [this.heap[index], this.heap[worse]] = [this.heap[worse]!, this.heap[index]!];
      index = worse;
    }
  }
}
