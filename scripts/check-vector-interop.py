import sys

import lance


source, destination = sys.argv[1:]
dataset = lance.dataset(source)
table = dataset.to_table()
query = table["vector"][7].as_py()
nearest = {
    "column": "vector",
    "q": query,
    "k": 5,
    "nprobes": 4,
    "refine_factor": 10,
}
scanner = dataset.scanner(nearest=nearest)
plan = scanner.explain_plan()
assert "ANNSubIndex" in plan, plan
assert scanner.to_table()["id"].to_pylist()[0] == 7
print("Python searched the TypeScript IVF_PQ index", flush=True)

lance.write_dataset(table, destination)
reference = lance.dataset(destination)
reference.create_index(
    "vector", index_type="IVF_PQ", num_partitions=4,
    num_sub_vectors=4, metric="l2",
)
