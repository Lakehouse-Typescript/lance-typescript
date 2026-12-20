# Upstream Lance fixtures

These exact-version files come from upstream Lance 16.0.0-beta.15 at source
commit `82dda044b5fc32a5ccafab154fc38391cb7c6052`. Upstream records that the
stable fixtures were generated with the baseline writer at commit
`3a72f8a61e14613f517dded6816d4bfc77817c93`.

The stable fixtures contain 4,097 rows covering primitive values, nullable
UTF-8, nullable Lists, dictionary values, Blob values, and multiple pages. The
self-described 2.0 fixture contains the first 257 rows with `id` and `name`.

| File | SHA-256 |
| --- | --- |
| `v2_0.lance` | `073c8c24eb4433b83d0dda95bf7a731a9f5d8f32d78440f2f391474e99b9c49a` |
| `v2_0_self_described.lance` | `6a3a9ce8ef56f058d1d105e7f4494ce35a9026479e2f76fc6f26c04b3201a406` |
| `v2_1.lance` | `3af97ba176b72c7e00a248b4a270a53402a72e594631950f76eb3daab45c50ce` |
| `v2_2.lance` | `8298cd9301e657417b0725461345c27cf46515529d2a8b35824be139e3466a14` |

The 2.3 codec fixtures were written with pylance 15.0.0 and PyArrow 26.0.1.
Each contains 512 rows. The integer values repeat in a cycle of 17, and the
tensor values repeat in a cycle of 7. The nullable tensor has a null every 41
rows.

| File | SHA-256 |
| --- | --- |
| `v2_3_inline_integers.lance` | `a40022ddf8ccd3cd2afa5723bc3535d80db7cb078aeaf2e3b4ba5d6a3e1f464a` |
| `v2_3_tensor_dictionary.lance` | `b873f024c83ed87db8fa374672500b5ba7176c7232227e74c3787bfb2184e25d` |
| `v2_3_nullable_tensor_dictionary.lance` | `2c6a30fd898925ffe630141bf97bb7d34577dcec519048918f2e1a81f93dffe0` |
