# Native runtime fixtures

`processors.json` is copied byte for byte from BotLab's
`src/domain/python/golden/processors.json`, exported by
`processorGoldenExport.test.ts`. Both repositories replay these traces to check
that native and browser processors preserve the same numerical behavior.

`site-runtime-cases.json` and `project-digest-vectors.json` are mirrored by
`scripts/sync_sdk.py` from BotLab's `scripts/fixtures/`, where
`scripts/site-runtime.test.mjs`, `scripts/build-embed.test.mjs` and
`pythonRelease.test.ts` replay the same vectors. Both repositories replay them
so a release package selects the same runtime facts, keeps the same engine
builds and computes the same project digest on either side;
`tests/test_sync_sdk.py` fails when the copies drift.

The ONNX files in `models/` are frozen copies of BotLab's
`public/templates/go2w-lab2mj/assets/models/vtm/student.onnx` and
`public/templates/go2w-lab2mj/assets/models/vtm_gru_sru/student_memory.onnx`.
They retain the native inference and recurrent-state tests without requiring a
BotLab checkout. These are test assets and are excluded from the Python wheel.
