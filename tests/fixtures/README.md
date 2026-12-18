# Native runtime fixtures

`processors.json` is the processor-level golden that BotLab's
`processorGoldenExport.test.ts` exports from its TypeScript engine
(`src/domain/python/golden/processors.json`). This repository replays it
(`python -m botlab._runtime.golden_check tests/fixtures/processors.json` and
`tests/runtime/test_golden_replay.py`) to check that the native processors
preserve the engine's numerical behavior.

`site-runtime-cases.json`, `project-digest-vectors.json`,
`display-protocol.json` and `command-input.json` are the conformance vectors
BotLab's `scripts/site-runtime.test.mjs`, `scripts/build-embed.test.mjs`,
`pythonRelease.test.ts` and `commandInputGolden.test.ts` replay from its
`scripts/fixtures/`, so a release package selects the same runtime facts,
keeps the same engine builds and computes the same project digest on either
side, the editor's display socket and the native runner speak the same wire
format, and the runner computes the same command vectors as the browser for
the same keys, pads and touch buttons.

All five files are generated on the BotLab side. `scripts/sync_botlab_data.py
--botlab <BotLab checkout>` mirrors them byte for byte into this directory;
never copy or edit them by hand. The flow for a new or changed plan node is:
commit the SDK and the native processor here, upgrade the submodule in BotLab
and add the TypeScript node with its golden case there, then run the sync
script here and check that the golden passes.

The ONNX files in `models/` are frozen copies of BotLab's
`public/templates/go2w-lab2mj/assets/models/vtm/student.onnx` and
`public/templates/go2w-lab2mj/assets/models/vtm_gru_sru/student_memory.onnx`.
They retain the native inference and recurrent-state tests without requiring a
BotLab checkout. These are test assets and are excluded from the Python wheel.

`omob-v1.json` is copied byte for byte from BotLab's
`src/domain/hil/golden/omob-v1.json`, exported by `export-omob-golden.py`: the
twelve OMOB v1 frames the web codec writes. `tests/test_omob_pipe.py` decodes
each with the board's `botlab.hil.omob`, encodes it back, and expects the same
bytes — the cross-language check that the board and the page agree on the wire.
