# Migrating from the standalone inference agent to OMO

Use [Onboard Magic OS (OMO)](https://github.com/OpenLegged/onboard-magic-os)
on the board. In web HIL, OMO executes the entire controller, including ONNX
inference. The browser advances the physics simulation after each response.

| Previous workflow | Current workflow |
| --- | --- |
| `botlab-agent`, `botlab agent`, `botlab-hil-gateway` | Install OMO using the board setup guide in the BotLab hardware panel. OMO includes its own gateway. |
| `botlab target` | Add and connect the device in the hardware panel. |
| `botlab deploy --target`, `botlab run --hil` | Deploy the full project and start a controller run from BotLab. |

1. Stop active runs. Preserve your projects, calibration, configuration,
   credentials and logs. Record the original service settings and keep the old
   environment available for rollback.
2. Stop the legacy agent and gateway through the service manager that started
   them. Ensure they stay stopped before OMO takes over the device or project
   directory.
3. Install the OMO revision recommended by your BotLab page in a separate
   environment. Both distributions install `botlab`. Keep `botlab-python` in
   your development environment.
4. Rebuild from trusted project sources and assets. A legacy model deployment
   lacks the full controller. Check any board startup and shutdown actions
   before starting a run, since these can affect physical hardware.

For local work, use `botlab run`, `botlab run --native` or
`botlab run --headless`. The native modes use the `runtime` extra.
`botlab build --control-plan FILE` exports a static Control Plan.
[Control API middleware](control-assistant.en.md) remains available through
`botlab control serve` with the `serve` extra.
