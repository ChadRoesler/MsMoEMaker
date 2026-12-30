"""The vendored Apostate core (MIT) + the headless runner.

Only the ablation cores were vendored - diode (core.diode.fit_and_bake) and
kcrn (core.kcrn_runner.run) plus the module chain they import and the
bundled prompt data (data/). The Textual TUI, chat, benchmark and
quantization tooling were not. It runs out-of-process exactly like the
Heretic core: the stage writes a settings JSON and spawns
`python -m ms_moe_maker.abliterate.apostate.abliterate --settings <path>`,
and the child writes a full checkpoint plus diode_report.json /
kcrn_report.json and apostate_config.json into the output dir.
"""
