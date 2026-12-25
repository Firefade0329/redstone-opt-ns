# Third-party check against MCHPRS

[MCHPRS](https://github.com/MCHPR/MCHPRS) (MIT) is an unrelated Rust server built for redstone. Its plain
(non-redpiler) world is a block-by-block reimplementation of the game rules, so agreement with it is
evidence that does not come from our own reading of the game code. Nothing of it is vendored here.

```bash
git clone --depth 1 https://github.com/MCHPR/MCHPRS.git /tmp/MCHPRS
scripts/oracle/build.sh /tmp/MCHPRS /tmp/mchprs_oracle        # prints the path of the binary
python scripts/oracle/compare.py /tmp/mchprs_oracle/target/release/mchprs_oracle --want 2000
```

`compare.py` builds random layouts, feeds them through floor levers behind input repeaters, drops the runs
whose result depends on the order of simultaneous events, and compares the level of every dust, torch,
repeater and comparator at every step.

Known limits of MCHPRS, handled by the script: it steps in units of 2 gt (levers flip on even gt only) and
has no torch burn-out (runs with a burnt torch are skipped). Position-dependent dust order differs from the
game (it uses the RedstoneWireTurbo algorithm), which cannot matter for order-independent runs.

Last result (MCHPRS commit 3c93c33): see `docs/PHYSICS.md`, section "Evidence".
