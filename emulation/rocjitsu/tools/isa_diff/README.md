# rj_isa_diff

Differential testing of two builds of one AMDGPU kernel or function on the RocJITsu
emulator, with no GPU needed.

## What it is

`rj_isa_diff` checks whether new machine code behaves like the old code it replaces. The
typical case is an LLVM change. The AMDGPU lit tests it regenerates contain the old and new
assembly of every affected function in their CHECK lines. `rj_isa_diff_pr` takes those
pairs, tests each one, and reports a verdict per function:

| verdict | meaning |
|---|---|
| `pass` | no input was found on which the two sides differ |
| `pass-masked` | the same, but only after per-bit masking of undefined or NaN bits |
| `mismatch` | a concrete input on which they differ, saved as a bundle that `replay` re-runs |
| `inconclusive` | not decided (unsupported instructions, over the time budget, ...) |

A pass means no counterexample was found with the given seed and budget. It is not a proof
of equivalence.

It covers every target RocJITsu executes: CDNA1-4, RDNA1-4 and gfx1250, in wave64 and
wave32. Inputs are code objects, raw instruction words, or `.s`/`.ll` files through the
LLVM plugin (`llvm/`).

## How it works

1. **Model.** Each side is decoded once into a `KernelModel`
   (`kernel_model.cpp`). The model holds:
   - the CFG;
   - register and VGPR liveness;
   - undefined values;
   - EXEC relative to the entry EXEC;
   - memory operations still outstanding.
2. **Diff.** The two instruction sequences are aligned, and each change becomes a region with
   one entry (`diff.cpp`, `region_planner.cpp`).
3. **Contract.** Each region gets an explicit entry/exit contract (`contract.h`):
   - the inputs that must be equal on both sides (live-ins);
   - what is compared at the exit (live-outs);
   - constraints from the common code before the region;
   - undefined inputs, the memory model and the calling convention.
4. **Execute.** Both versions of the region run from the same entry state through
   RocJITsu's own instruction execution (`region_runner.cpp`). Only the region runs in each
   case, not the whole kernel. Every test starts with a fixed sweep of boundary, NaN and
   corner values (`boundary.cpp`), followed by random cases (1000 by default).
5. **Compare.** Observable registers, lanes and stored bytes must match
   (`differential.cpp`), except where LLVM's semantics allow a difference:
   - **NaN results:** any NaN equals any NaN of the same format.
   - **Undefined values:** old re-runs with them refilled, and output bits that change are
     don't care.
   - **Poison:** filtered out on request.
   - **Lanes outside EXEC:** undefined to read, but a function must hand its caller's back
     unchanged.
6. **Settle.** A local mismatch is retried with more surrounding code. A verdict that stays
   open is settled by running the whole function. Counterexamples are reduced and can be
   replayed.

`analyze` writes `case.json` (regions and contracts) and `test` writes `results.json`
(verdicts); both formats are defined in `docs/schema/`. The driver also writes `report.md`
and `summary.json`.

## Quick start

```sh
# An LLVM change: base and head revisions of an llvm-project checkout.
rj_isa_diff_pr --repo ~/llvm-project --base BASE --head HEAD --out report/

# Two builds directly.
rj_isa_diff analyze --old old.s --new new.s --kernel f --out case/
rj_isa_diff test --case case/
rj_isa_diff replay --counterexample case/counterexamples/r0-case1.json
```

## More

- `docs/reference.md`: the full reference (contracts, targets, memory, control flow,
  NaN/undefined/poison rules, every option).
- `docs/findings.md`: results so far and the bugs found.
- `docs/schema/`: the output formats.
