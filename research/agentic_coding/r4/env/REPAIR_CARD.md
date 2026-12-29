# R4 closed-loop finite repair environment

This is a tiny synthetic agentic coding proxy, not SWE-bench, real repository repair or a claim of general coding ability. It measures whether a policy can interact with a bounded deterministic environment, use an observed file state, choose edits, test, and submit an actually correct repair. No downloaded code, Python expression evaluation, shell execution, real files, tool invocation or model training is involved.

## Finite DSL

Each simulated Python-file alias represents exactly one expression f(x) = op(x,k), with op in ADD/SUB/MUL/MIN/MAX, k in 1..4, and bounded integer x in -6..6. The interpreter uses a total explicit arithmetic switch over the allowed domain. There are 20 possible expressions. Exhaustive tests prove signatures are unique on the three public inputs (-5,0,5) AND on the separate 10 hidden inputs; all outputs bounded. The public issue gives expected outputs, not the initial operation or exact edit. The public examples are deliberately sufficient to infer a unique desired expression; this is a constrained inductive task, not unknown real requirements.

Commands (exact one-line ASCII finite grammar):
- R:a.py: read current operation and constant.
- W:a.py:op:ADD or W:a.py:k:2: edit one field.
- T:all: execute only public synthetic tests; observation includes actual outputs and pass count.
- S:all: terminal submit; the host computes hidden test results, returns aggregate pass/fail only.

The public observation history is chronological. Initial expressions appear only when read, test observations only after T. Unsupported commands, nonexistent paths, path traversal, line injection and out-of-range values are rejected; invalid actions count toward a 12-step budget without changing state. Raw invalid strings are never inserted into prompts. Hidden tests are executed only at S and include *all files*, including distractors; modifying a distractor can pass public tests but fail hidden tests. The score is inaccessible before terminal. No more actions after submit, step limit or context limit. The host gives the model only the public prompt string; private Task structures stay in the evaluator process. This is not a security sandbox if someone deliberately passes the Python env object to untrusted code; never do that.

For model integration, use a callable receiving only prompt and returning one command string. The host checks fixed 32-byte output reserve plus BOS/EOS before policy invocation and aborts context overflow without silent truncation or hidden access (default context 512). No generated string is ever executed as code.

## Data separation

- Train: 1,600 tasks, 800 op-only and 800 constant-only bugs; 0–1 unrelated distractor.
- Dev: 400 similarly balanced tasks, independent projects.
- Final: 400 withheld tasks, balanced between four compositions unseen in train/dev: op+k same function, two op bugs on two functions, two constants on two functions, and one op plus one constant on separate functions. Each contains two distractors.

All 2,400 project IDs share random identical format p+7hex, globally disjoint, exact canonical initial/goal/files states also disjoint ignoring identifier. The issue text may be equivalent across examples because correct operation requirements come from a finite vocabulary; the initial buggy state must be discovered by reading. Final is a compound shift in fault composition, number of edits/files and distractors, not an isolated composition-only ablation.

Private host task JSONL files contain intended expression and initial mappings; they are **never model training inputs**. Train/dev oracle traces produced by text-only public rule include only project issue, prior observations and next command, with no newly observed output in the same prefix. 6,400 train / 1,600 dev records, exact class balance R/W/T/S, 538,755/134,790 UTF-8 byte tokens, max prompt 106 bytes; use context 256 or 512 to satisfy fixed output reserve. Frames BOS257+prompt+completion+EOS258; PAD256/SEP259; V260. No final oracle traces exported. Final private tasks are host-only; final model evaluation once architecture and training protocol are frozen. Prespecified deterministic reference baselines aggregate over all splits; no model has been fit/scored.

## Reference baseline results

Primary metric: unconditional proportion of tasks passing every hidden test *at submit*, counting timeout/context abort as failure. Also report submit rate, conditional hidden-pass among submissions, exact patch (all files), steps, invalid command count, tests run and terminal reason, grouped by category.

| Split | Privileged oracle | Public-spec rule | Uniform random | Random-repair |
|---|---:|---:|---:|---:|
| Train | 100% | 100% | 3.00% | 31.06% |
| Dev | 100% | 100% | 2.75% | 31.00% |
| Final | 100% | 100% | 0.00% | 7.75% |

Oracle knows initial/goal mapping but actually takes read/edit/test/submit DSL steps. Public rule obtains all requirements from prompt and enumerates finite candidates, tracks read/acknowledged writes, tests before submit; it never receives Task or hidden cases. Both average 4 steps on train/dev and 5.75 final. Uniform random chooses legal R/W/T/S and random existing file/field/value; random-repair is stronger, reads targets, performs random differing edits on observed bad functions, tests and retries, submits on passing public tests or near budget. Dev random-repair averages 10.22 steps; final 11.02. All baselines generate only legal commands (invalid metric exercised separately).

The rule baseline is an explicit 100% ceiling/control, not evidence of model performance. Exact patch equivalence is expected here because the hidden test signatures distinguish the 20 permitted expressions.

## Reproduction

1. python generate_tasks.py (deterministic host task files, aggregate task_stats.json)
2. python benchmark_env.py (deterministic public-run trace arrays and aggregate baseline_stats.json)
3. python -m unittest -v test_repair_env.py

Ten tests pass: finite signatures/bounds, strict parser, no hidden access before submit via instrumented interpreter, terminal immutability, invalid action isolation, context limit, distractor regression, public rule, composed faults, canonical project/task split and causal trace replay of all train/dev examples. Only scripts/tests and aggregate stats should be committed; raw task bundles and trace arrays are reproducibly generated locally, not needed in Git.
