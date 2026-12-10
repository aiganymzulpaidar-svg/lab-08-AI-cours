# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved | A resumed run must use them, and a mismatch must be detected. |
| Q table | Saved | It is what was learned. |
| Visit count of each (stock, order) pair | Saved | The step size of the next update depends on it. |
| Total days trained | Saved | `evaluate` reports it. It must equal the sum of the visit counts. |
| Shop: stock, day inside the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state`) | The next demand and the next reset depend on them. |
| Exploration generator state, including its buffered 32 bits | Saved | `rng.choice` may keep half of a draw for the next call. |
| Legal-order mask, shop prices, transition table | Recomputed | They follow from the fee and the supplied code. |
| Policy, score, optimum, regret, digest | Recomputed | They follow from Q and the fee, so a stored copy could only disagree. |

The program is deterministic, so the fee, seed, settings and number of days would be enough to
replay the run. I do not do that for three reasons. The assignment forbids replaying. The time to
resume would grow in proportion to all earlier days, while loading a checkpoint reads a small file
of fixed structure (11 by 11 tables and two generator states). And a replay gives the same table
only while the code and the random streams stay the same: a change to the learner or to how numpy
turns the generator into a choice would silently produce a different past.

## 2. Tools and storage

**Checkpoint format: JSON** with a format name, a version number and a SHA-256 of the payload.
Alternative: numpy `.npz`. JSON holds the generator states (integers wider than 64 bits) without
conversion, keeps doubles exactly, can be read by eye, and loading it cannot execute code, unlike
pickle. The costs: it is text, and `-inf` is not standard JSON, so illegal orders are stored as
`null`. The file is written to a temporary file and then renamed over the target, so an interrupted
save leaves the old checkpoint.

**Command line: `argparse`.** Alternative: `click`. `argparse` is in the standard library, gives
subcommands, required arguments and exit code 2, and range checks fit in its `type=` functions.
This adds no dependency.

**Tests: `pytest`.** Alternative: `unittest`. Parametrised cases cover many session splits and bad
arguments compactly, and `tmp_path` isolates files. The table tests compare against the supplied
`run_q_learning`, so the expected values do not come from my own loop.

**Dependency pinning: `uv` with `uv.lock`.** Alternative: `requirements.txt` with `==`. The lock
file also pins indirect dependencies with hashes, and `.python-version` fixes Python 3.12. The
cost is that a user must install uv.

**CI: GitHub Actions.** Alternative: GitLab CI. The repository is on GitHub, so no second service
is needed. It installs with `uv sync --locked`, which fails if the lock file is out of date, then
runs ruff and pytest.

## 3. Failure behaviour

| Failure | What the program does | Test |
|---|---|---|
| Argument missing or out of range | Usage and message, exit 2 | `test_argument_out_of_range`, `test_missing_argument` |
| Checkpoint missing | `checkpoint not found`, exit 1 | `test_missing_checkpoint`, `test_missing_file` |
| Truncated or non-checkpoint file | Message, exit 1 | `test_truncated_file`, `test_file_that_is_not_a_checkpoint` |
| Altered content | `checksum does not match`, exit 1 | `test_altered_value_is_detected` |
| Unknown format version | Names both versions, exit 1 | `test_other_format_version_is_refused` |
| Resume settings differ | Names the option and the saved value, writes nothing | `test_mismatched_resume_writes_nothing` |
| `--out` in a missing directory | Refused before training | `test_out_in_a_missing_directory` |
| Saving fails part way | Old file kept, temporary file removed | `test_failed_save_keeps_the_old_file` |
| Anything unforeseen, such as a fee too large for a float | One line with the error type, exit 1 | `test_unforeseen_failure_has_no_traceback` |

The last row is a deliberate catch-all in `cli.main`: the contract forbids tracebacks. Its cost is
that a programming error shows less detail.

**Not handled:** two `train` runs that resume the same file at the same time. Each save is complete,
but the later one overwrites the earlier one, and those days are lost without a warning. Handling
it would need a lock file held from load to save, or a check before the rename that the file on
disk is still the one that was loaded.

## 4. AI-use declaration

I used Claude (Anthropic, model Claude Sonnet 5.5), and it did the main work. Claude designed the
program and wrote the code in `shoplearn/`, the tests, `pyproject.toml`, `uv.lock`, the CI
workflow, the README and this file, and it made the commits listed with it as author. The three
functions in `shoplearn/learners.py` come from my Lab 07 submission, where Claude also wrote them.
`lab08_core.py` was supplied by the course.
