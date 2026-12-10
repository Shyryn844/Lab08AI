# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
| --- | --- | --- |
| Q table | Saved | It contains what the learner has learned so far. |
| Visit counts for each state/action | Saved | They determine the next decaying step size. |
| Shop stock, day in current episode and demand RNG state | Saved | They preserve the exact next shop transition. |
| Agent RNG state | Saved | It preserves the exact next exploration choice. |
| Fee, seed and learning settings | Saved | They identify the run and validate resume settings. |
| Legality mask and shop parameters | Recomputed | They are deterministic from the fixed shop rules and fee. |
| Greedy policy, score and optimum | Recomputed | They are derived from the Q table and shop model. |

Saving only fee, seed and days would require replaying every previous training day. That repeats all environment steps and Q updates, so resume becomes slower as the run grows. It also depends on the exact same code, random-number generator implementation, update order and settings remaining unchanged. Saving the learner and both random streams avoids replay and continues from the precise state.

## 2. Tools and storage

- **Checkpoint format:** JSON; considered pickle, but JSON is readable and does not execute Python objects when loaded.
- **Command line library:** argparse; considered Click, but argparse is included with Python and is sufficient for these commands.
- **Test tool:** pytest; considered unittest, but pytest makes the checks concise.
- **Dependency pinning:** requirements.txt with exact versions; considered an unconstrained NumPy dependency, but exact pins make installs reproducible.
- **CI:** GitHub Actions; considered running tests manually only, but CI can run the test suite on every push.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
| --- | --- | --- |
| Checkpoint file is missing or invalid JSON | Prints a short error to stderr and exits non-zero. | `test_missing_checkpoint` |
| Checkpoint has an unsupported version | Prints a short error and exits non-zero. | `test_bad_version` |
| Resume fee or seed differs | Rejects resume before writing the output. | `test_resume_mismatch` |
| Invalid command-line range | argparse rejects the argument. | `test_invalid_days` |

One failure not fully handled is a sudden power loss while the operating system is writing to the storage device. The checkpoint is written to a temporary file and then replaced atomically, but hardware or filesystem failure would require backups or a more durable storage system.

## 4. AI-use declaration

I used ChatGPT to explain the assignment, plan the project structure, draft and review Python code, tests, README and these design notes. I reviewed and ran the code and used the supplied Lab 08 core and Lab 07 notebook as the course sources.
