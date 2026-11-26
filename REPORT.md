# Report

## Part 1: What happened

Taking away θ̇ broke learning. With the full observation, SAC averages about −150 on every seed. Without velocity it scores between −1,087 and −1,290, about the same as the random policy (−1,247). The reason is that cos θ and sin θ alone can't tell me whether the pendulum is swinging up or down, and SAC's policy has no memory, so the right torque is ambiguous. Stacking the last two observations fixes this without giving θ̇ back: velocity is just the change in angle between frames. Stacked agents reach about −149, though they learn slower (≈30,000 steps vs ≈12,000).

## Part 2: Coding agents

### 1. Context

I'd give the agent the project instructions file, the environment's interface (observation and action spaces, units, what a step and a reset do), one existing feature to copy as a pattern, and the command that runs the tests. I'd also say what "done" means.

I'd leave out anything the feature doesn't need: unrelated modules, long training logs, old chat history, and anything secret.

Too much context hurts because the important constraints get buried, so the agent may miss or underweight them. It also costs more and gives it more chances to copy outdated or contradictory details. In my own task I kept the instructions file short on purpose: seeds, no hyperparameter changes, no invented numbers.

### 2. Asking well

"Make the SAC agent better" gives the agent no goal, metric or limits, so it is likely to start changing hyperparameters, which my rules forbid. A better version: "Mean evaluation return on reset seeds 1000–1019 is currently −X. Without changing the algorithm, try only learning_rate and batch_size, run 3 seeds, report mean and std in a table, and change nothing else. Stop and ask if you need to touch other files."

A task is the right size when it fits in one reviewable diff, has one clear goal, and ends in something I can check, like a test or a number. In my task I asked for one file per prompt, which made problems easy to spot. My own prompt also forgot to ask for a seeded random baseline.

### 3. Checking the output

Reading the code isn't enough, because agent code can look right and still be wrong. For an environment I'd run Gymnasium's check_env, print observation shapes for every variant, test reset and step against the 1.0 API, and confirm that the same seed gives the same trajectory. For a training script I'd run a short smoke test (a few thousand steps), confirm the seeds and hyperparameters match the task, compare against a random-policy baseline, and look at the learning curves.

My own example: Copilot's make_env passed its own checks, but its "stack" variant never removed the velocity. It showed up when the code was reviewed against the task and the expected shape (4,). Tests the agent writes check what the agent thinks the task is, so I also need checks of my own.

### 4. Invented numbers

The risk is that a made-up efficiency or capacity looks perfectly believable. The code runs, the plots look fine, and nobody notices that a guess has become the foundation of every result. Then someone could draw conclusions about the hospital system from numbers nobody ever checked.

To stop this, I'd write into the instructions file that the agent must never invent constants and should leave a TODO instead. All physical parameters would live in one config file, each with a source (datasheet, hospital data, paper) or a TODO, and I'd review changes to that file separately from the code. Before reporting anything, I'd scan the diff for new numeric values and test how sensitive the results are to the assumed ones.

### 5. Permissions and risks

On its own, I'd let the agent read files, run tests and run read-only commands, because none of those can hurt anything. Everything else needs my okay every time: installing packages, deleting or moving files, anything outside the project folder. I kept VS Code on manual permissions in this task and read each command before allowing it once. Committing locally is fine after I've looked at the diff, since it's easy to undo. Pushing I'd keep for myself: the repository is public, and a push is hard to take back.

The agent should never push, rewrite history or change my settings by itself. Two things must never end up in a prompt or a commit: API keys or passwords (including .env files), and private data like patient or hospital records.

### 6. Working as a team

The easiest way to avoid collisions is to make sure people rarely touch the same files. Each person gets their own branch and clear ownership, say one on the environment, one on training and one on evaluation, and each agent only works on its owner's branch. We'd all share one instructions file so the agents follow the same rules, and changes to it get reviewed like code.

For reviewability, pull requests stay small with one goal each, and a human reads every agent-written diff before it's merged. A quick automated check, like the tests or a short smoke run, runs on every pull request. We'd merge often so branches don't drift apart, and agree on shared interfaces such as observation shapes before anyone builds on them. A short note in the PR about what the agent did makes the review faster.