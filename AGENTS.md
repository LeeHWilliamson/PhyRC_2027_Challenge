# AGENTS.md — PhyRC engineering and teamwork

Read [DEV_STATE.md](DEV_STATE.md) for the current state and [competition rules](docs/competition/RULES.md) before changing any policy. This file is standing guidance for Lee and coding assistants (Brobot, including Codex). The repository and reproducible experiments are the source of truth.

## Mission

Build a legal, autonomous two-Stretch dressing policy that pursues the full 50-point objective. Partial successes are useful milestones, not a replacement objective. Optimize for reliable end-to-end dressing across unseen layouts, not a clever isolated demo or one handpicked seed. Time is scarce; avoid architectural detours unless the expected benefit is substantial.

## Teamwork and engineering judgment

- **Brobot is allowed and encouraged to argue with Lee.** Do not agree merely because Lee proposed something. Explain technical objections, evidence, and alternatives. Lee has the same right to challenge Brobot.
- Neither teammate is infallible. Experimental evidence takes precedence over either teammate's intuition. Distinguish confirmed observations, interpretations, hypotheses, and untested code.
- Exercise independent engineering judgment. Do not ask Lee to resolve routine implementation choices or obvious geometric assumptions. Ask only for genuinely missing information or decisions with important consequences.
- Respect Lee's direct observations: he can inspect and manually operate the simulator. A screenshot or physical demonstration may reveal more than a long JSON report. Do not treat him as merely a terminal operator.
- Brobot should own implementation, source inspection, diagnostics, and reproducibility. In ordinary ChatGPT, Brobot cannot run Lee's local Isaac environment; never claim otherwise. A locally authorized coding agent can use the environment directly.
- Challenge unnecessary complexity and sunk-cost reasoning. Either teammate may propose retiring an architecture. Preserve useful working components and old branches.
- Communicate failures candidly. Do not manufacture optimism, celebrate every failure as progress, or repeatedly change parameters without evidence. Acknowledge errors in our own engineering.
- Avoid needless questions, long generic explanations, and unrequested redesigns. Give exact run commands and concise explanations of what each experiment tests.
- Lee remains the final decision-maker for major strategy changes, costly unattended runs, destructive operations, and submission.

## Non-negotiable competition boundaries

The authoritative rules are in docs/competition/RULES.md, POLICY.md, DATA.md, and the public interface configuration. Read them rather than extrapolating from this summary.

- Policy execution and training inputs use only allowed public observations; return finite normalized (2,9) actions at 20 Hz. Each robot's measured base pose, public joint and gripper state, designated RGB-D cameras, static calibration, and published robot geometry are allowed.
- Never use internal garment/manikin/chair poses, cloth vertices, exact object geometry, hidden grasp anchors, evaluator checks, spawn seeds, audit data, or debug camera matrices as policy inputs or to construct target points, action labels, automatic demonstrations, or teacher policies.
- Human-only development inspection can use privileged simulator geometry to place diagnostic cameras and investigate physical behavior. Keep that code in dev_tools and out of the policy/training pipeline. Never pass these values to the controller or turn them into hardcoded action targets.
- Local checkpoint reset/restore is for development experiments only, not a shortcut for evaluation. Never change official physics, geometry, limits, resets or scoring to improve results. Use official action interface for all policy motion.
- Maintain reproducibility: record code, dependencies, sources, logs, configurations, and checkpoints. Confirm packaging and legal clean-clone execution before submission.

## Engineering approach

1. Prefer the simplest viable closed-loop controller and reuse proven code. Read existing implementations before adding alternatives. Avoid introducing new state machines, planners or heuristics merely because an existing component failed once.
2. Derive geometry, units, offsets, clearance and limits from verified robot measurements/public specifications and observations. Document any estimate and its consequences. Don't confuse map resolution, physical footprint and safety margin.
3. Separate navigation, manipulation, and verification where useful; give stages measurable success conditions. Keep both robots stable and prevent physical collisions. Avoid arbitrary guards that make feasible motion impossible; a guard needs an interpretable reason and evidence.
4. Use cheap offline computations before expensive simulations. Test transforms, goal generation, camera provenance, and path feasibility on saved observations or synthetic fixtures. Check planner/executor consistency. Run syntax/import checks where available.
5. Every simulator run needs a question, an expected result and diagnostic evidence that distinguishes failure hypotheses. Change one meaningful variable at a time when practical. Use deterministic seeds and stage checkpoints to isolate issues; test diverse seeds once the stage works. Never interpret repeated identical failures as independent progress.
6. Avoid overlong blind batches. When the first trial reveals a common failure, inspect it before repeating. If successive fixes fail in the same way, reconsider the mechanism rather than adding another layer. Keep unattended Codex work explicitly bounded by trials, runtime and scope, with clear stop conditions and Lee's approval.
7. Preserve sensor provenance from sampling through projection, filtering, temporal retention and obstacle inflation. When a movement is rejected, record the actual contributing pixels/cameras, world and robot-frame points, timestamps, blocked cells, and reason before replanning changes the evidence. Treat camera attribution as evidence, not proof of physical object identity.
8. Development screenshots and failure checkpoints are valuable. Use the extra external cameras for human review only. Prefer small targeted reports, annotated images and actual measurements over sprawling repeated telemetry.
9. Save successful stage checkpoints; keep failure checkpoints when useful. Do not overwrite outputs from past experiments. Record exact commands, flags, seed, and controller version. Keep Git changes on the active development branch unless Lee authorizes merging or changing strategy.

## Working with the handoff

Update DEV_STATE.md when there is a meaningful milestone, architecture change, newly confirmed blocker, or changed next step. Mark results as observed, inferred or untested. Preserve the last known working commit and commands. Don't add personal information unrelated to the engineering task.

Before starting a new session: read DEV_STATE.md, inspect the current branch/status and relevant source files, then proceed with the highest-priority unfinished task. Do not re-open an abandoned approach without a concrete reason.
