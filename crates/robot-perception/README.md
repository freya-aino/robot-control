# robot-perception

Floating-base state estimation with covariance consistency, per SPECS.md
§11.2. Depends only on `robot-types`.

## What's here

| Module | Contents |
| --- | --- |
| `linear_kf` | `KalmanFilter`: generic discrete-time linear-Gaussian KF — predict, innovation, Mahalanobis gating, Joseph-form update |
| `attitude` | `AttitudeFilter`: multiplicative error-state attitude filter with gyro bias, built on `linear_kf` |
| `contact` | `ContactClassifier`: per-site hysteresis contact detection with confidence |
| `base` | `BaseEstimator`: base position and velocity in the world frame, propagated by world-frame IMU acceleration over the measured `dt`, corrected by stance-leg velocity (`leg_velocity`, checked against a rigidly moving base) and flat-ground height. Mahalanobis-gated, so a slipping foot is rejected and counted, not believed. Dropouts only predict |
| `opponent` | `OpponentTracker`: a constant-velocity track with gated detections, coasting through occlusion with growing uncertainty, reporting its age, and dropping the track (returning `None`) past the maximum age |
| `noise` | `NoisyChannel`: bias random walk, white noise, quantization and delay applied to `robot-sim`'s ideal sensor readings, with `record()` naming the injection point and seed (`crates/robot-sim/specs` Appendix B S-06's default location) |
| `consistency` | `Consistency`: NEES accumulation with the mean and the fraction inside the chi-square 95 % interval, the §11.2 comparison against synthetic truth |

Every one of SPECS.md §11.2's required specifications — "orientation/error-
state conventions, IMU bias dynamics, contact assumptions, covariance
propagation and measurement gating" — is named explicitly in `attitude`'s
module documentation rather than left implicit; see that file's doc comment
for the table mapping each requirement to its implementation.

This is an authored baseline under the policy of
`docs/decisions/0003-std-only-default-closure.md`: SPECS.md Appendix B.2.9's candidates (`multicalc`, `numeris`,
`typed_kalman`, `kfilter`) are all still `unverified`, and this crate is
what the project runs, and what any future candidate must be compared
against, until one of them clears Appendix B.6.

## A Jacobian bug the test suite caught

SPECS.md §11.2: "Autodiff Jacobians are optional and require validation, as
do hand-derived Jacobians." `measurement_jacobian`'s first draft had the
wrong sign — `measurement_jacobian_matches_central_finite_differences`
failed immediately, and two downstream tests
(`accelerometer_correction_reduces_a_known_tilt_error` and one gating test)
failed with it, because a wrong-signed Jacobian drives a Kalman update in
the wrong direction. This is recorded here because it is exactly the
scenario the finite-difference check exists for: a plausible-looking
hand derivation that is simply wrong, caught before it reached anything
downstream of this crate. The fixed derivation is explained in the function's
own doc comment.

The same guard now covers the other hand-derived matrix here. `propagate`
built the error-state transition `F` — the small-angle `exp(-[ω]ₓ dt)` block
and the `-I dt` gyro-bias block — by hand, and nothing differentiated it; it
was exercised only indirectly through nominal-state tests, where a sign or
transpose slip would have corrupted the covariance rather than the state and
surfaced, if at all, as a consistency failure far from its cause. `F` is now
`error_state_transition`, checked by
`error_state_transition_matches_central_finite_differences_of_the_exact_propagation`
against central differences of the exact nonlinear error propagation, at an
attitude 0.6 rad off identity and a rate with three distinct non-zero
components (both needed: the generator is antisymmetric, so a transpose is
invisible at zero rate and on the diagonal). The worst element-wise gap is
3.05e-6 at `dt` = 1 ms, which is the documented `(|ω| dt)²` truncation and
not an error;
`the_error_state_transition_residual_shrinks_quadratically_as_the_step_halves`
pins that down by measuring a 4.000x reduction when `dt` halves, where a sign
or transpose slip would give 2x. The derivation was found correct: the three
mutations (flipping the `-[ω]ₓ dt` sign, transposing it, flipping the bias
block's sign) raise the worst gap to 4.2e-3, 4.2e-3 and 2.0e-3 against a
tolerance of 1e-4. Both blocks of `F` are covered; the lower rows (`δb⁺ = δb`)
are exact by construction and are checked by the same loop.

The third hand-derived matrix here is not a Jacobian and needed a different
guard. `base`'s process-noise covariance `q` — the discrete white-noise-
acceleration discretization of the double integrator, `σ²t⁴/4`, `σ²t³/2`,
`σ²t²` per axis — was validated only *indirectly*, through the NEES runs
below, and that is the guard least able to catch it: NEES scales linearly
with a constant-factor error in `q`, and the assertion here bounds the mean
only to 0.5n–2n, so a `q` off by a factor of two could pass. The
construction is now `process_noise`, with its derivation in its doc comment,
and `the_process_noise_matrix_matches_the_closed_form_white_noise_acceleration_blocks`
compares it element-wise at `t` = 1 ms, 5 ms and 1/3 s with `σ` = 0.37
against the closed form built independently as the rank-one outer product
`σ² g gᵀ`, `g = [t²/2, t]ᵀ`, so the check cannot agree by sharing the
implementation's expressions. Unlike the finite-difference checks this is an
algebraic identity, so the tolerance is 8 ulps relative and structural zeros
must be exactly zero; the worst measured relative gap is **0** — the two
routes agree bit for bit. A companion test,
`the_process_noise_matrix_is_symmetric_and_scales_as_the_model_says`, pins
the two structural consequences: exact symmetry, and `q_pv² = q_pp q_vv`,
which holds only for a rank-one block, i.e. only when position and velocity
are driven by the same scalar acceleration. The derivation was found
correct. Six mutations are all killed — velocity block doubled (relative gap
1e0), both cross terms dropped (1e0), one cross term dropped so `q` is
asymmetric (1e0), a cross term written to the wrong axis (1e0), and the
continuous-time `σ²t³/3` position block confused for this one (1.33e3) —
and a transpose *within* an axis block is a no-op, since each block is
symmetric by construction.

`opponent::predict_to` used to build that same matrix from its own copy of
the same six lines, so the analytic guard covered one copy and not the other.
The two constructions were compared and found identical in every respect —
same 6x6 dimension, same `[p; v]` axis layout on the `(i, i + 3)` pairs, same
`σ²` convention, same interval in seconds, same four expressions — so they
are now one `pub(crate) fn process_noise` in `base`, called by both
`base::propagate` and `opponent::predict_to`. One derivation, one guard: the
two tests above are the guard for both call sites.

What keeps the shared helper from being bypassed again is
`coasting_grows_the_covariance_by_exactly_the_guarded_process_noise_matrix`,
which recomputes `F P Fᵀ + base::process_noise(q_acc, dt)` from the tracker's
pre-coast covariance, with `dt` read off the tracker's own clock, and
requires bit-for-bit equality with the covariance `predict_to` produced —
admissible because `KalmanFilter::predict` performs that same sequence on
those same inputs. Four mutations, each confirmed applied by a diff against a
pristine copy before the run: the velocity block doubled, both cross terms
dropped, and a cross term written to the wrong axis each fail both of `base`'s
analytic tests and — the point of the exercise — leave both of `opponent`'s
pre-existing coasting tests passing, which is what "only indirectly checked"
cost; scaling the call site's `σ` by 0.5 fails the new call-site test alone.

The last hand-derived matrix in this crate was `attitude::propagate`'s
process noise `q_proc`, and it had no direct guard either — only the
indirect one, and the indirect one is the weakest available here for exactly
the reason given above: a consistency check asks whether the reported
covariance matches the error spread, and a `q` wrong by a factor scales both
sides. Measured, not argued: when `base`'s `q` was mutated, both of
`opponent`'s pre-existing coasting tests still passed, and the same holds
here — every pre-existing `attitude` test passes under all six `q_proc`
mutations below. It is a much smaller derivation than `base`'s (diagonal, no
cross terms, `variance · dt` on both blocks), so only two things can be
wrong: the power of `dt`, and the two variances swapped across blocks. The
construction is now `process_noise`, with its derivation in its doc comment,
and `the_process_noise_matrix_matches_the_closed_form_gyro_and_bias_walk_blocks`
compares it element-wise at `dt` = 1 ms, 5 ms and 1/3 s with the two
variances deliberately 15x apart (0.041 and 0.0027 — equal variances could
never catch a swap) against the closed form built independently as two
scaled 3x3 identity blocks placed on the `δθ` and `δb` halves. As in `base`
this is an algebraic identity, so the tolerance is 4 ulps relative and the
structural zeros must be exactly zero; the worst measured relative gap is
**0**. A companion test,
`the_process_noise_matrix_is_linear_in_the_step_and_separates_the_two_variances`,
pins the two properties a tolerance cannot express: exact linearity in `dt`
(doubling the step doubles every entry bit for bit, which rules out any
other power of `dt`), and that the `δθ` block responds only to the gyro
variance while the `δb` block responds only to the bias-walk variance, which
kills a swap independently of their values. The derivation was found
correct: `q_proc` is the first-order discretization of this module's error
model, `diag(σ_g² dt · I₃, σ_b² dt · I₃)`, and the exact (Van Loan)
discretization's extra `σ_b² dt³/3` attitude term and `-σ_b² dt²/2` cross
term — nine or more orders of magnitude below `σ_g² dt` at this filter's
steps — are named in the doc comment as deliberately dropped rather than
left unsaid. Six mutations are all killed, each confirmed applied by a diff
against a pristine copy before the run: the two variances swapped, `dt`
raised to `dt²` in the gyro block and in the bias block, the gyro block
doubled, the bias block halved, and the Van-Loan cross term written in. The
swap, both `dt²` mutations and the cross term fail both tests; the two pure
scalings fail the element-wise test alone, which is the expected division of
labour — a scaling is still linear in `dt` and still block-separated.

This is still qualification against synthetic truth only, as everything else
in this crate is: a finite-difference check says the matrix matches the model
it was derived from, not that the model matches an IMU. The same holds, more
sharply, of the analytic `q` check: it establishes that `q` is the exact
discretization of the piecewise-constant-acceleration model, and nothing at
all about whether that model, or the `q_acc` handed to it, describes a real
accelerometer — a real IMU's acceleration error is not an i.i.d. constant
held over each interval, and carries bias and scale-factor structure this `q`
does not represent. That limit is now shared by both call sites, the base
estimator's and the opponent tracker's, exactly as the derivation is. It
extends word for word to `attitude`'s `q_proc`: its guard shows the matrix is
the exact first-order discretization of the gyro-plus-bias-random-walk model
it was derived from, and nothing about whether that model, or the
`gyro_noise_variance` and `bias_random_walk_variance` handed to it, describe a
real gyro — a real gyro's error is not white plus a pure random walk, and
carries scale-factor, temperature and axis-misalignment structure this `q`
does not represent.

## Where this estimator stops

The accelerometer correction gates on specific-force *magnitude* as a proxy
for "the body is approximately static," and now also on an explicit,
robot-independent contact condition. SPECS.md §11.2 asks the module to
specify its contact assumption; the answer is `ContactSupport`:
`correct_with_accelerometer_in_contact` refuses the update outright for an
`Airborne` body (a ballistic body's specific force carries no attitude
information, and a swing-phase reading can pass the magnitude band while
the body genuinely accelerates — exactly the sample the proxy wrongly
admits; the test constructs one and shows contact knowledge refusing it),
passes `Supported` and `Unknown` through to the magnitude and Mahalanobis
gates unchanged, and reports the decision in `CorrectionReport`.
`ContactSupport::from_confidences` derives the condition conservatively
from `ContactClassifier` outputs: one confident contact is support,
airborne needs *every* site confidently off, and an uncertain sensor
degrades to `Unknown` rather than asserting flight. Which sites make up
"support" on a particular robot stays the integrating crate's knowledge
(C-02); this filter only consumes the condition.

## Qualification against synthetic truth

§11.2: "Qualify filters under timestamp jitter, dropouts, outliers, slip
and poorly conditioned observations. Compare observable-state error and
covariance consistency against analytic or synthetic truth." The base
estimator's tests run 2000 steps with:
- ±20 % timestamp jitter;
- accelerometer and leg-velocity noise;
- a dropout every tenth step;
- in one run, 50 steps of a sliding foot.

They check the final velocity error and the mean NEES of the six-state
error, which must lie within a factor of two of its ideal. With the slip,
they check that at least 40 slipped measurements were rejected and the
estimate stayed accurate. No percentage threshold is assumed. The NEES
statistic itself is tested against errors drawn from a known covariance,
and against the same errors with an overconfident one.

## Testing

`cargo test -p robot-perception`: 34 tests, including the analytic check of
the shared `process_noise` covariance against its closed form and the
call-site check that `opponent`'s coasting uses it, the matching analytic and
structural checks of `attitude`'s `q_proc`, and the airborne refusal of a misleading at-gravity reading and the conservative `ContactSupport` derivation. The original 15 cover the Kalman filter checked
against analytic constant-velocity tracking, covariance collapse under a
near-perfect sensor, Mahalanobis-gate outlier rejection, and Joseph-form
positive-semidefiniteness after 200 updates (via eigenvalue check); the
attitude filter checked against exact rigid-body integration for constant
angular rate, both hand-derived matrices (the measurement Jacobian and the
error-state transition `F`) validated by central finite differences, tilt-
error convergence under repeated correction, the specific-force magnitude
gate, and bias correctly offsetting the integrated rotation; the contact
classifier checked for hysteresis (no chatter inside the band) and for
confidence ordering. The new ones cover the leg-velocity formula, base
estimation accuracy and consistency, slip gating, NEES against known and
overconfident covariances, the chi-square interval, opponent coasting
and aging, and false-detection rejection and track restart, and the noise model (white spread, square-root bias growth, quantization and delay).
