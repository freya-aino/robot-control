//! Staging optional experts, per SPECS.md Section 10.3: "Stage optional
//! experts asynchronously into a bounded cache; validate schema, checksum,
//! normalization and device memory before activation. Cold-load failure or
//! late retrieval retains a compatible current controller."
//!
//! [`ExpertCache::validate`] is the activation check, in the section's
//! order, and refuses with the first failure. [`Stager`] runs it off the
//! control thread: [`Stager::request`] hands an artifact to a worker and
//! [`Stager::poll`] collects results without blocking, so a slow or failed
//! load never stalls a decision; until a result arrives, the caller simply
//! keeps its current controller. Admitted experts are resident and their
//! memory is charged to the cache's budget until evicted.

use std::sync::mpsc::{channel, Receiver, Sender};

use robot_artifacts::hash::ContentId;
use robot_types::time::{Duration, Timestamp};

use crate::descriptor::SkillId;

/// An expert as loaded from storage.
#[derive(Clone, PartialEq, Debug)]
pub struct ExpertArtifact {
    /// The skill it implements.
    pub skill: SkillId,
    /// Input/output schema identifier it was exported with.
    pub schema: String,
    /// The bytes.
    pub bytes: Vec<u8>,
    /// Their content ID, from the manifest.
    pub checksum: ContentId,
    /// Whether observation normalizer statistics are present.
    pub has_normalizer: bool,
    /// Device memory needed when active, bytes.
    pub memory_bytes: u64,
}

/// Why an expert was not admitted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StageError {
    /// The schema differs from the controller's.
    Schema {
        /// Expected.
        expected: String,
        /// Found.
        found: String,
    },
    /// The bytes do not match their checksum.
    Checksum,
    /// No normalizer statistics: the weights cannot be used as trained.
    NoNormalizer,
    /// Not enough memory left in the budget.
    Memory {
        /// Needed.
        needed: u64,
        /// Free.
        free: u64,
    },
    /// The cache declares an expiry but the caller admitted without a
    /// clock, so the entry could never be found stale. Refused rather than
    /// admitted as immortal: SPECS.md Section 10.6 item 5 calls a cache
    /// without an expiry "a stale decision with better latency, which is
    /// not an improvement", and an unexpirable entry in a cache that
    /// claims an expiry is exactly that.
    ExpiryRequired,
    /// The artifact was already older than the cache's expiry when it was
    /// offered.
    Expired {
        /// Age at admission.
        age: Duration,
        /// The cache's expiry.
        expiry: Duration,
    },
}

impl core::fmt::Display for StageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Schema { expected, found } => {
                write!(f, "schema {found}, controller expects {expected}")
            }
            Self::Checksum => f.write_str("checksum mismatch"),
            Self::NoNormalizer => f.write_str("no observation normalizer"),
            Self::Memory { needed, free } => write!(f, "needs {needed} bytes, {free} free"),
            Self::ExpiryRequired => f.write_str(
                "this cache declares an expiry, so an expert must be admitted with a timestamp",
            ),
            Self::Expired { age, expiry } => {
                write!(f, "already {age} old, past the {expiry} expiry")
            }
        }
    }
}

impl core::error::Error for StageError {}

/// Resident experts within a memory budget.
#[derive(Clone, Debug)]
pub struct ExpertCache {
    schema: String,
    budget: u64,
    resident: Vec<Entry>,
    expiry: Option<Duration>,
}

/// One resident expert: its memory charge and, where the cache declares an
/// expiry, when it was admitted.
#[derive(Clone, PartialEq, Debug)]
struct Entry {
    skill: SkillId,
    memory_bytes: u64,
    admitted_at: Option<Timestamp>,
}

impl ExpertCache {
    /// A cache for experts of `schema` within `budget` bytes.
    #[must_use]
    pub fn new(schema: impl Into<String>, budget: u64) -> Self {
        Self {
            schema: schema.into(),
            budget,
            resident: Vec::new(),
            expiry: None,
        }
    }

    /// The same cache with an explicit expiry, after which a resident
    /// expert is stale and [`Self::expire`] evicts it.
    ///
    /// SPECS.md Section 10.6 item 5 permits caching "only with an explicit
    /// expiry and a recorded decision age". A cache built without this
    /// carries no expiry and never expires anything, which is honest for
    /// the staging cache of Section 10.3 as it was; declaring one here
    /// makes every admission require a timestamp, so an entry whose age
    /// cannot be known is refused rather than kept forever.
    #[must_use]
    pub fn with_expiry(mut self, expiry: Duration) -> Self {
        self.expiry = Some(expiry);
        self
    }

    /// The declared expiry, if any.
    #[must_use]
    pub const fn expiry(&self) -> Option<Duration> {
        self.expiry
    }

    /// Free bytes.
    #[must_use]
    pub fn free(&self) -> u64 {
        self.budget - self.resident.iter().map(|e| e.memory_bytes).sum::<u64>()
    }

    /// The activation checks of Section 10.3, against the current budget.
    pub fn validate(&self, a: &ExpertArtifact) -> Result<(), StageError> {
        validate(&self.schema, self.free(), a)
    }

    /// Admits a validated expert (re-checking memory, which may have
    /// changed since the worker validated it). The same skill's old entry
    /// is retired first, so replacing a resident expert is budgeted as the
    /// swap it is, not as both generations at once.
    pub fn admit(&mut self, a: &ExpertArtifact) -> Result<(), StageError> {
        if self.expiry.is_some() {
            return Err(StageError::ExpiryRequired);
        }
        self.admit_inner(a, None)
    }

    /// Admits a validated expert at a known time, recording it so the
    /// entry's age -- and therefore its expiry -- is measurable.
    ///
    /// # Errors
    ///
    /// [`StageError`] as [`Self::admit`] reports it, plus
    /// [`StageError::Expired`] when `produced_at` is already further in the
    /// past than the cache's expiry.
    pub fn admit_at(
        &mut self,
        a: &ExpertArtifact,
        produced_at: Timestamp,
        now: Timestamp,
    ) -> Result<(), StageError> {
        if let Some(expiry) = self.expiry {
            // A clock disagreement is treated as expired for the same
            // reason `expire` does: an age that cannot be computed is not
            // evidence of freshness.
            let age = now
                .since(produced_at)
                .map(|(age, _)| age)
                .unwrap_or(expiry + Duration::from_nanos(1));
            if age > expiry {
                return Err(StageError::Expired { age, expiry });
            }
        }
        self.admit_inner(a, Some(produced_at))
    }

    fn admit_inner(
        &mut self,
        a: &ExpertArtifact,
        admitted_at: Option<Timestamp>,
    ) -> Result<(), StageError> {
        let old = self.resident.clone();
        self.resident.retain(|e| e.skill != a.skill);
        if let Err(e) = self.validate(a) {
            self.resident = old;
            return Err(e);
        }
        self.resident.push(Entry {
            skill: a.skill,
            memory_bytes: a.memory_bytes,
            admitted_at,
        });
        Ok(())
    }

    /// Evicts an expert, freeing its memory.
    pub fn evict(&mut self, skill: SkillId) -> bool {
        let before = self.resident.len();
        self.resident.retain(|e| e.skill != skill);
        before != self.resident.len()
    }

    /// Resident skills.
    #[must_use]
    pub fn resident(&self) -> Vec<SkillId> {
        self.resident.iter().map(|e| e.skill).collect()
    }

    /// Evicts every resident expert older than the declared expiry,
    /// returning the skills evicted, newest first by nothing in
    /// particular -- order is the residency order.
    ///
    /// A cache with no declared expiry evicts nothing and says so by
    /// returning an empty list. An entry whose admission clock disagrees
    /// with `now` is treated as expired: a decision age that cannot be
    /// computed is not evidence of freshness.
    pub fn expire(&mut self, now: Timestamp) -> Vec<SkillId> {
        let Some(expiry) = self.expiry else {
            return Vec::new();
        };
        let mut evicted = Vec::new();
        self.resident.retain(|e| {
            let fresh = e
                .admitted_at
                .and_then(|at| now.since(at).ok())
                .is_some_and(|(age, _)| age <= expiry);
            if !fresh {
                evicted.push(e.skill);
            }
            fresh
        });
        evicted
    }

    /// The age of a resident expert at `now`, which is the recorded
    /// decision age item 5 requires alongside the expiry.
    #[must_use]
    pub fn age_of(&self, skill: SkillId, now: Timestamp) -> Option<Duration> {
        let at = self
            .resident
            .iter()
            .find(|e| e.skill == skill)?
            .admitted_at?;
        now.since(at).ok().map(|(age, _)| age)
    }
}

fn validate(schema: &str, free: u64, a: &ExpertArtifact) -> Result<(), StageError> {
    if a.schema != schema {
        return Err(StageError::Schema {
            expected: schema.to_owned(),
            found: a.schema.clone(),
        });
    }
    if a.checksum.verify(&a.bytes).is_err() {
        return Err(StageError::Checksum);
    }
    if !a.has_normalizer {
        return Err(StageError::NoNormalizer);
    }
    if a.memory_bytes > free {
        return Err(StageError::Memory {
            needed: a.memory_bytes,
            free,
        });
    }
    Ok(())
}

/// Background validation of staged experts.
pub struct Stager {
    tx: Sender<(ExpertArtifact, String, u64)>,
    rx: Receiver<(ExpertArtifact, Result<(), StageError>)>,
}

impl Default for Stager {
    fn default() -> Self {
        Self::new()
    }
}

impl Stager {
    /// Starts the worker.
    #[must_use]
    pub fn new() -> Self {
        let (tx, work) = channel::<(ExpertArtifact, String, u64)>();
        let (done, rx) = channel();
        std::thread::spawn(move || {
            for (a, schema, free) in work {
                let r = validate(&schema, free, &a);
                if done.send((a, r)).is_err() {
                    break;
                }
            }
        });
        Self { tx, rx }
    }

    /// Queues `artifact` for validation against `cache`'s schema and its
    /// free memory now. Never blocks.
    pub fn request(&self, cache: &ExpertCache, artifact: ExpertArtifact) -> bool {
        self.tx
            .send((artifact, cache.schema.clone(), cache.free()))
            .is_ok()
    }

    /// A finished validation, if any. Never blocks.
    pub fn poll(&self) -> Option<(ExpertArtifact, Result<(), StageError>)> {
        self.rx.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expert(skill: u32, mem: u64) -> ExpertArtifact {
        let bytes = vec![skill as u8; 16];
        ExpertArtifact {
            skill: SkillId(skill),
            schema: "obs-v3".into(),
            checksum: ContentId::of(&bytes),
            bytes,
            has_normalizer: true,
            memory_bytes: mem,
        }
    }

    fn at(ns: i64) -> Timestamp {
        Timestamp::sampling(ns, robot_types::time::ClockId::Simulation)
    }

    #[test]
    fn a_cache_with_an_expiry_refuses_an_admission_it_could_never_expire() {
        // The hazard Section 10.6 item 5 names: an entry admitted without a
        // clock in a cache that claims an expiry would live forever, which
        // is "a stale decision with better latency".
        let mut cache = ExpertCache::new("obs-v3", 100).with_expiry(Duration::from_millis(500));
        assert_eq!(cache.expiry(), Some(Duration::from_millis(500)));
        assert_eq!(cache.admit(&expert(1, 10)), Err(StageError::ExpiryRequired));
        assert!(cache.resident().is_empty(), "the refusal admitted nothing");
        // With a clock it is admitted and its age is readable.
        cache
            .admit_at(&expert(1, 10), at(0), at(100_000_000))
            .unwrap();
        assert_eq!(cache.resident(), vec![SkillId(1)]);
        assert_eq!(
            cache.age_of(SkillId(1), at(300_000_000)),
            Some(Duration::from_millis(300))
        );
    }

    #[test]
    fn an_artifact_already_past_the_expiry_is_refused_at_admission() {
        let mut cache = ExpertCache::new("obs-v3", 100).with_expiry(Duration::from_millis(100));
        assert_eq!(
            cache.admit_at(&expert(1, 10), at(0), at(250_000_000)),
            Err(StageError::Expired {
                age: Duration::from_millis(250),
                expiry: Duration::from_millis(100),
            })
        );
        assert!(cache.resident().is_empty());
        assert_eq!(cache.free(), 100, "a refused admission charges nothing");
    }

    #[test]
    fn expire_evicts_the_stale_and_keeps_the_fresh() {
        let mut cache = ExpertCache::new("obs-v3", 100).with_expiry(Duration::from_millis(100));
        cache.admit_at(&expert(1, 10), at(0), at(0)).unwrap();
        cache
            .admit_at(&expert(2, 10), at(80_000_000), at(80_000_000))
            .unwrap();
        assert_eq!(cache.free(), 80);

        // At 150 ms, expert 1 is 150 ms old (stale) and expert 2 is 70 ms.
        assert_eq!(cache.expire(at(150_000_000)), vec![SkillId(1)]);
        assert_eq!(cache.resident(), vec![SkillId(2)]);
        assert_eq!(cache.free(), 90, "an expired entry releases its memory");
        // Nothing stale left.
        assert!(cache.expire(at(150_000_000)).is_empty());
        // Later, the second goes too.
        assert_eq!(cache.expire(at(400_000_000)), vec![SkillId(2)]);
        assert!(cache.resident().is_empty());
        assert_eq!(cache.free(), 100);
    }

    #[test]
    fn an_entry_whose_clock_disagrees_counts_as_stale() {
        // An age that cannot be computed is not evidence of freshness.
        let mut cache = ExpertCache::new("obs-v3", 100).with_expiry(Duration::from_millis(100));
        cache.admit_at(&expert(1, 10), at(0), at(0)).unwrap();
        let other_clock = Timestamp::sampling(10_000_000, robot_types::time::ClockId::Source(7));
        assert_eq!(cache.expire(other_clock), vec![SkillId(1)]);
        assert!(cache.resident().is_empty());
    }

    #[test]
    fn a_cache_without_an_expiry_behaves_exactly_as_before() {
        // The staging cache of Section 10.3 as it was: no expiry declared,
        // so `admit` needs no clock and `expire` evicts nothing.
        let mut cache = ExpertCache::new("obs-v3", 100);
        assert_eq!(cache.expiry(), None);
        cache.admit(&expert(1, 10)).unwrap();
        assert_eq!(cache.resident(), vec![SkillId(1)]);
        assert!(cache.expire(at(i64::from(u32::MAX))).is_empty());
        assert_eq!(cache.resident(), vec![SkillId(1)]);
        assert_eq!(cache.age_of(SkillId(1), at(1)), None, "no clock, no age");
    }

    #[test]
    fn each_activation_check_refuses_in_turn() {
        let cache = ExpertCache::new("obs-v3", 100);
        assert_eq!(cache.validate(&expert(1, 50)), Ok(()));
        let mut e = expert(1, 50);
        e.schema = "obs-v2".into();
        assert!(matches!(cache.validate(&e), Err(StageError::Schema { .. })));
        let mut e = expert(1, 50);
        e.bytes[0] ^= 1;
        assert_eq!(cache.validate(&e), Err(StageError::Checksum));
        let mut e = expert(1, 50);
        e.has_normalizer = false;
        assert_eq!(cache.validate(&e), Err(StageError::NoNormalizer));
        assert_eq!(
            cache.validate(&expert(1, 500)),
            Err(StageError::Memory {
                needed: 500,
                free: 100
            })
        );
    }

    #[test]
    fn admission_charges_the_budget_and_eviction_frees_it() {
        let mut cache = ExpertCache::new("obs-v3", 100);
        cache.admit(&expert(1, 60)).unwrap();
        assert_eq!(cache.free(), 40);
        assert!(cache.admit(&expert(2, 60)).is_err());
        assert!(cache.evict(SkillId(1)));
        cache.admit(&expert(2, 60)).unwrap();
        assert_eq!(cache.resident(), vec![SkillId(2)]);
    }

    #[test]
    fn staging_runs_off_thread_and_polling_never_blocks() {
        let cache = ExpertCache::new("obs-v3", 100);
        let stager = Stager::new();
        assert!(stager.request(&cache, expert(3, 10)));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let (a, r) = loop {
            if let Some(x) = stager.poll() {
                break x;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        };
        assert_eq!(a.skill, SkillId(3));
        assert_eq!(r, Ok(()));
        assert!(stager.poll().is_none());
    }
}
