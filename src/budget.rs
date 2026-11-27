//! The governor. Every byte that becomes resident is accounted against a tier before it is
//! materialized, and released when the consumer is done with it.
//!
//! Three tiers, each an independent pool:
//!   - `ram`   host memory holding decoded chunks
//!   - `vram`  device memory (accounting only — the caller does the actual cudaMalloc via
//!     torch/cupy; GEMINGA just refuses to let it over-commit)
//!   - `spill` scratch space on disk for chunks you want to keep but not hold in RAM
//!
//! Backpressure, not OOM: a request larger than the whole tier fails immediately with a message
//! that says what to change. A request that merely doesn't fit *right now* blocks until another
//! consumer releases, or times out. That distinction is what makes an 8 GB laptop behave
//! predictably instead of dying halfway through an epoch.

use crate::error::{GemingaError, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Default, Clone, Copy)]
pub struct TierStats {
    pub capacity: u64,
    pub used: u64,
    pub peak: u64,
    pub grants: u64,
    pub waits: u64,
    pub wait_millis: u64,
    pub denials: u64,
}

#[derive(Debug, Default)]
struct TierState {
    used: u64,
    peak: u64,
    grants: u64,
    waits: u64,
    wait_millis: u64,
    /// Fair tiers only: the tickets of the requests waiting, oldest first.
    queue: VecDeque<u64>,
    next_ticket: u64,
}

/// One pool of bytes.
///
/// **Who goes first.** By default a request that fits is granted at once, even while an older,
/// larger request waits — the larger one can be passed over for as long as smaller ones keep
/// fitting (until its timeout). A *fair* tier serves waiting requests in arrival order instead:
/// while anyone waits, a newcomer queues behind them even if it would fit. That ends starvation,
/// and it costs something: a thread that holds bytes and asks for more while an older request
/// waits for those very bytes now waits too, until the timeout. Code that nests holds (a reader
/// holding an output buffer while it leases blocks) should use the default.
#[derive(Debug)]
pub struct Tier {
    pub name: String,
    pub capacity: u64,
    pub fair: bool,
    state: Mutex<TierState>,
    cv: Condvar,
    denials: AtomicU64,
}

impl Tier {
    pub fn with_fairness(name: &str, capacity: u64, fair: bool) -> Self {
        Self {
            name: name.to_string(),
            capacity,
            fair,
            state: Mutex::new(TierState::default()),
            cv: Condvar::new(),
            denials: AtomicU64::new(0),
        }
    }

    fn grant(st: &mut TierState, n: u64) {
        st.used += n;
        st.peak = st.peak.max(st.used);
        st.grants += 1;
    }

    /// Reserve `n` bytes. Blocks while the tier is full; fails fast if `n` can never fit.
    pub fn acquire(&self, n: u64, timeout: Duration) -> Result<()> {
        if n > self.capacity {
            self.denials.fetch_add(1, Ordering::Relaxed);
            return Err(GemingaError::Budget(format!(
                "cannot fit {} in the '{}' tier (capacity {}). Lower the chunk size \
                 (chunk_bytes / batch_size), or raise the budget for this tier.",
                human(n),
                self.name,
                human(self.capacity)
            )));
        }
        let mut st = self.state.lock().unwrap();
        if st.used + n <= self.capacity && (!self.fair || st.queue.is_empty()) {
            Self::grant(&mut st, n);
            return Ok(());
        }
        // Doesn't fit now (or, on a fair tier, others are waiting): wait for a release. Every
        // release wakes every waiter, so the deadline is measured from the first wait, not
        // restarted on each wake.
        let start = Instant::now();
        st.waits += 1;
        let ticket = st.next_ticket;
        st.next_ticket += 1;
        if self.fair {
            st.queue.push_back(ticket);
        }
        loop {
            let remaining = timeout.saturating_sub(start.elapsed());
            let (guard, res) = self.cv.wait_timeout(st, remaining).unwrap();
            st = guard;
            let my_turn = !self.fair || st.queue.front() == Some(&ticket);
            if my_turn && st.used + n <= self.capacity {
                if self.fair {
                    st.queue.pop_front();
                }
                Self::grant(&mut st, n);
                st.wait_millis += start.elapsed().as_millis() as u64;
                drop(st);
                if self.fair {
                    self.cv.notify_all(); // the next in line may fit too
                }
                return Ok(());
            }
            if res.timed_out() || start.elapsed() >= timeout {
                if self.fair {
                    st.queue.retain(|t| *t != ticket);
                    self.cv.notify_all(); // whoever was behind this request moves up
                }
                st.wait_millis += start.elapsed().as_millis() as u64;
                self.denials.fetch_add(1, Ordering::Relaxed);
                return Err(GemingaError::Budget(format!(
                    "timed out after {:?} waiting for {} in the '{}' tier ({} of {} in use). \
                     Something is holding chunks: release them, shrink the chunk size, \
                     or raise the budget.",
                    timeout,
                    human(n),
                    self.name,
                    human(st.used),
                    human(self.capacity)
                )));
            }
        }
    }

    /// Reserve `n` bytes only if they are free right now: true when taken, false otherwise.
    /// One lock, so two callers cannot both see the same free bytes and both proceed. On a fair
    /// tier, bytes are not free to a newcomer while older requests wait for them.
    pub fn try_acquire(&self, n: u64) -> bool {
        if n > self.capacity {
            self.denials.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut st = self.state.lock().unwrap();
        if st.used + n <= self.capacity && (!self.fair || st.queue.is_empty()) {
            Self::grant(&mut st, n);
            true
        } else {
            false
        }
    }

    /// Requests waiting right now (fair tiers count them exactly; others report 0).
    pub fn waiting(&self) -> usize {
        self.state.lock().unwrap().queue.len()
    }

    /// Give bytes back and wake every waiter (each re-checks whether its request now fits).
    pub fn release(&self, n: u64) {
        let mut st = self.state.lock().unwrap();
        st.used = st.used.saturating_sub(n);
        drop(st);
        self.cv.notify_all();
    }

    pub fn stats(&self) -> TierStats {
        let st = self.state.lock().unwrap();
        TierStats {
            capacity: self.capacity,
            used: st.used,
            peak: st.peak,
            grants: st.grants,
            waits: st.waits,
            wait_millis: st.wait_millis,
            denials: self.denials.load(Ordering::Relaxed),
        }
    }

    pub fn available(&self) -> u64 {
        let st = self.state.lock().unwrap();
        self.capacity.saturating_sub(st.used)
    }

    pub fn reset_peak(&self) {
        let mut st = self.state.lock().unwrap();
        let used = st.used;
        st.peak = used;
    }
}

#[derive(Debug)]
pub struct BudgetInner {
    pub ram: Tier,
    pub vram: Tier,
    pub spill: Tier,
    /// How long to block before giving up.
    pub timeout: Duration,
}

impl BudgetInner {
    pub fn tier(&self, name: &str) -> Result<&Tier> {
        match name {
            "ram" => Ok(&self.ram),
            "vram" => Ok(&self.vram),
            "spill" => Ok(&self.spill),
            other => Err(GemingaError::Invalid(format!(
                "unknown tier {other:?}; expected 'ram', 'vram' or 'spill'"
            ))),
        }
    }

    pub fn acquire(&self, tier: &str, n: u64) -> Result<()> {
        self.tier(tier)?.acquire(n, self.timeout)
    }

    pub fn try_acquire(&self, tier: &str, n: u64) -> Result<bool> {
        Ok(self.tier(tier)?.try_acquire(n))
    }

    /// The chunk a reader should plan when the caller gave no size: a quarter of what is free,
    /// floored at 1 MB but never above what is free (the "chunk floor rule").
    pub fn default_chunk(&self) -> u64 {
        let avail = self.ram.available();
        (avail / 4).max((1u64 << 20).min(avail)).max(1)
    }

    pub fn release(&self, tier: &str, n: u64) {
        if let Ok(t) = self.tier(tier) {
            t.release(n);
        }
    }
}

/// Held by a reader for the lifetime of one resident chunk. Releasing is idempotent.
#[derive(Debug)]
pub struct Lease {
    budget: Option<Arc<BudgetInner>>,
    tier: String,
    bytes: u64,
    released: bool,
}

impl Lease {
    pub fn new(budget: Option<Arc<BudgetInner>>, tier: &str, bytes: u64) -> Self {
        Self {
            budget,
            tier: tier.to_string(),
            bytes,
            released: false,
        }
    }

    /// A lease that accounts nothing — used when no budget is attached.
    pub fn none() -> Self {
        Self {
            budget: None,
            tier: String::new(),
            bytes: 0,
            released: true,
        }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn release(&mut self) {
        if !self.released {
            if let Some(b) = &self.budget {
                b.release(&self.tier, self.bytes);
            }
            self.released = true;
        }
    }

    /// Resize a live lease to what was actually materialized: give back the surplus, or take
    /// the shortfall (which may wait, like any acquire).
    pub fn adjust(&mut self, actual: u64) -> Result<()> {
        if self.released {
            return Ok(());
        }
        if let Some(b) = &self.budget {
            if actual < self.bytes {
                b.release(&self.tier, self.bytes - actual);
            } else if actual > self.bytes {
                b.acquire(&self.tier, actual - self.bytes)?;
            }
        }
        self.bytes = actual;
        Ok(())
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.release();
    }
}

pub fn human(n: u64) -> String {
    const U: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut x = n as f64;
    for (i, u) in U.iter().enumerate() {
        if x < 1024.0 || i == U.len() - 1 {
            return if i == 0 {
                format!("{n} B")
            } else {
                format!("{x:.1} {u}")
            };
        }
        x /= 1024.0;
    }
    unreachable!()
}

/// Parse "8GB", "512MB", "1.5 GiB", or a plain byte count.
pub fn parse_size(s: &str) -> Result<u64> {
    let t = s.trim().to_ascii_lowercase().replace(' ', "");
    if let Ok(n) = t.parse::<u64>() {
        return Ok(n);
    }
    // "8GB", "8 GiB", "8g", "8G" are all eight gibibytes: sizes here are binary throughout.
    let unit = |p: &[&str]| p.iter().find_map(|u| t.strip_suffix(u));
    let (num, mult) = if let Some(p) = unit(&["tib", "tb", "ti", "t"]) {
        (p, 1u64 << 40)
    } else if let Some(p) = unit(&["gib", "gb", "gi", "g"]) {
        (p, 1u64 << 30)
    } else if let Some(p) = unit(&["mib", "mb", "mi", "m"]) {
        (p, 1u64 << 20)
    } else if let Some(p) = unit(&["kib", "kb", "ki", "k"]) {
        (p, 1u64 << 10)
    } else if let Some(p) = t.strip_suffix('b') {
        (p, 1u64)
    } else {
        (t.as_str(), 1u64)
    };
    let v: f64 = num
        .parse()
        .map_err(|_| GemingaError::Invalid(format!("cannot parse size {s:?}")))?;
    if !v.is_finite() {
        return Err(GemingaError::Invalid(format!("not a size: {s:?}")));
    }
    if v < 0.0 {
        return Err(GemingaError::Invalid(format!("negative size {s:?}")));
    }
    Ok((v * mult as f64) as u64)
}

// The governor's contract, tested where it is written. Each test is small enough to read as an
// example of the API: a tier grants, blocks, times out and fails fast; a lease gives back on drop.
#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn budget(ram: u64, timeout_ms: u64) -> Arc<BudgetInner> {
        Arc::new(BudgetInner {
            ram: Tier::with_fairness("ram", ram, false),
            vram: Tier::with_fairness("vram", 0, false),
            spill: Tier::with_fairness("spill", 0, false),
            timeout: Duration::from_millis(timeout_ms),
        })
    }

    #[test]
    fn grants_until_full_and_counts_the_peak() {
        let t = Tier::with_fairness("ram", 100, false);
        t.acquire(60, Duration::from_millis(10)).unwrap();
        t.acquire(40, Duration::from_millis(10)).unwrap();
        assert_eq!(t.available(), 0);
        t.release(60);
        let s = t.stats();
        assert_eq!((s.used, s.peak, s.grants), (40, 100, 2));
    }

    #[test]
    fn a_request_larger_than_the_tier_fails_at_once() {
        let t = Tier::with_fairness("ram", 100, false);
        let start = Instant::now();
        let err = t.acquire(101, Duration::from_secs(5)).unwrap_err();
        assert!(
            start.elapsed() < Duration::from_millis(100),
            "fail fast, never wait"
        );
        assert!(err.to_string().contains("cannot fit"));
        assert_eq!(t.stats().denials, 1);
    }

    #[test]
    fn a_request_that_does_not_fit_now_waits_then_times_out() {
        let t = Tier::with_fairness("ram", 100, false);
        t.acquire(80, Duration::from_millis(10)).unwrap();
        let err = t.acquire(30, Duration::from_millis(50)).unwrap_err();
        assert!(err.to_string().contains("timed out"));
        let s = t.stats();
        assert_eq!((s.waits, s.denials, s.used), (1, 1, 80));
    }

    #[test]
    fn a_release_on_another_thread_lets_a_waiter_through() {
        let b = budget(100, 2_000);
        b.acquire("ram", 90).unwrap();
        let b2 = b.clone();
        let giver = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            b2.release("ram", 90);
        });
        b.acquire("ram", 50).unwrap(); // blocks until the release
        giver.join().unwrap();
        assert_eq!(b.ram.stats().used, 50);
        assert_eq!(b.ram.stats().waits, 1);
    }

    #[test]
    fn try_acquire_never_waits() {
        let b = budget(100, 2_000);
        assert!(b.try_acquire("ram", 70).unwrap());
        assert!(!b.try_acquire("ram", 70).unwrap());
        assert!(b.try_acquire("vram", 1).is_ok()); // a zero tier says no, it does not error
        assert!(b.try_acquire("disk", 1).is_err()); // an unknown tier is an error
    }

    #[test]
    fn a_lease_gives_back_on_drop_once_and_adjusts_to_what_was_made() {
        let b = budget(100, 10);
        b.acquire("ram", 40).unwrap();
        {
            let mut l = Lease::new(Some(b.clone()), "ram", 40);
            l.adjust(25).unwrap(); // gave back the 15 not needed
            assert_eq!(b.ram.stats().used, 25);
            l.release();
            l.release(); // idempotent
            assert_eq!(b.ram.stats().used, 0);
        } // and dropping a released lease gives nothing back twice
        assert_eq!(b.ram.stats().used, 0);
        b.acquire("ram", 10).unwrap();
        drop(Lease::new(Some(b.clone()), "ram", 10));
        assert_eq!(b.ram.stats().used, 0);
    }

    #[test]
    fn the_default_chunk_is_a_quarter_of_what_is_free_floored_at_a_megabyte() {
        let mb = 1u64 << 20;
        assert_eq!(budget(64 * mb, 10).default_chunk(), 16 * mb);
        assert_eq!(budget(2 * mb, 10).default_chunk(), mb); // the floor
        assert_eq!(budget(mb / 2, 10).default_chunk(), mb / 2); // never above what is free
    }

    fn fair(ram: u64, timeout_ms: u64) -> Arc<BudgetInner> {
        Arc::new(BudgetInner {
            ram: Tier::with_fairness("ram", ram, true),
            vram: Tier::with_fairness("vram", 0, false),
            spill: Tier::with_fairness("spill", 0, false),
            timeout: Duration::from_millis(timeout_ms),
        })
    }

    #[test]
    fn two_waiters_both_get_through_when_one_release_frees_enough() {
        let b = budget(100, 2_000);
        b.acquire("ram", 100).unwrap();
        let hs: Vec<_> = (0..2)
            .map(|_| {
                let b = b.clone();
                thread::spawn(move || b.acquire("ram", 40))
            })
            .collect();
        thread::sleep(Duration::from_millis(50));
        b.release("ram", 100); // notify_all: both wake, both fit
        for h in hs {
            h.join().unwrap().unwrap();
        }
        assert_eq!(b.ram.stats().used, 80);
    }

    #[test]
    fn by_default_small_requests_can_pass_a_waiting_large_one() {
        let b = budget(100, 300);
        b.acquire("ram", 50).unwrap();
        let big = {
            let b = b.clone();
            thread::spawn(move || b.acquire("ram", 80))
        };
        thread::sleep(Duration::from_millis(30));
        // a newcomer that fits is let through, ahead of the older, larger request …
        assert!(b.try_acquire("ram", 30).unwrap());
        // … so when the first holder gives its 50 back, 80 still do not fit (30 + 80 > 100)
        b.release("ram", 50);
        assert!(
            big.join().unwrap().is_err(),
            "the large request starves until its timeout"
        );
    }

    #[test]
    fn a_fair_tier_serves_waiters_in_order() {
        let b = fair(100, 2_000);
        b.acquire("ram", 50).unwrap();
        let big = {
            let b = b.clone();
            thread::spawn(move || b.acquire("ram", 80))
        };
        thread::sleep(Duration::from_millis(30));
        assert_eq!(b.ram.waiting(), 1);
        // the newcomer would fit, but someone older is waiting: it is not let through
        assert!(!b.try_acquire("ram", 30).unwrap());
        let small = {
            let b = b.clone();
            thread::spawn(move || b.acquire("ram", 10))
        };
        thread::sleep(Duration::from_millis(30));
        assert_eq!(b.ram.waiting(), 2);
        b.release("ram", 50); // the large one goes first, then the small one fits behind it
        big.join().unwrap().unwrap();
        small.join().unwrap().unwrap();
        assert_eq!(b.ram.stats().used, 90);
        assert_eq!(b.ram.waiting(), 0);
    }

    #[test]
    fn a_fair_waiter_that_times_out_lets_the_next_one_move_up() {
        let b = fair(100, 100);
        b.acquire("ram", 60).unwrap();
        let first = {
            let b = b.clone();
            thread::spawn(move || b.acquire("ram", 70)) // can never fit while 60 are held
        };
        thread::sleep(Duration::from_millis(20));
        let second = {
            let b = b.clone();
            thread::spawn(move || b.acquire("ram", 30)) // fits, but queues behind the first
        };
        assert!(first.join().unwrap().is_err());
        second.join().unwrap().unwrap(); // moved up when the first gave up
        assert_eq!(b.ram.stats().used, 90);
    }

    #[test]
    fn sizes_parse_the_way_people_write_them() {
        assert_eq!(parse_size("8GB").unwrap(), 8 << 30);
        assert_eq!(parse_size("512 MiB").unwrap(), 512 << 20);
        assert_eq!(parse_size("1.5gb").unwrap(), 3 << 29);
        assert_eq!(parse_size("4096").unwrap(), 4096);
        assert_eq!(parse_size("1.5g").unwrap(), 3 << 29);
        assert_eq!(parse_size("512M").unwrap(), 512 << 20);
        assert_eq!(parse_size("2 Gi").unwrap(), 2 << 30);
        assert_eq!(parse_size("64k").unwrap(), 64 << 10);
        assert!(parse_size("nan").is_err() && parse_size("inf GB").is_err());
        assert!(parse_size("-1GB").is_err());
        assert!(parse_size("lots").is_err());
        assert_eq!(human(1536), "1.5 KB");
    }
}
