// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training dashboards in which a loss spike
// or a dropped measurement survives any zoom level, for its clients. If your
// team needs expertise in monitoring long machine-learning runs, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A bounded series that keeps a whole training run in view.
//!
//! The latest samples are kept exactly, in a live ring. A sample the live
//! ring lets go is folded into the coarse ring, whose buckets each keep the
//! minimum, the maximum, the mean and how many samples were gaps (sent as
//! `null`, never `0`). When the coarse ring fills, neighbouring buckets are
//! merged in pairs, so the first step of the run stays in view however long
//! it runs while memory stays bounded. Drawn at any width, a column takes
//! every bucket and sample that falls in it, so a one-step spike shows as
//! its column's maximum and a gap as a marked column, never smoothed away.

use std::collections::VecDeque;

/// Samples kept exactly.
pub const LIVE: usize = 512;
/// Buckets kept for everything older.
pub const COARSE: usize = 256;

/// One sample: the step it was taken at, the wall-clock seconds since the
/// run's first job started (when reported), and the value (`None`: a gap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// The optimiser step.
    pub step: u64,
    /// Seconds since the first job of the stage started, across restarts.
    pub elapsed: Option<f64>,
    /// The value; `None` when it was sent unrepresentable.
    pub value: Option<f64>,
}

/// Where a sample or bucket sits along the x axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum XAxis {
    /// By optimiser step.
    #[default]
    Step,
    /// By wall clock.
    Clock,
}

impl XAxis {
    /// The other axis.
    #[must_use]
    pub fn next(self) -> Self {
        match self {
            XAxis::Step => XAxis::Clock,
            XAxis::Clock => XAxis::Step,
        }
    }

    /// Its name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            XAxis::Step => "step",
            XAxis::Clock => "wall clock",
        }
    }
}

/// Consecutive samples folded together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bucket {
    /// The first sample's step.
    pub first_step: u64,
    /// The last sample's step.
    pub last_step: u64,
    /// The first sample's elapsed seconds, when reported.
    pub first_elapsed: Option<f64>,
    /// The smallest value (meaningless when `count` is 0).
    pub min: f64,
    /// The largest value.
    pub max: f64,
    sum: f64,
    /// Samples with a value.
    pub count: u32,
    /// Samples that were gaps.
    pub gaps: u32,
}

impl Bucket {
    fn of(sample: Sample) -> Self {
        let mut bucket = Bucket {
            first_step: sample.step,
            last_step: sample.step,
            first_elapsed: sample.elapsed,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            sum: 0.0,
            count: 0,
            gaps: 0,
        };
        bucket.add(sample.value);
        bucket
    }

    fn add(&mut self, value: Option<f64>) {
        match value.filter(|v| v.is_finite()) {
            Some(v) => {
                self.min = self.min.min(v);
                self.max = self.max.max(v);
                self.sum += v;
                self.count += 1;
            }
            None => self.gaps += 1,
        }
    }

    fn absorb(&mut self, later: &Bucket) {
        self.last_step = later.last_step;
        self.first_elapsed = self.first_elapsed.or(later.first_elapsed);
        self.min = self.min.min(later.min);
        self.max = self.max.max(later.max);
        self.sum += later.sum;
        self.count += later.count;
        self.gaps += later.gaps;
    }

    /// The mean of its values; `None` when every sample was a gap.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| (self.sum / f64::from(self.count)).clamp(self.min, self.max))
    }

    /// Where it sits along `axis`: its first sample's place.
    fn x(&self, axis: XAxis) -> Option<f64> {
        match axis {
            XAxis::Step => Some(self.first_step as f64),
            XAxis::Clock => self.first_elapsed,
        }
    }
}

/// A series in two tiers: see the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub struct Tiered {
    live: VecDeque<Sample>,
    live_capacity: usize,
    coarse: VecDeque<Bucket>,
    coarse_capacity: usize,
    /// The bucket being filled from the live ring, and how many samples it
    /// holds.
    filling: Option<(Bucket, usize)>,
    /// Samples per coarse bucket: doubles each time the coarse ring is
    /// merged.
    span: usize,
}

impl Default for Tiered {
    fn default() -> Self {
        Self::new(LIVE, COARSE)
    }
}

impl Tiered {
    /// A series keeping `live` samples exactly and at most `coarse` buckets.
    #[must_use]
    pub fn new(live: usize, coarse: usize) -> Self {
        Self {
            live: VecDeque::with_capacity(live.max(1)),
            live_capacity: live.max(1),
            coarse: VecDeque::new(),
            coarse_capacity: coarse.max(2),
            filling: None,
            span: 1,
        }
    }

    /// Appends a sample.
    pub fn push(&mut self, sample: Sample) {
        self.live.push_back(sample);
        if self.live.len() > self.live_capacity {
            if let Some(oldest) = self.live.pop_front() {
                self.fold(oldest);
            }
        }
    }

    fn fold(&mut self, sample: Sample) {
        let (bucket, n) = match self.filling.take() {
            Some((mut bucket, n)) => {
                bucket.absorb(&Bucket::of(sample));
                (bucket, n + 1)
            }
            None => (Bucket::of(sample), 1),
        };
        if n < self.span {
            self.filling = Some((bucket, n));
            return;
        }
        self.coarse.push_back(bucket);
        if self.coarse.len() > self.coarse_capacity {
            let merged: VecDeque<Bucket> = self
                .coarse
                .make_contiguous()
                .chunks(2)
                .map(|pair| {
                    let mut first = pair[0];
                    if let Some(second) = pair.get(1) {
                        first.absorb(second);
                    }
                    first
                })
                .collect();
            self.coarse = merged;
            self.span *= 2;
        }
    }

    /// Everything held, oldest first, as buckets (a live sample is a bucket
    /// of one).
    pub fn buckets(&self) -> impl Iterator<Item = Bucket> + '_ {
        self.coarse
            .iter()
            .copied()
            .chain(self.filling.map(|(b, _)| b))
            .chain(self.live.iter().map(|s| Bucket::of(*s)))
    }

    /// The samples kept exactly, oldest first.
    pub fn live(&self) -> impl Iterator<Item = &Sample> {
        self.live.iter()
    }

    /// How many buckets the coarse ring holds.
    #[must_use]
    pub fn coarse_len(&self) -> usize {
        self.coarse.len()
    }

    /// The last sample.
    #[must_use]
    pub fn last(&self) -> Option<&Sample> {
        self.live.back()
    }

    /// Everything held, folded into one bucket; `None` when empty.
    #[must_use]
    pub fn summary(&self) -> Option<Bucket> {
        self.buckets().reduce(|mut a, b| {
            a.absorb(&b);
            a
        })
    }

    /// The range of x along `axis`; `None` when nothing has a place on it.
    #[must_use]
    pub fn x_range(&self, axis: XAxis) -> Option<(f64, f64)> {
        let mut xs = self.buckets().filter_map(|b| b.x(axis));
        let first = xs.next()?;
        Some(xs.fold((first, first), |(lo, hi), x| (lo.min(x), hi.max(x))))
    }

    /// The series drawn `width` columns wide over `range` along `axis`: each
    /// column every bucket whose place falls in it, folded; `None` for a
    /// column nothing falls in.
    #[must_use]
    pub fn columns(&self, axis: XAxis, range: (f64, f64), width: usize) -> Vec<Option<Bucket>> {
        let mut out: Vec<Option<Bucket>> = vec![None; width];
        if width == 0 {
            return out;
        }
        for bucket in self.buckets() {
            let Some(at) = bucket.x(axis).and_then(|x| column_of(x, range, width)) else {
                continue;
            };
            match &mut out[at] {
                Some(held) => held.absorb(&bucket),
                slot @ None => *slot = Some(bucket),
            }
        }
        out
    }
}

/// The column of `x` among `width` columns spanning `range`, both ends
/// included; `None` outside it.
#[must_use]
pub fn column_of(x: f64, range: (f64, f64), width: usize) -> Option<usize> {
    let (lo, hi) = range;
    if width == 0 || !x.is_finite() || x < lo || x > hi {
        return None;
    }
    if hi <= lo {
        return Some(0);
    }
    let at = ((x - lo) / (hi - lo) * (width as f64 - 1.0)).round() as usize;
    Some(at.min(width - 1))
}
