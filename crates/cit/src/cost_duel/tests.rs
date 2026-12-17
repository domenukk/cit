use super::*;

#[test]
fn cost_duel_filters_cold_start_and_selects_cheaper_arm() {
    let mut duel = CostDuel::new();
    let units = [100.0, 100.0];

    // Warm up First arm (10 ns/unit = 1,000 ns/batch after initial 4,000 ns cold start)
    // and Second arm (25 ns/unit = 2,500 ns/batch).
    for step in 0..20_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let ns = match dec.arm {
                DuelArm::First => {
                    if step < 400 {
                        4_000
                    } else {
                        1_000
                    }
                }
                DuelArm::Second => 2_500,
            };
            duel.record(dec.arm, 100.0, ns);
        }
        if dec.settled {
            assert_eq!(dec.arm, DuelArm::First);
            break;
        }
    }

    let first_est = duel.estimated_nanos_per_unit(DuelArm::First).expect("First measured");
    let second_est = duel.estimated_nanos_per_unit(DuelArm::Second).expect("Second measured");
    assert!(
        (first_est - 10.0).abs() < 1.0,
        "cold-start group filter must converge to 10 ns/unit, got {first_est}"
    );
    assert!((second_est - 25.0).abs() < 1.0, "expected 25 ns/unit, got {second_est}");
}

#[test]
fn cost_duel_switches_when_second_arm_is_cheaper() {
    let mut duel = CostDuel::new();
    let units = [100.0, 100.0];
    let mut settled_arm = None;

    for _ in 0..20_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let ns = match dec.arm {
                DuelArm::First => 3_000,  // 30 ns/unit
                DuelArm::Second => 1_000, // 10 ns/unit
            };
            duel.record(dec.arm, 100.0, ns);
        }
        if dec.settled {
            settled_arm = Some(dec.arm);
            break;
        }
    }
    assert_eq!(settled_arm, Some(DuelArm::Second));
}

#[test]
fn non_positive_or_nan_units_do_not_poison_cost_duel() {
    let mut duel = CostDuel::new();
    duel.record(DuelArm::First, 0.0, 1_000);
    duel.record(DuelArm::First, -5.0, 1_000);
    duel.record(DuelArm::First, f64::NAN, 1_000);
    duel.record(DuelArm::First, f64::INFINITY, 1_000);
    let d_nan = duel.decide(DuelArm::First, [f64::NAN, -1.0]);
    assert_eq!(d_nan.arm, DuelArm::First);
    let d_inf = duel.decide(DuelArm::First, [f64::INFINITY, 0.0]);
    assert_eq!(d_inf.arm, DuelArm::First);
    assert_eq!(f64_clamped_to_u64(f64::NAN, 16.0, 1024.0), 16);
    assert_eq!(duel.estimated_nanos_per_unit(DuelArm::First), None);
}

#[test]
fn f64_clamped_to_u64_clamps_infinities_and_large_magnitudes() {
    assert_eq!(f64_clamped_to_u64(f64::INFINITY, 16.0, 1024.0), 1024);
    assert_eq!(f64_clamped_to_u64(f64::NEG_INFINITY, 16.0, 1024.0), 16);
    let two_pow_54 = 18_014_398_509_481_984.0;
    let two_pow_55 = 36_028_797_018_963_968.0;
    assert_eq!(f64_clamped_to_u64(two_pow_54, 1.0, two_pow_55), 18_014_398_509_481_984);
}

#[test]
fn mid_streak_nan_or_negative_decide_units_are_sanitized() {
    let mut duel = CostDuel::new();
    let d0 = duel.decide(DuelArm::First, [100.0, 100.0]);
    assert!(d0.timed && !d0.settled);
    duel.record(d0.arm, 100.0, 50_000);
    // Mid-streak untimed/timed decide with non-finite/negative units must sanitize `streak.units`.
    for _ in 0..32 {
        let d = duel.decide(DuelArm::First, [f64::NAN, -50.0]);
        if d.timed {
            duel.record(d.arm, 100.0, 1_500_000);
        }
    }
    let est = duel.estimated_nanos_per_unit(DuelArm::First).expect("streak must settle First");
    assert!(est.is_finite() && est > 0.0, "expected finite positive estimate, got {est}");
}

#[test]
fn coarse_timer_zero_nanos_samples_amortize_without_upward_bias() {
    // Scale tick width under Miri so the exact same 4:1 coarse-clock ratio settles in
    // milliseconds instead of hundreds of thousands of interpreted loop steps.
    #[cfg(miri)]
    const SCALE: i64 = 100;
    #[cfg(not(miri))]
    const SCALE: i64 = 1;
    const COARSE_TICK_NS: i64 = 42 * SCALE;
    const SECOND_ARM_NS: i64 = 25 * SCALE;
    let expected_first = (COARSE_TICK_NS as f64) / 4.0;
    let expected_second = SECOND_ARM_NS as f64;
    let tol = 1.0 * (SCALE as f64);

    let mut duel = CostDuel::new();
    let units = [1.0, 1.0];
    let mut first_timed_calls = 0usize;

    // Simulate a coarse clock where Arm First returns three `0 ns` readings followed by one
    // tick (`COARSE_TICK_NS`), while Arm Second always takes `SECOND_ARM_NS`. Without
    // `pending_zero_units` amortization, First appears to cost `42` (> `25`) and loses;
    // with amortization it converges to `10.5` (< `25`) and wins.
    let mut settled_arm = None;
    for _ in 0..800_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let ns = match dec.arm {
                DuelArm::First => {
                    first_timed_calls += 1;
                    if first_timed_calls.is_multiple_of(4) {
                        COARSE_TICK_NS
                    } else {
                        0
                    }
                }
                DuelArm::Second => SECOND_ARM_NS,
            };
            duel.record(dec.arm, 1.0, ns);
        }
        if dec.settled {
            settled_arm = Some(dec.arm);
            break;
        }
    }
    assert_eq!(settled_arm, Some(DuelArm::First), "amortized fast arm must beat slower arm");
    let first_est = duel.estimated_nanos_per_unit(DuelArm::First).expect("First measured");
    let second_est = duel.estimated_nanos_per_unit(DuelArm::Second).expect("Second measured");
    assert!(
        (first_est - expected_first).abs() < tol,
        "expected ~{expected_first} ns/unit amortized, got {first_est}"
    );
    assert!(
        (second_est - expected_second).abs() < tol,
        "expected ~{expected_second} ns/unit, got {second_est}"
    );

    // Continue on the running arm and verify zero-nanos amortization holds across closed
    // running groups as well.
    for _ in 0..600_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed && dec.arm == DuelArm::First {
            first_timed_calls += 1;
            let ns = if first_timed_calls.is_multiple_of(4) { COARSE_TICK_NS } else { 0 };
            duel.record(DuelArm::First, 1.0, ns);
        } else if dec.timed {
            duel.record(dec.arm, 1.0, SECOND_ARM_NS);
        }
        if duel.running.count >= DUEL_MIN_RUNNING_GROUPS {
            break;
        }
    }
    let running_est = duel.estimated_nanos_per_unit(DuelArm::First).expect("First known");
    assert!(
        (running_est - expected_first).abs() < tol,
        "running-arm amortized estimate must stay near {expected_first}, got {running_est}"
    );
}

#[test]
fn record_running_rearms_quiet_until_for_inline_decide_fast_path() {
    #[cfg(miri)]
    const FAST_NS: i64 = 1_000;
    #[cfg(not(miri))]
    const FAST_NS: i64 = 100;
    const SLOW_NS: i64 = FAST_NS * 4;

    let mut duel = CostDuel::new();
    let units = [1.0, 1.0];

    for _ in 0..100_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let ns = if dec.arm == DuelArm::First { FAST_NS } else { SLOW_NS };
            duel.record(dec.arm, 1.0, ns);
        }
        if dec.settled {
            break;
        }
    }
    assert!(duel.is_settled());
    assert_eq!(duel.chosen_arm(), DuelArm::First);

    // Advance until a settled timed running-arm sample fires, then record it and assert
    // `quiet_until` is rearmed immediately (not reset to 0) so the next `decide()` stays on
    // the inline fast path instead of falling into `#[cold] reconsider()`.
    let mut verified_rearm = false;
    for _ in 0..200_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.settled && dec.timed && dec.arm == DuelArm::First {
            duel.record(DuelArm::First, 1.0, FAST_NS);
            let expected_quiet = duel.explore_at().min(duel.next_timed_at).saturating_sub(1);
            assert_eq!(duel.cached_explore_at, duel.explore_at());
            assert_eq!(
                duel.quiet_until, expected_quiet,
                "record_running must rearm quiet_until inline instead of clearing it to 0"
            );
            if duel.quiet_until > duel.batches {
                let saved_quiet = duel.quiet_until;
                let next = duel.decide(DuelArm::First, units);
                assert_eq!(next, DuelDecision { arm: DuelArm::First, timed: false, settled: true });
                assert_eq!(
                    duel.quiet_until, saved_quiet,
                    "next decide() must hit inline fast path without recomputing in reconsider()"
                );
                verified_rearm = true;
                break;
            }
        } else if dec.timed {
            let ns = if dec.arm == DuelArm::First { FAST_NS } else { SLOW_NS };
            duel.record(dec.arm, 1.0, ns);
        }
    }
    assert!(verified_rearm, "must observe at least one settled timed sample with stride > 1");
}

/// Deterministic CPU vector-unit warm-up/power-down simulator matching measured wide-SIMD
/// turbo/power-gate dynamics (`4x` cold slowdown after `700 µs` idle).
struct SimulatedVectorCore {
    warm_up_nanos: i64,
    since_vector_nanos: i64,
    warm_nanos: f64,
}

impl SimulatedVectorCore {
    const COLD_SLOWDOWN: f64 = 4.0;
    const WARM_UP_NANOS: i64 = 1_000_000;
    const LONGEST_WARM_UP_NANOS: i64 = 2_400_000;
    const POWER_DOWN_NANOS: i64 = 700_000;

    const fn new(warm_up_nanos: i64) -> Self {
        Self { warm_up_nanos, since_vector_nanos: Self::POWER_DOWN_NANOS, warm_nanos: 0.0 }
    }

    fn run_vector(&mut self, warm_nanos: i64) -> i64 {
        if self.since_vector_nanos >= Self::POWER_DOWN_NANOS {
            self.warm_nanos = 0.0;
        }
        self.since_vector_nanos = 0;
        let work = warm_nanos as f64;
        let cold_left = ((self.warm_up_nanos as f64) - self.warm_nanos).max(0.0);
        let cold_work = work.min(cold_left / Self::COLD_SLOWDOWN);
        let nanos = cold_work * Self::COLD_SLOWDOWN + (work - cold_work);
        self.warm_nanos += nanos;
        nanos.round() as i64
    }

    fn run_scalar(&mut self, nanos: i64) -> i64 {
        self.since_vector_nanos = self.since_vector_nanos.saturating_add(nanos);
        nanos
    }
}

#[test]
fn simulated_vector_core_cold_start_and_power_down_keep_faster_vector_arm() {
    for warm_up in [SimulatedVectorCore::WARM_UP_NANOS, SimulatedVectorCore::LONGEST_WARM_UP_NANOS]
    {
        let mut core = SimulatedVectorCore::new(warm_up);
        let mut duel = CostDuel::new();
        let units = [1000.0, 1000.0];
        let mut vector_chosen = 0_usize;
        let mut total_settled = 0_usize;

        // Vector takes 10 µs warm (40 µs cold!), scalar takes 18 µs always.
        for _ in 0..8_000 {
            let dec = duel.decide(DuelArm::First, units);
            let ns = match dec.arm {
                DuelArm::First => core.run_vector(10_000),
                DuelArm::Second => core.run_scalar(18_000),
            };
            if dec.timed {
                duel.record(dec.arm, 1000.0, ns);
            }
            if dec.settled {
                total_settled += 1;
                if dec.arm == DuelArm::First {
                    vector_chosen += 1;
                }
            }
        }
        assert!(total_settled > 4_000);
        assert_eq!(vector_chosen, total_settled, "warm_up={warm_up}: vector must stay chosen");
    }
}

#[test]
fn mild_cold_start_preemption_and_burst_interference_do_not_corrupt_winner() {
    let mut duel = CostDuel::new();
    let units = [100.0, 100.0];
    // Mild 1.3x cold start on First (within 1.5x WARM_FACTOR, above 1.1x WARM_MEAN_FACTOR).
    let mut settled_batches = 0_usize;
    let mut first_batches = 0_usize;
    for step in 0..10_000_usize {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let mut ns = match dec.arm {
                DuelArm::First if step < 80 => 13_000,
                DuelArm::First => 10_000,
                DuelArm::Second => 15_000,
            };
            // Single 10 ms preemption spike and short periodic 150 µs page-fault burst.
            if dec.settled && step == 2_000 {
                ns += 10_000_000;
            } else if dec.settled && (4_000..4_005).contains(&step) {
                ns += 150_000;
            }
            duel.record(dec.arm, 100.0, ns);
        }
        if dec.settled {
            settled_batches += 1;
            if dec.arm == DuelArm::First {
                first_batches += 1;
            }
        }
    }
    assert!(settled_batches > 5_000);
    assert_eq!(first_batches, settled_batches);
}

#[test]
fn host_slowdown_recheck_and_hopeless_exploration_early_abort() {
    // 1. Hopeless > 5x challenger aborts early after DUEL_STREAK_SAMPLES timed batches.
    let mut duel = CostDuel::new();
    let units = [100.0, 100.0];
    let mut second_timed = 0_u32;
    for _ in 0..5_000 {
        let dec = duel.decide(DuelArm::First, units);
        if dec.timed {
            let ns = match dec.arm {
                DuelArm::First => 10_000,
                DuelArm::Second => {
                    second_timed += 1;
                    100_000 // 10x slower > 5x DUEL_COLD_FACTOR
                }
            };
            duel.record(dec.arm, 100.0, ns);
        }
        if dec.settled {
            break;
        }
    }
    assert_eq!(second_timed, DUEL_STREAK_SAMPLES);
    assert_eq!(duel.chosen_arm(), DuelArm::First);

    // 2. Transient host slowdown (2.5x on running First) switches to Second with `recheck = true`,
    //    then quickly recovers back to First once the slowdown ends.
    let mut d2 = CostDuel::new();
    let mut saw_switch_to_second = false;
    let mut saw_recheck_flag = false;
    let mut recovered_to_first = false;
    let mut slowdown_active = false;
    let mut settled_count = 0_usize;
    for _ in 0..30_000 {
        let dec = d2.decide(DuelArm::First, units);
        if dec.settled {
            settled_count += 1;
            if settled_count == 1_200 {
                slowdown_active = true;
            }
            if slowdown_active && dec.arm == DuelArm::Second {
                saw_switch_to_second = true;
                saw_recheck_flag |= d2.arms[DuelArm::First.index()].recheck;
                slowdown_active = false;
            } else if saw_switch_to_second && dec.arm == DuelArm::First {
                recovered_to_first = true;
                break;
            }
        }
        if dec.timed {
            let base = if dec.arm == DuelArm::First { 20_000 } else { 30_000 };
            let ns = if slowdown_active { base * 3 } else { base };
            d2.record(dec.arm, 100.0, ns);
        }
    }
    assert!(saw_switch_to_second && saw_recheck_flag && recovered_to_first);
}

#[test]
fn nested_duel_record_if_settled_does_not_pollute_zero_tick_amortization() {
    let mut outer = CostDuel::new();
    let units = [100.0, 100.0];
    let mut first_calls = 0_usize;
    for _ in 0..10_000 {
        let dec = outer.decide(DuelArm::First, units);
        if dec.timed {
            match dec.arm {
                DuelArm::First => {
                    first_calls += 1;
                    // First 50 timed calls represent an unsettled inner duel: must NOT be treated
                    // as 0-ns coarse-clock ticks that would deflate First's estimate below 200 ns/u!
                    let inner_settled = first_calls > 50;
                    outer.record_if_settled(DuelArm::First, 100.0, 20_000, inner_settled);
                }
                DuelArm::Second => {
                    outer.record(DuelArm::Second, 100.0, 10_000);
                }
            }
        }
        if dec.settled {
            assert_eq!(dec.arm, DuelArm::Second);
            break;
        }
    }
    let est1 = outer.estimated_nanos_per_unit(DuelArm::First).expect("First measured");
    assert!((est1 - 200.0).abs() < 1.0, "expected 200 ns/unit, got {est1}");

    // `f64::MAX` unit overflow must never underflow in `end_streak`.
    let mut extreme = CostDuel::new();
    for _ in 0..16 {
        let d = extreme.decide(DuelArm::First, [f64::MAX, f64::MAX]);
        if d.timed {
            extreme.record(d.arm, f64::MAX, 2_000_000);
        }
    }
    assert_eq!(extreme.chosen_arm(), DuelArm::First);
}

#[test]
fn sticky_log2_and_ratio_bands_suppress_boundary_thrashing_and_overflow() {
    let mut log_band: StickyLog2Band<6, 2, 8> = StickyLog2Band::new(1024);
    let b_lo = log_band.classify(2047);
    let b_hi_raw = StickyLog2Band::<6, 2, 8>::band_of(2048, 1024);
    assert_ne!(b_lo, b_hi_raw);
    // Just across the 2048 boundary (+1 < 2048/8): stays pinned to `b_lo`.
    assert_eq!(log_band.classify(2048), b_lo);
    assert_eq!(log_band.classify(2047), b_lo);
    // Well across the boundary: transitions cleanly.
    assert_eq!(log_band.classify(4096), b_hi_raw);
    assert_eq!(log_band.classify(usize::MAX), 5);
    log_band.reset();
    assert_eq!(log_band.current(), None);

    let mut ratio: StickyRatioBand<8, 8> = StickyRatioBand::new();
    assert_eq!(ratio.classify(0, 0), 0);
    assert_eq!(ratio.classify(1024, 1024), 0);
    let r_a = ratio.classify(511, 1024);
    let r_b_raw = StickyRatioBand::<8, 8>::band_of(512, 1024);
    assert_ne!(r_a, r_b_raw);
    assert_eq!(ratio.classify(512, 1024), r_a, "sticky across partial boundary");
    // Transition to full band 0 is never sticky.
    assert_eq!(ratio.classify(1024, 1024), 0);
    // Saturating arithmetic near `usize::MAX` does not overflow.
    assert!(ratio.classify(usize::MAX - 1, usize::MAX) < 8);
}
