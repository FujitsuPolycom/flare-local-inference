/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::ReplayWorker;
use std::time::Duration;

#[test]
fn cooperative_worker_grids_clamp_along_each_axis() {
    for axis in 0..3 {
        let mut captured = [1; 3];
        let mut expected = [1; 3];
        captured[axis] = 48;
        expected[axis] = 40;
        assert_eq!(clamp_cooperative_grid(captured, 40).unwrap(), expected);
        assert_eq!(clamp_cooperative_grid(expected, 40).unwrap(), expected);
        assert_eq!(clamp_cooperative_grid(captured, 80).unwrap(), captured);
    }
}

#[test]
fn cooperative_grid_clamping_preserves_other_dimensions() {
    for (captured, expected) in [
        ([48, 2, 3], [6, 2, 3]),
        ([2, 48, 3], [2, 6, 3]),
        ([2, 3, 48], [2, 3, 6]),
    ] {
        assert_eq!(clamp_cooperative_grid(captured, 40).unwrap(), expected);
    }
}

#[test]
fn cooperative_grid_clamping_rejects_planes_above_capacity() {
    for (grid, capacity) in [([1, 1, 48], 0), ([8, 8, 8], 40), ([u32::MAX; 3], 40)] {
        assert!(clamp_cooperative_grid(grid, capacity).is_err());
    }
}

#[test]
fn validate_graph_sm_bounds_enforces_device_and_partition_limits() {
    validate_graph_sm_bounds("g", 0, 0, 48, false, "").unwrap();
    validate_graph_sm_bounds("g", 48, 8, 48, false, "").unwrap();
    validate_graph_sm_bounds("g", 40, 8, 40, true, "; use --lossless-kv-compression cpu").unwrap();

    let dev_min = validate_graph_sm_bounds("g", 64, 0, 48, false, "; ignored")
        .unwrap_err()
        .to_string();
    assert!(dev_min.contains("requires at least 64 compute SMs, but device has 48 SMs"));
    assert!(!dev_min.contains("--lossless-kv-compression"));

    let dev_cluster = validate_graph_sm_bounds("g", 0, 64, 48, false, "; ignored")
        .unwrap_err()
        .to_string();
    assert!(dev_cluster.contains("declares cluster size 64, exceeding device SM count 48"));

    let part_min =
        validate_graph_sm_bounds("g", 64, 0, 48, true, "; use --lossless-kv-compression cpu")
            .unwrap_err()
            .to_string();
    assert!(part_min.contains(
        "requires at least 64 compute SMs, but partition has 48 SMs; use --lossless-kv-compression cpu"
    ));

    let part_cluster =
        validate_graph_sm_bounds("g", 0, 64, 48, true, "; use --lossless-kv-compression cpu")
            .unwrap_err()
            .to_string();
    assert!(part_cluster.contains(
        "declares cluster size 64, exceeding partition SM count 48; use --lossless-kv-compression cpu"
    ));
}

#[test]
fn plan_cooperative_grid_enforces_fixed_policy_and_clamps_clampable_or_legacy() {
    // Fitting and exact-capacity fixed grids stay untouched without clamping.
    for capacity in [180u64, 128u64] {
        assert_eq!(
            plan_cooperative_grid(
                [64, 2, 1],
                capacity,
                CooperativeGridPolicy::Fixed,
                false,
                "decode_b1",
                "triton_red_fused",
                1,
                capacity as u32,
                "",
            )
            .unwrap(),
            None,
        );
    }

    // Oversized fixed grid fails closed under partition check (status == 0) and 720.
    let err_partition = plan_cooperative_grid(
        [64, 2, 1],
        96,
        CooperativeGridPolicy::Fixed,
        false,
        "decode_b1",
        "triton_red_fused",
        1,
        96,
        "; use --lossless-kv-compression cpu",
    )
    .unwrap_err()
    .to_string();
    assert!(err_partition.contains("fixed-grid cooperative kernel triton_red_fused"));
    assert!(err_partition.contains("128 CTAs"));
    assert!(err_partition.contains("exceeding resident capacity 96"));
    assert!(err_partition.contains("--lossless-kv-compression cpu"));

    let err_720 = plan_cooperative_grid(
        [64, 2, 1],
        128,
        CooperativeGridPolicy::Fixed,
        true,
        "decode_b1",
        "triton_red_fused",
        1,
        128,
        "",
    )
    .unwrap_err()
    .to_string();
    assert!(err_720.contains("fixed-grid cooperative kernel triton_red_fused"));
    assert!(err_720.contains("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE"));

    // Explicit ClampLargestAxis and legacy Unspecified clamp when exceeding capacity,
    // and leave fitting or exact-capacity grids unmodified when status == 0.
    for policy in [
        CooperativeGridPolicy::ClampLargestAxis,
        CooperativeGridPolicy::Unspecified,
    ] {
        assert_eq!(
            plan_cooperative_grid([40, 1, 1], 48, policy, false, "g", "k", 1, 48, "").unwrap(),
            None,
        );
        assert_eq!(
            plan_cooperative_grid([64, 2, 1], 128, policy, false, "g", "k", 1, 128, "").unwrap(),
            None,
        );
        assert_eq!(
            plan_cooperative_grid([64, 2, 1], 96, policy, false, "g", "k", 1, 96, "").unwrap(),
            Some([48, 2, 1]),
        );
        assert_eq!(
            plan_cooperative_grid([64, 2, 1], 96, policy, true, "g", "k", 1, 96, "").unwrap(),
            Some([48, 2, 1]),
        );
    }

    // Grid CTA product overflow fails closed.
    assert!(
        plan_cooperative_grid(
            [u32::MAX, u32::MAX, 2],
            128,
            CooperativeGridPolicy::Fixed,
            false,
            "g",
            "k",
            1,
            128,
            "",
        )
        .is_err()
    );
}

#[test]
fn plan_cooperative_grid_with_sm_budget_preserves_reserve_sms_and_enforces_min_compute_sms() {
    // 188-SM export with reserve_sms=4 (grid=184, 1 block/SM):
    // - On 188-SM GPU: usable_sms=184 -> grid fits untouched.
    // - On 170-SM RTX 5090: usable_sms=166 -> clamps from 184 to 166, preserving 4 SMs free.
    // - On 110-SM RTX PRO 5000: usable_sms=106 -> clamps from 184 to 106, preserving 4 SMs free.
    // - On 40-SM Green Context: usable_sms=36 -> clamps from 184 to 36, preserving 4 SMs free.
    assert_eq!(
        plan_cooperative_grid_with_sm_budget(
            [184, 1, 1],
            1,
            188,
            4,
            1,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "prefill",
            "moe_kernel",
            "",
            None,
            None,
        )
        .unwrap(),
        None,
    );
    assert_eq!(
        plan_cooperative_grid_with_sm_budget(
            [184, 1, 1],
            1,
            170,
            4,
            1,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "prefill",
            "moe_kernel",
            "",
            None,
            None,
        )
        .unwrap(),
        Some([166, 1, 1]),
    );
    assert_eq!(
        plan_cooperative_grid_with_sm_budget(
            [184, 1, 1],
            1,
            110,
            4,
            1,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "prefill",
            "moe_kernel",
            "",
            None,
            None,
        )
        .unwrap(),
        Some([106, 1, 1]),
    );
    assert_eq!(
        plan_cooperative_grid_with_sm_budget(
            [184, 1, 1],
            1,
            40,
            4,
            1,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "prefill",
            "moe_kernel",
            "",
            None,
            None,
        )
        .unwrap(),
        Some([36, 1, 1]),
    );

    // Multi-CTA/SM cooperative kernel scales usable_sms * blocks_per_sm.
    assert_eq!(
        plan_cooperative_grid_with_sm_budget(
            [368, 1, 1],
            2,
            110,
            4,
            1,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "decode",
            "w4a16_fused",
            "",
            None,
            None,
        )
        .unwrap(),
        Some([212, 1, 1]),
    );

    // Fixed policy with reserve_sms rejects when grid exceeds usable_sms * blocks_per_sm.
    let fixed_err = plan_cooperative_grid_with_sm_budget(
        [184, 1, 1],
        1,
        184,
        4,
        1,
        None,
        CooperativeGridPolicy::Fixed,
        false,
        "prefill",
        "fixed_coop",
        "",
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(fixed_err.contains("fixed-grid cooperative kernel fixed_coop"));
    assert!(fixed_err.contains("exceeding resident capacity 180"));

    // Partition with avail_sms < reserve_sms + max(1, min_compute_sms) fails closed.
    let floor_err = plan_cooperative_grid_with_sm_budget(
        [16, 1, 1],
        1,
        19,
        4,
        16,
        None,
        CooperativeGridPolicy::ClampLargestAxis,
        false,
        "prefill",
        "moe_kernel",
        "; use --lossless-kv-compression cpu",
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(floor_err.contains("requires at least 20 compute SMs"));
    assert!(floor_err.contains("min_compute_sms=16, reserve_sms=4"));
    assert!(floor_err.contains("--lossless-kv-compression cpu"));

    // reserve_sms >= avail_sms fails closed even when min_compute_sms == 0.
    let reserve_err = plan_cooperative_grid_with_sm_budget(
        [4, 1, 1],
        1,
        4,
        4,
        0,
        None,
        CooperativeGridPolicy::ClampLargestAxis,
        false,
        "prefill",
        "moe_kernel",
        "",
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(reserve_err.contains("requires at least 5 compute SMs"));
}

#[test]
fn validate_kernel_sm_bounds_enforces_per_node_min_and_reserve_sms() {
    validate_kernel_sm_bounds("g", 0, "k", 0, 0, 48, "device", "").unwrap();
    validate_kernel_sm_bounds("g", 1, "k", 4, 1, 48, "partition", "").unwrap();
    let err = validate_kernel_sm_bounds("g", 2, "streamk", 0, 188, 170, "device", "")
        .unwrap_err()
        .to_string();
    assert!(err.contains("graph g node 2 kernel streamk requires at least 188 compute SMs"));
    assert!(err.contains("device has 170 SMs"));

    let overflow = validate_kernel_sm_bounds("g", 3, "k", u32::MAX, 1, 188, "device", "")
        .unwrap_err()
        .to_string();
    assert!(overflow.contains("overflows u32"));
}

#[test]
#[ignore = "requires FLARE_COOPERATIVE_TEST_CORE exported by cooperative_core_fixture.py on the assigned GPU"]
fn oversized_cooperative_grids_replay_at_device_capacity() {
    let root =
        std::path::PathBuf::from(std::env::var_os("FLARE_COOPERATIVE_TEST_CORE").unwrap());
    let owner =
        unsafe { NativeResources::load(test_support::authorize(root.join("core")), 0).unwrap() };
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    let length = expected["length"].as_u64().unwrap() as usize;
    let worker = unsafe { ReplayWorker::new(owner.graph_bundle(), 1).unwrap() };
    let poison = vec![0xff; (length * 2 + 3) * 4];
    for _ in 0..4 {
        for (index, name) in owner.graph_names().iter().enumerate() {
            owner.upload(name, &poison).unwrap();
            worker.submit(index, 3).unwrap();
            let result = worker.poll(Duration::from_secs(10)).unwrap().unwrap();
            assert!(result.error.is_none(), "{:?}", result.error);
            let bytes = owner.download(name).unwrap();
            let values: Vec<i32> = bytes
                .chunks_exact(4)
                .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            for i in 0..length {
                assert_eq!(values[i], i as i32 * 3 + 7, "{name}: element {i}");
                assert_eq!(
                    values[length + i],
                    if name == "ordinary" {
                        -1
                    } else {
                        (length - 1 - i) as i32 * 3 + 18
                    },
                    "{name}: post-barrier element {i}",
                );
            }
            let grid: Vec<i32> = serde_json::from_value(expected["grids"][name].clone()).unwrap();
            assert_eq!(values[length * 2..], grid, "{name}: replayed grid");
        }
    }
    assert!(worker.close().drained);
}
