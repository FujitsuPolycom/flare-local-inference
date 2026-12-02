/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
fn plan(arena: u64, staging: u64) -> Vec<PlannedRegion> {
    vec![
        PlannedRegion {
            name: "arena",
            bytes: arena,
            backed_bytes: 0,
        },
        PlannedRegion {
            name: "staging",
            bytes: staging,
            backed_bytes: 0,
        },
    ]
}

#[test]
fn approval_charges_whole_regions_and_each_gpu_before_registration() {
    let plan = plan(1 << 30, 1 << 29);
    let (host, device) = Budget::costs(plan.iter().map(|region| (region.bytes, region.backed_bytes))).unwrap();
    assert_eq!((host, device), (3 << 29, 3 << 20));
    let budget = Budget {
        host: Ok(host),
        devices: vec![(device, false); 2],
    };
    assert!(budget.approve(&plan).is_ok());
    assert_eq!(budget.charges(host, device), vec![device; 2]);
    assert!(
        Budget {
            host: Ok(host - 1),
            ..budget
        }
        .approve(&plan)
        .unwrap_err()
        .contains("host budget")
    );
    let budget = Budget {
        host: Ok(host),
        devices: vec![(device, false), (device - 1, false)],
    };
    assert!(budget.approve(&plan).unwrap_err().contains("GPU 1"));
    assert!(
        Budget::costs(
            self::plan(u64::MAX, 1)
                .iter()
                .map(|region| (region.bytes, region.backed_bytes))
        )
        .is_err()
    );
}

#[test]
fn remote_staging_and_shared_memory_use_the_same_budget() {
    let plan = vec![PlannedRegion {
        name: "data-staging",
        bytes: 4097,
        backed_bytes: 0,
    }];
    assert_eq!(
        Budget::costs(plan.iter().map(|region| (region.bytes, region.backed_bytes))).unwrap(),
        (4097, 9)
    );
    let budget = Budget {
        host: Ok(4097),
        devices: vec![(2058, true), (2058, true), (9, false)],
    };
    assert_eq!(budget.charges(4097, 9), [2058, 2058, 9]);
    assert!(budget.approve(&plan).is_ok());
    assert!(
        Budget {
            host: Ok(4097),
            devices: vec![(2057, true), (2058, true)]
        }
        .approve(&plan)
        .is_err()
    );
    assert!(
        Budget {
            host: Err("no memory observation".into()),
            devices: Vec::new()
        }
        .approve(&plan)
        .unwrap_err()
        .contains("no memory observation")
    );
}

#[test]
fn preallocated_shm_skips_host_double_count_but_keeps_device_charge() {
    let arena = 32u64 << 30;
    let staging = 8u64 << 30;
    let plan = vec![
        PlannedRegion {
            name: "arena",
            bytes: arena,
            backed_bytes: arena,
        },
        PlannedRegion {
            name: "staging",
            bytes: staging,
            backed_bytes: staging,
        },
    ];
    let (host, device) = Budget::costs(
        plan.iter()
            .map(|region| (region.bytes, region.backed_bytes)),
    )
    .unwrap();
    assert_eq!(host, 0);
    assert_eq!(device, (arena + staging) / 512);
    // Remaining host budget below 40 GiB approves because tmpfs blocks are already
    // deducted from MemAvailable, while GPU registration metadata is still charged.
    let budget = Budget {
        host: Ok(25u64 << 30),
        devices: vec![(device, false), (device, true)],
    };
    assert!(budget.approve(&plan).is_ok());
    assert_eq!(budget.charges(host, device), vec![device, device]);
    assert!(
        Budget {
            host: Ok(25u64 << 30),
            devices: vec![(device - 1, false)],
        }
        .approve(&plan)
        .unwrap_err()
        .contains("GPU 0")
    );
    assert!(
        Budget {
            host: Err("no memory observation".into()),
            devices: vec![(device, false)],
        }
        .approve(&plan)
        .unwrap_err()
        .contains("no memory observation")
    );
}

#[test]
fn partially_backed_shm_charges_only_unbacked_remainder() {
    let plan = vec![
        PlannedRegion {
            name: "arena",
            bytes: 16 << 20,
            backed_bytes: 12 << 20,
        },
        PlannedRegion {
            name: "staging",
            bytes: 4 << 20,
            backed_bytes: 8 << 20, // clamped to region.bytes
        },
        PlannedRegion {
            name: "data-staging",
            bytes: 2 << 20,
            backed_bytes: 0,
        },
    ];
    let (host, device) = Budget::costs(
        plan.iter()
            .map(|region| (region.bytes, region.backed_bytes)),
    )
    .unwrap();
    assert_eq!(host, 6 << 20);
    assert_eq!(device, (22 << 20) / 512);
    assert!(
        Budget {
            host: Ok(6 << 20),
            devices: vec![(device, false)],
        }
        .approve(&plan)
        .is_ok()
    );
    assert!(
        Budget {
            host: Ok((6 << 20) - 1),
            devices: vec![(device, false)],
        }
        .approve(&plan)
        .unwrap_err()
        .contains("host budget")
    );
}
