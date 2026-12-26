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
        },
        PlannedRegion {
            name: "staging",
            bytes: staging,
        },
    ]
}

#[test]
fn approval_charges_whole_regions_and_each_gpu_before_registration() {
    let plan = plan(1 << 30, 1 << 29);
    let (host, device) = Budget::costs(plan.iter().map(|region| region.bytes)).unwrap();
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
        .to_string()
        .contains("host budget")
    );
    let budget = Budget {
        host: Ok(host),
        devices: vec![(device, false), (device - 1, false)],
    };
    assert!(budget.approve(&plan).unwrap_err().to_string().contains("GPU 1"));
    assert!(Budget::costs(self::plan(u64::MAX, 1).iter().map(|region| region.bytes)).is_err());
}

#[test]
fn remote_staging_and_shared_memory_use_the_same_budget() {
    let plan = vec![PlannedRegion {
        name: "data-staging",
        bytes: 4097,
    }];
    assert_eq!(
        Budget::costs(plan.iter().map(|region| region.bytes)).unwrap(),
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
    let missing_observation = Budget {
        host: Err("no memory observation".into()),
        devices: Vec::new(),
    }.approve(&plan).unwrap_err();
    assert_eq!(missing_observation.kind(), ErrorKind::Other);
    assert!(missing_observation.to_string().contains("no memory observation"));
}

#[test]
fn approve_rejects_overflowing_integrated_device_charge() {
    let huge = vec![PlannedRegion {
        name: "arena",
        bytes: u64::MAX,
    }];
    let budget = Budget {
        host: Ok(u64::MAX),
        devices: vec![(u64::MAX, true)],
    };
    let err = budget.approve(&huge).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert!(err.to_string().contains("overflow"));

    // Exact boundary without overflow succeeds; exceeding u64::MAX by 1 fails closed.
    let single = Budget {
        host: Ok(u64::MAX),
        devices: vec![(u64::MAX, true), (10, false)],
    };
    assert_eq!(
        single.checked_charges(100, u64::MAX - 100).unwrap(),
        vec![u64::MAX, u64::MAX - 100]
    );
    assert!(single.checked_charges(100, u64::MAX - 99).is_err());

    // Discrete GPUs do not add host share and approve exact device budgets.
    let discrete = Budget {
        host: Ok(u64::MAX),
        devices: vec![(u64::MAX.div_ceil(512), false)],
    };
    assert!(discrete.approve(&huge).is_ok());
}
