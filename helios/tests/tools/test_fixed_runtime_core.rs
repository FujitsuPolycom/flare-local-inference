/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use flare_helios::{Error, ExecutionError, ReplayWorker, runtime_core::NativeResources};
use serde::Deserialize;
use std::{collections::HashMap, path::PathBuf, time::Duration};

mod tp4_collective;

#[derive(Deserialize)]
struct Reference {
    allocation: String,
    offset: usize,
}
#[derive(Deserialize)]
struct Expected {
    reference: Reference,
    bytes: Vec<u8>,
    addresses: HashMap<String, usize>,
    zero_reference: Reference,
    zero_bytes: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("expected fixture directory")?,
    );
    if std::env::args().nth(2).as_deref() == Some("--tp4-collective") {
        return tp4_collective::run(root);
    }
    let expected: Expected = serde_json::from_slice(&std::fs::read(root.join("expected.json"))?)?;
    // The caller must bind the owning context even when another thread loaded the core.
    let owner = std::thread::spawn(move || unsafe {
        NativeResources::load(
            flare_helios::runtime_core::test_support::authorize(root.join("core")),
            0,
        )
    })
    .join()
    .unwrap()?;
    for (name, address) in expected.addresses {
        assert_eq!(owner.allocation(&name)?.address, address);
    }
    owner.execution_manifest()?.validate()?;
    let name = &expected.zero_reference.allocation;
    let mut transient = owner.download(name)?;
    assert!(
        transient
            [expected.zero_reference.offset..expected.zero_reference.offset + expected.zero_bytes]
            .iter()
            .all(|byte| *byte == 0)
    );
    // The entire transient range must stay zero outside the upload window.
    let offset = expected.zero_reference.offset + 1;
    let mut window = [0; 6];
    owner.upload_at(name, offset, &[19, 8, 7, 23])?;
    owner.download_into(name, offset - 1, &mut window)?;
    assert_eq!(window, [0, 19, 8, 7, 23, 0]);
    let allocation_end = transient.len();
    owner.upload_at(name, allocation_end, &[])?;
    owner.download_into(name, allocation_end, &mut [])?;
    let saved = window;
    for result in [
        owner.upload(name, &window),
        owner.upload_at(name, allocation_end - 1, &window),
        owner.download_into(name, usize::MAX, &mut window),
        owner.upload_at("unknown", 0, &[]),
    ] {
        assert!(matches!(
            result,
            Err(Error::Execution(ExecutionError::Manifest(_)))
        ));
    }
    assert_eq!(window, saved);
    owner.upload_at(name, offset, &[0; 4])?;
    assert_eq!(owner.download(name)?, transient);
    let worker = unsafe { ReplayWorker::new(owner.graph_bundle(), 1)? };
    let replay = |repetitions| -> Result<(), Box<dyn std::error::Error>> {
        let ticket = worker.submit(0, repetitions)?;
        let result = worker
            .poll(Duration::from_secs(30))?
            .ok_or("replay timed out")?;
        assert_eq!(result.ticket, ticket);
        if let Some(error) = result.error {
            return Err(error.into());
        }
        Ok(())
    };
    // The first kernel inverts the last byte into its neighbor. A readback
    // before replay would hide a device transfer that finished after upload.
    let end = expected.zero_reference.offset + expected.zero_bytes;
    for value in [0x35, 0xca] {
        transient[end - 1] = value;
        owner.upload(name, &transient)?;
        replay(1)?;
        assert_eq!(&owner.download(name)?[end - 2..end], &[!value, value]);
    }
    replay(7)?;
    let bytes = owner.download(&expected.reference.allocation)?;
    assert_eq!(
        &bytes[expected.reference.offset..expected.reference.offset + expected.bytes.len()],
        &expected.bytes
    );
    // Leave a one-byte prefix untouched and replay directly after a partial upload.
    for value in [0x72, 0x8d] {
        transient[end - 1] = value;
        owner.upload_at(name, offset, &transient[offset..end])?;
        replay(1)?;
        let mut tail = [0; 2];
        owner.download_into(name, end - 2, &mut tail)?;
        assert_eq!(tail, [!value, value]);
    }
    assert!(worker.close().drained);
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    assert!(
        !maps.contains("libpython")
            && !maps.contains("libtorch")
            && !maps.contains("site-cores")
    );
    println!(
        "native fixed-address replay passed with mapped host input and reconstructed execution contract"
    );
    Ok(())
}
