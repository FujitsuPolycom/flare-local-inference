/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! ELF transformations that preserve CUDA section and symbol indices.

use super::{ExportResult, Kernel, invalid, wire};
use helios_core::runtime_core::{
    SHT_CUDA_GLOBAL, SHT_CUDA_LOCAL, SHT_CUDA_RESERVED_SHARED, SHT_CUDA_SHARED, SHT_NOBITS,
    is_cubin_nobits_kind as is_nobits_kind,
};
use libloading::Library;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CString, OsStr, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const EM_CUDA: u64 = 190;
const PT_LOAD: u32 = 1;
const PT_PHDR: u32 = 6;
const PF_R: u32 = 4;
const PF_RX: u32 = 5;
const PF_RW: u32 = 6;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOTE: u32 = 7;
const SHT_REL: u32 = 9;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const SHT_CUDA_GLOBAL_INIT: u32 = 0x7000_0008;
const SHT_CUDA_CAPMERC_TEXT: u32 = 0x7000_0016;
const SHT_CUDA_MERC_CONSTANT_USER: u32 = 0x7000_007c;
const SHT_CUDA_MERC_CONSTANT_PIC: u32 = 0x7000_007d;
const SHT_CUDA_MERC_START: u32 = 0x7000_0080;
const SHT_CUDA_MERC_REL: u32 = 0x7000_0081;
const SHT_CUDA_MERC_RELA: u32 = 0x7000_0082;
const SHT_CUDA_MERC_INFO: u32 = 0x7000_0083;
const SHT_CUDA_MERC_SYMTAB: u32 = 0x7000_0085;
const SHT_CUDA_COMPAT: u32 = 0x7000_0086;
const SHT_CUDA_MERC_CALLGRAPH: u32 = 0x7000_008a;
const SHT_CUDA_MERC_END: u32 = 0x7000_00ff;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_INFO_LINK: u64 = 0x40;
const SHF_CUDA_MERCURY: u64 = 0x1000_0000;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;
const MAX_SECTION_ALIGN: u64 = 65536;

#[derive(Clone, Debug)]
struct Section {
    name: usize,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: u32,
    align: u64,
    stride: usize,
}
struct Elf<'a> {
    image: &'a [u8],
    offset: usize,
    names: usize,
    sections: Vec<Section>,
}
fn number(image: &[u8], offset: usize, size: usize) -> ExportResult<u64> {
    let bytes = image
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
        )
        .ok_or_else(|| invalid("invalid cubin extent"))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}
fn put(image: &mut [u8], offset: usize, value: u64, size: usize) {
    image[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}
fn overlap(a: usize, size: usize, b: usize, length: usize) -> bool {
    size > 0
        && length > 0
        && (a as u128) < b as u128 + length as u128
        && (b as u128) < a as u128 + size as u128
}
impl<'a> Elf<'a> {
    fn parse(image: &'a [u8]) -> ExportResult<Self> {
        if image.len() < 64 || &image[..6] != b"\x7fELF\x02\x01" {
            return Err(invalid("expected an ELF64 little-endian cubin"));
        }
        let offset = number(image, 40, 8)? as usize;
        let count = number(image, 60, 2)? as usize;
        let names = number(image, 62, 2)? as usize;
        if number(image, 58, 2)? != 64
            || names == 0
            || names >= count
            || offset
                .checked_add(count * 64)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid cubin ELF section table"));
        }
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 64;
            sections.push(Section {
                name: number(image, p, 4)? as usize,
                kind: number(image, p + 4, 4)? as u32,
                flags: number(image, p + 8, 8)?,
                addr: number(image, p + 16, 8)?,
                offset: number(image, p + 24, 8)? as usize,
                size: number(image, p + 32, 8)? as usize,
                link: number(image, p + 40, 4)? as usize,
                info: number(image, p + 44, 4)? as u32,
                align: number(image, p + 48, 8)?,
                stride: number(image, p + 56, 8)? as usize,
            });
        }
        Ok(Self {
            image,
            offset,
            names,
            sections,
        })
    }
    /// CUDA ELF ABI 8 and later store a section index in the high byte of `e_flags`.
    fn cuinfo_note_index(&self) -> ExportResult<Option<usize>> {
        let index = usize::from(self.image[51]);
        if self.image[8] < 8 || index == 0 {
            return Ok(None);
        }
        if index >= self.sections.len()
            || self.sections[index].kind != SHT_NOTE
            || !matches!(
                self.string(self.names, self.sections[index].name)?,
                b".note.nv.cuinfo" | b".note.nv.cuver"
            )
        {
            return Err(invalid("cubin ABI-8 e_flags note index is invalid"));
        }
        Ok(Some(index))
    }
    fn contents(&self, index: usize) -> ExportResult<&'a [u8]> {
        let s = self
            .sections
            .get(index)
            .ok_or_else(|| invalid("invalid cubin section reference"))?;
        if is_nobits_kind(s.kind) {
            return Err(invalid("invalid cubin section extent"));
        }
        self.image
            .get(
                s.offset
                    ..s.offset
                        .checked_add(s.size)
                        .ok_or_else(|| invalid("invalid cubin section extent"))?,
            )
            .ok_or_else(|| invalid("invalid cubin section extent"))
    }
    fn string(&self, table: usize, index: usize) -> ExportResult<&'a [u8]> {
        if self.sections.get(table).is_none_or(|s| s.kind != SHT_STRTAB) {
            return Err(invalid("invalid cubin string reference"));
        }
        let data = self
            .contents(table)?
            .get(index..)
            .ok_or_else(|| invalid("invalid cubin string reference"))?;
        let end = data
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| invalid("unterminated cubin string"))?;
        Ok(&data[..end])
    }
    fn valid_symbol_shndx(&self, index: u16) -> bool {
        index != SHN_XINDEX && (index >= SHN_LORESERVE || usize::from(index) < self.sections.len())
    }
    fn symbols(
        &self,
        alternate: bool,
    ) -> ExportResult<Vec<(usize, usize, &'a [u8], u8, usize, u64, usize)>> {
        let mut result = Vec::new();
        for (index, s) in self.sections.iter().enumerate() {
            if s.kind != SHT_SYMTAB && !(alternate && s.kind == SHT_CUDA_MERC_SYMTAB) {
                continue;
            }
            if s.link == 0 || s.link >= self.sections.len() || s.stride != 24 || s.size % 24 != 0 {
                return Err(invalid("invalid cubin symbol table"));
            }
            self.contents(index)
                .map_err(|_| invalid("invalid cubin symbol table extent"))?;
            for p in (s.offset..s.offset + s.size).step_by(24) {
                result.push((
                    p,
                    s.link,
                    self.string(s.link, number(self.image, p, 4)? as usize)?,
                    self.image[p + 4] & 15,
                    number(self.image, p + 6, 2)? as usize,
                    number(self.image, p + 8, 8)?,
                    number(self.image, p + 16, 8)? as usize,
                ));
            }
        }
        Ok(result)
    }
}

pub(crate) fn strip_global_source(symbol: &str, data: &[u8]) -> ExportResult<Vec<u8>> {
    if !symbol.starts_with("assertFile_") {
        return Ok(data.to_vec());
    }
    if data.last() != Some(&0) {
        return Err(invalid(
            "CUDA assertion filename must be a terminated string",
        ));
    }
    let mut result = vec![0; data.len()];
    let length = 6.min(data.len() - 1);
    result[..length].copy_from_slice(&b"kernel"[..length]);
    Ok(result)
}

pub(crate) fn strip_debug(image: &[u8]) -> ExportResult<Vec<u8>> {
    let elf = Elf::parse(image)?;
    let mut debug = BTreeSet::new();
    for (i, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if is_debug_section(name) {
            debug.insert(i);
        }
    }
    let mut result = image.to_vec();
    for &i in &debug {
        let s = &elf.sections[i];
        if (s.flags & SHF_ALLOC) != 0
            || s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid or device-allocated cubin debug section"));
        }
        for (j, t) in elf.sections.iter().enumerate() {
            if !debug.contains(&j)
                && !is_nobits_kind(t.kind)
                && overlap(s.offset, s.size, t.offset, t.size)
            {
                return Err(invalid("cubin debug section overlaps executable metadata"));
            }
        }
        result[s.offset..s.offset + s.size].fill(0);
        put(&mut result, elf.offset + i * 64 + 32, 0, 8);
    }
    for (_, _, name, kind, index, value, size) in elf.symbols(true)? {
        if kind != 1
            || !name.starts_with(b"assertFile_")
            || index == 0
            || index >= elf.sections.len()
        {
            continue;
        }
        let s = &elf.sections[index];
        if is_nobits_kind(s.kind)
            || value
                .checked_add(size as u64)
                .is_none_or(|end| end > s.size as u64)
        {
            return Err(invalid("invalid CUDA assertion filename symbol"));
        }
        elf.contents(index)?;
        let start = s.offset + value as usize;
        let clean = strip_global_source(std::str::from_utf8(name)?, &image[start..start + size])?;
        result[start..start + size].copy_from_slice(&clean);
    }
    Ok(result)
}

pub(crate) fn global_symbols(image: &[u8]) -> ExportResult<Vec<String>> {
    Elf::parse(image)?.global_symbols_inner()
}

/// Returns true if the cubin carries any module-level state section (`.nv.global*`,
/// `.nv.texref*`, `.nv.surfref*`, `.nv.samplerref*`, non-parameter `.nv.constant*`,
/// `.bss*`, `.data*`, or their SM120+ `.nv.merc*`/`.nv.capmerc*` counterparts) or any
/// `STT_OBJECT` symbol referencing such a section across standard and `SHT_CUDA_MERC_SYMTAB`
/// symbol tables.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_module_state_sections(image: &[u8]) -> ExportResult<bool> {
    Elf::parse(image)?.has_module_state_sections_inner()
}

/// Inspects both `global_symbols` and `has_module_state_sections` from a single `Elf::parse`.
pub(crate) fn inspect_module_state(image: &[u8]) -> ExportResult<(Vec<String>, bool)> {
    let elf = Elf::parse(image)?;
    Ok((
        elf.global_symbols_inner()?,
        elf.has_module_state_sections_inner()?,
    ))
}

/// Returns true if an ELF section name represents module-level state rather than per-kernel
/// parameter space (`.nv.constant0.<func>`), code, debug, info, or relocation metadata.
///
/// Normalizes SM120+ Mercury/capmerc prefixes (`.nv.merc*`, `.nv.capmerc*`) so stateless
/// Mercury cubins remain deduplicatable while Mercury-prefixed state sections (such as
/// `.nv.merc.nv.global*` or `.nv.merc.nv.constant*`) are treated as stateful.
fn is_module_state_section_name(name: &[u8]) -> bool {
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    let stem = base.strip_prefix(b".nv").unwrap_or(base);
    stem.starts_with(b".global")
        || stem.starts_with(b".texref")
        || stem.starts_with(b".surfref")
        || stem.starts_with(b".samplerref")
        || (stem.starts_with(b".constant") && !stem.starts_with(b".constant0."))
        || stem == b".bss"
        || stem.starts_with(b".bss.")
        || stem == b".data"
        || stem.starts_with(b".data.")
}

impl<'a> Elf<'a> {
    fn global_symbols_inner(&self) -> ExportResult<Vec<String>> {
        let mut result = BTreeSet::new();
        for (_, _, name, kind, index, _, size) in self.symbols(false)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if section_name.starts_with(b".nv.global") || section_name.starts_with(b".nv.constant")
            {
                result.insert(std::str::from_utf8(name)?.to_owned());
            }
        }
        Ok(result.into_iter().collect())
    }

    fn has_module_state_sections_inner(&self) -> ExportResult<bool> {
        for s in &self.sections {
            if s.size == 0 {
                continue;
            }
            let name = self.string(self.names, s.name)?;
            if is_module_state_section_name(name) {
                return Ok(true);
            }
        }
        for (_, _, _, kind, index, _, size) in self.symbols(true)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if is_module_state_section_name(section_name) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is_debug_section(name: &[u8]) -> bool {
    // Relocations and Mercury can wrap a section name. After the section kind,
    // a suffix such as `debug_tiles` in `.text.debug_tiles` names the kernel.
    let Some(section) = name.strip_prefix(b".") else {
        return false;
    };
    let kind = section
        .split(|&byte| byte == b'.')
        .find(|part| !matches!(*part, b"rel" | b"rela" | b"nv" | b"merc" | b"capmerc"));
    name == b".comment"
        || kind.is_some_and(|kind| {
            kind.starts_with(b"debug")
                || kind.starts_with(b"zdebug")
                || kind.starts_with(b"nv_debug")
        })
}

fn is_mercury_section(section: &Section, name: &[u8]) -> bool {
    (SHT_CUDA_MERC_START..=SHT_CUDA_MERC_END).contains(&section.kind)
        || matches!(
            section.kind,
            SHT_CUDA_CAPMERC_TEXT | SHT_CUDA_MERC_CONSTANT_USER | SHT_CUDA_MERC_CONSTANT_PIC
        )
        || (section.flags & SHF_CUDA_MERCURY) != 0
        || name.starts_with(b".nv.merc")
        || name.starts_with(b".nv.capmerc")
}

fn mercury_text_fn_name(name: &[u8]) -> Option<&[u8]> {
    name.strip_prefix(b".nv.capmerc.text.")
        .or_else(|| name.strip_prefix(b".nv.merc.text."))
}

fn is_capmerc_text_section(section: &Section, name: &[u8]) -> bool {
    section.kind == SHT_CUDA_CAPMERC_TEXT || name.starts_with(b".nv.capmerc.text.")
}

/// A capsule begins with the image-local section index of its finalized machine code.
fn capmerc_text_index(elf: &Elf<'_>, si: usize) -> ExportResult<Option<usize>> {
    Ok(elf
        .contents(si)?
        .first_chunk::<4>()
        .map(|word| u32::from_le_bytes(*word) as usize))
}

fn reloc_stride_and_mercury(kind: u32) -> Option<(usize, bool)> {
    match kind {
        SHT_REL => Some((16, false)),
        SHT_RELA => Some((24, false)),
        SHT_CUDA_MERC_REL => Some((16, true)),
        SHT_CUDA_MERC_RELA => Some((24, true)),
        _ => None,
    }
}

fn relocation_symbols(raw: &[u8], stride: usize) -> Option<impl Iterator<Item = usize> + '_> {
    if raw.len() % stride != 0 {
        return None;
    }
    // ELF64 REL and RELA both store the symbol index in the high word of r_info.
    Some(
        raw.chunks_exact(stride)
            .map(|entry| u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize),
    )
}

fn is_supported_mercury_section(section: &Section, name: &[u8]) -> bool {
    match section.kind {
        SHT_CUDA_COMPAT => name == b".nv.compat",
        SHT_CUDA_MERC_SYMTAB => name == b".nv.merc.symtab",
        SHT_CUDA_CAPMERC_TEXT => mercury_text_fn_name(name).is_some(),
        SHT_CUDA_MERC_INFO => {
            name == b".nv.merc.nv.info" || name.starts_with(b".nv.merc.nv.info.")
        }
        SHT_CUDA_MERC_CALLGRAPH => name == b".nv.merc.nv.callgraph",
        SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA => {
            name.starts_with(b".nv.merc.rel.") || name.starts_with(b".nv.merc.rela.")
        }
        SHT_CUDA_MERC_CONSTANT_USER | SHT_CUDA_MERC_CONSTANT_PIC => {
            name.starts_with(b".nv.merc.nv.constant")
        }
        SHT_CUDA_GLOBAL | SHT_CUDA_GLOBAL_INIT => name.starts_with(b".nv.merc.nv.global"),
        SHT_CUDA_LOCAL => name.starts_with(b".nv.merc.nv.local."),
        SHT_CUDA_SHARED | SHT_CUDA_RESERVED_SHARED => name.starts_with(b".nv.merc.nv.shared."),
        SHT_PROGBITS => {
            mercury_text_fn_name(name).is_some()
                || name.starts_with(b".nv.merc.nv.constant")
                || name.starts_with(b".nv.merc.nv.global")
        }
        SHT_NOBITS => {
            name.starts_with(b".nv.merc.nv.global")
                || name.starts_with(b".nv.merc.nv.shared.")
                || name.starts_with(b".nv.merc.nv.local.")
        }
        _ => false,
    }
}

fn sh_info_is_section(section: &Section, name: &[u8]) -> bool {
    if section.kind == SHT_SYMTAB
        || section.kind == SHT_CUDA_MERC_SYMTAB
        || name.starts_with(b".text.")
        || mercury_text_fn_name(name).is_some()
    {
        return false;
    }
    if reloc_stride_and_mercury(section.kind).is_some()
        || (section.flags & SHF_INFO_LINK) != 0
        || name == b".note.nv.cuver"
    {
        return true;
    }
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    if base.starts_with(b".nv.info.")
        || base.starts_with(b".nv.shared.")
        || base.starts_with(b".nv.local.")
    {
        return true;
    }
    // Per-kernel constant banks (e.g. .nv.constant0.<fn>, .nv.constant2.<fn>) carry
    // the target .text.<fn> section index in sh_info even when SHF_INFO_LINK is omitted.
    if let Some(rest) = base.strip_prefix(b".nv.constant") {
        return rest.first().is_some_and(u8::is_ascii_digit) && rest.contains(&b'.');
    }
    false
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    let target = out.len().next_multiple_of(align.max(1));
    if target > out.len() {
        out.resize(target, 0);
    }
}

struct EiattrRecord<'a> {
    fmt: u8,
    attr: u8,
    raw: &'a [u8],
}

impl EiattrRecord<'_> {
    /// Global stack and register records contain a symbol index and a value. CRS stack
    /// records belong to a per-function section and contain only the value.
    fn function_value<'a>(
        &self,
        function: Option<&'a str>,
        symbols: &[Sym<'a>],
    ) -> Option<(&'a str, u32)> {
        if self.fmt != 4 {
            return None;
        }
        let payload = &self.raw[4..];
        let (name, value) = match (function, self.attr) {
            (Some(name), EIATTR_CRS_STACK_SIZE) => (name, payload),
            (
                None,
                EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE | EIATTR_REGCOUNT,
            ) => {
                let (index, value) = payload.split_first_chunk::<4>()?;
                let symbol = symbols.get(u32::from_le_bytes(*index) as usize)?;
                if symbol.name.is_empty() || symbol.info & 0xf != STT_FUNC || symbol.shndx == 0 {
                    return None;
                }
                (std::str::from_utf8(symbol.name).ok()?, value)
            }
            _ => return None,
        };
        Some((name, u32::from_le_bytes(value.try_into().ok()?)))
    }

    fn extern_symbols(&self) -> Option<impl Iterator<Item = usize> + '_> {
        let payload = &self.raw[4..];
        if self.fmt != 4 || payload.len() % 4 != 0 {
            return None;
        }
        Some(
            payload
                .chunks_exact(4)
                .map(|index| u32::from_le_bytes(index.try_into().unwrap()) as usize),
        )
    }
}

fn parse_eiattr_records(raw: &[u8]) -> Option<Vec<EiattrRecord<'_>>> {
    let mut records = Vec::new();
    let mut o = 0usize;
    while o < raw.len() {
        if o + 4 > raw.len() {
            return None;
        }
        let fmt = raw[o];
        let attr = raw[o + 1];
        let rec_len = match fmt {
            1 | 2 | 3 => 4,
            4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
            _ => return None,
        };
        if o + rec_len > raw.len() {
            return None;
        }
        records.push(EiattrRecord {
            fmt,
            attr,
            raw: &raw[o..o + rec_len],
        });
        o += rec_len;
    }
    Some(records)
}

/// CUDA indexes arguments by ordinal, not by the order of the descriptors in the section.
fn kernel_parameter_layout(records: &[EiattrRecord<'_>]) -> Option<Vec<(u16, u64)>> {
    let parameters = records.iter().filter(|rec| rec.attr == EIATTR_KPARAM_INFO);
    // Bound allocation by the record count. Each positive size must fill a distinct slot.
    let mut layout = vec![(0u16, 0u64); parameters.clone().count()];
    for rec in parameters {
        if rec.fmt != 4 || rec.raw.len() != 16 {
            return None;
        }
        // SVAL payload: u32 index, u16 ordinal, u16 offset, u32 size and flags.
        let ordinal = u16::from_le_bytes(rec.raw[8..10].try_into().unwrap());
        let offset = u16::from_le_bytes(rec.raw[10..12].try_into().unwrap());
        let size = u32::from_le_bytes(rec.raw[12..16].try_into().unwrap()) >> 18;
        let slot = layout.get_mut(usize::from(ordinal))?;
        if size == 0 || slot.1 != 0 {
            return None;
        }
        *slot = (offset, u64::from(size));
    }
    Some(layout)
}

fn filter_global_nvinfo(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let records = parse_eiattr_records(raw)?;
    let mut out = Vec::with_capacity(raw.len());
    for rec in records {
        // Global .nv.info carries per-symbol EIATTR_FRAME_SIZE (0x11),
        // EIATTR_MIN_STACK_SIZE (0x12), EIATTR_MAX_STACK_SIZE (0x23), and
        // EIATTR_REGCOUNT (0x2f) as (u32 sym_idx, u32 val).
        if rec.fmt == 4
            && rec.raw.len() == 12
            && matches!(rec.attr, 0x11 | 0x12 | 0x23 | 0x2f)
        {
            let sym_idx =
                u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]) as usize;
            if dead_syms.contains(&sym_idx) {
                continue;
            }
        }
        out.extend_from_slice(rec.raw);
    }
    Some(out)
}

// Sentinel pairs have a == 0; direct-call edges have a >= 1.
fn parse_callgraph(raw: &[u8]) -> Option<Vec<(u32, u32)>> {
    if raw.len() % 8 != 0 {
        return None;
    }
    let mut pairs = Vec::with_capacity(raw.len() / 8);
    let mut in_trailing = false;
    for chunk in raw.chunks_exact(8) {
        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        // CUDA 13.2 ptxas appends empty CG_PROTO (0xffff_fffe), CG_ICALL (0xffff_fffd),
        // and CG_ICALL_EDGE (0xffff_fffc) headers with zero entries. Non-empty payloads
        // carry .strtab offsets (CG_PROTO/CG_ICALL) or indirect-call symbol pairs
        // (CG_ICALL_EDGE) and must fall back to passthrough.
        match (in_trailing, a, b) {
            (_, 0, 0xffff_fffe | 0xffff_fffd | 0xffff_fffc) => in_trailing = true,
            (false, 0, 0xffff_ffff) | (false, 1.., ..0xffff_fff0) => {}
            _ => return None,
        }
        pairs.push((a, b));
    }
    Some(pairs)
}

fn filter_callgraph(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    for (a, b) in parse_callgraph(raw)? {
        if a != 0 && (dead_syms.contains(&(a as usize)) || dead_syms.contains(&(b as usize))) {
            continue;
        }
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }
    Some(out)
}

struct Sym<'a> {
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
    name: &'a [u8],
}

struct PrunableLayout<'a> {
    sec_names: Vec<&'a [u8]>,
    symtab_idx: usize,
    strtab_idx: usize,
    syms: Vec<Sym<'a>>,
    merc_symtab_idx: Option<usize>,
    merc_syms: Vec<Sym<'a>>,
    merc_text_to_std_text: BTreeMap<usize, usize>,
    cuinfo_note_sec: Option<usize>,
    has_ro_segment: bool,
    keep_text: BTreeSet<usize>,
}

fn std_text_for_section(
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    shx: usize,
) -> Option<usize> {
    if shx == 0 || shx >= sec_names.len() {
        return None;
    }
    if sec_names[shx].starts_with(b".text.") {
        return Some(shx);
    }
    merc_text_to_std_text.get(&shx).copied()
}

fn callee_text_section(
    syms: &[Sym<'_>],
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    sym_idx: usize,
) -> Option<usize> {
    let sym = syms.get(sym_idx)?;
    std_text_for_section(sec_names, merc_text_to_std_text, sym.shndx as usize)
}

fn reloc_owner_text(
    elf: &Elf<'_>,
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    target_si: usize,
) -> Option<usize> {
    let mut cur = target_si;
    for _ in 0..2 {
        if let Some(std_si) = std_text_for_section(sec_names, merc_text_to_std_text, cur) {
            return Some(std_si);
        }
        let s = elf.sections.get(cur)?;
        if !sh_info_is_section(s, sec_names[cur]) || s.info == 0 {
            return None;
        }
        let next = s.info as usize;
        if next >= sec_names.len() || next == cur {
            return None;
        }
        cur = next;
    }
    std_text_for_section(sec_names, merc_text_to_std_text, cur)
}

fn parse_symtab<'a>(
    elf: &'a Elf<'a>,
    symtab_idx: usize,
    strtab_idx: usize,
) -> ExportResult<Option<Vec<Sym<'a>>>> {
    let symtab_sec = &elf.sections[symtab_idx];
    if strtab_idx == 0
        || elf.sections.get(strtab_idx).is_none_or(|s| s.kind != SHT_STRTAB)
        || symtab_sec.link != strtab_idx
        || symtab_sec.stride != 24
        || symtab_sec.size % 24 != 0
    {
        return Ok(None);
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let mut syms: Vec<Sym<'a>> = Vec::with_capacity(sym_bytes.len() / 24);
    for chunk in sym_bytes.chunks_exact(24) {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_other = chunk[5];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        if !elf.valid_symbol_shndx(st_shndx) {
            return Ok(None);
        }
        let st_value = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let st_size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let name = elf.string(strtab_idx, st_name)?;
        syms.push(Sym {
            info: st_info,
            other: st_other,
            shndx: st_shndx,
            value: st_value,
            size: st_size,
            name,
        });
    }
    Ok(Some(syms))
}

fn add_str<'a>(
    str_buf: &mut Vec<u8>,
    str_cache: &mut BTreeMap<&'a [u8], u32>,
    name: &'a [u8],
) -> ExportResult<u32> {
    if let Some(&off) = str_cache.get(name) {
        return Ok(off);
    }
    let off = u32::try_from(str_buf.len())
        .map_err(|_| invalid("cubin .strtab offset exceeded 32-bit range"))?;
    str_buf.extend_from_slice(name);
    str_buf.push(0);
    str_cache.insert(name, off);
    Ok(off)
}

fn rebuild_symtab<'a>(
    syms: &[Sym<'a>],
    old_to_new_sec: &[Option<usize>],
    str_buf: &mut Vec<u8>,
    str_cache: &mut BTreeMap<&'a [u8], u32>,
) -> ExportResult<(Vec<u8>, BTreeSet<usize>)> {
    let mut dead_syms: BTreeSet<usize> = BTreeSet::new();
    let mut new_symtab = Vec::with_capacity(syms.len() * 24);
    for (idx, sym) in syms.iter().enumerate() {
        let mut entry = [0u8; 24];
        if idx == 0 {
            new_symtab.extend_from_slice(&entry);
            continue;
        }
        if sym.shndx == 0 || sym.shndx >= SHN_LORESERVE {
            let n_off = add_str(str_buf, str_cache, sym.name)?;
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, sym.shndx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else if let Some(new_shx) = old_to_new_sec.get(sym.shndx as usize).copied().flatten() {
            let n_off = add_str(str_buf, str_cache, sym.name)?;
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, new_shx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else {
            // Preserve local/global binding so symtab.sh_info stays valid; clear type, section, and name.
            dead_syms.insert(idx);
            entry[4] = sym.info & 0xf0;
        }
        new_symtab.extend_from_slice(&entry);
    }
    Ok((new_symtab, dead_syms))
}

fn parse_prunable_layout<'a>(
    elf: &'a Elf<'a>,
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<PrunableLayout<'a>>> {
    let image = elf.image;
    let machine = number(image, 18, 2)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if machine != EM_CUDA
        || phnum == 0
        || phentsize != 56
        || elf.sections.len() >= SHN_LORESERVE as usize
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Ok(None);
    }

    // Verify standard NVIDIA segment invariants (vaddr == paddr == 0, R/RX/RW PT_LOAD + PT_PHDR).
    let mut has_ro_segment = false;
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_flags = number(image, p + 4, 4)? as u32;
        let p_vaddr = number(image, p + 16, 8)?;
        let p_paddr = number(image, p + 24, 8)?;
        if p_vaddr != 0 || p_paddr != 0 {
            return Ok(None);
        }
        match p_type {
            PT_PHDR => {
                if p_flags == PF_R {
                    has_ro_segment = true;
                }
            }
            PT_LOAD if matches!(p_flags, PF_R | PF_RX | PF_RW) => {
                if p_flags == PF_R {
                    has_ro_segment = true;
                }
            }
            _ => return Ok(None),
        }
    }

    let mut sec_names: Vec<&[u8]> = Vec::with_capacity(elf.sections.len());
    let mut text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut merc_text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut symtab_idx: Option<usize> = None;
    let mut merc_symtab_idx: Option<usize> = None;
    for (si, s) in elf.sections.iter().enumerate() {
        if s.addr != 0
            || (s.align != 0 && (!s.align.is_power_of_two() || s.align > MAX_SECTION_ALIGN))
        {
            return Ok(None);
        }
        let name = elf.string(elf.names, s.name)?;
        if si > 0 && name.is_empty() {
            return Ok(None);
        }
        // Prototype sections carry .strtab offsets that pruning does not rewrite.
        if s.kind == SHT_CUDA_PROTOTYPE || name == b".nv.prototype" {
            return Ok(None);
        }
        if !is_debug_section(name)
            && is_mercury_section(s, name)
            && !is_supported_mercury_section(s, name)
        {
            return Ok(None);
        }
        sec_names.push(name);
        if let Some(rest) = name.strip_prefix(b".text.") {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            if text_by_fn.insert(fn_name, si).is_some() {
                return Ok(None);
            }
        } else if let Some(rest) = mercury_text_fn_name(name) {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            if merc_text_by_fn.insert(fn_name, si).is_some() {
                return Ok(None);
            }
        } else if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Ok(None);
            }
            symtab_idx = Some(si);
        } else if s.kind == SHT_CUDA_MERC_SYMTAB {
            if merc_symtab_idx.is_some() {
                return Ok(None);
            }
            merc_symtab_idx = Some(si);
        }
    }

    if text_by_fn.len() <= keep_functions.len() {
        return Ok(None);
    }
    let Some(symtab_idx) = symtab_idx else {
        return Ok(None);
    };
    let strtab_idx = elf.sections[symtab_idx].link;
    let Ok(cuinfo_note_sec) = elf.cuinfo_note_index() else {
        return Ok(None);
    };

    // Require 1-to-1 correspondence between .text.<fn> and Mercury text sections when present.
    let mut merc_text_to_std_text: BTreeMap<usize, usize> = BTreeMap::new();
    if !merc_text_by_fn.is_empty() {
        if merc_symtab_idx.is_none() || merc_text_by_fn.len() != text_by_fn.len() {
            return Ok(None);
        }
        for (&fn_name, &merc_si) in &merc_text_by_fn {
            let Some(&std_si) = text_by_fn.get(fn_name) else {
                return Ok(None);
            };
            if is_capmerc_text_section(&elf.sections[merc_si], sec_names[merc_si])
                && capmerc_text_index(elf, merc_si)? != Some(std_si)
            {
                return Ok(None);
            }
            merc_text_to_std_text.insert(merc_si, std_si);
        }
    }

    // Compacting .strtab shifts string offsets; bail if any non-debug section other than
    // .symtab and .nv.merc.symtab links to it, or if Mercury metadata lacks a valid symtab link.
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = sec_names[si];
        if is_debug_section(name) {
            continue;
        }
        if si != symtab_idx && Some(si) != merc_symtab_idx && s.link == strtab_idx {
            return Ok(None);
        }
        match s.kind {
            SHT_REL | SHT_RELA => {
                if s.link != symtab_idx {
                    return Ok(None);
                }
            }
            SHT_CUDA_INFO | SHT_CUDA_CALLGRAPH => {
                if s.link != 0 && s.link != symtab_idx {
                    return Ok(None);
                }
            }
            SHT_CUDA_MERC_INFO
            | SHT_CUDA_MERC_CALLGRAPH
            | SHT_CUDA_MERC_REL
            | SHT_CUDA_MERC_RELA => {
                // Shipped cuBLASLt SM100/SM120 cubins carry an off-by-one sh_link pointing to
                // the immediately preceding SHT_CUDA_RESERVED_SHARED section instead of
                // .nv.merc.symtab; normalize those links to .nv.merc.symtab during emission.
                let Some(ms) = merc_symtab_idx else {
                    return Ok(None);
                };
                let valid_link = s.link == ms
                    || (matches!(
                        s.kind,
                        SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA
                    ) && s.link.checked_add(1) == Some(ms)
                        && elf.sections[s.link].kind == SHT_CUDA_RESERVED_SHARED);
                if !valid_link {
                    return Ok(None);
                }
            }
            SHT_CUDA_CAPMERC_TEXT => {
                if merc_symtab_idx.is_none() || (s.link != 0 && merc_symtab_idx != Some(s.link)) {
                    return Ok(None);
                }
            }
            _ if mercury_text_fn_name(name).is_some() => {
                if merc_symtab_idx.is_none() || (s.link != 0 && merc_symtab_idx != Some(s.link)) {
                    return Ok(None);
                }
            }
            _ => {}
        }
    }

    let mut keep_text: BTreeSet<usize> = BTreeSet::new();
    for &fn_name in keep_functions {
        let Some(&si) = text_by_fn.get(fn_name) else {
            return Ok(None);
        };
        keep_text.insert(si);
    }

    let Some(syms) = parse_symtab(elf, symtab_idx, strtab_idx)? else {
        return Ok(None);
    };
    let merc_syms = match merc_symtab_idx {
        Some(ms_idx) => {
            let Some(parsed) = parse_symtab(elf, ms_idx, strtab_idx)? else {
                return Ok(None);
            };
            parsed
        }
        None => Vec::new(),
    };

    Ok(Some(PrunableLayout {
        sec_names,
        symtab_idx,
        strtab_idx,
        syms,
        merc_symtab_idx,
        merc_syms,
        merc_text_to_std_text,
        cuinfo_note_sec,
        has_ro_segment,
        keep_text,
    }))
}

fn compute_reachable_text(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
) -> ExportResult<Option<BTreeSet<usize>>> {
    let mut keep_text = layout.keep_text.clone();
    let sec_names = &layout.sec_names;
    let syms = &layout.syms;
    let merc_syms = &layout.merc_syms;
    let merc_text_to_std_text = &layout.merc_text_to_std_text;

    // Relocations targeting global sections (e.g. .rela.nv.constant4, .nv.merc.rela.nv.constant.pic)
    // root any referenced text section immediately; per-function relocations (e.g. .rela.text.<fn>,
    // .nv.merc.rela.text.<fn>) are followed only if their owning function becomes reachable.
    let mut reloc_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) else {
            continue;
        };
        if is_debug_section(sec_names[si]) {
            continue;
        }
        let target = s.info as usize;
        if target >= sec_names.len() {
            return Ok(None);
        }
        if is_debug_section(sec_names[target]) {
            continue;
        }
        let sym_table = if is_merc { merc_syms } else { syms };
        let Some(symbols) = relocation_symbols(elf.contents(si)?, stride) else {
            return Ok(None);
        };
        let owner_text = reloc_owner_text(elf, sec_names, merc_text_to_std_text, target);
        for r_sym in symbols {
            if r_sym >= sym_table.len() {
                return Ok(None);
            }
            if let Some(shx) =
                callee_text_section(sym_table, sec_names, merc_text_to_std_text, r_sym)
            {
                match owner_text {
                    Some(owner) => reloc_edges.entry(owner).or_default().push(shx),
                    None => {
                        keep_text.insert(shx);
                    }
                }
            }
        }
    }

    // Build direct-call edges from .nv.callgraph and .nv.merc.nv.callgraph; bail on non-empty
    // trailing or unknown subsections.
    let mut call_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let sym_table = match s.kind {
            SHT_CUDA_CALLGRAPH => syms,
            SHT_CUDA_MERC_CALLGRAPH => merc_syms,
            _ => continue,
        };
        let Some(pairs) = parse_callgraph(elf.contents(si)?) else {
            return Ok(None);
        };
        for (a, b) in pairs {
            if a != 0 {
                let (a, b) = (a as usize, b as usize);
                if a >= sym_table.len() || b >= sym_table.len() {
                    return Ok(None);
                }
                if let (Some(caller_shx), Some(callee_shx)) = (
                    callee_text_section(sym_table, sec_names, merc_text_to_std_text, a),
                    callee_text_section(sym_table, sec_names, merc_text_to_std_text, b),
                ) {
                    call_edges.entry(caller_shx).or_default().push(callee_shx);
                }
            }
        }
    }

    // Map standard .text.<fn> section index -> per-function .nv.info.<fn> and .nv.merc.nv.info.<fn>
    // sections (for EIATTR_EXTERNS).
    let mut info_for_text: BTreeMap<usize, Vec<(usize, bool)>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let is_merc = match s.kind {
            SHT_CUDA_INFO if sec_names[si].starts_with(b".nv.info.") => false,
            SHT_CUDA_MERC_INFO if sec_names[si].starts_with(b".nv.merc.nv.info.") => true,
            _ => continue,
        };
        let target = s.info as usize;
        if let Some(std_si) = std_text_for_section(sec_names, merc_text_to_std_text, target) {
            info_for_text.entry(std_si).or_default().push((si, is_merc));
        }
    }

    // Transitive closure over per-function relocations, callgraphs, and EIATTR_EXTERNS (0x0f).
    let mut worklist: Vec<usize> = keep_text.iter().copied().collect();
    while let Some(text_si) = worklist.pop() {
        let mut enqueue = |shx: usize| {
            if keep_text.insert(shx) {
                worklist.push(shx);
            }
        };
        if let Some(callees) = call_edges.get(&text_si) {
            for &shx in callees {
                enqueue(shx);
            }
        }
        if let Some(targets) = reloc_edges.get(&text_si) {
            for &shx in targets {
                enqueue(shx);
            }
        }
        if let Some(info_secs) = info_for_text.get(&text_si) {
            for &(info_si, is_merc) in info_secs {
                let sym_table = if is_merc { merc_syms } else { syms };
                let Some(records) = parse_eiattr_records(elf.contents(info_si)?) else {
                    return Ok(None);
                };
                for rec in records {
                    if rec.attr == EIATTR_EXTERNS {
                        let Some(symbols) = rec.extern_symbols() else {
                            return Ok(None);
                        };
                        for ext_sym in symbols {
                            if let Some(shx) = callee_text_section(
                                sym_table,
                                sec_names,
                                merc_text_to_std_text,
                                ext_sym,
                            ) {
                                enqueue(shx);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Some(keep_text))
}

fn emit_pruned_cubin(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
    keep_text: &BTreeSet<usize>,
) -> ExportResult<Option<Vec<u8>>> {
    let sec_names = &layout.sec_names;
    let symtab_idx = layout.symtab_idx;
    let strtab_idx = layout.strtab_idx;
    let syms = &layout.syms;
    let merc_symtab_idx = layout.merc_symtab_idx;
    let merc_syms = &layout.merc_syms;

    // Drop dead .text.*/.nv.capmerc.text.* sections, debug sections, and any section whose
    // sh_info targets a dropped section.
    let mut keep_sec = vec![true; elf.sections.len()];
    for (si, name) in sec_names.iter().enumerate().skip(1) {
        if is_debug_section(name) {
            keep_sec[si] = false;
        } else if name.starts_with(b".text.") && !keep_text.contains(&si) {
            keep_sec[si] = false;
        } else if let Some(&std_si) = layout.merc_text_to_std_text.get(&si)
            && !keep_text.contains(&std_si)
        {
            keep_sec[si] = false;
        }
    }
    loop {
        let mut changed = false;
        for (si, s) in elf.sections.iter().enumerate().skip(1) {
            if !keep_sec[si] {
                continue;
            }
            if sh_info_is_section(s, sec_names[si]) {
                let target = s.info as usize;
                if target > 0 && target < keep_sec.len() && !keep_sec[target] {
                    keep_sec[si] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if !keep_sec[symtab_idx]
        || !keep_sec[strtab_idx]
        || !keep_sec[elf.names]
        || merc_symtab_idx.is_some_and(|ms| !keep_sec[ms])
        || layout.cuinfo_note_sec.is_some_and(|ni| !keep_sec[ni])
        || keep_sec.iter().all(|&k| k)
    {
        return Ok(None);
    }

    let mut old_to_new_sec: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut new_secs_old_idx: Vec<usize> = Vec::new();
    for (si, &keep) in keep_sec.iter().enumerate() {
        if keep {
            old_to_new_sec[si] = Some(new_secs_old_idx.len());
            new_secs_old_idx.push(si);
        }
    }

    // Rebuild .shstrtab with surviving section names.
    let mut shstr_buf = vec![0u8];
    let mut new_sec_name_off = vec![0u32; elf.sections.len()];
    for &old_si in &new_secs_old_idx {
        let name = sec_names[old_si];
        if !name.is_empty() {
            new_sec_name_off[old_si] = shstr_buf.len() as u32;
            shstr_buf.extend_from_slice(name);
            shstr_buf.push(0);
        }
    }

    // Rebuild .symtab and optional .nv.merc.symtab (keeping exact symbol indices) and compact .strtab.
    let mut str_buf = vec![0u8];
    let mut str_cache: BTreeMap<&[u8], u32> = BTreeMap::new();
    str_cache.insert(b"", 0);
    let (mut new_symtab, dead_syms) =
        rebuild_symtab(syms, &old_to_new_sec, &mut str_buf, &mut str_cache)?;
    let (mut new_merc_symtab, dead_merc_syms) = if merc_symtab_idx.is_some() {
        rebuild_symtab(merc_syms, &old_to_new_sec, &mut str_buf, &mut str_cache)?
    } else {
        (Vec::new(), BTreeSet::new())
    };

    // Bail cleanly if any surviving relocation targets a dropped symbol.
    for &old_si in &new_secs_old_idx {
        if old_si == 0 {
            continue;
        }
        let s = &elf.sections[old_si];
        let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) else {
            continue;
        };
        let (sym_count, dead) = if is_merc {
            (merc_syms.len(), &dead_merc_syms)
        } else {
            (syms.len(), &dead_syms)
        };
        let Some(symbols) = relocation_symbols(elf.contents(old_si)?, stride) else {
            return Ok(None);
        };
        for r_sym in symbols {
            if r_sym >= sym_count || dead.contains(&r_sym) {
                return Ok(None);
            }
        }
    }

    // Prepare payloads for surviving sections.
    let mut payloads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for &old_si in &new_secs_old_idx {
        let s = &elf.sections[old_si];
        if old_si == 0 || is_nobits_kind(s.kind) {
            continue;
        }
        if old_si == elf.names {
            payloads.insert(old_si, std::mem::take(&mut shstr_buf));
        } else if old_si == strtab_idx {
            payloads.insert(old_si, std::mem::take(&mut str_buf));
        } else if old_si == symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_symtab));
        } else if Some(old_si) == merc_symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_merc_symtab));
        } else if s.kind == SHT_CUDA_INFO && sec_names[old_si] == b".nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_MERC_INFO && sec_names[old_si] == b".nv.merc.nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_merc_syms)
            else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_MERC_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_merc_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if is_capmerc_text_section(s, sec_names[old_si])
            && let Some(&old_std_si) = layout.merc_text_to_std_text.get(&old_si)
        {
            let Some(new_std_si) = old_to_new_sec[old_std_si] else {
                return Ok(None);
            };
            let Ok(new_std_u32) = u32::try_from(new_std_si) else {
                return Ok(None);
            };
            let mut patched = elf.contents(old_si)?.to_vec();
            if patched.len() < 4 {
                return Ok(None);
            }
            patched[..4].copy_from_slice(&new_std_u32.to_le_bytes());
            payloads.insert(old_si, patched);
        }
    }

    // Detect exact offset/size aliases (e.g. .nv.merc.nv.constant.pic aliasing .nv.constant4
    // and .nv.merc.nv.global.init aliasing .nv.global.init) and reject partial overlaps.
    let seg_class = |flags: u64| flags & (SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR);
    let mut alias_of: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut group_align: Vec<usize> = elf
        .sections
        .iter()
        .map(|s| s.align.max(1) as usize)
        .collect();
    for (pos_a, &si_a) in new_secs_old_idx.iter().enumerate() {
        if si_a == 0 {
            continue;
        }
        let a = &elf.sections[si_a];
        if is_nobits_kind(a.kind) || a.size == 0 {
            continue;
        }
        for &si_b in &new_secs_old_idx[pos_a + 1..] {
            let b = &elf.sections[si_b];
            if is_nobits_kind(b.kind) || b.size == 0 {
                continue;
            }
            if !overlap(a.offset, a.size, b.offset, b.size) {
                continue;
            }
            if a.offset != b.offset
                || a.size != b.size
                || payloads.contains_key(&si_a)
                || payloads.contains_key(&si_b)
                || seg_class(a.flags) != seg_class(b.flags)
            {
                return Ok(None);
            }
            let primary = alias_of[si_a].unwrap_or(si_a);
            alias_of[si_b] = Some(primary);
            group_align[primary] = group_align[primary].max(b.align.max(1) as usize);
        }
    }

    // Partition primary surviving sections into standard non-ALLOC, PT_LOAD segments
    // (optional RO, RX, RW), and trailing Mercury non-ALLOC sections (NVIDIA's ELF loader
    // and cuobjdump require non-ALLOC Mercury sections after the PT_LOAD segments).
    let mut non_alloc_std = Vec::new();
    let mut non_alloc_merc = Vec::new();
    let mut non_alloc_merc_nobits = Vec::new();
    let mut ro_alloc = Vec::new();
    let mut rx_alloc = Vec::new();
    let mut rw_alloc = Vec::new();
    for &old_si in &new_secs_old_idx {
        if old_si == 0 || alias_of[old_si].is_some() {
            continue;
        }
        let s = &elf.sections[old_si];
        let is_nobits = is_nobits_kind(s.kind);
        let is_merc_payload = (s.flags & SHF_CUDA_MERCURY) != 0;
        if (s.flags & SHF_ALLOC) == 0 || (is_merc_payload && is_nobits) {
            if is_merc_payload {
                if is_nobits {
                    non_alloc_merc_nobits.push(old_si);
                } else {
                    non_alloc_merc.push(old_si);
                }
            } else {
                non_alloc_std.push(old_si);
            }
        } else if (s.flags & SHF_WRITE) != 0 {
            rw_alloc.push(old_si);
        } else if layout.has_ro_segment && (s.flags & SHF_EXECINSTR) == 0 {
            if is_nobits {
                return Ok(None);
            }
            ro_alloc.push(old_si);
        } else {
            if is_nobits {
                return Ok(None);
            }
            rx_alloc.push(old_si);
        }
    }

    let mut out = vec![0u8; 64];
    let mut new_offsets = vec![0usize; elf.sections.len()];
    let mut new_sizes = vec![0usize; elf.sections.len()];

    let place = |old_si: usize,
                 out: &mut Vec<u8>,
                 new_offsets: &mut [usize],
                 new_sizes: &mut [usize]|
     -> ExportResult<()> {
        let s = &elf.sections[old_si];
        let align = group_align[old_si];
        if is_nobits_kind(s.kind) {
            pad_to(out, align);
            new_offsets[old_si] = out.len();
            new_sizes[old_si] = s.size;
            return Ok(());
        }
        pad_to(out, align);
        new_offsets[old_si] = out.len();
        if let Some(owned) = payloads.get(&old_si) {
            new_sizes[old_si] = owned.len();
            out.extend_from_slice(owned);
        } else {
            let slice = elf.contents(old_si)?;
            new_sizes[old_si] = slice.len();
            out.extend_from_slice(slice);
        }
        Ok(())
    };

    for &old_si in &non_alloc_std {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    let has_ro = !ro_alloc.is_empty();
    let mut ro_start = 0usize;
    let mut ro_end = 0usize;
    let mut ro_align = 8usize;
    if has_ro {
        ro_align = ro_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, ro_align);
        ro_start = out.len();
        for &old_si in &ro_alloc {
            place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
        }
        ro_end = out.len();
    }

    let has_rx = !rx_alloc.is_empty();
    let mut rx_start = 0usize;
    let mut rx_end = 0usize;
    let mut rx_align = 8usize;
    if has_rx {
        rx_align = rx_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rx_align);
        rx_start = out.len();
        for &old_si in &rx_alloc {
            place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
        }
        rx_end = out.len();
    }

    let has_rw = !rw_alloc.is_empty();
    let mut rw_start = 0usize;
    let mut rw_filesz = 0usize;
    let mut rw_memsz = 0usize;
    let mut rw_align = 8usize;
    if has_rw {
        rw_align = rw_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rw_align);
        rw_start = out.len();
        for &old_si in &rw_alloc {
            if !is_nobits_kind(elf.sections[old_si].kind) {
                place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
            }
        }
        rw_filesz = out.len() - rw_start;
        let nobits_align = rw_alloc
            .iter()
            .filter(|&&si| is_nobits_kind(elf.sections[si].kind))
            .map(|&si| elf.sections[si].align.max(1) as usize)
            .max()
            .unwrap_or(1);
        let Some(nobits_off) = out.len().checked_next_multiple_of(nobits_align) else {
            return Ok(None);
        };
        let mut mem_cur = nobits_off;
        for &old_si in &rw_alloc {
            let s = &elf.sections[old_si];
            if is_nobits_kind(s.kind) {
                let align = s.align.max(1) as usize;
                // NOBITS sections occupy zero file bytes; keep their sh_offset at the end of
                // rw_filesz (never advancing past e_shoff/EOF) while accumulating rw_memsz.
                new_offsets[old_si] = nobits_off;
                new_sizes[old_si] = s.size;
                let Some(aligned) = mem_cur.checked_next_multiple_of(align) else {
                    return Ok(None);
                };
                let Some(next) = aligned.checked_add(s.size) else {
                    return Ok(None);
                };
                mem_cur = next;
            }
        }
        rw_memsz = mem_cur - rw_start;
        if nobits_off > out.len() {
            out.resize(nobits_off, 0);
        }
    }

    for &old_si in &non_alloc_merc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }
    for &old_si in &non_alloc_merc_nobits {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    // Mirror exact offsets and sizes onto aliased sections.
    for &old_si in &new_secs_old_idx {
        if let Some(primary) = alias_of[old_si] {
            new_offsets[old_si] = new_offsets[primary];
            new_sizes[old_si] = new_sizes[primary];
        }
    }

    // Section header table.
    pad_to(&mut out, 8);
    let new_shoff = out.len();
    for &old_si in &new_secs_old_idx {
        let mut sh = [0u8; 64];
        if old_si != 0 {
            let s = &elf.sections[old_si];
            let sh_link = if s.link == 0 {
                0
            } else if matches!(
                s.kind,
                SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA
            ) && merc_symtab_idx.is_some_and(|ms| {
                s.link.checked_add(1) == Some(ms)
                    && elf.sections[s.link].kind == SHT_CUDA_RESERVED_SHARED
            }) {
                let Some(mapped) = old_to_new_sec[merc_symtab_idx.unwrap()] else {
                    return Ok(None);
                };
                mapped as u32
            } else {
                let Some(mapped) = old_to_new_sec.get(s.link).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            };
            let sh_info = if sh_info_is_section(s, sec_names[old_si]) {
                if s.info == 0 {
                    0
                } else {
                    let Some(mapped) = old_to_new_sec.get(s.info as usize).copied().flatten()
                    else {
                        return Ok(None);
                    };
                    mapped as u32
                }
            } else if s.kind == SHT_SYMTAB
                || s.kind == SHT_CUDA_MERC_SYMTAB
                || sec_names[old_si].starts_with(b".text.")
                || mercury_text_fn_name(sec_names[old_si]).is_some()
            {
                s.info
            } else if s.info != 0 {
                // Bail on unrecognized non-zero sh_info rather than emitting a stale index.
                return Ok(None);
            } else {
                0
            };
            put(&mut sh, 0, new_sec_name_off[old_si] as u64, 4);
            put(&mut sh, 4, s.kind as u64, 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 16, s.addr, 8);
            put(&mut sh, 24, new_offsets[old_si] as u64, 8);
            put(&mut sh, 32, new_sizes[old_si] as u64, 8);
            put(&mut sh, 40, sh_link as u64, 4);
            put(&mut sh, 44, sh_info as u64, 4);
            put(&mut sh, 48, s.align, 8);
            put(&mut sh, 56, s.stride as u64, 8);
        }
        out.extend_from_slice(&sh);
    }

    // Program header table at the end, matching NVIDIA's layout.
    pad_to(&mut out, 8);
    let new_phoff = out.len();
    let new_phnum: usize =
        2 + usize::from(has_ro) + usize::from(has_rx) + usize::from(has_rw);
    let ph_bytes = new_phnum * 56;
    let phdr_flags = if layout.has_ro_segment { PF_R } else { PF_RX };
    let push_ph = |out: &mut Vec<u8>,
                   p_type: u32,
                   p_flags: u32,
                   off: usize,
                   filesz: usize,
                   memsz: usize,
                   align: usize| {
        let mut ph = [0u8; 56];
        put(&mut ph, 0, p_type as u64, 4);
        put(&mut ph, 4, p_flags as u64, 4);
        put(&mut ph, 8, off as u64, 8);
        put(&mut ph, 32, filesz as u64, 8);
        put(&mut ph, 40, memsz as u64, 8);
        put(&mut ph, 48, align as u64, 8);
        out.extend_from_slice(&ph);
    };
    push_ph(&mut out, PT_PHDR, phdr_flags, new_phoff, ph_bytes, ph_bytes, 8);
    if has_ro {
        push_ph(
            &mut out,
            PT_LOAD,
            PF_R,
            ro_start,
            ro_end - ro_start,
            ro_end - ro_start,
            ro_align,
        );
    }
    if has_rx {
        push_ph(
            &mut out,
            PT_LOAD,
            PF_RX,
            rx_start,
            rx_end - rx_start,
            rx_end - rx_start,
            rx_align,
        );
    }
    if has_rw {
        push_ph(
            &mut out, PT_LOAD, PF_RW, rw_start, rw_filesz, rw_memsz, rw_align,
        );
    }
    push_ph(&mut out, PT_LOAD, phdr_flags, new_phoff, ph_bytes, ph_bytes, 8);

    // Patch ELF64 header.
    out[..64].copy_from_slice(&elf.image[..64]);
    let new_shstrndx = old_to_new_sec[elf.names].unwrap();
    put(&mut out, 32, new_phoff as u64, 8);
    put(&mut out, 40, new_shoff as u64, 8);
    if let Some(old_note_idx) = layout.cuinfo_note_sec {
        let Some(new_note_idx) = old_to_new_sec[old_note_idx] else {
            return Ok(None);
        };
        let Ok(new_note_byte) = u8::try_from(new_note_idx) else {
            return Ok(None);
        };
        let orig_flags = number(elf.image, 48, 4)? as u32;
        let patched_flags = (orig_flags & 0x00ff_ffff) | ((new_note_byte as u32) << 24);
        put(&mut out, 48, patched_flags as u64, 4);
    }
    put(&mut out, 54, 56, 2);
    put(&mut out, 56, new_phnum as u64, 2);
    put(&mut out, 58, 64, 2);
    put(&mut out, 60, new_secs_old_idx.len() as u64, 2);
    put(&mut out, 62, new_shstrndx as u64, 2);
    Ok(Some(out))
}

fn validate_symtab_entries(elf: &Elf<'_>, symtab_idx: usize) -> ExportResult<Vec<bool>> {
    let symtab = &elf.sections[symtab_idx];
    let strtab_idx = symtab.link;
    if symtab.stride != 24 || symtab.size % 24 != 0 {
        return Err(invalid("pruned cubin has invalid symbol table geometry"));
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let sym_count = sym_bytes.len() / 24;
    let mut zeroed_syms = vec![false; sym_count];
    for (idx, chunk) in sym_bytes.chunks_exact(24).enumerate() {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        elf.string(strtab_idx, st_name)?;
        if !elf.valid_symbol_shndx(st_shndx) {
            return Err(invalid("pruned cubin symbol st_shndx out of bounds"));
        }
        if idx > 0 && st_name == 0 && (st_info & 0x0f) == 0 && st_shndx == 0 {
            zeroed_syms[idx] = true;
        }
    }
    Ok(zeroed_syms)
}

fn validate_pruned_cubin(image: &[u8]) -> ExportResult<()> {
    let elf = Elf::parse(image)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if phentsize != 56
        || phnum == 0
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Err(invalid("pruned cubin has invalid program header table"));
    }
    let mut load_segments = Vec::new();
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_offset = number(image, p + 8, 8)? as usize;
        let p_filesz = number(image, p + 32, 8)? as usize;
        let p_memsz = number(image, p + 40, 8)? as usize;
        let p_align = number(image, p + 48, 8)? as usize;
        if p_filesz > p_memsz
            || p_offset
                .checked_add(p_filesz)
                .is_none_or(|end| end > image.len())
            || p_offset.checked_add(p_memsz).is_none()
            || p_align == 0
            || !p_align.is_power_of_two()
            || p_offset % p_align != 0
        {
            return Err(invalid("pruned cubin has invalid program header extent"));
        }
        if p_type == PT_LOAD {
            load_segments.push((p_offset, p_offset + p_filesz, p_offset + p_memsz));
        }
    }

    elf.cuinfo_note_index()?;

    let mut symtab_idx = None;
    let mut merc_symtab_idx = None;
    let mut text_sections: BTreeMap<&[u8], usize> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = elf.string(elf.names, s.name)?;
        if let Some(fn_name) = name.strip_prefix(b".text.") {
            text_sections.insert(fn_name, si);
        }
        let align = s.align.max(1) as usize;
        if !align.is_power_of_two() || s.offset % align != 0 {
            return Err(invalid("pruned cubin section violates alignment"));
        }
        if !is_nobits_kind(s.kind) {
            elf.contents(si)?;
        } else if s.offset > image.len() {
            return Err(invalid("pruned cubin NOBITS section offset exceeds image"));
        }
        if (s.flags & SHF_ALLOC) != 0
            && !((s.flags & SHF_CUDA_MERCURY) != 0 && is_nobits_kind(s.kind))
        {
            let end = s
                .offset
                .checked_add(s.size)
                .ok_or_else(|| invalid("pruned cubin ALLOC section extent overflows"))?;
            let covered = load_segments
                .iter()
                .any(|&(seg_off, seg_file_end, seg_mem_end)| {
                    s.offset >= seg_off
                        && end <= seg_mem_end
                        && (is_nobits_kind(s.kind) || end <= seg_file_end)
                });
            if !covered {
                return Err(invalid("pruned cubin ALLOC section lies outside PT_LOAD"));
            }
        }
        if s.link >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_link out of bounds"));
        }
        if sh_info_is_section(s, name) && s.info != 0 && (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_info out of bounds"));
        }
        if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate symbol tables"));
            }
            symtab_idx = Some(si);
        } else if s.kind == SHT_CUDA_MERC_SYMTAB {
            if merc_symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate Mercury symbol tables"));
            }
            merc_symtab_idx = Some(si);
        }
    }

    let symtab_idx =
        symtab_idx.ok_or_else(|| invalid("pruned cubin is missing a symbol table"))?;
    let zeroed_syms = validate_symtab_entries(&elf, symtab_idx)?;
    let zeroed_merc_syms = match merc_symtab_idx {
        Some(ms_idx) => Some(validate_symtab_entries(&elf, ms_idx)?),
        None => None,
    };

    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = elf.string(elf.names, s.name)?;
        if let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) {
            let (expected_symtab, zeroed) = if is_merc {
                let ms_idx = merc_symtab_idx
                    .ok_or_else(|| invalid("pruned cubin Mercury relocation lacks symbol table"))?;
                (ms_idx, zeroed_merc_syms.as_deref().unwrap())
            } else {
                (symtab_idx, zeroed_syms.as_slice())
            };
            if s.link != expected_symtab || (s.info as usize) >= elf.sections.len() {
                return Err(invalid("pruned cubin relocation header is out of bounds"));
            }
            let symbols = relocation_symbols(elf.contents(si)?, stride)
                .ok_or_else(|| invalid("pruned cubin relocation table is misaligned"))?;
            for r_sym in symbols {
                if r_sym >= zeroed.len() || zeroed[r_sym] {
                    return Err(invalid("pruned cubin relocation targets dropped symbol"));
                }
            }
        } else if s.kind == SHT_CUDA_CALLGRAPH || s.kind == SHT_CUDA_MERC_CALLGRAPH {
            let is_merc = s.kind == SHT_CUDA_MERC_CALLGRAPH;
            let (expected_symtab, zeroed) = if is_merc {
                let ms_idx = merc_symtab_idx
                    .ok_or_else(|| invalid("pruned cubin Mercury callgraph lacks symbol table"))?;
                (ms_idx, zeroed_merc_syms.as_deref().unwrap())
            } else {
                (symtab_idx, zeroed_syms.as_slice())
            };
            if (is_merc && s.link != expected_symtab)
                || (!is_merc && s.link != 0 && s.link != expected_symtab)
            {
                return Err(invalid("pruned cubin callgraph sh_link mismatch"));
            }
            let pairs = parse_callgraph(elf.contents(si)?)
                .ok_or_else(|| invalid("pruned cubin has malformed callgraph"))?;
            for (a, b) in pairs {
                if a != 0 {
                    let (a, b) = (a as usize, b as usize);
                    if a >= zeroed.len() || b >= zeroed.len() || zeroed[a] || zeroed[b] {
                        return Err(invalid("pruned cubin callgraph targets dropped symbol"));
                    }
                }
            }
        } else if is_capmerc_text_section(s, name) {
            let Some(fn_name) = mercury_text_fn_name(name) else {
                return Err(invalid("pruned cubin .nv.capmerc.text has invalid name"));
            };
            let Some(&expected_text_si) = text_sections.get(fn_name) else {
                return Err(invalid(
                    "pruned cubin .nv.capmerc.text lacks paired .text section",
                ));
            };
            if capmerc_text_index(&elf, si)? != Some(expected_text_si) {
                return Err(invalid(
                    "pruned cubin .nv.capmerc.text target .text section index mismatch",
                ));
            }
        }
    }

    Ok(())
}

/// Strip debug sections and assertion filenames, then compact out unreferenced
/// kernel sections when the cubin follows standard NVIDIA ELF64 layout (including
/// Blackwell Mercury `.nv.merc.*`/`.nv.capmerc.*` sections).
///
/// Standalone modules (`keep_functions` empty) and cubins with stripped section
/// names, missing program headers, unrecognized Mercury sections, indirect-call
/// metadata, prototype sections, or non-standard segment layouts are returned
/// debug-stripped without structural pruning.
pub(crate) fn strip_and_prune(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Vec<u8>> {
    let clean = strip_debug(image)?;
    if keep_functions.is_empty() {
        return Ok(clean);
    }
    match try_prune_unused_kernels(&clean, keep_functions)? {
        Some(pruned) => {
            validate_pruned_cubin(&pruned)?;
            Ok(pruned)
        }
        None => Ok(clean),
    }
}

fn try_prune_unused_kernels(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<Vec<u8>>> {
    let elf = Elf::parse(image)?;
    let Some(layout) = parse_prunable_layout(&elf, keep_functions)? else {
        return Ok(None);
    };
    let Some(keep_text) = compute_reachable_text(&elf, &layout)? else {
        return Ok(None);
    };
    emit_pruned_cubin(&elf, &layout, &keep_text)
}


const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_FUNC: u8 = 2;
const EF_CUDA_MERCURY: u32 = 0x0001_0000;
const EIATTR_EXTERNS: u8 = 0x0f;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_KPARAM_INFO: u8 = 0x17;
const EIATTR_CRS_STACK_SIZE: u8 = 0x1e;
const EIATTR_MAX_STACK_SIZE: u8 = 0x23;
const EIATTR_REGCOUNT: u8 = 0x2f;
/// Stack attribute value the CUDA toolchain records for a call tree it cannot bound statically;
/// Helios core loading rejects kernels carrying it when sizing `CU_LIMIT_STACK_SIZE`.
const UNBOUNDED_STACK_SENTINEL: u32 = 0xffff_ffff;
const NVJITLINK_INPUT_CUBIN: c_int = 1;
const NVJITLINK_SUCCESS: c_int = 0;
/// Upper bound on input modules linked into one fat cubin.
const MAX_MODULES_PER_FAT_CUBIN: usize = 256;
/// Upper bound on summed input cubin bytes linked into one fat cubin.
const MAX_INPUT_BYTES_PER_FAT_CUBIN: usize = 16 << 20;
/// Smallest bucket worth linking; a single module stays standalone.
const MIN_MODULES_TO_LINK: usize = 2;

fn is_cuda_reserved_smem_symbol(name: &str) -> bool {
    name.starts_with(".nv.reservedSmem.") || name.starts_with("__nv_reservedSMEM_")
}

/// Function metadata is compared by name because the linker renumbers symbols and sections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FunctionMetadata {
    frame_size: Option<u32>,
    min_stack_size: Option<u32>,
    max_stack_size: Option<u32>,
    crs_stack_size: Option<u32>,
    regcount: Option<u32>,
    /// Absent section and present section with no arguments are distinct for link parity.
    /// Each entry records `(offset, size)` indexed by ordinal.
    parameter_layout: Option<Vec<(u16, u64)>>,
    externs: BTreeSet<String>,
    shared_size: Option<u64>,
}

impl FunctionMetadata {
    /// The linker may repeat identical records. Differing values invalidate the entire image.
    fn record(&mut self, attr: u8, value: u32) -> bool {
        let slot = match attr {
            EIATTR_FRAME_SIZE => &mut self.frame_size,
            EIATTR_MIN_STACK_SIZE => &mut self.min_stack_size,
            EIATTR_MAX_STACK_SIZE => &mut self.max_stack_size,
            EIATTR_CRS_STACK_SIZE => &mut self.crs_stack_size,
            EIATTR_REGCOUNT => &mut self.regcount,
            _ => unreachable!(),
        };
        let previous = slot.get_or_insert(value);
        let conflict = *previous != value;
        *previous = (*previous).max(value);
        conflict
    }
}

/// Metadata extracted from one cubin ELF64 image to determine fat-cubin consolidation eligibility.
#[derive(Clone, Debug, Default)]
pub(crate) struct StatelessCubinInfo {
    pub e_type: u16,
    pub abi_version: u8,
    pub e_flags: u32,
    pub sm_arch: Option<u32>,
    pub defined_global_symbols: BTreeSet<String>,
    /// Global and weak functions at offset zero in their own executable `.text.<name>` section.
    pub defined_global_functions: BTreeSet<String>,
    pub has_undef_global_symbols: bool,
    pub is_stateful: bool,
    pub has_invalid_symbol_layout: bool,
    pub has_cuda_prototype: bool,
    pub has_malformed_nv_info: bool,
    has_conflicting_nv_info: bool,
    pub has_nonzero_stack_or_calls: bool,
    pub has_unbounded_stack: bool,
    pub reserved_smem_profile: Vec<(String, u64, u64)>,
    /// File offset of each per-function `sh_size` and its size before finalization.
    shared_section_headers: Vec<(usize, u64)>,
    has_undersized_shared: bool,
    sass: BTreeMap<String, FunctionMetadata>,
    mercury: Option<BTreeMap<String, FunctionMetadata>>,
}

impl StatelessCubinInfo {
    /// Compare the ABI and target flags, not the note index assigned by pruning or linking.
    fn link_flags(&self) -> (u8, u32) {
        let flags = if self.abi_version >= 8 {
            self.e_flags & 0x00ff_ffff
        } else {
            self.e_flags
        };
        (self.abi_version, flags)
    }

    fn is_pure_mercury(&self) -> bool {
        // Before ABI 8 bit 16 belongs to the virtual architecture field.
        (self.abi_version >= 8 && self.e_flags & EF_CUDA_MERCURY != 0)
            || (self.mercury.is_some() && self.defined_global_functions.is_empty())
    }

    fn matches_kernel(&self, symbol: &str, sizes: &[u64]) -> bool {
        let matches = |entry: &FunctionMetadata| {
            entry
                .parameter_layout
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|&(_, size)| size)
                .eq(sizes.iter().copied())
        };
        self.defined_global_functions.contains(symbol)
            && self.sass.get(symbol).is_some_and(matches)
            && self
                .mercury
                .as_ref()
                .is_none_or(|table| table.get(symbol).is_some_and(matches))
    }

    /// Relinking a finalized cubin can discard stack frames and internal calls.
    fn validate_relink_input(&self) -> Result<(), &'static str> {
        if self.is_pure_mercury() {
            return Err("cannot relink pure Mercury code");
        }
        if self.has_cuda_prototype {
            return Err("cannot relink cubin with CUDA or Mercury prototypes");
        }
        if self.e_type != ET_EXEC || self.has_invalid_symbol_layout {
            return Err("expected a finalized cubin with a relocatable layout");
        }
        if self.has_undersized_shared {
            return Err("cubin shared memory is smaller than .nv.reservedSmem.cap");
        }
        if self.has_malformed_nv_info || self.has_conflicting_nv_info || self.has_unbounded_stack {
            return Err("cannot relink cubin with invalid .nv.info");
        }
        if self.has_nonzero_stack_or_calls {
            return Err("cannot relink cubin with stack frames or callees");
        }
        Ok(())
    }
}

/// Inspect the finalized code and its optional Blackwell capsules independently. Each symbol
/// table owns its own attribute and relocation indices, even when function names coincide.
pub(crate) fn inspect_for_consolidation(image: &[u8]) -> ExportResult<StatelessCubinInfo> {
    let elf = Elf::parse(image)?;
    if number(image, 18, 2)? != EM_CUDA {
        return Err(invalid("expected an EM_CUDA cubin image"));
    }
    elf.cuinfo_note_index()?;
    let e_flags = number(image, 48, 4)? as u32;
    let abi_version = image[8];
    let sm_raw = if abi_version >= 8 {
        (e_flags >> 8) & 0xff
    } else {
        e_flags & 0xff
    };
    let mut info = StatelessCubinInfo {
        e_type: number(image, 16, 2)? as u16,
        abi_version,
        e_flags,
        sm_arch: (sm_raw >= 50).then_some(sm_raw),
        is_stateful: !elf.global_symbols_inner()?.is_empty()
            || elf.has_module_state_sections_inner()?,
        ..Default::default()
    };
    let mut symtab_idx = None;
    let mut merc_symtab_idx = None;
    let mut sec_names = Vec::with_capacity(elf.sections.len());
    let mut text_by_name = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        sec_names.push(name);
        match s.kind {
            SHT_SYMTAB => info.has_invalid_symbol_layout |= symtab_idx.replace(si).is_some(),
            SHT_CUDA_MERC_SYMTAB => {
                info.has_invalid_symbol_layout |= merc_symtab_idx.replace(si).is_some();
            }
            _ => {}
        }
        if let Some(function) = name.strip_prefix(b".text.")
            && s.kind == SHT_PROGBITS
            && s.flags & SHF_EXECINSTR != 0
            && s.size != 0
        {
            info.has_invalid_symbol_layout |= text_by_name.insert(function, si).is_some();
        }
    }
    let strtab_idx = symtab_idx.map_or(0, |si| elf.sections[si].link);
    let mut read_symbols = |index| -> ExportResult<_> {
        let Some(syms) = parse_symtab(&elf, index, strtab_idx)? else {
            info.has_invalid_symbol_layout = true;
            return Ok(Vec::new());
        };
        Ok(syms)
    };
    let syms = symtab_idx
        .map(&mut read_symbols)
        .transpose()?
        .unwrap_or_default();
    let merc_syms = merc_symtab_idx
        .map(read_symbols)
        .transpose()?
        .unwrap_or_default();
    info.has_invalid_symbol_layout |= syms.is_empty();
    if info.has_invalid_symbol_layout {
        return Ok(info);
    }
    info.mercury = merc_symtab_idx.map(|_| BTreeMap::new());
    let mut merc_text_to_std_text = BTreeMap::new();
    let mut capsule_by_name = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let name = sec_names[si];
        if s.kind == SHT_CUDA_PROTOTYPE
            || matches!(name, b".nv.prototype" | b".nv.merc.nv.prototype")
        {
            info.has_cuda_prototype = true;
            continue;
        }
        if is_debug_section(name) || !is_mercury_section(s, name) {
            continue;
        }
        if !is_supported_mercury_section(s, name)
            || (s.kind != SHT_CUDA_COMPAT && merc_symtab_idx.is_none())
        {
            return Err(invalid("unsupported Mercury section in cubin"));
        }
        if let Some(function) = mercury_text_fn_name(name) {
            let Some(&text) = text_by_name.get(function) else {
                return Err(invalid("Mercury capsule lacks finalized executable text"));
            };
            if !name.starts_with(b".nv.capmerc.text.")
                || (s.link != 0 && Some(s.link) != merc_symtab_idx)
                || capmerc_text_index(&elf, si)? != Some(text)
                || capsule_by_name.insert(function, si).is_some()
            {
                return Err(invalid("invalid Mercury capsule binding"));
            }
            merc_text_to_std_text.insert(si, text);
        }
    }

    let is_entry = |sym: &Sym<'_>, mercury: bool| {
        let sections = if mercury {
            &capsule_by_name
        } else {
            &text_by_name
        };
        sym.value == 0 && sections.get(sym.name) == Some(&usize::from(sym.shndx))
    };
    let mut merc_entries = BTreeSet::new();
    // A capsule can have a zero reservation even when its paired machine code reserves 1 KiB.
    let mut sass_cap = None;
    let mut merc_cap = None;
    for (mercury, table) in [(false, &syms), (true, &merc_syms)] {
        for sym in table {
            let bind = sym.info >> 4;
            let kind = sym.info & 0x0f;
            if sym.name.is_empty() {
                continue;
            }
            if kind == STT_FUNC && sym.shndx != 0 {
                let functions = if mercury {
                    info.mercury.as_mut().unwrap()
                } else {
                    &mut info.sass
                };
                functions
                    .entry(std::str::from_utf8(sym.name)?.to_owned())
                    .or_default();
                info.has_nonzero_stack_or_calls |= bind == STB_LOCAL;
            }
            if !matches!(bind, STB_GLOBAL | STB_WEAK) {
                continue;
            }
            let name = std::str::from_utf8(sym.name)?;
            let reserved = is_cuda_reserved_smem_symbol(name);
            if reserved {
                let prefix = if mercury { "merc:sym" } else { "sym" };
                info.reserved_smem_profile
                    .push((format!("{prefix}:{name}"), sym.value, sym.size));
                if name == ".nv.reservedSmem.cap" {
                    let cap = if mercury {
                        &mut merc_cap
                    } else {
                        &mut sass_cap
                    };
                    if cap.replace(sym.value).is_some_and(|prev| prev != sym.value) {
                        info.has_invalid_symbol_layout = true;
                    }
                }
            }
            if sym.shndx == 0 {
                info.has_undef_global_symbols |= !reserved;
                continue;
            }
            // Only weak non-function CUDA reserved-memory aliases may coalesce across cubins.
            if !(bind == STB_WEAK && kind != STT_FUNC && reserved) {
                info.defined_global_symbols.insert(name.to_owned());
            }
            if kind != STT_FUNC {
                continue;
            }
            let shndx = usize::from(sym.shndx);
            if sym.shndx >= SHN_LORESERVE {
                info.has_invalid_symbol_layout = true;
            } else if mercury {
                if is_entry(sym, true) {
                    merc_entries.insert(name);
                } else if bind != STB_WEAK || !merc_text_to_std_text.contains_key(&shndx) {
                    info.has_invalid_symbol_layout = true;
                }
            } else if is_entry(sym, false) {
                info.defined_global_functions.insert(name.to_owned());
            }
        }
    }
    if merc_symtab_idx.is_some()
        && (capsule_by_name.len() != text_by_name.len()
            || merc_entries
                .into_iter()
                .ne(info.defined_global_functions.iter().map(String::as_str)))
    {
        info.has_invalid_symbol_layout = true;
    }

    // A weak subroutine can share the caller's text without being its entry symbol.
    let references_callee = |sym: &Sym<'_>, owner: Option<usize>, mercury: bool| {
        (sym.info & 0xf == STT_FUNC && !is_entry(sym, mercury))
            || std_text_for_section(&sec_names, &merc_text_to_std_text, usize::from(sym.shndx))
                .is_some_and(|text| Some(text) != owner)
    };
    for (si, s) in elf.sections.iter().enumerate() {
        let name = sec_names[si];
        if is_debug_section(name) {
            continue;
        }
        if matches!(s.kind, SHT_CUDA_CALLGRAPH | SHT_CUDA_MERC_CALLGRAPH) {
            let expected = if s.kind == SHT_CUDA_MERC_CALLGRAPH {
                merc_symtab_idx
            } else {
                symtab_idx
            };
            if Some(s.link) != expected && !(s.kind == SHT_CUDA_CALLGRAPH && s.link == 0) {
                return Err(invalid("invalid cubin callgraph symbol table"));
            }
            // Empty direct, prototype and indirect call subsections still have headers.
            info.has_nonzero_stack_or_calls |= parse_callgraph(elf.contents(si)?)
                .is_none_or(|pairs| pairs.iter().any(|&(caller, _)| caller != 0));
            continue;
        }
        if let Some((stride, mercury)) = reloc_stride_and_mercury(s.kind) {
            let target = s.info as usize;
            if target >= sec_names.len() {
                return Err(invalid("invalid cubin relocation target"));
            }
            if is_debug_section(sec_names[target]) {
                continue;
            }
            let (table, expected) = if mercury {
                (&merc_syms, merc_symtab_idx)
            } else {
                (&syms, symtab_idx)
            };
            if Some(s.link) != expected {
                return Err(invalid("invalid cubin relocation symbol table"));
            }
            let owner = reloc_owner_text(&elf, &sec_names, &merc_text_to_std_text, target);
            let symbols = relocation_symbols(elf.contents(si)?, stride)
                .ok_or_else(|| invalid("misaligned cubin relocation table"))?;
            for index in symbols {
                let sym = table
                    .get(index)
                    .ok_or_else(|| invalid("cubin relocation references an invalid symbol"))?;
                info.has_nonzero_stack_or_calls |= references_callee(sym, owner, mercury);
            }
            continue;
        }
        let merc_name = name.strip_prefix(b".nv.merc");
        let base = merc_name.unwrap_or(name);
        let shared = base.strip_prefix(b".nv.shared.");
        if shared.is_none() && !matches!(s.kind, SHT_CUDA_INFO | SHT_CUDA_MERC_INFO) {
            continue;
        }
        let (metadata, table, expected, cap) = if merc_name.is_some() {
            let mercury = info
                .mercury
                .as_mut()
                .ok_or_else(|| invalid("missing Mercury symbol table"))?;
            (mercury, &merc_syms, merc_symtab_idx, merc_cap.or(sass_cap))
        } else {
            (&mut info.sass, &syms, symtab_idx, sass_cap)
        };
        if let Some(function) = shared {
            if function.starts_with(b"reserved.") {
                info.reserved_smem_profile.push((
                    format!("sec:{}", std::str::from_utf8(name)?),
                    s.flags,
                    s.size as u64,
                ));
                continue;
            }
            let owner = s.info as usize;
            if (owner != 0 || s.flags & SHF_INFO_LINK != 0)
                && text_by_name.get(function) != Some(&owner)
                && (merc_name.is_none() || capsule_by_name.get(function) != Some(&owner))
            {
                return Err(invalid("cubin shared memory has the wrong function owner"));
            }
            let entry = metadata
                .get_mut(std::str::from_utf8(function)?)
                .ok_or_else(|| invalid("cubin shared memory lacks a function"))?;
            if entry.shared_size.replace(s.size as u64).is_some() {
                return Err(invalid("duplicate cubin shared memory section"));
            }
            if let Some(cap) = cap.filter(|&cap| cap != 0) {
                if let Some(size) = (s.size as u64).checked_sub(cap) {
                    info.shared_section_headers
                        .push((elf.offset + si * 64 + 32, size));
                } else {
                    info.has_undersized_shared = true;
                }
            }
            continue;
        }
        if Some(s.link) != expected && !(s.kind == SHT_CUDA_INFO && s.link == 0) {
            return Err(invalid("invalid cubin .nv.info symbol table"));
        }
        let Some(records) = parse_eiattr_records(elf.contents(si)?) else {
            info.has_malformed_nv_info = true;
            continue;
        };
        let Some(layout) = kernel_parameter_layout(&records) else {
            info.has_malformed_nv_info = true;
            continue;
        };
        let function = base
            .strip_prefix(b".nv.info.")
            .map(std::str::from_utf8)
            .transpose()?;
        let owner = if let Some(function) = function {
            let Some(entry) = metadata.get_mut(function) else {
                info.has_malformed_nv_info = true;
                continue;
            };
            let text = text_by_name.get(function.as_bytes()).copied();
            if s.info != 0
                && (text.is_none()
                    || std_text_for_section(&sec_names, &merc_text_to_std_text, s.info as usize)
                        != text)
            {
                info.has_malformed_nv_info = true;
            }
            info.has_malformed_nv_info |= entry.parameter_layout.replace(layout).is_some();
            text
        } else if base == b".nv.info" && layout.is_empty() {
            None
        } else {
            info.has_malformed_nv_info = true;
            continue;
        };
        for rec in records {
            if rec.attr == EIATTR_EXTERNS {
                let (Some(function), Some(symbols)) = (function, rec.extern_symbols()) else {
                    info.has_malformed_nv_info = true;
                    continue;
                };
                for index in symbols {
                    let Some(sym) = table.get(index).filter(|sym| !sym.name.is_empty()) else {
                        info.has_malformed_nv_info = true;
                        continue;
                    };
                    info.has_nonzero_stack_or_calls |=
                        references_callee(sym, owner, merc_name.is_some());
                    metadata
                        .get_mut(function)
                        .unwrap()
                        .externs
                        .insert(std::str::from_utf8(sym.name)?.to_owned());
                }
                continue;
            }
            if !matches!(
                rec.attr,
                EIATTR_FRAME_SIZE
                    | EIATTR_MIN_STACK_SIZE
                    | EIATTR_MAX_STACK_SIZE
                    | EIATTR_CRS_STACK_SIZE
                    | EIATTR_REGCOUNT
            ) {
                continue;
            }
            let Some((function, value)) = rec.function_value(function, table) else {
                info.has_malformed_nv_info = true;
                continue;
            };
            if rec.attr != EIATTR_REGCOUNT {
                info.has_unbounded_stack |= value == UNBOUNDED_STACK_SENTINEL;
                info.has_nonzero_stack_or_calls |= value != 0;
            }
            let entry = metadata.get_mut(function).unwrap();
            info.has_conflicting_nv_info |= entry.record(rec.attr, value);
        }
    }
    info.reserved_smem_profile.sort();
    info.reserved_smem_profile.dedup();
    Ok(info)
}

/// Convert a standalone linked cubin (`ET_EXEC`) into a relocatable ELF object (`ET_REL`) so
/// `nvJitLink` retains and links its entry-point sections instead of skipping
/// executable images.
///
/// Subtract the reserved capacity from finalized per-function shared memory so that the
/// linker adds it exactly once. Reserved sections are not per-function storage.
fn prepare_relocatable_cubin(image: &[u8], info: &StatelessCubinInfo) -> ExportResult<Vec<u8>> {
    info.validate_relink_input().map_err(invalid)?;
    let mut rel = image.to_vec();
    put(&mut rel, 16, u64::from(ET_REL), 2);
    put(&mut rel, 32, 0, 8); // e_phoff
    put(&mut rel, 54, 0, 2); // e_phentsize
    put(&mut rel, 56, 0, 2); // e_phnum
    for &(size_offset, adjusted) in &info.shared_section_headers {
        put(&mut rel, size_offset, adjusted, 8);
    }
    Ok(rel)
}

/// Offline CUDA cubin linker interface (implemented by `NvJitLinkBackend`).
pub(crate) trait CubinLinker {
    fn link_cubins(&self, arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>>;
    /// Linker name for progress reporting, with its version when known (`libnvJitLink 13.5`).
    fn label(&self) -> String;
}

type NvJitLinkVersionFn = unsafe extern "C" fn(*mut c_uint, *mut c_uint) -> c_int;
type NvJitLinkCreateFn =
    unsafe extern "C" fn(*mut *mut c_void, u32, *const *const c_char) -> c_int;
type NvJitLinkDestroyFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type NvJitLinkAddDataFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize, *const c_char) -> c_int;
type NvJitLinkCompleteFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type NvJitLinkGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type NvJitLinkGetBufFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type NvJitLinkGetLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;

/// Host-side offline cubin linker backed by `libnvJitLink` (requires no GPU context).
pub(crate) struct NvJitLinkBackend {
    _library: Library,
    version: Option<(u32, u32)>,
    create: NvJitLinkCreateFn,
    destroy: NvJitLinkDestroyFn,
    add_data: NvJitLinkAddDataFn,
    complete: NvJitLinkCompleteFn,
    get_cubin_size: NvJitLinkGetSizeFn,
    get_cubin: NvJitLinkGetBufFn,
    get_error_log_size: Option<NvJitLinkGetSizeFn>,
    get_error_log: Option<NvJitLinkGetLogFn>,
}

struct NvJitLinkGuard {
    handle: *mut c_void,
    destroy: NvJitLinkDestroyFn,
}

impl Drop for NvJitLinkGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.destroy)(&mut self.handle);
            }
        }
    }
}

/// File names under which CUDA toolkits and the CUDA wheels ship `libnvJitLink`.
#[cfg(not(windows))]
const NVJITLINK_FILE_NAMES: [&str; 3] = ["libnvJitLink.so", "libnvJitLink.so.13", "libnvJitLink.so.12"];
#[cfg(windows)]
const NVJITLINK_FILE_NAMES: [&str; 2] = ["nvJitLink_130_0.dll", "nvJitLink_120_0.dll"];

/// Toolkit subdirectories holding `libnvJitLink` below `CUDA_HOME` or `CUDA_PATH`, besides the
/// per-platform `targets/<platform>/lib` directories.
#[cfg(not(windows))]
const NVJITLINK_TOOLKIT_DIRS: [&str; 2] = ["lib64", "lib"];
#[cfg(windows)]
const NVJITLINK_TOOLKIT_DIRS: [&str; 2] = ["bin/x64", "bin"];

fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}

#[cfg(unix)]
fn names_nvjitlink(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().contains("libnvJitLink"))
}

/// The loader visits preloads before libraries imported later, regardless of mapping addresses.
#[cfg(target_os = "linux")]
fn loaded_nvjitlink_files() -> Vec<PathBuf> {
    unsafe extern "C" fn collect(
        info: *mut libc::dl_phdr_info,
        _: usize,
        data: *mut c_void,
    ) -> c_int {
        use std::os::unix::ffi::OsStrExt;
        // The loader owns the NUL-terminated name only for the duration of this callback.
        let name = unsafe { (*info).dlpi_name };
        if !name.is_null() {
            let bytes = unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes();
            let path = Path::new(OsStr::from_bytes(bytes));
            if bytes.contains(&b'/') && names_nvjitlink(path) {
                unsafe { &mut *data.cast::<Vec<PathBuf>>() }.push(path.to_owned());
            }
        }
        0
    }

    let mut files: Vec<PathBuf> = Vec::new();
    // dl_iterate_phdr calls collect synchronously and does not retain the vector pointer.
    unsafe { libc::dl_iterate_phdr(Some(collect), (&raw mut files).cast()) };
    files.retain(|path| path.is_file());
    files
}

/// Existing `libnvJitLink` files that the Unix dynamic-loader overrides name explicitly, in
/// loader precedence order: `LD_PRELOAD` entries whose file name contains `libnvJitLink`, then
/// the `NVJITLINK_FILE_NAMES` present in each `LD_LIBRARY_PATH` directory.
///
/// Candidates are concrete file paths because the dynamic loader resolves a bare SONAME to any
/// already loaded library with that SONAME (for example a CUDA wheel's `libnvJitLink` loaded by
/// PyTorch or Triton) rather than to the file the override names.
#[cfg(unix)]
fn explicit_nvjitlink_candidates(
    preload: Option<&OsStr>,
    library_path: Option<&OsStr>,
    loaded: &[PathBuf],
) -> Vec<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut paths = Vec::new();
    if let Some(preload) = preload {
        for entry in preload
            .as_bytes()
            .split(|byte| *byte == b':' || byte.is_ascii_whitespace())
        {
            let path = Path::new(OsStr::from_bytes(entry));
            if !names_nvjitlink(path) {
                continue;
            }
            if cfg!(target_os = "linux") && !entry.contains(&b'/') {
                // A bare preload is a loader name, not a path relative to the working directory.
                // A loaded object can be the target of a versioned symlink.
                if let Some(file) = loaded.iter().find(|file| {
                    file.file_name() == Some(path.as_os_str())
                        || file.with_file_name(path).canonicalize().is_ok_and(|p| p == **file)
                }) {
                    push_unique(&mut paths, file.clone());
                } else if let Some(file) =
                    search_path_files(library_path, &[path]).find(|file| file.is_file())
                {
                    push_unique(&mut paths, file);
                }
            } else if path.is_file() {
                push_unique(&mut paths, path.to_path_buf());
            }
        }
    }
    push_search_path_candidates(&mut paths, library_path);
    paths
}

/// An empty Unix search component names the working directory. Keep the `./` so the loader
/// opens that file instead of resolving a bare SONAME against already loaded objects.
fn search_path_files<'a>(
    search_path: Option<&'a OsStr>,
    names: &'a [impl AsRef<Path>],
) -> impl Iterator<Item = PathBuf> + 'a {
    search_path
        .filter(|value| !value.is_empty())
        .into_iter()
        .flat_map(std::env::split_paths)
        .flat_map(move |mut dir| {
            if cfg!(unix) && dir.as_os_str().is_empty() {
                dir.push(".");
            }
            names.iter().map(move |name| dir.join(name))
        })
}

fn push_search_path_candidates(paths: &mut Vec<PathBuf>, search_path: Option<&OsStr>) {
    for path in search_path_files(search_path, &NVJITLINK_FILE_NAMES) {
        if path.is_file() {
            push_unique(paths, path);
        }
    }
}

/// `libnvJitLink` candidates for highest-version selection, in discovery order: existing files
/// in each toolkit root's `NVJITLINK_TOOLKIT_DIRS` and `targets/<platform>/lib`, existing files
/// in each `search_path` directory (`PATH` on Windows), loaded libraries in loader order on
/// Linux, the default Linux toolkit locations, and finally the bare
/// library names resolved by the dynamic loader. Discovery order breaks version ties.
fn ambient_nvjitlink_candidates(
    toolkit_roots: &[PathBuf],
    search_path: Option<&OsStr>,
    loaded: &[PathBuf],
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for root in toolkit_roots {
        let mut dirs: Vec<PathBuf> = NVJITLINK_TOOLKIT_DIRS.iter().map(|dir| root.join(dir)).collect();
        if let Ok(entries) = std::fs::read_dir(root.join("targets")) {
            let mut targets: Vec<PathBuf> = entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path().join("lib"))
                .collect();
            targets.sort();
            dirs.extend(targets);
        }
        for dir in dirs {
            for name in NVJITLINK_FILE_NAMES {
                let path = dir.join(name);
                if path.is_file() {
                    push_unique(&mut paths, path);
                }
            }
        }
    }
    push_search_path_candidates(&mut paths, search_path);
    for path in loaded {
        push_unique(&mut paths, path.clone());
    }
    #[cfg(not(windows))]
    for path in ["/usr/local/cuda/lib64/libnvJitLink.so", "/opt/cuda/lib64/libnvJitLink.so"] {
        let path = Path::new(path);
        if path.is_file() {
            push_unique(&mut paths, path.to_path_buf());
        }
    }
    for name in NVJITLINK_FILE_NAMES {
        push_unique(&mut paths, PathBuf::from(name));
    }
    paths
}

/// Keep the first library on ties. An unreported version ranks below any reported one.
fn highest_version<T>(
    candidates: impl Iterator<Item = T>,
    version: impl Fn(&T) -> Option<(u32, u32)>,
) -> Option<T> {
    let mut best: Option<T> = None;
    for candidate in candidates {
        if best
            .as_ref()
            .is_none_or(|current| version(&candidate) > version(current))
        {
            best = Some(candidate);
        }
    }
    best
}

impl NvJitLinkBackend {
    fn resolve_symbol<T: Copy>(
        library: &Library,
        base: &str,
        suffixes: &[String],
    ) -> Option<T> {
        for suffix in suffixes {
            let name = if suffix.is_empty() {
                format!("{base}\0")
            } else {
                format!("__{base}_{suffix}\0")
            };
            if let Ok(sym) = unsafe { library.get::<T>(name.as_bytes()) } {
                return Some(*sym);
            }
        }
        None
    }

    /// Load `libnvJitLink` for offline linking. On Unix, the first loadable file named by the
    /// dynamic loader overrides (`explicit_nvjitlink_candidates`) wins. Otherwise every loadable
    /// `ambient_nvjitlink_candidates` library is opened and the one reporting the highest
    /// version is kept, because which cubins link depends on the `libnvJitLink` version. Windows
    /// `PATH` is only an ambient location, so it never overrides the toolkit that `[paths] cuda`
    /// selects through `CUDA_HOME` and `CUDA_PATH`.
    pub(crate) fn load() -> Option<Self> {
        #[cfg(target_os = "linux")]
        let loaded = loaded_nvjitlink_files();
        #[cfg(not(target_os = "linux"))]
        let loaded = [];
        #[cfg(unix)]
        if let Some(backend) = explicit_nvjitlink_candidates(
            std::env::var_os("LD_PRELOAD").as_deref(),
            std::env::var_os("LD_LIBRARY_PATH").as_deref(),
            &loaded,
        )
        .iter()
        .find_map(|path| Self::open(path))
        {
            return Some(backend);
        }

        let mut toolkit_roots = Vec::new();
        for variable in ["CUDA_HOME", "CUDA_PATH"] {
            if let Some(root) = std::env::var_os(variable).filter(|root| !root.is_empty()) {
                push_unique(&mut toolkit_roots, PathBuf::from(root));
            }
        }
        #[cfg(windows)]
        let search_path = std::env::var_os("PATH");
        #[cfg(not(windows))]
        let search_path: Option<std::ffi::OsString> = None;
        let paths =
            ambient_nvjitlink_candidates(&toolkit_roots, search_path.as_deref(), &loaded);
        highest_version(paths.iter().filter_map(|path| Self::open(path)), Self::version)
    }

    /// Open `path` (a file path or a bare library name for the dynamic loader) and resolve the
    /// `nvJitLink` entry points; `None` when the library does not load or lacks one of them.
    fn open(path: &Path) -> Option<Self> {
        let library = unsafe { Library::new(path) }.ok()?;
        let mut suffixes = Vec::new();
        let mut version = None;
        if let Ok(ver_fn) = unsafe { library.get::<NvJitLinkVersionFn>(b"nvJitLinkVersion\0") } {
            let (mut major, mut minor) = (0u32, 0u32);
            if unsafe { ver_fn(&mut major, &mut minor) } == NVJITLINK_SUCCESS && major > 0 {
                version = Some((major, minor));
                suffixes.push(format!("{major}_{minor}"));
                for m in (0..minor).rev() {
                    suffixes.push(format!("{major}_{m}"));
                }
            }
        }
        for fallback in ["13_0", "12_9", "12_8", "12_6", "12_4", "12_3", "12_0", ""] {
            if !suffixes.iter().any(|s| s == fallback) {
                suffixes.push(fallback.to_owned());
            }
        }

        let create = Self::resolve_symbol(&library, "nvJitLinkCreate", &suffixes)?;
        let destroy = Self::resolve_symbol(&library, "nvJitLinkDestroy", &suffixes)?;
        let add_data = Self::resolve_symbol(&library, "nvJitLinkAddData", &suffixes)?;
        let complete = Self::resolve_symbol(&library, "nvJitLinkComplete", &suffixes)?;
        let get_cubin_size =
            Self::resolve_symbol(&library, "nvJitLinkGetLinkedCubinSize", &suffixes)?;
        let get_cubin = Self::resolve_symbol(&library, "nvJitLinkGetLinkedCubin", &suffixes)?;
        let get_error_log_size =
            Self::resolve_symbol(&library, "nvJitLinkGetErrorLogSize", &suffixes);
        let get_error_log = Self::resolve_symbol(&library, "nvJitLinkGetErrorLog", &suffixes);
        Some(Self {
            _library: library,
            version,
            create,
            destroy,
            add_data,
            complete,
            get_cubin_size,
            get_cubin,
            get_error_log_size,
            get_error_log,
        })
    }

    /// `(major, minor)` reported by `nvJitLinkVersion`, when the library exports it.
    pub(crate) fn version(&self) -> Option<(u32, u32)> {
        self.version
    }

    fn read_error_log(&self, handle: *mut c_void) -> String {
        let (Some(get_size), Some(get_log)) = (self.get_error_log_size, self.get_error_log) else {
            return String::new();
        };
        let mut size = 0usize;
        if unsafe { get_size(handle, &mut size) } != NVJITLINK_SUCCESS || size == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if unsafe { get_log(handle, buf.as_mut_ptr().cast()) } != NVJITLINK_SUCCESS {
            return String::new();
        }
        if let Some(nul) = buf.iter().position(|&b| b == 0) {
            buf.truncate(nul);
        }
        String::from_utf8_lossy(&buf).trim().to_owned()
    }
}

impl CubinLinker for NvJitLinkBackend {
    fn label(&self) -> String {
        match self.version {
            Some((major, minor)) => format!("libnvJitLink {major}.{minor}"),
            None => "libnvJitLink".to_owned(),
        }
    }

    fn link_cubins(&self, arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
        let arch_opt = CString::new(format!("-arch={arch}"))
            .map_err(|_| invalid("invalid arch option"))?;
        let opts = [arch_opt.as_ptr()];
        let mut handle = std::ptr::null_mut();
        let rc = unsafe { (self.create)(&mut handle, opts.len() as u32, opts.as_ptr()) };
        if rc != NVJITLINK_SUCCESS {
            return Err(invalid(format!("nvJitLinkCreate({arch}) failed with code {rc}")));
        }
        let guard = NvJitLinkGuard {
            handle,
            destroy: self.destroy,
        };
        for &(name, data) in inputs {
            let cname = CString::new(name).map_err(|_| invalid("invalid input name"))?;
            let rc = unsafe {
                (self.add_data)(
                    guard.handle,
                    NVJITLINK_INPUT_CUBIN,
                    data.as_ptr().cast(),
                    data.len(),
                    cname.as_ptr(),
                )
            };
            if rc != NVJITLINK_SUCCESS {
                let log = self.read_error_log(guard.handle);
                return Err(invalid(format!("nvJitLinkAddData({name}) failed ({rc}): {log}")));
            }
        }
        let rc = unsafe { (self.complete)(guard.handle) };
        if rc != NVJITLINK_SUCCESS {
            let log = self.read_error_log(guard.handle);
            return Err(invalid(format!("nvJitLinkComplete failed ({rc}): {log}")));
        }
        let mut out_size = 0usize;
        let rc = unsafe { (self.get_cubin_size)(guard.handle, &mut out_size) };
        if rc != NVJITLINK_SUCCESS || out_size == 0 {
            return Err(invalid(format!("nvJitLinkGetLinkedCubinSize failed ({rc})")));
        }
        let mut out = vec![0u8; out_size];
        let rc = unsafe { (self.get_cubin)(guard.handle, out.as_mut_ptr().cast()) };
        if rc != NVJITLINK_SUCCESS {
            return Err(invalid(format!("nvJitLinkGetLinkedCubin failed ({rc})")));
        }
        Ok(out)
    }
}

/// Summary statistics emitted after stateless fat-cubin consolidation. Every eligible module is
/// counted exactly once as consolidated, singleton, or fallback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConsolidationStats {
    /// Discovered stateless modules admitted to a linker bucket.
    pub eligible_modules: usize,
    /// Modules replaced by a fat cubin.
    pub consolidated_modules: usize,
    pub fat_cubins: usize,
    /// Modules alone in their bucket; they remain standalone without a link attempt.
    pub singleton_modules: usize,
    /// Modules in buckets of two or more whose link or post-link verification failed; they
    /// remain standalone.
    pub fallback_modules: usize,
    /// Buckets whose link or post-link verification failed.
    pub failed_buckets: usize,
    /// First graph lookup or bucket failure. Truncation appends an ellipsis
    /// after `MAX_FAILURE_CHARS` characters, for at most 241 characters in total.
    pub first_failure: Option<String>,
}

/// Maximum number of failure characters retained before the optional ellipsis.
const MAX_FAILURE_CHARS: usize = 240;

/// Collapse whitespace and mark truncated failure descriptions with an ellipsis.
fn concise_failure(reason: &str) -> String {
    let collapsed = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    match collapsed.char_indices().nth(MAX_FAILURE_CHARS) {
        Some((end, _)) => format!("{}…", &collapsed[..end]),
        None => collapsed,
    }
}

/// Candidate linker target strings for `sm_arch`: always try baseline `sm_{sm}` first so
/// baseline cubins are never promoted to arch-specific `sm_{sm}a`; only retry with `sm_{sm}a`
/// when linking `sm >= 90` inputs containing arch-specific instructions rejected under baseline.
fn target_arch_candidates_for_sm(sm: u32) -> Vec<String> {
    if sm >= 90 {
        vec![format!("sm_{sm}"), format!("sm_{sm}a")]
    } else {
        vec![format!("sm_{sm}")]
    }
}

/// Load-time `CUfunction` attributes that `helios::runtime_core` applies sequentially
/// without per-node recovery. Attribute `8` (`MAX_DYNAMIC_SHARED_SIZE_BYTES`) is raised
/// per graph node in `prepare_graphs`, while `[9, 14, 15]` (and any future attributes)
/// remain sticky on the shared `CUfunction` handle.
fn sticky_function_attributes(attributes: &[wire::FunctionAttribute]) -> Vec<(i32, i32)> {
    let mut sticky: Vec<(i32, i32)> = attributes
        .iter()
        .filter(|attr| attr.id != 8)
        .map(|attr| (attr.id, attr.value))
        .collect();
    sticky.sort_unstable();
    sticky
}

/// Parameter sizes and sticky load-time attributes of one exported function. Two modules can
/// serve the same symbol through one `CUfunction` only when these agree.
pub(crate) type FunctionSignature = (Vec<u64>, Vec<(i32, i32)>);

/// Function signatures of every symbol each module exports, and the modules that export one
/// symbol under two different signatures. Module deduplication and fat-cubin linking leave a
/// self-conflicting module standalone because one `CUfunction` cannot carry both signatures.
pub(crate) fn module_function_signatures(
    functions: &[wire::Function],
) -> (HashMap<&str, HashMap<String, FunctionSignature>>, HashSet<&str>) {
    let mut module_symbols: HashMap<&str, HashMap<String, FunctionSignature>> = HashMap::new();
    let mut self_conflicting: HashSet<&str> = HashSet::new();
    for function in functions {
        let sig = (
            function.parameter_sizes.clone(),
            sticky_function_attributes(&function.attributes),
        );
        let entry = module_symbols.entry(function.module.as_str()).or_default();
        if let Some(existing) = entry.get(&function.symbol) {
            if existing != &sig {
                self_conflicting.insert(function.module.as_str());
            }
        } else {
            entry.insert(function.symbol.clone(), sig);
        }
    }
    (module_symbols, self_conflicting)
}

/// Helios stack bounds for relinking. Unbounded kernels and callers of external `vprintf`
/// have no usable bound.
type HeliosStackNeeds = HashMap<String, Option<u64>>;

/// One discovered module admitted to fat-cubin linking.
struct ConsolidationCandidate {
    name: String,
    image: Arc<[u8]>,
    info: StatelessCubinInfo,
    required_symbols: BTreeSet<String>,
    stack_needs: HeliosStackNeeds,
}

/// Verify a debug-stripped linked cubin against the bucket it was linked from, returning the
/// first violated requirement.
///
/// A linked `ET_EXEC` image must match the inputs' architecture, ABI and target flags. Inspection
/// validates its CUDA note and each capsule's local indices. Required kernels must retain their
/// executable entry, captured parameter sizes, shared memory, standard and Mercury attributes,
/// and Helios stack bound.
fn verify_fat_cubin(
    linked: &[u8],
    sm_arch: u32,
    input_flags: (u8, u32),
    items: &[ConsolidationCandidate],
) -> Result<(), String> {
    let linked_info = inspect_for_consolidation(linked)
        .map_err(|error| format!("linked image is not a valid cubin: {error}"))?;
    let structural = [
        (linked_info.e_type != ET_EXEC, "linked image is not ET_EXEC"),
        (linked_info.is_pure_mercury(), "linked image contains pure Mercury code"),
        (
            linked_info.link_flags() != input_flags || linked_info.sm_arch != Some(sm_arch),
            "linked ELF ABI or target flags differ from the inputs",
        ),
        (linked_info.has_undef_global_symbols, "linked image has unresolved globals"),
        (linked_info.is_stateful, "linked image carries module state"),
        (linked_info.has_undersized_shared, "linked shared memory is smaller than its reservation"),
        (
            linked_info.has_invalid_symbol_layout,
            "linked image has an invalid symbol table",
        ),
        (linked_info.has_malformed_nv_info, "linked image has malformed .nv.info"),
        (linked_info.has_conflicting_nv_info, "linked image has conflicting .nv.info"),
        (linked_info.has_unbounded_stack, "linked image has an unbounded stack sentinel"),
        (linked_info.has_cuda_prototype, "linked image has .nv.prototype"),
        (
            linked_info.has_nonzero_stack_or_calls,
            "linked image has stack frames or call edges",
        ),
    ];
    if let Some(&(_, reason)) = structural.iter().find(|(failed, _)| *failed) {
        return Err(reason.to_owned());
    }
    let linked_stack = helios_core::runtime_core::cubin_kernel_stack_needs(linked)
        .map_err(|error| format!("Helios stack analysis rejects the linked image: {error}"))?;
    for item in items {
        for sym in &item.required_symbols {
            let failure = if !linked_info.defined_global_functions.contains(sym) {
                "is not defined".to_owned()
            } else if item.info.sass.get(sym) != linked_info.sass.get(sym) {
                "changed static shared memory or .nv.info attributes".to_owned()
            } else if item.info.mercury.as_ref().map(|m| m.get(sym))
                != linked_info.mercury.as_ref().map(|m| m.get(sym))
            {
                "changed its Mercury capsule, shared memory or .nv.merc.nv.info attributes".to_owned()
            } else if item.stack_needs.get(sym) != linked_stack.get(sym) {
                format!(
                    "changed its Helios stack bound from {:?} to {:?}",
                    item.stack_needs.get(sym),
                    linked_stack.get(sym)
                )
            } else {
                continue;
            };
            return Err(format!("kernel {sym} of {} {failure}", item.name));
        }
    }
    Ok(())
}

/// Link one bucket and return its verified, debug-stripped fat cubin, or the failure of every
/// candidate target architecture when conversion, linking, or verification fails for all of them.
///
/// Each target is verified inside the loop so a baseline link that succeeds with mismatched
/// e_flags (for example linking sm_120a inputs under sm_120) retries the accelerated target
/// before failing closed. Verification reads the debug-stripped bytes that export writes.
fn link_verified_fat_cubin<L: CubinLinker>(
    linker: &L,
    sm_arch: u32,
    input_flags: (u8, u32),
    items: &[ConsolidationCandidate],
) -> Result<Vec<u8>, String> {
    // Admission already rejected every input `prepare_relocatable_cubin` refuses; an error here
    // leaves the bucket standalone.
    let prepared = items
        .iter()
        .map(|item| {
            Ok((
                format!("{}.cubin", item.name),
                prepare_relocatable_cubin(&item.image, &item.info)?,
            ))
        })
        .collect::<ExportResult<Vec<_>>>()
        .map_err(|error| format!("input conversion failed: {error}"))?;
    let input_refs: Vec<(&str, &[u8])> = prepared
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let mut failures = Vec::new();
    for arch in target_arch_candidates_for_sm(sm_arch) {
        let attempt = linker
            .link_cubins(&arch, &input_refs)
            .and_then(|linked| strip_debug(&linked))
            .map_err(|error| error.to_string())
            .and_then(|cleaned| {
                verify_fat_cubin(&cleaned, sm_arch, input_flags, items).map(|()| cleaned)
            });
        match attempt {
            Ok(cleaned) => return Ok(cleaned),
            Err(reason) => failures.push(format!("{arch}: {reason}")),
        }
    }
    Err(failures.join("; "))
}

/// Consolidate auto-discovered stateless cubin modules into arch-matched, symbol-disjoint fat
/// cubins via `nvJitLink`.
///
/// Stateful modules, pure Mercury code and explicit non-discovered modules remain standalone.
/// Only finalized `ET_EXEC` modules with the same graph users, architecture, ELF ABI, capsule layout,
/// target flags and reserved shared-memory profile can link. A module Helios rejects stays
/// standalone, and every fat cubin passes `verify_fat_cubin`, so consolidation never
/// turns kernels Helios loads into kernels it rejects. If linking or post-link verification fails
/// for a bucket, those modules remain standalone without failing export.
pub(crate) fn consolidate_stateless_modules<L: CubinLinker>(
    discovered: &[String],
    modules: &mut BTreeMap<String, Arc<[u8]>>,
    kernels: &mut [Kernel],
    graphs: &[wire::GraphIndex],
    functions: &mut [wire::Function],
    linker: &L,
) -> ConsolidationStats {
    // Helios selects graphs and unloads completed tuning graphs by identity. Equal sets of
    // graph users preserve both decisions without reproducing the loader's selection policy.
    // Function IDs index the post-deduplication catalog, so count each module once per graph.
    let mut users: HashMap<&str, Vec<usize>> = HashMap::new();
    for (graph_id, graph) in graphs.iter().enumerate() {
        for &id in &graph.functions {
            let Some(function) = usize::try_from(id).ok().and_then(|index| functions.get(index)) else {
                return ConsolidationStats {
                    first_failure: Some(format!(
                        "graph {graph_id} references function ID {id} outside the catalog of {} functions",
                        functions.len()
                    )),
                    ..Default::default()
                };
            };
            let ids = users.entry(&function.module).or_default();
            if ids.last() != Some(&graph_id) {
                ids.push(graph_id);
            }
        }
    }
    let (mut module_symbols, self_conflicting) = module_function_signatures(functions);

    type BucketKey = (u32, (u8, u32), bool, Vec<(String, u64, u64)>, Vec<usize>);
    let mut by_arch: BTreeMap<BucketKey, Vec<ConsolidationCandidate>> = BTreeMap::new();
    for name in discovered {
        if self_conflicting.contains(name.as_str()) {
            continue;
        }
        let Some(graph_ids) = users.remove(name.as_str()) else {
            continue;
        };
        let Some(image) = modules.get(name) else {
            continue;
        };
        if !image.starts_with(b"\x7fELF") {
            continue;
        }
        let Ok(mut info) = inspect_for_consolidation(image) else {
            continue;
        };
        let Some(sm_arch) = info.sm_arch else {
            continue;
        };
        if info.is_stateful || info.has_undef_global_symbols || info.validate_relink_input().is_err() {
            continue;
        }
        let Some(signatures) = module_symbols.remove(name.as_str()) else {
            continue;
        };
        // The linked image must retain this metadata in each table independently.
        if !signatures
            .iter()
            .all(|(symbol, (sizes, _))| info.matches_kernel(symbol, sizes))
        {
            continue;
        }
        // A module the Helios stack analyzer rejects as a whole stays standalone so its
        // rejection cannot extend to the kernels of a shared fat cubin.
        let Ok(stack_needs) = helios_core::runtime_core::cubin_kernel_stack_needs(image) else {
            continue;
        };
        // Helios also counts `.nv.local.<fn>` bytes, even for a zero-byte frame.
        if !signatures.keys().all(|sym| {
            matches!(stack_needs.get(sym), Some(&Some(bytes)) if bytes <= helios_core::runtime_core::MAX_KERNEL_STACK_BYTES)
        }) {
            continue;
        }
        let profile = std::mem::take(&mut info.reserved_smem_profile);
        by_arch
            .entry((sm_arch, info.link_flags(), info.mercury.is_some(), profile, graph_ids))
            .or_default()
            .push(ConsolidationCandidate {
                name: name.clone(),
                image: Arc::clone(image),
                info,
                required_symbols: signatures.into_keys().collect(),
                stack_needs,
            });
    }

    let mut stats = ConsolidationStats::default();
    let mut remap: HashMap<String, String> = HashMap::new();
    let mut new_fat_modules: Vec<(String, Arc<[u8]>)> = Vec::new();
    let mut consumed_modules: Vec<String> = Vec::new();
    let mut fat_counter = 0usize;

    for ((sm_arch, input_flags, ..), mut candidates) in by_arch {
        candidates.sort_by(|a, b| a.name.cmp(&b.name));
        stats.eligible_modules += candidates.len();

        // Bin-pack into symbol-disjoint, size-bounded buckets.
        struct Bucket {
            items: Vec<ConsolidationCandidate>,
            symbols: HashSet<String>,
            input_bytes: usize,
        }
        let mut buckets: Vec<Bucket> = Vec::new();
        for candidate in candidates {
            let cand_bytes = candidate.image.len();
            let target = buckets.iter_mut().find(|bucket| {
                bucket.items.len() < MAX_MODULES_PER_FAT_CUBIN
                    && bucket.input_bytes.saturating_add(cand_bytes)
                        <= MAX_INPUT_BYTES_PER_FAT_CUBIN
                    && candidate
                        .info
                        .defined_global_symbols
                        .iter()
                        .all(|sym| !bucket.symbols.contains(sym))
            });
            if let Some(bucket) = target {
                bucket.input_bytes = bucket.input_bytes.saturating_add(cand_bytes);
                for sym in &candidate.info.defined_global_symbols {
                    bucket.symbols.insert(sym.clone());
                }
                bucket.items.push(candidate);
            } else {
                let symbols: HashSet<String> =
                    candidate.info.defined_global_symbols.iter().cloned().collect();
                buckets.push(Bucket {
                    input_bytes: cand_bytes,
                    symbols,
                    items: vec![candidate],
                });
            }
        }

        for bucket in buckets {
            if bucket.items.len() < MIN_MODULES_TO_LINK {
                stats.singleton_modules += bucket.items.len();
                continue;
            }
            let cleaned = match link_verified_fat_cubin(
                linker,
                sm_arch,
                input_flags,
                &bucket.items,
            ) {
                Ok(cleaned) => cleaned,
                Err(reason) => {
                    stats.fallback_modules += bucket.items.len();
                    stats.failed_buckets += 1;
                    stats
                        .first_failure
                        .get_or_insert_with(|| concise_failure(&reason));
                    continue;
                }
            };
            let mut fat_name = format!("fat-cubin-sm{sm_arch}-{fat_counter}");
            while modules.contains_key(&fat_name)
                || new_fat_modules.iter().any(|(n, _)| n == &fat_name)
            {
                fat_counter += 1;
                fat_name = format!("fat-cubin-sm{sm_arch}-{fat_counter}");
            }
            fat_counter += 1;
            stats.consolidated_modules += bucket.items.len();
            stats.fat_cubins += 1;
            for item in bucket.items {
                remap.insert(item.name.clone(), fat_name.clone());
                consumed_modules.push(item.name);
            }
            new_fat_modules.push((fat_name, Arc::from(cleaned)));
        }
    }

    if !remap.is_empty() {
        for name in consumed_modules {
            modules.remove(&name);
        }
        for (name, image) in new_fat_modules {
            modules.insert(name, image);
        }
        for kernel in kernels.iter_mut() {
            if let Some(target) = remap.get(&kernel.module) {
                kernel.module.clone_from(target);
            }
        }
        for function in functions.iter_mut() {
            if let Some(target) = remap.get(&function.module) {
                function.module.clone_from(target);
            }
        }
    }

    stats
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) fn executable(symbols: &[&str]) -> Vec<u8> {
        consolidation_fixture_cubin(ET_EXEC, 120, &[], symbols)
    }

    fn cubin() -> Vec<u8> {
        let names = b"\0.strtab\0.symtab\0.text.descriptive_kernel\0.shstrtab\0.nv.global\0.debug_info\0.nv.info.descriptive_kernel\0";
        let strings = b"\0/private/source/descriptive_kernel\0weight_layout\0__assertfail\0.nv.reservedSmem.offset0\0";
        let find =
            |data: &[u8], name: &[u8]| data.windows(name.len()).position(|w| w == name).unwrap();
        let mut symbols = vec![0; 24];
        for (name, kind, index, size) in [
            (b"/private/source".as_slice(), 4u8, 0xfff1u64, 0),
            (b"descriptive_kernel", 0x12, 3, 16),
            (b"weight_layout", 0x11, 5, 8),
            (b"__assertfail", 0x12, 0, 0),
            (b".nv.reservedSmem.offset0", 0x11, 5, 8),
        ] {
            let mut symbol = vec![0; 24];
            put(&mut symbol, 0, find(strings, name) as u64, 4);
            symbol[4] = kind;
            put(&mut symbol, 6, index, 2);
            put(&mut symbol, 16, size, 8);
            symbols.extend(symbol);
        }
        let entries = [
            (b"".as_slice(), 0, 0, vec![], 0, 0),
            (b".strtab", 3, 0, strings.to_vec(), 0, 0),
            (b".symtab", 2, 0, symbols, 1, 24),
            (b".text.descriptive_kernel", 1, 6, (0..16).collect(), 0, 0),
            (b".shstrtab", 3, 0, names.to_vec(), 0, 0),
            (b".nv.global", 1, 3, b"constant".to_vec(), 0, 0),
            (b".debug_info", 1, 0, b"/private/kernel.py\0".to_vec(), 0, 0),
            (
                b".nv.info.descriptive_kernel",
                0x70000000,
                0,
                b"cuda metadata".to_vec(),
                2,
                0,
            ),
        ];
        let mut image = vec![0; 64 + entries.len() * 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 40, 64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, entries.len() as u64, 2);
        put(&mut image, 62, 4, 2);
        for (i, (name, kind, flags, data, link, stride)) in entries.iter().enumerate() {
            let p = 64 + i * 64;
            put(
                &mut image,
                p,
                if name.is_empty() {
                    0
                } else {
                    find(names, name) as u64
                },
                4,
            );
            put(&mut image, p + 4, *kind, 4);
            put(&mut image, p + 8, *flags, 8);
            let offset = image.len();
            put(&mut image, p + 24, offset as u64, 8);
            put(&mut image, p + 32, data.len() as u64, 8);
            put(&mut image, p + 40, *link, 4);
            put(&mut image, p + 56, *stride, 8);
            image.extend(data);
        }
        image
    }
    #[test]
    fn debug_stripping_preserves_executable_layout_and_symbol_names() {
        let original = cubin();
        let clean = strip_debug(&original).unwrap();
        for name in [b"descriptive_kernel".as_slice(), b"weight_layout"] {
            assert!(clean.windows(name.len()).any(|bytes| bytes == name));
        }
        assert_eq!(global_symbols(&clean).unwrap(), vec![".nv.reservedSmem.offset0", "weight_layout"]);
        let before = Elf::parse(&original).unwrap();
        let after = Elf::parse(&clean).unwrap();
        for i in [1, 2, 3, 4, 5, 7] {
            assert_eq!(before.contents(i).unwrap(), after.contents(i).unwrap());
            assert_eq!(before.sections[i].offset, after.sections[i].offset);
        }
        assert_eq!(after.sections[6].size, 0);
        assert!(clean[before.sections[6].offset..before.sections[6].offset + before.sections[6].size]
            .iter().all(|byte| *byte == 0));
    }
    #[test]
    fn debug_stripping_redacts_embedded_assertion_filenames() {
        let mut image = cubin();
        let symbol = image
            .windows(13)
            .position(|w| w == b"weight_layout")
            .unwrap();
        image[symbol..symbol + 13].copy_from_slice(b"assertFile_1\0");
        assert!(
            strip_debug(&image)
                .unwrap_err()
                .to_string()
                .contains("terminated string")
        );
        let start = Elf::parse(&image).unwrap().sections[5].offset;
        image[start..start + 8].copy_from_slice(b"/tmp/a\0\0");
        let clean = strip_debug(&image).unwrap();
        assert_eq!(&clean[start..start + 8], b"kernel\0\0");
    }

    #[test]
    fn assertion_source_redaction_preserves_size_and_termination() {
        for size in 1..20 {
            let mut source = vec![b'x'; size];
            source[size - 1] = 0;
            let clean = strip_global_source("assertFile_1", &source).unwrap();
            assert_eq!(clean.len(), size);
            assert_eq!(*clean.last().unwrap(), 0);
            assert!(clean.starts_with(&b"kernel"[..6.min(size - 1)]));
        }
        assert!(strip_global_source("assertFile_1", b"unterminated").is_err());
        assert_eq!(
            strip_global_source("other", b"/private/file").unwrap(),
            b"/private/file"
        );
    }

    #[derive(Default)]
    struct FixtureOptions {
        use_externs_attr: bool,
        extra_section: Option<(Vec<u8>, u32, u64, u32, u32, u64, u64, Vec<u8>)>,
        extra_callgraph_pairs: Vec<(u32, u32)>,
        direct_sentinel_first: bool,
        corrupt_live_info: bool,
        rw_nobits_align: Option<u64>,
    }

    fn multi_kernel_cubin_with(opts: FixtureOptions) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab
        // 4: .nv.info (global)
        // 5: .nv.callgraph
        // 6: .nv.info.live_kernel (info=10)
        // 7: .nv.info.helper_fn (info=11)
        // 8: .nv.info.dead_kernel (info=12)
        // 9: .nv.constant0.live_kernel (info=10)
        // 10: .text.live_kernel
        // 11: .text.helper_fn
        // 12: .text.dead_kernel
        // 13: .nv.constant0.dead_kernel (info=12)
        // 14: .nv.global (RW)
        // 15: .debug_info
        // 16: optional extra section
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");

        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        for (name_off, info, shndx, sz) in [
            (sym_live, 0x12u8, 10u16, 64u64),   // sym 1
            (sym_helper, 0x12u8, 11u16, 32u64), // sym 2
            (sym_dead, 0x12u8, 12u16, 4096u64), // sym 3
            (sym_glob, 0x11u8, 14u16, 16u64),   // sym 4
        ] {
            let mut e = [0u8; 24];
            put(&mut e, 0, name_off as u64, 4);
            e[4] = info;
            put(&mut e, 6, shndx as u64, 2);
            put(&mut e, 16, sz, 8);
            symtab.extend_from_slice(&e);
        }

        // Global .nv.info with EIATTR_REGCOUNT (0x2f) for sym 1 (live) and sym 3 (dead).
        let mut global_info = Vec::new();
        for (sym_i, regs) in [(1u32, 32u32), (3u32, 64u32)] {
            global_info.extend_from_slice(&[4, 0x2f, 8, 0]);
            global_info.extend_from_slice(&sym_i.to_le_bytes());
            global_info.extend_from_slice(&regs.to_le_bytes());
        }

        // Either wire live_kernel -> helper_fn through .nv.callgraph OR through EIATTR_EXTERNS (0x0f).
        let mut callgraph = Vec::new();
        let push_pair = |buf: &mut Vec<u8>, a: u32, b: u32| {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        };
        if opts.direct_sentinel_first {
            push_pair(&mut callgraph, 0, 0xffff_ffff);
        }
        if !opts.use_externs_attr {
            push_pair(&mut callgraph, 1, 2);
        }
        // Dead edge: dead_kernel -> dead_kernel
        push_pair(&mut callgraph, 3, 3);
        if !opts.direct_sentinel_first {
            push_pair(&mut callgraph, 0, 0xffff_ffff);
        }
        for (a, b) in opts.extra_callgraph_pairs {
            push_pair(&mut callgraph, a, b);
        }

        let mut live_info = Vec::new();
        if opts.corrupt_live_info {
            // Unrecognized EIFMT byte placed before EIATTR_EXTERNS.
            live_info.extend_from_slice(&[0x99, 0x01, 0x00, 0x00]);
        }
        if opts.use_externs_attr {
            live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            live_info.extend_from_slice(&2u32.to_le_bytes());
        } else {
            live_info.extend_from_slice(&[3, 0x19, 0x10, 0]);
        }

        let mut name_offs = vec![
            0,
            add_sh(b".shstrtab"),
            add_sh(b".strtab"),
            add_sh(b".symtab"),
            add_sh(b".nv.info"),
            add_sh(b".nv.callgraph"),
            add_sh(b".nv.info.live_kernel"),
            add_sh(b".nv.info.helper_fn"),
            add_sh(b".nv.info.dead_kernel"),
            add_sh(b".nv.constant0.live_kernel"),
            add_sh(b".text.live_kernel"),
            add_sh(b".text.helper_fn"),
            add_sh(b".text.dead_kernel"),
            add_sh(b".nv.constant0.dead_kernel"),
            add_sh(b".nv.global"),
            add_sh(b".debug_info"),
        ];

        let (rw_kind, rw_align, rw_payload) = match opts.rw_nobits_align {
            Some(align) => (SHT_NOBITS, align, vec![]),
            None => (1u32, 8u64, vec![0x55; 16]),
        };

        let mut payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            global_info,
            callgraph,
            live_info,
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            vec![0xaa; 64],
            vec![0x11; 64],
            vec![0x22; 32],
            vec![0xdd; 4096],
            vec![0xcc; 256],
            rw_payload,
            b"/tmp/private.cu\0".to_vec(),
        ];

        // (kind, flags, link, info, align, stride, explicit_size)
        let mut meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>)> = vec![
            (0, 0, 0, 0, 0, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 10, 4, 0, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 11, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 12, 4, 0, None),
            (1, SHF_ALLOC, 0, 10, 4, 0, None),
            (1, SHF_ALLOC | 4, 3, (32 << 24) | 1, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (16 << 24) | 2, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (64 << 24) | 3, 128, 0, None),
            (1, SHF_ALLOC, 0, 12, 4, 0, None),
            (
                rw_kind,
                SHF_ALLOC | SHF_WRITE,
                0,
                0,
                rw_align,
                0,
                opts.rw_nobits_align.map(|_| 16),
            ),
            (1, 0, 0, 0, 1, 0, None),
        ];

        if let Some((ename, kind, flags, link, info, align, stride, data)) = opts.extra_section {
            let off = payloads[1].len() as u32;
            payloads[1].extend_from_slice(&ename);
            payloads[1].push(0);
            name_offs.push(off);
            let explicit_size = (kind == SHT_NOBITS).then_some(32);
            payloads.push(if kind == SHT_NOBITS { vec![] } else { data });
            meta.push((kind, flags, link, info, align, stride, explicit_size));
        }

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            let align = meta[i].4.max(1) as usize;
            if meta[i].0 == SHT_NOBITS {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        let rw_filesz = if opts.rw_nobits_align.is_some() { 0 } else { 16 };
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, 5u32, phoff, 4 * 56, 4 * 56),
            (PT_LOAD, 5, offsets[9], offsets[14] - offsets[9], offsets[14] - offsets[9]),
            (PT_LOAD, 6, offsets[14], rw_filesz, 16),
            (PT_LOAD, 5, phoff, 4 * 56, 4 * 56),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 4, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn multi_kernel_cubin(use_externs_attr: bool) -> Vec<u8> {
        multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr,
            ..Default::default()
        })
    }

    #[test]
    fn pruning_removes_dead_kernels_and_keeps_callees_and_globals() {
        for use_externs in [false, true] {
            let original = multi_kernel_cubin(use_externs);
            let keep = BTreeSet::from(["live_kernel"]);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 4000);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(11).any(|w| w == b".debug_info"));

            let elf = Elf::parse(&pruned).unwrap();
            let names: BTreeSet<String> = elf
                .sections
                .iter()
                .map(|s| {
                    std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert!(names.contains(".text.live_kernel"));
            assert!(names.contains(".text.helper_fn"));
            assert!(names.contains(".nv.info.live_kernel"));
            assert!(names.contains(".nv.constant0.live_kernel"));
            assert!(names.contains(".nv.global"));
            assert!(!names.contains(".text.dead_kernel"));
            assert!(!names.contains(".nv.info.dead_kernel"));
            assert!(!names.contains(".nv.constant0.dead_kernel"));

            // Verify live companion sh_info remapped to the new .text.live_kernel section index.
            let live_text_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".text.live_kernel")
                .unwrap();
            let live_c0_si = elf
                .sections
                .iter()
                .position(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.constant0.live_kernel"
                })
                .unwrap();
            assert_eq!(elf.sections[live_c0_si].info as usize, live_text_si);

            // Verify RX PT_LOAD aligns to .text.* alignment so (sh_offset - p_offset) % sh_align == 0.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let rx_off = number(&pruned, phoff + 56 + 8, 8).unwrap() as usize;
            let rx_align = number(&pruned, phoff + 56 + 48, 8).unwrap() as usize;
            assert_eq!(rx_align, 128);
            assert_eq!(rx_off % 128, 0);
            assert_eq!((elf.sections[live_text_si].offset - rx_off) % 128, 0);

            // Global .nv.info keeps sym 1 (live) and drops sym 3 (dead).
            let ginfo_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.info")
                .unwrap();
            assert_eq!(elf.contents(ginfo_si).unwrap().len(), 12);
            // Global symbol remains intact and discoverable.
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
        }
    }

    #[test]
    fn pruning_preserves_debug_prefixed_kernel_sections() {
        let mut image = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            extra_section: Some((
                b".rela.debug_info".to_vec(),
                SHT_RELA,
                0,
                3,
                15,
                8,
                24,
                vec![0; 24],
            )),
            ..Default::default()
        });
        // Rename the live symbol and its sections without shifting string table offsets.
        for entry in image.split_mut(|&byte| byte == 0) {
            if entry.ends_with(b"live_kernel") {
                let start = entry.len() - b"live_kernel".len();
                entry[start..].copy_from_slice(b"debug_tiles");
            }
        }

        let clean = strip_debug(&image).unwrap();
        let stripped = Elf::parse(&clean).unwrap();
        assert_eq!(stripped.sections[15].size, 0);
        assert_eq!(stripped.sections[16].size, 0);

        let pruned = strip_and_prune(&image, &BTreeSet::from(["debug_tiles"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let contents = |name: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == name)
                .map(|i| elf.contents(i).unwrap())
        };
        assert_eq!(contents(b".text.debug_tiles").unwrap(), &[0x11; 64]);
        assert_eq!(contents(b".nv.constant0.debug_tiles").unwrap(), &[0xaa; 64]);
        // Only the kernel's .nv.info entry references this helper.
        assert_eq!(contents(b".text.helper_fn").unwrap(), &[0x22; 32]);
        assert!(contents(b".text.dead_kernel").is_none());
        assert!(contents(b".debug_info").is_none());
    }

    #[test]
    fn pruning_preserves_standalone_and_no_phdr_modules() {
        let original = multi_kernel_cubin(false);
        let standalone = strip_and_prune(&original, &BTreeSet::new()).unwrap();
        assert_eq!(standalone, strip_debug(&original).unwrap());

        let no_phdr = cubin();
        let kept = strip_and_prune(&no_phdr, &BTreeSet::from(["descriptive_kernel"])).unwrap();
        assert_eq!(kept, strip_debug(&no_phdr).unwrap());
    }

    #[derive(Clone, Copy)]
    enum MercuryReachabilityMode {
        MercCallgraph,
        MercExterns,
        MercRela,
    }

    fn mercury_multi_kernel_cubin(mode: MercuryReachabilityMode) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section layout mirroring CUDA 13.x SM120/SM121/SM110 Blackwell ABI-8 cubins:
        //  0: NULL
        //  1: .shstrtab
        //  2: .strtab
        //  3: .symtab (link=2)
        //  4: .debug_frame
        //  5: .note.nv.tkinfo
        //  6: .note.nv.cuinfo (SHF_INFO_LINK, link=5, info=8=.nv.compat)
        //  7: .nv.info (link=3)
        //  8: .nv.compat (SHT_CUDA_COMPAT)
        //  9: .nv.info.live_kernel (info=16)
        // 10: .nv.info.helper_fn (info=17)
        // 11: .nv.info.dead_kernel (info=18)
        // 12: .nv.callgraph (link=3)
        // 13: .rela.nv.constant4 (link=3, info=15)
        // 14: .rela.debug_frame (link=3, info=4)
        // 15: .nv.constant4 (RO, aliased by 33)
        // 16: .text.live_kernel (RX, link=3, info=1)
        // 17: .text.helper_fn (RX, link=3, info=2)
        // 18: .text.dead_kernel (RX, link=3, info=3)
        // 19: .nv.global.init (RW, aliased by 37)
        // 20: .nv.shared.live_kernel (RW NOBITS, info=16)
        // 21: .nv.shared.dead_kernel (RW NOBITS, info=18)
        // 22: .nv.constant0.live_kernel (RO, info=16)
        // 23: .nv.constant0.dead_kernel (RO, info=18)
        // 24: .nv.merc.symtab (SHT_CUDA_MERC_SYMTAB, link=2)
        // 25: .nv.merc.debug_frame
        // 26: .nv.merc.nv.info (link=24)
        // 27: .nv.merc.nv.info.live_kernel (link=24, info=34)
        // 28: .nv.merc.nv.info.helper_fn (link=24, info=35)
        // 29: .nv.merc.nv.info.dead_kernel (link=24, info=36)
        // 30: .nv.merc.nv.callgraph (link=24)
        // 31: .nv.merc.rela.text.live_kernel (link=24, info=34)
        // 32: .nv.merc.rela.text.dead_kernel (link=24, info=36)
        // 33: .nv.merc.nv.constant.pic (RO, aliases 15)
        // 34: .nv.capmerc.text.live_kernel (link=24, info=1)
        // 35: .nv.capmerc.text.helper_fn (link=24, info=2)
        // 36: .nv.capmerc.text.dead_kernel (link=24, info=3)
        // 37: .nv.merc.nv.global.init (RW, aliases 19)
        // 38: .nv.merc.nv.shared.reserved.0 (SHT_CUDA_RESERVED_SHARED, NOBITS size=128)
        // 39: .nv.merc.rela.nv.constant.pic (link=24, info=33)
        // 40: .nv.merc.rela.debug_frame (link=24, info=25)
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");
        let sym_dbg = add_st(b".debug_frame");

        let make_symtab = |entries: &[(u32, u8, u16, u64)]| -> Vec<u8> {
            let mut buf = vec![0u8; 24];
            for &(name_off, info, shndx, sz) in entries {
                let mut e = [0u8; 24];
                put(&mut e, 0, name_off as u64, 4);
                e[4] = info;
                put(&mut e, 6, shndx as u64, 2);
                put(&mut e, 16, sz, 8);
                buf.extend_from_slice(&e);
            }
            buf
        };
        let symtab = make_symtab(&[
            (sym_live, 0x12, 16, 64),   // sym 1
            (sym_helper, 0x12, 17, 32), // sym 2
            (sym_dead, 0x12, 18, 2048), // sym 3
            (sym_glob, 0x11, 19, 16),   // sym 4
            (sym_dbg, 0x03, 4, 0),      // sym 5 (local section sym for debug)
        ]);
        let merc_symtab = make_symtab(&[
            (sym_live, 0x12, 34, 48),   // sym 1 -> .nv.capmerc.text.live_kernel
            (sym_helper, 0x12, 35, 24), // sym 2 -> .nv.capmerc.text.helper_fn
            (sym_dead, 0x12, 36, 1536), // sym 3 -> .nv.capmerc.text.dead_kernel
            (sym_glob, 0x1d, 37, 16),   // sym 4 -> .nv.merc.nv.global.init
            (sym_dbg, 0x03, 25, 0),     // sym 5 -> .nv.merc.debug_frame
        ]);

        let make_global_info = || -> Vec<u8> {
            let mut buf = Vec::new();
            for (sym_i, regs) in [(1u32, 32u32), (2u32, 16u32), (3u32, 64u32)] {
                buf.extend_from_slice(&[4, 0x2f, 8, 0]);
                buf.extend_from_slice(&sym_i.to_le_bytes());
                buf.extend_from_slice(&regs.to_le_bytes());
            }
            buf
        };

        let push_pair = |buf: &mut Vec<u8>, a: u32, b: u32| {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        };
        let mut std_callgraph = Vec::new();
        push_pair(&mut std_callgraph, 0, 0xffff_ffff);
        push_pair(&mut std_callgraph, 3, 3);
        push_pair(&mut std_callgraph, 0, 0xffff_fffe);
        push_pair(&mut std_callgraph, 0, 0xffff_fffd);
        push_pair(&mut std_callgraph, 0, 0xffff_fffc);

        let mut merc_callgraph = Vec::new();
        push_pair(&mut merc_callgraph, 0, 0xffff_ffff);
        if matches!(mode, MercuryReachabilityMode::MercCallgraph) {
            push_pair(&mut merc_callgraph, 1, 2);
        }
        push_pair(&mut merc_callgraph, 3, 3);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffe);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffd);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffc);

        let mut merc_live_info = vec![3, 0x19, 0x10, 0];
        if matches!(mode, MercuryReachabilityMode::MercExterns) {
            merc_live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            merc_live_info.extend_from_slice(&2u32.to_le_bytes());
        }

        let make_rela = |entries: &[(u64, u32, u32, i64)]| -> Vec<u8> {
            let mut buf = Vec::new();
            for &(off, sym, rtype, addend) in entries {
                let mut e = [0u8; 24];
                put(&mut e, 0, off, 8);
                put(&mut e, 8, ((sym as u64) << 32) | (rtype as u64), 8);
                put(&mut e, 16, addend as u64, 8);
                buf.extend_from_slice(&e);
            }
            buf
        };
        let rela_const4 = make_rela(&[(0, 4, 2, 0)]);
        let rela_dbg = make_rela(&[(0, 1, 2, 0), (8, 3, 2, 0)]);
        let merc_rela_live = if matches!(mode, MercuryReachabilityMode::MercRela) {
            make_rela(&[(0, 1, 0x10008, 0), (16, 2, 0x10002, 0)])
        } else {
            make_rela(&[(0, 1, 0x10008, 0)])
        };
        // Self-relocation inside dead kernel must NOT keep dead_kernel alive.
        let merc_rela_dead = make_rela(&[(0, 3, 0x10008, 128)]);
        let merc_rela_pic = make_rela(&[(0, 4, 0x10002, 0)]);
        let merc_rela_dbg = make_rela(&[(0, 1, 0x1003d, 0), (8, 3, 0x1003d, 0)]);

        let names: [&[u8]; 41] = [
            b"",
            b".shstrtab",
            b".strtab",
            b".symtab",
            b".debug_frame",
            b".note.nv.tkinfo",
            b".note.nv.cuinfo",
            b".nv.info",
            b".nv.compat",
            b".nv.info.live_kernel",
            b".nv.info.helper_fn",
            b".nv.info.dead_kernel",
            b".nv.callgraph",
            b".rela.nv.constant4",
            b".rela.debug_frame",
            b".nv.constant4",
            b".text.live_kernel",
            b".text.helper_fn",
            b".text.dead_kernel",
            b".nv.global.init",
            b".nv.shared.live_kernel",
            b".nv.shared.dead_kernel",
            b".nv.constant0.live_kernel",
            b".nv.constant0.dead_kernel",
            b".nv.merc.symtab",
            b".nv.merc.debug_frame",
            b".nv.merc.nv.info",
            b".nv.merc.nv.info.live_kernel",
            b".nv.merc.nv.info.helper_fn",
            b".nv.merc.nv.info.dead_kernel",
            b".nv.merc.nv.callgraph",
            b".nv.merc.rela.text.live_kernel",
            b".nv.merc.rela.text.dead_kernel",
            b".nv.merc.nv.constant.pic",
            b".nv.capmerc.text.live_kernel",
            b".nv.capmerc.text.helper_fn",
            b".nv.capmerc.text.dead_kernel",
            b".nv.merc.nv.global.init",
            b".nv.merc.nv.shared.reserved.0",
            b".nv.merc.rela.nv.constant.pic",
            b".nv.merc.rela.debug_frame",
        ];
        let name_offs: Vec<u32> = names
            .iter()
            .map(|n| if n.is_empty() { 0 } else { add_sh(n) })
            .collect();

        let make_capmerc = |text_si: u32, fill: u8, len: usize| {
            let mut buf = vec![fill; len];
            buf[..4].copy_from_slice(&text_si.to_le_bytes());
            buf
        };
        let payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            vec![0xde; 32],
            vec![0x77; 16],
            vec![0x88; 16],
            make_global_info(),
            vec![0x02, 0x09, 0x00, 0x00],
            vec![3, 0x19, 0x10, 0],
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            std_callgraph,
            rela_const4,
            rela_dbg,
            vec![0x44; 16],               // 15: .nv.constant4
            vec![0x11; 64],               // 16: .text.live_kernel
            vec![0x22; 32],               // 17: .text.helper_fn
            vec![0xdd; 2048],             // 18: .text.dead_kernel
            vec![0x55; 16],               // 19: .nv.global.init
            vec![],                       // 20: .nv.shared.live_kernel (NOBITS)
            vec![],                       // 21: .nv.shared.dead_kernel (NOBITS)
            vec![0xaa; 64],               // 22: .nv.constant0.live_kernel
            vec![0xcc; 256],              // 23: .nv.constant0.dead_kernel
            merc_symtab,                  // 24: .nv.merc.symtab
            vec![0xdf; 32],               // 25: .nv.merc.debug_frame
            make_global_info(),           // 26: .nv.merc.nv.info
            merc_live_info,               // 27: .nv.merc.nv.info.live_kernel
            vec![3, 0x19, 0x08, 0],       // 28: .nv.merc.nv.info.helper_fn
            vec![3, 0x19, 0x20, 0],       // 29: .nv.merc.nv.info.dead_kernel
            merc_callgraph,               // 30: .nv.merc.nv.callgraph
            merc_rela_live,               // 31: .nv.merc.rela.text.live_kernel
            merc_rela_dead,               // 32: .nv.merc.rela.text.dead_kernel
            vec![],                       // 33: .nv.merc.nv.constant.pic (aliases 15)
            make_capmerc(16, 0xa1, 48),   // 34: .nv.capmerc.text.live_kernel
            make_capmerc(17, 0xa2, 24),   // 35: .nv.capmerc.text.helper_fn
            make_capmerc(18, 0xee, 1536), // 36: .nv.capmerc.text.dead_kernel
            vec![],                       // 37: .nv.merc.nv.global.init (aliases 19)
            vec![],                       // 38: .nv.merc.nv.shared.reserved.0 (NOBITS 128)
            merc_rela_pic,                // 39: .nv.merc.rela.nv.constant.pic
            merc_rela_dbg,                // 40: .nv.merc.rela.debug_frame
        ];

        // (kind, flags, link, info, align, stride, explicit_size, alias_of)
        let meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>, Option<usize>)> = vec![
            (0, 0, 0, 0, 0, 0, None, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None, None),
            (SHT_PROGBITS, 0, 0, 0, 1, 0, None, None),
            (7, 0x0200_0000, 0, 0, 4, 0, None, None),
            (7, 0x0100_0000 | SHF_INFO_LINK, 5, 8, 4, 0, None, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None, None),
            (SHT_CUDA_COMPAT, 0, 0, 0, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 16, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 17, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 18, 4, 0, None, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 8, None, None),
            (SHT_RELA, SHF_INFO_LINK, 3, 15, 8, 24, None, None),
            (SHT_RELA, SHF_INFO_LINK, 3, 4, 8, 24, None, None),
            (SHT_PROGBITS, SHF_ALLOC, 0, 0, 8, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 1, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 2, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 3, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0, 0, 4, 0, None, None),
            (SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_INFO_LINK, 0, 16, 4, 0, Some(256), None),
            (SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_INFO_LINK, 0, 18, 4, 0, Some(512), None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_INFO_LINK, 0, 16, 4, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_INFO_LINK, 0, 18, 4, 0, None, None),
            (SHT_CUDA_MERC_SYMTAB, SHF_CUDA_MERCURY, 2, 1, 8, 24, None, None),
            (SHT_PROGBITS, SHF_CUDA_MERCURY, 0, 0, 1, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY, 24, 0, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 34, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 35, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 36, 4, 0, None, None),
            (SHT_CUDA_MERC_CALLGRAPH, SHF_CUDA_MERCURY, 24, 0, 4, 8, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 34, 8, 24, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 36, 8, 24, None, None),
            (SHT_CUDA_MERC_CONSTANT_PIC, SHF_CUDA_MERCURY | SHF_ALLOC, 0, 0, 8, 0, Some(16), Some(15)),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 1, 16, 0, None, None),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 2, 16, 0, None, None),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 3, 16, 0, None, None),
            (SHT_CUDA_GLOBAL_INIT, SHF_CUDA_MERCURY | SHF_ALLOC | SHF_WRITE, 0, 0, 4, 0, Some(16), Some(19)),
            (SHT_CUDA_RESERVED_SHARED, SHF_CUDA_MERCURY | SHF_ALLOC | SHF_WRITE, 0, 0, 16, 0, Some(128), None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 33, 8, 24, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 25, 8, 24, None, None),
        ];

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            if let Some(primary) = meta[i].7 {
                offsets[i] = offsets[primary];
                continue;
            }
            let align = meta[i].4.max(1) as usize;
            if is_nobits_kind(meta[i].0) {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, PF_R, phoff, 6 * 56, 6 * 56),
            (PT_LOAD, PF_R, phoff, 6 * 56, 6 * 56),
            (PT_LOAD, PF_R, offsets[15], 16, 16),
            (PT_LOAD, PF_RX, offsets[16], offsets[19] - offsets[16], offsets[19] - offsets[16]),
            (PT_LOAD, PF_RW, offsets[19], 16, 16 + 256 + 512),
            (PT_LOAD, PF_R, offsets[22], 64 + 256, 64 + 256),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x41\x08");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        // ABI-8 e_flags[31:24] encodes the .note.nv.cuinfo section index (6 before pruning).
        put(&mut image, 48, (6u64 << 24) | 0x0000_7802, 4);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 6, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn pruning_rewrites_blackwell_mercury_sections_symtab_aliases_and_ro_segments() {
        let keep = BTreeSet::from(["live_kernel"]);
        for mode in [
            MercuryReachabilityMode::MercCallgraph,
            MercuryReachabilityMode::MercExterns,
            MercuryReachabilityMode::MercRela,
        ] {
            let original = mercury_multi_kernel_cubin(mode);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 3500);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(12).any(|w| w == b".debug_frame"));

            let elf = Elf::parse(&pruned).unwrap();
            let find_sec = |target: &[u8]| {
                elf.sections
                    .iter()
                    .position(|s| elf.string(elf.names, s.name).unwrap() == target)
            };

            // Live SASS + Mercury sections survive; dead + debug sections are removed.
            let live_text = find_sec(b".text.live_kernel").unwrap();
            let helper_text = find_sec(b".text.helper_fn").unwrap();
            let live_cap = find_sec(b".nv.capmerc.text.live_kernel").unwrap();
            let helper_cap = find_sec(b".nv.capmerc.text.helper_fn").unwrap();
            let merc_symtab = find_sec(b".nv.merc.symtab").unwrap();
            let strtab = find_sec(b".strtab").unwrap();
            let tkinfo = find_sec(b".note.nv.tkinfo").unwrap();
            let cuinfo = find_sec(b".note.nv.cuinfo").unwrap();
            let compat = find_sec(b".nv.compat").unwrap();
            let const4 = find_sec(b".nv.constant4").unwrap();
            let merc_pic = find_sec(b".nv.merc.nv.constant.pic").unwrap();
            let glob_init = find_sec(b".nv.global.init").unwrap();
            let merc_glob_init = find_sec(b".nv.merc.nv.global.init").unwrap();
            let merc_info = find_sec(b".nv.merc.nv.info").unwrap();
            let merc_live_info = find_sec(b".nv.merc.nv.info.live_kernel").unwrap();
            let merc_cg = find_sec(b".nv.merc.nv.callgraph").unwrap();
            let merc_rela_live = find_sec(b".nv.merc.rela.text.live_kernel").unwrap();
            let merc_rela_pic = find_sec(b".nv.merc.rela.nv.constant.pic").unwrap();
            let merc_reserved_smem = find_sec(b".nv.merc.nv.shared.reserved.0").unwrap();

            for dropped in [
                b".text.dead_kernel".as_slice(),
                b".nv.capmerc.text.dead_kernel",
                b".nv.info.dead_kernel",
                b".nv.merc.nv.info.dead_kernel",
                b".nv.merc.rela.text.dead_kernel",
                b".nv.constant0.dead_kernel",
                b".nv.shared.dead_kernel",
                b".debug_frame",
                b".nv.merc.debug_frame",
                b".rela.debug_frame",
                b".nv.merc.rela.debug_frame",
            ] {
                assert!(
                    find_sec(dropped).is_none(),
                    "expected {} to be dropped",
                    String::from_utf8_lossy(dropped)
                );
            }

            // Verify section links, ABI-8 e_flags note index, and sh_info remapping.
            let pruned_flags = number(&pruned, 48, 4).unwrap() as u32;
            assert_eq!(((pruned_flags >> 24) & 0xff) as usize, cuinfo);
            assert_eq!(pruned_flags & 0x00ff_ffff, 0x0000_7802);
            assert_eq!(elf.sections[cuinfo].link, tkinfo);
            assert_eq!(elf.sections[cuinfo].info as usize, compat);
            assert_eq!(elf.sections[merc_symtab].link, strtab);
            assert_eq!(elf.sections[merc_live_info].link, merc_symtab);
            assert_eq!(elf.sections[merc_live_info].info as usize, live_cap);
            assert_eq!(elf.sections[merc_rela_live].link, merc_symtab);
            assert_eq!(elf.sections[merc_rela_live].info as usize, live_cap);
            assert_eq!(elf.sections[merc_rela_pic].link, merc_symtab);
            assert_eq!(elf.sections[merc_rela_pic].info as usize, merc_pic);

            // Verify .nv.capmerc.text.* leading u32 tracks the compacted .text.* section index.
            assert_ne!(live_text, 16);
            assert_ne!(helper_text, 17);
            let live_cap_bytes = elf.contents(live_cap).unwrap();
            assert_eq!(
                u32::from_le_bytes(live_cap_bytes[..4].try_into().unwrap()) as usize,
                live_text
            );
            assert!(live_cap_bytes[4..].iter().all(|&b| b == 0xa1));
            let helper_cap_bytes = elf.contents(helper_cap).unwrap();
            assert_eq!(
                u32::from_le_bytes(helper_cap_bytes[..4].try_into().unwrap()) as usize,
                helper_text
            );
            assert!(helper_cap_bytes[4..].iter().all(|&b| b == 0xa2));
            assert_eq!(elf.sections[live_cap].link, merc_symtab);
            assert_eq!(elf.sections[live_cap].info, 1);
            assert_eq!(elf.sections[helper_cap].info, 2);

            // Exact offset aliases are preserved without duplicating payload bytes.
            assert_eq!(elf.sections[const4].offset, elf.sections[merc_pic].offset);
            assert_eq!(elf.sections[const4].size, elf.sections[merc_pic].size);
            assert_eq!(elf.sections[glob_init].offset, elf.sections[merc_glob_init].offset);
            assert_eq!(elf.sections[glob_init].size, elf.sections[merc_glob_init].size);

            // Verify .nv.merc.symtab rewrites st_shndx and .strtab offsets while zeroing dead syms.
            let mbytes = elf.contents(merc_symtab).unwrap();
            let read_sym = |idx: usize| {
                let c = &mbytes[idx * 24..(idx + 1) * 24];
                let name_off = u32::from_le_bytes(c[0..4].try_into().unwrap()) as usize;
                let info = c[4];
                let shndx = u16::from_le_bytes(c[6..8].try_into().unwrap()) as usize;
                (elf.string(strtab, name_off).unwrap(), info, shndx)
            };
            assert_eq!(read_sym(1), (b"live_kernel".as_slice(), 0x12, live_cap));
            assert_eq!(read_sym(2), (b"helper_fn".as_slice(), 0x12, helper_cap));
            assert_eq!(read_sym(3), (b"".as_slice(), 0x10, 0));
            assert_eq!(read_sym(4), (b"shared_lut".as_slice(), 0x1d, merc_glob_init));
            assert_eq!(read_sym(5), (b"".as_slice(), 0x00, 0));

            // Global .nv.merc.nv.info drops sym 3 (dead) and retains syms 1 and 2 (2 * 12 bytes).
            assert_eq!(elf.contents(merc_info).unwrap().len(), 24);

            // .nv.merc.nv.callgraph drops dead edge (3, 3) and preserves CUDA 13.2 trailing headers.
            let cg_pairs = parse_callgraph(elf.contents(merc_cg).unwrap()).unwrap();
            assert!(!cg_pairs.contains(&(3, 3)));
            if matches!(mode, MercuryReachabilityMode::MercCallgraph) {
                assert!(cg_pairs.contains(&(1, 2)));
            }
            assert!(cg_pairs.ends_with(&[
                (0, 0xffff_fffe),
                (0, 0xffff_fffd),
                (0, 0xffff_fffc),
            ]));

            // ABI-8 program headers emit separate PF_R, PF_RX, and PF_RW PT_LOAD segments, and
            // SHT_CUDA_RESERVED_SHARED does not inflate RW PT_LOAD filesz/memsz.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let phnum = number(&pruned, 56, 2).unwrap() as usize;
            assert_eq!(phnum, 5);
            assert_eq!(number(&pruned, phoff + 4, 4).unwrap() as u32, PF_R);
            assert_eq!(number(&pruned, phoff + 56 + 4, 4).unwrap() as u32, PF_R);
            assert_eq!(number(&pruned, phoff + 2 * 56 + 4, 4).unwrap() as u32, PF_RX);
            let rw_p = phoff + 3 * 56;
            assert_eq!(number(&pruned, rw_p + 4, 4).unwrap() as u32, PF_RW);
            assert_eq!(number(&pruned, rw_p + 32, 8).unwrap(), 16);
            assert_eq!(number(&pruned, rw_p + 40, 8).unwrap(), 16 + 256);
            assert_eq!(elf.sections[merc_reserved_smem].size, 128);
            assert_eq!(elf.sections[live_text].size, 64);
            assert_eq!(elf.sections[helper_text].size, 32);
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
            assert!(has_module_state_sections(&pruned).unwrap());
        }
    }

    #[test]
    fn pruning_falls_back_on_unrecognized_mercury_sections_and_unrecognized_sh_info() {
        let keep = BTreeSet::from(["live_kernel"]);

        let unknown_mercury = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.unknown".to_vec(),
                0x7000_0089,
                SHF_CUDA_MERCURY,
                0,
                0,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unknown_mercury, &keep).unwrap(),
            strip_debug(&unknown_mercury).unwrap()
        );

        let merc_prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.nv.prototype".to_vec(),
                0x7000_008b,
                SHF_CUDA_MERCURY,
                3,
                0,
                4,
                8,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&merc_prototype, &keep).unwrap(),
            strip_debug(&merc_prototype).unwrap()
        );

        let mismatched_capmerc = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.capmerc.text.live_kernel".to_vec(),
                SHT_CUDA_CAPMERC_TEXT,
                SHF_CUDA_MERCURY,
                0,
                1,
                16,
                0,
                vec![0u8; 16],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&mismatched_capmerc, &keep).unwrap(),
            strip_debug(&mismatched_capmerc).unwrap()
        );

        // Mismatched or short .nv.capmerc.text.<fn> leading target-section word must fall
        // back to strip_debug rather than emitting stale section indices, and
        // validate_pruned_cubin must reject a corrupted target index.
        let mut bad_capmerc_hdr = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let bad_elf = Elf::parse(&bad_capmerc_hdr).unwrap();
        let cap_off = bad_elf.sections[34].offset;
        put(&mut bad_capmerc_hdr, cap_off, 999, 4);
        assert_eq!(
            strip_and_prune(&bad_capmerc_hdr, &keep).unwrap(),
            strip_debug(&bad_capmerc_hdr).unwrap()
        );

        let mut short_capmerc = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let short_shoff = number(&short_capmerc, 40, 8).unwrap() as usize;
        put(&mut short_capmerc, short_shoff + 34 * 64 + 32, 2, 8);
        assert_eq!(
            strip_and_prune(&short_capmerc, &keep).unwrap(),
            strip_debug(&short_capmerc).unwrap()
        );

        let mut tampered = strip_and_prune(
            &mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph),
            &keep,
        )
        .unwrap();
        let tampered_elf = Elf::parse(&tampered).unwrap();
        let tampered_cap = tampered_elf
            .sections
            .iter()
            .find(|s| {
                tampered_elf.string(tampered_elf.names, s.name).unwrap()
                    == b".nv.capmerc.text.live_kernel"
            })
            .unwrap();
        let tampered_cap_off = tampered_cap.offset;
        put(&mut tampered, tampered_cap_off, 16, 4);
        assert!(validate_pruned_cubin(&tampered).is_err());

        // Partial (non-identical) section offset overlap must fall back to strip_debug.
        let mut partial_overlap = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&partial_overlap, 40, 8).unwrap() as usize;
        // Shrink .nv.merc.nv.constant.pic (sec 33) size from 16 to 8 while keeping same offset as .nv.constant4.
        put(&mut partial_overlap, shoff + 33 * 64 + 32, 8, 8);
        assert_eq!(
            strip_and_prune(&partial_overlap, &keep).unwrap(),
            strip_debug(&partial_overlap).unwrap()
        );

        let unrecognized_info = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.custom_meta".to_vec(),
                1,
                0,
                0,
                10,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unrecognized_info, &keep).unwrap(),
            strip_debug(&unrecognized_info).unwrap()
        );

        // Verify supported vs rejected Mercury (kind, name) allowlist arms including
        // SHT_CUDA_LOCAL, SHT_PROGBITS, and SHT_NOBITS Mercury variants.
        let sec = |kind: u32| Section {
            name: 0,
            kind,
            flags: SHF_CUDA_MERCURY,
            addr: 0,
            offset: 0,
            size: 0,
            link: 0,
            info: 0,
            align: 1,
            stride: 0,
        };
        for (kind, name) in [
            (SHT_CUDA_LOCAL, b".nv.merc.nv.local.live_kernel".as_slice()),
            (SHT_PROGBITS, b".nv.merc.text.live_kernel"),
            (SHT_PROGBITS, b".nv.merc.nv.constant0.live_kernel"),
            (SHT_PROGBITS, b".nv.merc.nv.global.init"),
            (SHT_NOBITS, b".nv.merc.nv.global"),
            (SHT_NOBITS, b".nv.merc.nv.shared.live_kernel"),
            (SHT_NOBITS, b".nv.merc.nv.local.live_kernel"),
        ] {
            assert!(
                is_supported_mercury_section(&sec(kind), name),
                "expected ({kind:#x}, {}) to be supported",
                String::from_utf8_lossy(name)
            );
        }
        for (kind, name) in [
            (SHT_CUDA_LOCAL, b".nv.merc.nv.shared.live_kernel".as_slice()),
            (SHT_PROGBITS, b".nv.merc.unknown"),
            (SHT_NOBITS, b".nv.merc.unknown"),
        ] {
            assert!(
                !is_supported_mercury_section(&sec(kind), name),
                "expected ({kind:#x}, {}) to be rejected",
                String::from_utf8_lossy(name)
            );
        }
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_mercury_and_callgraph_references() {
        let original = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let elf = Elf::parse(&pruned).unwrap();
        let find_sec = |target: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == target)
                .unwrap()
        };

        // Corrupt .nv.merc.symtab symbol 1's st_shndx out of bounds.
        let merc_symtab = find_sec(b".nv.merc.symtab");
        let mut bad_merc_sym = pruned.clone();
        put(&mut bad_merc_sym, elf.sections[merc_symtab].offset + 24 + 6, 999, 2);
        assert!(validate_pruned_cubin(&bad_merc_sym).is_err());

        // Corrupt .nv.merc.rela.text.live_kernel r_sym to target dropped symbol 3.
        let merc_rela = find_sec(b".nv.merc.rela.text.live_kernel");
        let mut bad_merc_rela = pruned.clone();
        put(
            &mut bad_merc_rela,
            elf.sections[merc_rela].offset + 8,
            (3u64 << 32) | 0x10008,
            8,
        );
        assert!(validate_pruned_cubin(&bad_merc_rela).is_err());

        // Corrupt .nv.merc.nv.callgraph edge (1, 2) to reference dropped symbol 3.
        let merc_cg = find_sec(b".nv.merc.nv.callgraph");
        let mut bad_merc_cg = pruned.clone();
        put(&mut bad_merc_cg, elf.sections[merc_cg].offset + 8 + 4, 3, 4);
        assert!(validate_pruned_cubin(&bad_merc_cg).is_err());

        // Corrupt ABI-8 e_flags[31:24] to point out of bounds, at a non-NOTE section, at a NOTE
        // section whose name is neither .note.nv.cuinfo nor .note.nv.cuver, and corrupt
        // .note.nv.cuinfo's sh_type away from SHT_NOTE.
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut oob_note_flags = pruned.clone();
        put(&mut oob_note_flags, 48, (0xffu64 << 24) | 0x0000_7802, 4);
        assert!(validate_pruned_cubin(&oob_note_flags).is_err());

        let mut bad_note_flags = pruned.clone();
        put(&mut bad_note_flags, 48, (1u64 << 24) | 0x0000_7802, 4);
        assert!(validate_pruned_cubin(&bad_note_flags).is_err());

        let tkinfo = find_sec(b".note.nv.tkinfo");
        let mut wrong_note_flags = pruned.clone();
        put(&mut wrong_note_flags, 48, ((tkinfo as u64) << 24) | 0x0000_7802, 4);
        assert!(validate_pruned_cubin(&wrong_note_flags).is_err());

        let cuinfo = find_sec(b".note.nv.cuinfo");
        let mut non_note_cuinfo = pruned.clone();
        put(&mut non_note_cuinfo, shoff + cuinfo * 64 + 4, SHT_PROGBITS as u64, 4);
        assert!(validate_pruned_cubin(&non_note_cuinfo).is_err());

        // Corrupt a non-PT_LOAD Mercury NOBITS section sh_offset past EOF, accept sh_offset == EOF,
        // and reject a non-power-of-two sh_addralign even when sh_offset % sh_addralign == 0.
        let merc_reserved = find_sec(b".nv.merc.nv.shared.reserved.0");
        let mut bad_merc_nobits_off = pruned.clone();
        let past_eof_aligned = (bad_merc_nobits_off.len() + 64).next_multiple_of(16) as u64;
        put(
            &mut bad_merc_nobits_off,
            shoff + merc_reserved * 64 + 24,
            past_eof_aligned,
            8,
        );
        assert!(validate_pruned_cubin(&bad_merc_nobits_off).is_err());

        let mut eof_merc_nobits = pruned.clone();
        let eof_len = eof_merc_nobits.len() as u64;
        put(&mut eof_merc_nobits, shoff + merc_reserved * 64 + 24, eof_len, 8);
        put(&mut eof_merc_nobits, shoff + merc_reserved * 64 + 48, 1, 8);
        assert!(validate_pruned_cubin(&eof_merc_nobits).is_ok());

        let mut non_pow2_align = pruned.clone();
        put(&mut non_pow2_align, shoff + merc_reserved * 64 + 24, 0, 8);
        put(&mut non_pow2_align, shoff + merc_reserved * 64 + 48, 3, 8);
        assert!(validate_pruned_cubin(&non_pow2_align).is_err());

        // Corrupt a standard RW NOBITS section sh_offset past EOF and misalign it while in bounds.
        let live_shared = find_sec(b".nv.shared.live_kernel");
        let mut bad_nobits_off = pruned.clone();
        let past_eof = (bad_nobits_off.len() + 64) as u64;
        put(&mut bad_nobits_off, shoff + live_shared * 64 + 24, past_eof, 8);
        assert!(validate_pruned_cubin(&bad_nobits_off).is_err());

        // Corrupt a NOBITS section sh_offset to violate its alignment while staying in bounds.
        assert!(elf.sections[live_shared].align > 1);
        let mut misaligned_nobits = pruned.clone();
        let misaligned = (elf.sections[live_shared].offset + 1) as u64;
        put(
            &mut misaligned_nobits,
            shoff + live_shared * 64 + 24,
            misaligned,
            8,
        );
        assert!(validate_pruned_cubin(&misaligned_nobits).is_err());

        // Under-size the RW PT_LOAD p_memsz below the surviving RW NOBITS section extent,
        // and under-size the RX PT_LOAD p_filesz/p_memsz below a file-backed ALLOC section.
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_p = phoff + 3 * 56;
        let rw_memsz = number(&pruned, rw_p + 40, 8).unwrap();
        let mut short_rw_memsz = pruned.clone();
        put(&mut short_rw_memsz, rw_p + 40, rw_memsz - 1, 8);
        assert!(validate_pruned_cubin(&short_rw_memsz).is_err());

        let rx_p = phoff + 2 * 56;
        let rx_sz = number(&pruned, rx_p + 32, 8).unwrap();
        let mut short_rx_filesz = pruned.clone();
        put(&mut short_rx_filesz, rx_p + 32, rx_sz - 1, 8);
        assert!(validate_pruned_cubin(&short_rx_filesz).is_err());

        // Move a file-backed Mercury SHF_ALLOC section (.nv.merc.nv.constant.pic) to an aligned
        // in-bounds offset outside every PT_LOAD segment.
        let merc_pic = find_sec(b".nv.merc.nv.constant.pic");
        let mut merc_alloc_outside_load = pruned.clone();
        put(
            &mut merc_alloc_outside_load,
            shoff + merc_pic * 64 + 24,
            elf.sections[merc_symtab].offset as u64,
            8,
        );
        assert!(validate_pruned_cubin(&merc_alloc_outside_load).is_err());
    }

    #[test]
    fn pruning_normalizes_cublaslt_reserved_shared_sh_link_and_keeps_nobits_offsets_in_bounds() {
        // Part 1: Verify consecutive RW NOBITS sections whose sizes exceed the pruned file length
        // share the aligned file offset at the end of rw_filesz instead of advancing past EOF.
        let mut nobits_img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&nobits_img, 40, 8).unwrap() as usize;
        // Inflate .nv.shared.live_kernel (sec 20) to 64 KiB and turn sec 21 into a global RW NOBITS
        // section (sh_info = 0, size = 64) so both survive in rw_alloc.
        put(&mut nobits_img, shoff + 20 * 64 + 32, 65536, 8);
        put(&mut nobits_img, shoff + 21 * 64 + 32, 64, 8);
        put(&mut nobits_img, shoff + 21 * 64 + 44, 0, 4);
        let pruned_nobits =
            strip_and_prune(&nobits_img, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned_nobits).unwrap();
        let pruned_shoff = number(&pruned_nobits, 40, 8).unwrap() as usize;
        let s_live = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.shared.live_kernel")
            .unwrap();
        let s_second = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.shared.dead_kernel")
            .unwrap();
        assert_eq!(elf.sections[s_live].size, 65536);
        assert_eq!(elf.sections[s_second].size, 64);
        assert_eq!(elf.sections[s_live].offset, elf.sections[s_second].offset);
        assert!(elf.sections[s_second].offset <= pruned_shoff);
        let phoff = number(&pruned_nobits, 32, 8).unwrap() as usize;
        let rw_p = phoff + 3 * 56;
        assert_eq!(number(&pruned_nobits, rw_p + 32, 8).unwrap(), 16);
        assert_eq!(
            number(&pruned_nobits, rw_p + 40, 8).unwrap(),
            16 + 65536 + 64
        );

        // Part 2: Verify the shipped cuBLASLt SM100/SM120 quirk where SHT_CUDA_RESERVED_SHARED
        // immediately precedes .nv.merc.symtab and .nv.merc.nv.info* / .nv.merc.rela.* point
        // sh_link to that reserved-shared section instead of .nv.merc.symtab.
        let mut cublas_img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&cublas_img, 40, 8).unwrap() as usize;
        // Swap sec 24 (.nv.merc.symtab) and sec 39 (.nv.merc.rela.nv.constant.pic) so sec 38
        // (SHT_CUDA_RESERVED_SHARED) immediately precedes sec 39 (.nv.merc.symtab).
        let sec24 = cublas_img[shoff + 24 * 64..shoff + 25 * 64].to_vec();
        let sec39 = cublas_img[shoff + 39 * 64..shoff + 40 * 64].to_vec();
        cublas_img[shoff + 24 * 64..shoff + 25 * 64].copy_from_slice(&sec39);
        cublas_img[shoff + 39 * 64..shoff + 40 * 64].copy_from_slice(&sec24);
        // Point .nv.merc.nv.callgraph (30) and .nv.capmerc.text.* (34..=36) to new merc symtab 39;
        // point .nv.merc.nv.info* (26..=29) and .nv.merc.rela.* (24, 31, 32, 40) to off-by-one 38.
        for si in [30usize, 34, 35, 36] {
            put(&mut cublas_img, shoff + si * 64 + 40, 39, 4);
        }
        for si in [24usize, 26, 27, 28, 29, 31, 32, 40] {
            put(&mut cublas_img, shoff + si * 64 + 40, 38, 4);
        }
        let pruned_cublas =
            strip_and_prune(&cublas_img, &BTreeSet::from(["live_kernel"])).unwrap();
        assert!(pruned_cublas.len() < cublas_img.len() - 3500);
        let celf = Elf::parse(&pruned_cublas).unwrap();
        let msym = celf
            .sections
            .iter()
            .position(|s| s.kind == SHT_CUDA_MERC_SYMTAB)
            .unwrap();
        for s in &celf.sections {
            if matches!(
                s.kind,
                SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_RELA | SHT_CUDA_MERC_CALLGRAPH
            ) {
                assert_eq!(s.link, msym);
            }
        }
    }

    #[test]
    fn pruning_pads_aligned_mercury_nobits_before_shoff_and_passes_helios_stack_limit() {
        let keep = BTreeSet::from(["live_kernel"]);
        for align in [128u64, 4096u64] {
            let mut img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
            let shoff = number(&img, 40, 8).unwrap() as usize;
            // Set .nv.merc.nv.shared.reserved.0 (sec 38, SHT_CUDA_RESERVED_SHARED) to a size
            // exceeding the pruned tail headers and high alignment (128 B / 4096 B).
            put(&mut img, shoff + 38 * 64 + 32, 8192, 8);
            put(&mut img, shoff + 38 * 64 + 48, align, 8);

            let pruned = strip_and_prune(&img, &keep).unwrap();
            validate_pruned_cubin(&pruned).unwrap();
            let elf = Elf::parse(&pruned).unwrap();
            let pruned_shoff = number(&pruned, 40, 8).unwrap() as usize;
            let reserved = elf
                .sections
                .iter()
                .find(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.merc.nv.shared.reserved.0"
                })
                .unwrap();
            assert_eq!(reserved.size, 8192);
            assert_eq!(reserved.offset % (align as usize), 0);
            assert!(
                reserved.offset <= pruned_shoff,
                "align={align}: NOBITS offset {} exceeded e_shoff {pruned_shoff}",
                reserved.offset
            );
            assert!(
                reserved.offset + reserved.size > pruned.len(),
                "test precondition: CUDA-NOBITS offset + size must exceed pruned image length"
            );
            helios_core::runtime_core::test_support::kernel_stack_needs(&pruned).unwrap();
        }
    }

    #[test]
    fn pruning_sizes_rw_memsz_from_aligned_nobits_offset_and_bails_on_overflow() {
        let keep = BTreeSet::from(["live_kernel"]);
        // Shrink .nv.global.init (19) and its alias .nv.merc.nv.global.init (37) to 4 bytes,
        // and configure two surviving RW NOBITS sections: A (align=4, size=32) followed by
        // B (align=64, size=4). Both share nobits_off = rw_start + 64, so rw_memsz must cover
        // A's [64, 96) and B's aligned extent [128, 132).
        let mut img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&img, 40, 8).unwrap() as usize;
        put(&mut img, shoff + 19 * 64 + 32, 4, 8);
        put(&mut img, shoff + 37 * 64 + 32, 4, 8);
        put(&mut img, shoff + 20 * 64 + 32, 32, 8);
        put(&mut img, shoff + 20 * 64 + 48, 4, 8);
        put(&mut img, shoff + 21 * 64 + 32, 4, 8);
        put(&mut img, shoff + 21 * 64 + 44, 0, 4);
        put(&mut img, shoff + 21 * 64 + 48, 64, 8);

        let pruned = strip_and_prune(&img, &keep).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_p = phoff + 3 * 56;
        let rw_off = number(&pruned, rw_p + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, rw_p + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, rw_p + 40, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 4);
        assert_eq!(rw_memsz, 132);
        for name in [b".nv.shared.live_kernel".as_slice(), b".nv.shared.dead_kernel"] {
            let sec = elf
                .sections
                .iter()
                .find(|s| elf.string(elf.names, s.name).unwrap() == name)
                .unwrap();
            assert_eq!(sec.offset, rw_off + 64);
            assert!(sec.offset - rw_off + sec.size <= rw_memsz);
        }

        // Huge malformed RW NOBITS size must bail cleanly to strip_debug without overflow panic.
        put(&mut img, shoff + 20 * 64 + 32, u64::MAX, 8);
        assert_eq!(
            strip_and_prune(&img, &keep).unwrap(),
            strip_debug(&img).unwrap()
        );
    }

    #[test]
    #[ignore = "requires nvcc with Blackwell (sm_103/sm_110/sm_120/sm_121) support on PATH"]
    fn real_blackwell_mercury_cubins_prune_and_validate() {
        use std::process::Command;

        let dir = tempfile::tempdir().unwrap();
        let cu = dir.path().join("blackwell_prune.cu");
        std::fs::write(
            &cu,
            r#"
__device__ float shared_lut[16] = {1.0f, 2.0f, 3.0f, 4.0f};
__device__ float bss_scratch[1024];
__constant__ float const_lut[8] = {0.5f, 1.5f, 2.5f, 3.5f};

__noinline__ __device__ float helper_fn(float x, int idx) {
    return x * shared_lut[idx & 15] + const_lut[idx & 7] + bss_scratch[idx & 1023];
}

extern "C" __global__ void live_kernel(const float* in, float* out, int n) {
    __shared__ float smem[2048];
    volatile float live_local[16];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    if (tid < 2048) smem[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    if (gid < n) {
        for (int i = 0; i < 16; ++i) live_local[i] = smem[(tid + i) & 2047];
        out[gid] = helper_fn(live_local[tid & 15], gid);
    }
}

extern "C" __global__ void dead_kernel(const float* in, float* out, int n) {
    __shared__ float dead_smem[128];
    volatile float local_buf[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    if (tid < 128) dead_smem[tid] = (gid < n) ? in[gid] * 2.0f : 1.0f;
    __syncthreads();
    if (gid < n) {
        for (int i = 0; i < 32; ++i) local_buf[i] = dead_smem[(tid + i) & 127] + (float)i;
        out[gid] = local_buf[tid & 31];
    }
}
"#,
        )
        .unwrap();

        let keep = BTreeSet::from(["live_kernel"]);
        for arch in ["sm_120", "sm_121", "sm_103", "sm_110"] {
            for lineinfo in [false, true] {
                let tag = if lineinfo { "lineinfo" } else { "nodebug" };
                let raw_path = dir.path().join(format!("test_{arch}_{tag}.cubin"));
                let mut cmd = Command::new("nvcc");
                cmd.args(["-cubin", &format!("-arch={arch}")]);
                if lineinfo {
                    cmd.arg("-lineinfo");
                }
                let status = cmd
                    .arg(&cu)
                    .arg("-o")
                    .arg(&raw_path)
                    .status()
                    .expect("nvcc invocation failed");
                assert!(status.success(), "nvcc -cubin -arch={arch} ({tag}) failed");

                let raw = std::fs::read(&raw_path).unwrap();
                let stripped = strip_debug(&raw).unwrap();
                let pruned = strip_and_prune(&raw, &keep).unwrap();
                assert!(
                    pruned.len() < stripped.len(),
                    "{arch} ({tag}): expected pruned ({}) < stripped ({})",
                    pruned.len(),
                    stripped.len()
                );

                let raw_elf = Elf::parse(&raw).unwrap();
                let raw_live_text = raw_elf
                    .sections
                    .iter()
                    .position(|s| {
                        raw_elf.string(raw_elf.names, s.name).unwrap() == b".text.live_kernel"
                    })
                    .unwrap();
                let raw_live_cap = raw_elf
                    .sections
                    .iter()
                    .position(|s| {
                        raw_elf.string(raw_elf.names, s.name).unwrap()
                            == b".nv.capmerc.text.live_kernel"
                    })
                    .unwrap();
                assert_eq!(
                    u32::from_le_bytes(raw_elf.contents(raw_live_cap).unwrap()[..4].try_into().unwrap())
                        as usize,
                    raw_live_text,
                    "{arch} ({tag}): raw .nv.capmerc.text.live_kernel leading word did not match .text.live_kernel"
                );

                let elf = Elf::parse(&pruned).unwrap();
                let pruned_live_text = elf
                    .sections
                    .iter()
                    .position(|s| {
                        elf.string(elf.names, s.name).unwrap() == b".text.live_kernel"
                    })
                    .unwrap();
                let pruned_live_cap = elf
                    .sections
                    .iter()
                    .position(|s| {
                        elf.string(elf.names, s.name).unwrap()
                            == b".nv.capmerc.text.live_kernel"
                    })
                    .unwrap();
                assert_ne!(
                    pruned_live_text, raw_live_text,
                    "{arch} ({tag}): expected pruning to shift .text.live_kernel section index"
                );
                assert_eq!(
                    u32::from_le_bytes(elf.contents(pruned_live_cap).unwrap()[..4].try_into().unwrap())
                        as usize,
                    pruned_live_text,
                    "{arch} ({tag}): pruned .nv.capmerc.text.live_kernel leading word did not match new .text.live_kernel"
                );
                let names: BTreeSet<String> = elf
                    .sections
                    .iter()
                    .map(|s| {
                        std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                            .unwrap()
                            .to_owned()
                    })
                    .collect();
                assert!(
                    names.contains(".text.live_kernel"),
                    "{arch} ({tag}): missing .text.live_kernel"
                );
                assert!(
                    names.contains(".nv.capmerc.text.live_kernel"),
                    "{arch} ({tag}): missing .nv.capmerc.text.live_kernel"
                );
                assert!(
                    names.contains(".nv.merc.symtab"),
                    "{arch} ({tag}): missing .nv.merc.symtab"
                );
                assert!(
                    !names.contains(".text.dead_kernel"),
                    "{arch} ({tag}): dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.capmerc.text.dead_kernel"),
                    "{arch} ({tag}): capmerc dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.merc.nv.info.dead_kernel"),
                    "{arch} ({tag}): merc info dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.merc.rela.text.dead_kernel"),
                    "{arch} ({tag}): merc rela dead_kernel survived"
                );

                let pruned_path = dir.path().join(format!("pruned_{arch}_{tag}.cubin"));
                std::fs::write(&pruned_path, &pruned).unwrap();
                let dump = Command::new("cuobjdump")
                    .args(["--dump-elf"])
                    .arg(&pruned_path)
                    .output()
                    .expect("cuobjdump invocation failed");
                if !dump.status.success() {
                    let re = Command::new("readelf")
                        .args(["-W", "-h", "-l", "-S", "-s"])
                        .arg(&pruned_path)
                        .output()
                        .ok();
                    panic!(
                        "{arch} ({tag}): cuobjdump --dump-elf failed: {}\nreadelf:\n{}",
                        String::from_utf8_lossy(&dump.stderr),
                        re.map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                            .unwrap_or_default()
                    );
                }
                let stdout = String::from_utf8_lossy(&dump.stdout);
                assert!(stdout.contains(".text.live_kernel"));
                assert!(!stdout.contains("dead_kernel"));

                let sass = Command::new("cuobjdump")
                    .args(["--dump-sass"])
                    .arg(&pruned_path)
                    .output()
                    .expect("cuobjdump --dump-sass failed");
                assert!(
                    sass.status.success(),
                    "{arch} ({tag}): cuobjdump --dump-sass failed: {}",
                    String::from_utf8_lossy(&sass.stderr)
                );
                let disasm = Command::new("nvdisasm")
                    .arg(&pruned_path)
                    .output()
                    .expect("nvdisasm invocation failed");
                assert!(
                    disasm.status.success(),
                    "{arch} ({tag}): nvdisasm failed: {}",
                    String::from_utf8_lossy(&disasm.stderr)
                );
                let stack_needs =
                    helios_core::runtime_core::test_support::kernel_stack_needs(&pruned)
                        .unwrap_or_else(|err| {
                            panic!("{arch} ({tag}): Helios stack_limit rejected pruned cubin: {err}")
                        });
                assert!(
                    stack_needs.get("live_kernel").copied().flatten().is_some(),
                    "{arch} ({tag}): expected bounded stack need for live_kernel, got {stack_needs:?}"
                );
                assert!(
                    !stack_needs.contains_key("dead_kernel"),
                    "{arch} ({tag}): dead_kernel remained in stack_limit analysis"
                );
                println!(
                    "{arch} ({tag}): raw={} B -> stripped={} B -> pruned={} B ({:.1}% vs stripped)",
                    raw.len(),
                    stripped.len(),
                    pruned.len(),
                    100.0 * (1.0 - pruned.len() as f64 / stripped.len() as f64)
                );
            }
        }
    }

    #[test]
    fn pruning_falls_back_on_callgraph_proto_icall_and_prototype_sections() {
        let keep = BTreeSet::from(["live_kernel"]);

        assert!(parse_callgraph(&[0; 4]).is_none());

        // Use in-bounds symbol indices (1, 2) so non-empty trailing subsections are rejected by
        // parse_callgraph's in_trailing guard rather than compute_reachable_text's syms.len() check.
        for pairs in [
            vec![(0, 0xffff_fffe), (1, 2)],
            vec![(0, 0xffff_fffd), (1, 2)],
            vec![(0, 0xffff_fffc), (1, 2)],
            vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (1, 2)],
            vec![(0, 0xffff_fffb)],
            vec![(0, 0xffff_fffe), (0, 0xffff_ffff)],
            vec![(0, 0xffff_fffe), (0, 0xffff_fffb)],
            vec![(0, 0xffff_fffe), (0, 1)],
            vec![(0, 0)],
            vec![(1, 0xffff_fff0)],
        ] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pairs: pairs,
                ..Default::default()
            });
            assert_eq!(
                strip_and_prune(&image, &keep).unwrap(),
                strip_debug(&image).unwrap()
            );
        }

        let prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.prototype".to_vec(),
                SHT_CUDA_PROTOTYPE,
                0,
                3,
                0,
                4,
                0,
                vec![1, 0, 0, 0, 1, 0, 0, 0],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&prototype, &keep).unwrap(),
            strip_debug(&prototype).unwrap()
        );
    }

    #[test]
    fn pruning_allows_empty_trailing_cuda132_callgraph_subsections() {
        let keep = BTreeSet::from(["live_kernel"]);
        for (direct_sentinel_first, trailing) in [
            (false, vec![(0, 0xffff_fffe)]),
            (false, vec![(0, 0xffff_fffd)]),
            (false, vec![(0, 0xffff_fffc)]),
            (
                false,
                vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (0, 0xffff_fffc)],
            ),
            (
                true,
                vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (0, 0xffff_fffc)],
            ),
        ] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pairs: trailing.clone(),
                direct_sentinel_first,
                ..Default::default()
            });
            let pruned = strip_and_prune(&image, &keep).unwrap();
            assert!(pruned.len() < image.len());

            let elf = Elf::parse(&pruned).unwrap();
            let names: Vec<&[u8]> = elf
                .sections
                .iter()
                .map(|s| elf.string(elf.names, s.name).unwrap())
                .collect();
            assert!(names.contains(&b".text.live_kernel".as_slice()));
            assert!(names.contains(&b".text.helper_fn".as_slice()));
            assert!(!names.contains(&b".text.dead_kernel".as_slice()));

            let cg_si = elf
                .sections
                .iter()
                .position(|s| s.kind == SHT_CUDA_CALLGRAPH)
                .unwrap();
            let prefix = if direct_sentinel_first {
                [(0u32, 0xffff_ffff), (1, 2)]
            } else {
                [(1u32, 2), (0, 0xffff_ffff)]
            };
            let expected_pairs: Vec<(u32, u32)> = prefix.into_iter().chain(trailing).collect();
            let expected: Vec<u8> = expected_pairs
                .iter()
                .flat_map(|&(a, b)| [a, b])
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(parse_callgraph(&expected), Some(expected_pairs));
            assert_eq!(elf.contents(cg_si).unwrap(), expected.as_slice());
        }
    }

    #[test]
    fn pruning_falls_back_on_malformed_nvinfo_and_rx_nobits() {
        let keep = BTreeSet::from(["live_kernel"]);

        let bad_nvinfo = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            corrupt_live_info: true,
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&bad_nvinfo, &keep).unwrap(),
            strip_debug(&bad_nvinfo).unwrap()
        );

        let rx_nobits = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.ro_nobits".to_vec(),
                SHT_NOBITS,
                SHF_ALLOC,
                0,
                0,
                16,
                0,
                vec![],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&rx_nobits, &keep).unwrap(),
            strip_debug(&rx_nobits).unwrap()
        );
    }

    #[test]
    fn pruning_aligns_rw_nobits_segment_without_overlapping_shdr() {
        let original = multi_kernel_cubin_with(FixtureOptions {
            rw_nobits_align: Some(128),
            ..Default::default()
        });
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_off = number(&pruned, phoff + 2 * 56 + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, phoff + 2 * 56 + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, phoff + 2 * 56 + 40, 8).unwrap() as usize;
        let rw_align = number(&pruned, phoff + 2 * 56 + 48, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 0);
        assert_eq!(rw_memsz, 16);
        assert_eq!(rw_align, 128);
        assert_eq!(rw_off % 128, 0);
        let global_si = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.global")
            .unwrap();
        assert_eq!(elf.sections[global_si].offset, rw_off);
        assert!(elf.sections[global_si].offset <= shoff);
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_cross_references() {
        let pruned =
            strip_and_prune(&multi_kernel_cubin(false), &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut bad_link = pruned.clone();
        // Corrupt section 1's sh_link to point past e_shnum.
        put(&mut bad_link, shoff + 64 + 40, 999, 4);
        assert!(validate_pruned_cubin(&bad_link).is_err());

        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let mut bad_ph = pruned.clone();
        let bad_filesz = (bad_ph.len() + 64) as u64;
        // Corrupt RX PT_LOAD p_filesz past image end.
        put(&mut bad_ph, phoff + 56 + 32, bad_filesz, 8);
        assert!(validate_pruned_cubin(&bad_ph).is_err());
    }

    fn state_fixture_cubin(
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        symtab_kind: u32,
        symbols: &[(&[u8], u8, u16, u64)],
    ) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |name: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(name);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |name: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(name);
            strtab.push(0);
            off
        };

        let mut symbytes = vec![0u8; 24];
        for &(name, info, shndx, size) in symbols {
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, add_str(name) as u64, 4);
            sym[4] = info;
            put(&mut sym, 6, shndx as u64, 2);
            put(&mut sym, 16, size, 8);
            symbytes.extend_from_slice(&sym);
        }

        // Section layout:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: symtab (.symtab or .nv.merc.symtab)
        // 4: .text.kern
        // 5..: extra_sections
        let symtab_name: &[u8] = if symtab_kind == SHT_CUDA_MERC_SYMTAB {
            b".nv.merc.symtab"
        } else {
            b".symtab"
        };
        let mut defs: Vec<(u32, u32, u64, usize, u32, u64, Vec<u8>)> = vec![
            (0, 0, 0, 0, 0, 0, vec![]),
            (add_sh(b".shstrtab"), SHT_STRTAB, 0, 0, 0, 0, vec![]),
            (add_sh(b".strtab"), SHT_STRTAB, 0, strtab.len(), 0, 0, strtab),
            (add_sh(symtab_name), symtab_kind, 0, symbytes.len(), 2, 24, symbytes),
            (add_sh(b".text.kern"), 1, SHF_ALLOC | 4, 16, 0, 0, vec![0x11; 16]),
        ];
        for (name, kind, flags, size, data) in extra_sections {
            defs.push((add_sh(name), *kind, *flags, *size, 0, 0, data.clone()));
        }
        defs[1].3 = shstr.len();
        defs[1].6 = shstr;

        let mut image = vec![0u8; 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let mut offsets = Vec::with_capacity(defs.len());
        for (_, kind, _, _, _, _, data) in &defs {
            if *kind == SHT_NOBITS || data.is_empty() {
                offsets.push(image.len());
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                offsets.push(off);
            }
        }
        let shoff = image.len();
        for (i, (name_off, kind, flags, size, link, stride, _)) in defs.iter().enumerate() {
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, *name_off as u64, 4);
            put(&mut sh, 4, *kind as u64, 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, if i == 0 { 0 } else { offsets[i] as u64 }, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, *link as u64, 4);
            put(&mut sh, 56, *stride, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, defs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn stripping_preserves_debug_prefixed_kernel_sections_in_mercury() {
        let image = state_fixture_cubin(
            &[
                (
                    b".nv.capmerc.text.debug_tiles",
                    1,
                    SHF_CUDA_MERCURY,
                    16,
                    vec![1; 16],
                ),
                (b".nv_debug_line_sass", 1, 0, 8, vec![2; 8]),
                (b".zdebug_line", 1, 0, 8, vec![3; 8]),
                (b".nv.merc.debug_info", 1, SHF_CUDA_MERCURY, 8, vec![4; 8]),
            ],
            SHT_CUDA_MERC_SYMTAB,
            &[(b"debug_tiles", 0x12, 5, 16)],
        );
        let clean = strip_debug(&image).unwrap();
        let elf = Elf::parse(&clean).unwrap();
        assert_eq!(elf.contents(5).unwrap(), &[1; 16]);
        for section in &elf.sections[6..] {
            assert_eq!(section.size, 0);
        }
    }

    #[test]
    fn has_module_state_sections_classifies_stateless_and_stateful_elf_fixtures() {
        // Stateless cubin including per-kernel parameter bank and SM120 Mercury metadata.
        let stateless = state_fixture_cubin(
            &[
                (b".nv.constant0.kern", 1, SHF_ALLOC, 64, vec![0; 64]),
                (b".nv.info.kern", SHT_CUDA_INFO, 0, 16, vec![0; 16]),
                (b".nv.shared.kern", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 1024, vec![]),
                (b".nv.capmerc.text.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".nv.merc.nv.info.kern", SHT_CUDA_MERC_START, SHF_CUDA_MERCURY, 16, vec![0; 16]),
                (b".nv.merc.nv.constant0.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".debug_info", 1, 0, 12, vec![0; 12]),
                // Zero-sized state section with no symbols is empty and stateless.
                (b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![]),
            ],
            SHT_SYMTAB,
            &[(b"kern", 0x12, 4, 16)],
        );
        assert!(!has_module_state_sections(&stateless).unwrap());
        let (globals, has_state) = inspect_module_state(&stateless).unwrap();
        assert!(globals.is_empty());
        assert!(!has_state);

        // Every module-level state section family must trigger detection (including SHT_NOBITS and Mercury).
        for &(name, kind) in &[
            (b".nv.global".as_slice(), SHT_NOBITS),
            (b".nv.global.init".as_slice(), 1u32),
            (b".nv.texref".as_slice(), 1u32),
            (b".nv.surfref".as_slice(), 1u32),
            (b".nv.samplerref".as_slice(), 1u32),
            (b".nv.constant0".as_slice(), 1u32),
            (b".nv.constant2.kern".as_slice(), 1u32),
            (b".nv.constant3".as_slice(), 1u32),
            (b".nv.constant4".as_slice(), 1u32),
            (b".bss".as_slice(), SHT_NOBITS),
            (b".bss.state".as_slice(), SHT_NOBITS),
            (b".data".as_slice(), 1u32),
            (b".data.state".as_slice(), 1u32),
            (b".nv.merc.nv.global".as_slice(), SHT_NOBITS),
            (b".nv.merc.global".as_slice(), 1u32),
            (b".nv.merc.nv.constant4".as_slice(), 1u32),
            (b".nv.capmerc.nv.global".as_slice(), 1u32),
        ] {
            let data = if kind == SHT_NOBITS { vec![] } else { vec![1u8; 8] };
            let img = state_fixture_cubin(
                &[(name, kind, SHF_ALLOC | SHF_WRITE, 8, data)],
                SHT_SYMTAB,
                &[(b"kern", 0x12, 4, 16)],
            );
            assert!(
                has_module_state_sections(&img).unwrap(),
                "expected state detection for {}",
                String::from_utf8_lossy(name)
            );
        }

        // Standard and SHT_CUDA_MERC_SYMTAB object symbols referencing a zero-size state section
        // must still be caught via the symbol table pass, while non-object / zero-size / param-bank
        // symbols must not false-positive.
        for symtab_kind in [SHT_SYMTAB, SHT_CUDA_MERC_SYMTAB] {
            let with_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"state_sym", 0x11, 5, 8)],
            );
            assert!(
                has_module_state_sections(&with_obj).unwrap(),
                "expected symbol-pass detection for symtab_kind={symtab_kind:#x}"
            );

            let zero_size_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"empty_sym", 0x11, 5, 0)],
            );
            assert!(!has_module_state_sections(&zero_size_obj).unwrap());

            let func_sym = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"not_object", 0x12, 5, 8)],
            );
            assert!(!has_module_state_sections(&func_sym).unwrap());

            let param_bank_obj = state_fixture_cubin(
                &[(b".nv.constant0.kern", 1, SHF_ALLOC, 32, vec![0; 32])],
                symtab_kind,
                &[(b"param_entry", 0x11, 5, 8)],
            );
            assert!(!has_module_state_sections(&param_bank_obj).unwrap());
        }

        assert!(has_module_state_sections(b"not-an-elf").is_err());
    }

    /// Build a minimal EM_CUDA ELF64 cubin with configurable e_type, e_flags, extra sections,
    /// and global FUNC symbols for deterministic consolidation unit tests.
    fn consolidation_fixture_cubin(
        e_type: u16,
        sm_arch: u32,
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        func_symbols: &[&str],
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut add_shstr = |s: &[u8]| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s);
            shstrtab.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        let sh_shstrtab = add_shstr(b".shstrtab");
        let sh_strtab = add_shstr(b".strtab");
        let sh_symtab = add_shstr(b".symtab");
        let sh_nvinfo = add_shstr(b".nv.info");
        let mut text_sections: Vec<(u32, u32, usize)> = Vec::new();
        for &sym in func_symbols {
            let sec_name = format!(".text.{sym}");
            let name_off = add_shstr(sec_name.as_bytes());
            let sym_off = add_str(sym.as_bytes());
            text_sections.push((name_off, sym_off, 16));
        }
        let mut extra_name_offs = Vec::new();
        for &(name, _, _, _, _) in extra_sections {
            extra_name_offs.push(add_shstr(name));
        }

        // Section indices: 0=null, 1=.shstrtab, 2=.strtab, 3=.symtab, 4..=4+funcs-1=.text.*,
        // 4+funcs=.nv.info, rest=extra. Every function gets a zero minimum stack record so Helios
        // stack analysis bounds it at 0 bytes.
        let mut symtab = vec![0u8; 24];
        let mut nvinfo = Vec::new();
        for (idx, &(_, sym_off, size)) in text_sections.iter().enumerate() {
            nvinfo.extend_from_slice(&[4, EIATTR_MIN_STACK_SIZE, 8, 0]);
            nvinfo.extend_from_slice(&(1 + idx as u32).to_le_bytes());
            nvinfo.extend_from_slice(&0u32.to_le_bytes());
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, u64::from(sym_off), 4);
            sym[4] = (STB_GLOBAL << 4) | STT_FUNC;
            put(&mut sym, 6, (4 + idx) as u64, 2);
            put(&mut sym, 16, size as u64, 8);
            symtab.extend_from_slice(&sym);
        }

        let mut image = vec![0u8; 64];
        image[..6].copy_from_slice(b"\x7fELF\x02\x01");
        image[6] = 1;
        image[8] = 8; // CUDA 12/13 ABI version
        put(&mut image, 16, u64::from(e_type), 2);
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 20, 1, 4);
        let e_flags = 2 | ((sm_arch & 0xff) << 8);
        put(&mut image, 48, u64::from(e_flags), 4);
        put(&mut image, 52, 64, 2);
        put(&mut image, 58, 64, 2);

        let mut shdrs: Vec<(u32, u32, u64, usize, usize, u32, u32, u64, usize)> = vec![
            (0, 0, 0, 0, 0, 0, 0, 0, 0),
        ];
        let mut push_sec = |name: u32, kind: u32, flags: u64, link: u32, info: u32, align: u64, stride: usize, data: &[u8], nobits_size: usize| {
            let offset = if kind == SHT_NOBITS {
                image.len()
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                off
            };
            let size = if kind == SHT_NOBITS { nobits_size } else { data.len() };
            shdrs.push((name, kind, flags, offset, size, link, info, align, stride));
        };
        push_sec(sh_shstrtab, SHT_STRTAB, 0, 0, 0, 1, 0, &shstrtab, 0);
        push_sec(sh_strtab, SHT_STRTAB, 0, 0, 0, 1, 0, &strtab, 0);
        push_sec(sh_symtab, SHT_SYMTAB, 0, 2, 1, 8, 24, &symtab, 0);
        for &(name_off, _, size) in &text_sections {
            push_sec(name_off, 1, SHF_ALLOC | 4, 0, 0, 16, 0, &vec![0x90u8; size], 0);
        }
        push_sec(sh_nvinfo, SHT_CUDA_INFO, 0, 3, 0, 4, 0, &nvinfo, 0);
        for (&(_, kind, flags, size, ref data), &name_off) in extra_sections.iter().zip(&extra_name_offs) {
            push_sec(name_off, kind, flags, 0, 0, 8, 0, data, size);
        }

        let shoff = image.len();
        for (name, kind, flags, offset, size, link, info, align, stride) in &shdrs {
            let mut sh = [0u8; 64];
            put(&mut sh, 0, u64::from(*name), 4);
            put(&mut sh, 4, u64::from(*kind), 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, *offset as u64, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, u64::from(*link), 4);
            put(&mut sh, 44, u64::from(*info), 4);
            put(&mut sh, 48, *align, 8);
            put(&mut sh, 56, *stride as u64, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 60, shdrs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn prepare_for_link(image: &[u8]) -> ExportResult<Vec<u8>> {
        let info = inspect_for_consolidation(image)?;
        prepare_relocatable_cubin(image, &info)
    }

    /// Assert that Helios core loading statically bounds every exported function in the module
    /// its `wire::Function` names.
    fn assert_helios_bounds_every_function(
        modules: &BTreeMap<String, Arc<[u8]>>,
        functions: &[wire::Function],
    ) {
        for function in functions {
            let image = modules.get(&function.module).unwrap();
            let needs = helios_core::runtime_core::cubin_kernel_stack_needs(image).unwrap();
            assert!(
                matches!(needs.get(&function.symbol), Some(Some(_))),
                "Helios must bound {} in {}",
                function.symbol,
                function.module
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvjitlink_candidates_name_existing_override_files_before_ambient_locations() {
        let root = tempfile::tempdir().unwrap();
        let touch = |relative: &str| {
            let path = root.path().join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"").unwrap();
            path
        };
        let preloaded = touch("preload/libnvJitLink.so.13");
        touch("preload/libcudart.so.13");
        let wheel_lib = touch("wheel/lib/libnvJitLink.so.13");
        let unversioned = touch("search/libnvJitLink.so");
        let legacy = touch("search/libnvJitLink.so.12");
        let toolkit_lib64 = touch("toolkit/lib64/libnvJitLink.so.13");
        let toolkit_target = touch("toolkit/targets/x86_64-linux/lib/libnvJitLink.so");
        let path_lib = touch("path/libnvJitLink.so.13");
        let mapped = touch("mapped/libnvJitLink.so.13");

        let preload = format!(
            "{} {}:{}:{}",
            root.path().join("preload/libcudart.so.13").display(),
            root.path().join("missing/libnvJitLink.so.13").display(),
            preloaded.display(),
            wheel_lib.display(),
        );
        let search_path = std::env::join_paths([
            root.path().join("wheel/lib"),
            root.path().join("missing"),
            root.path().join("search"),
        ])
        .unwrap();
        // The preload entries are kept in order and a file reached again through the search
        // path is listed once; missing files and other libraries are skipped.
        assert_eq!(
            explicit_nvjitlink_candidates(Some(OsStr::new(&preload)), Some(&search_path), &[]),
            vec![preloaded, wheel_lib, unversioned, legacy]
        );
        assert!(explicit_nvjitlink_candidates(None, None, &[]).is_empty());

        let loaded = [mapped.clone(), toolkit_lib64.clone()];
        // Ambient search-path directories (Windows `PATH`) follow the toolkit roots, so a
        // library they hold competes on version and wins ties only after the toolkit's.
        let ambient_path =
            std::env::join_paths([root.path().join("path"), root.path().join("toolkit/lib64")])
                .unwrap();
        let mut expected = vec![toolkit_lib64, toolkit_target, path_lib, mapped];
        expected.extend(
            ["/usr/local/cuda/lib64/libnvJitLink.so", "/opt/cuda/lib64/libnvJitLink.so"]
                .map(PathBuf::from)
                .into_iter()
                .filter(|path| path.is_file()),
        );
        expected.extend(NVJITLINK_FILE_NAMES.map(PathBuf::from));
        assert_eq!(
            ambient_nvjitlink_candidates(
                &[root.path().join("toolkit")],
                Some(&ambient_path),
                &loaded,
            ),
            expected
        );
    }

    #[cfg(unix)]
    #[test]
    fn empty_library_path_components_preserve_explicit_files_and_search_order() {
        let preload = Path::new("libnvJitLink.so.13.5");
        assert!(
            search_path_files(Some(OsStr::new("")), &NVJITLINK_FILE_NAMES)
                .next()
                .is_none()
        );
        for (search, position) in [(":other", 0), ("other:", 1), ("a::b", 1)] {
            let path = Some(OsStr::new(search));
            let mut files = search_path_files(path, &NVJITLINK_FILE_NAMES);
            assert_eq!(
                files.nth(position * NVJITLINK_FILE_NAMES.len()),
                Some(PathBuf::from("./libnvJitLink.so"))
            );
            assert_eq!(
                search_path_files(path, &[preload]).nth(position),
                Some(PathBuf::from("./libnvJitLink.so.13.5"))
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn preload_basename_precedes_other_linker_versions_in_the_search_path() {
        let search = tempfile::tempdir().unwrap();
        let name = "libnvJitLink.so.12";
        let legacy = search.path().join(name);
        let newer = search.path().join("libnvJitLink.so.13");
        std::fs::write(&legacy, []).unwrap();
        std::fs::write(&newer, []).unwrap();
        let candidates = |loaded: &[PathBuf]| {
            explicit_nvjitlink_candidates(
                Some(OsStr::new(name)),
                Some(search.path().as_os_str()),
                loaded,
            )
        };
        assert_eq!(candidates(&[]), [legacy.clone(), newer.clone()]);
        assert_eq!(
            candidates(&[newer.clone(), legacy.clone()]),
            [legacy.clone(), newer.clone()]
        );

        // The loader resolved the preload through a symlink before the search path changed.
        let loaded = tempfile::tempdir().unwrap();
        let target = loaded
            .path()
            .canonicalize()
            .unwrap()
            .join("libnvJitLink.so.12.9");
        std::fs::write(&target, []).unwrap();
        std::os::unix::fs::symlink(&target, loaded.path().join(name)).unwrap();
        assert_eq!(
            candidates(std::slice::from_ref(&target)),
            [target, newer, legacy]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn preload_basename_uses_loader_order_for_identically_named_libraries() {
        let root = tempfile::tempdir().unwrap();
        let name = OsStr::new("libnvJitLink.so.13");
        let mut loaded = ["z-preload", "a-wheel"].map(|dir| {
            let dir = root.path().join(dir);
            std::fs::create_dir(&dir).unwrap();
            let file = dir.join(name);
            std::fs::write(&file, []).unwrap();
            file
        });
        // The later import can have a lower address and sort first by path.
        for _ in 0..2 {
            let paths = explicit_nvjitlink_candidates(Some(name), None, &loaded);
            assert_eq!(paths, loaded[..1]);
            loaded.reverse();
        }
    }

    #[test]
    fn nvjitlink_selection_prefers_the_highest_reported_version() {
        let highest_version_index = |versions: &[Option<(u32, u32)>]| {
            highest_version(0..versions.len(), |&index| versions[index])
        };
        assert_eq!(highest_version_index(&[]), None);
        assert_eq!(highest_version_index(&[None, None]), Some(0));
        assert_eq!(
            highest_version_index(&[Some((13, 2)), None, Some((13, 5)), Some((12, 9))]),
            Some(2)
        );
        // Equal versions keep discovery order, and minor versions compare numerically.
        assert_eq!(
            highest_version_index(&[Some((13, 10)), Some((13, 5)), Some((13, 10))]),
            Some(0)
        );
        assert_eq!(highest_version_index(&[None, Some((12, 0))]), Some(1));

        // Only the winner so far may still hold a handle when the next library opens.
        let handles = Arc::new(());
        let candidates = [2, 5, 4, 3].into_iter().map(|minor| {
            assert!(Arc::strong_count(&handles) <= 2);
            (minor, Arc::clone(&handles))
        });
        let best = highest_version(candidates, |(minor, _)| Some((13, *minor))).unwrap();
        assert_eq!(best.0, 5);
    }

    pub(crate) struct FixedLinker(pub(crate) Vec<u8>);

    impl CubinLinker for FixedLinker {
        fn label(&self) -> String {
            "fixed test linker".to_owned()
        }

        fn link_cubins(&self, _arch: &str, _inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
            Ok(self.0.clone())
        }
    }

    pub(crate) fn two_module_fixture(
        in_a: Vec<u8>,
        in_b: Vec<u8>,
    ) -> (Vec<String>, BTreeMap<String, Arc<[u8]>>, Vec<Kernel>, Vec<wire::Function>) {
        let discovered = vec!["m0".to_owned(), "m1".to_owned()];
        let modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(in_a)),
            ("m1".to_owned(), Arc::from(in_b)),
        ]);
        let kernels = vec![
            Kernel { function: 1, module: "m0".into(), arguments: vec![] },
            Kernel { function: 2, module: "m1".into(), arguments: vec![] },
        ];
        let functions = vec![
            wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
            wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
        ];
        (discovered, modules, kernels, functions)
    }

    fn shared_graph(functions: &[wire::Function]) -> [wire::GraphIndex; 1] {
        [wire::GraphIndex {
            name: "decode".into(),
            functions: (0..functions.len() as u64).collect(),
            ..Default::default()
        }]
    }

    #[test]
    fn invalid_graph_function_id_reports_failure_before_remapping() {
        let (discovered, mut modules, mut kernels, mut functions) =
            two_module_fixture(executable(&["ka"]), executable(&["kb"]));
        let originals = modules.clone();
        for id in [2, u64::MAX] {
            let mut graphs = shared_graph(&functions);
            graphs[0].functions.push(id);
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &graphs,
                &mut functions,
                &FixedLinker(executable(&["ka", "kb"])),
            );
            assert!(
                stats
                    .first_failure
                    .unwrap()
                    .contains(&format!("graph 0 references function ID {id}"))
            );
            assert_eq!(modules, originals);
            for (i, name) in discovered.iter().enumerate() {
                assert_eq!(&functions[i].module, name);
                assert_eq!(&kernels[i].module, name);
            }
        }
    }

    #[test]
    fn consolidation_preserves_tuning_unload_and_batch_selection() {
        let graph = |name: &str, functions: Vec<u64>| wire::GraphIndex {
            name: name.into(),
            functions,
            ..Default::default()
        };
        for graphs in [
            [graph("startup-tuning", vec![0]), graph("decode-1", vec![1])],
            [graph("decode-1", vec![0]), graph("decode-8", vec![0, 1])],
        ] {
            let (discovered, mut modules, mut kernels, mut functions) =
                two_module_fixture(executable(&["ka"]), executable(&["kb"]));
            let originals = modules.clone();
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &graphs,
                &mut functions,
                &FixedLinker(executable(&["ka", "kb"])),
            );
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (2, 2));
            assert_eq!(modules, originals);
            for (i, name) in discovered.iter().enumerate() {
                assert_eq!(&functions[i].module, name);
                assert_eq!(&kernels[i].module, name);
            }
        }
    }

    struct MockMergeLinker {
        fail_on_symbol: Option<String>,
        drop_symbol: Option<String>,
    }

    impl CubinLinker for MockMergeLinker {
        fn label(&self) -> String {
            "merging test linker".to_owned()
        }

        fn link_cubins(&self, _arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
            let mut all_syms = Vec::new();
            let mut sm = 120u32;
            for &(_, data) in inputs {
                let info = inspect_for_consolidation(data)?;
                // Verify prepare_relocatable_cubin converted ET_EXEC -> ET_REL.
                assert_eq!(info.e_type, ET_REL);
                if let Some(s) = info.sm_arch {
                    sm = s;
                }
                for sym in info.defined_global_functions {
                    if self.fail_on_symbol.as_deref() == Some(sym.as_str()) {
                        return Err(invalid("simulated linker failure"));
                    }
                    if self.drop_symbol.as_deref() != Some(sym.as_str()) {
                        all_syms.push(sym);
                    }
                }
            }
            let refs: Vec<&str> = all_syms.iter().map(String::as_str).collect();
            Ok(consolidation_fixture_cubin(ET_EXEC, sm, &[], &refs))
        }
    }

    #[test]
    fn consolidate_stateless_modules_links_stateless_and_preserves_stateful_and_explicit() {
        let m0 = executable(&["kern_a"]);
        let m1 = executable(&["kern_b"]);
        // Colliding global symbol `kern_a` must split into a separate bucket instead of colliding.
        let m2_collide = executable(&["kern_a"]);
        let m3 = executable(&["kern_c"]);
        // Stateful module with .nv.global must remain standalone.
        let m_stateful = consolidation_fixture_cubin(
            ET_EXEC,
            120,
            &[(b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 16, vec![])],
            &["kern_stateful"],
        );
        // Explicit non-discovered module must remain standalone.
        let m_explicit = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_explicit"]);

        let discovered = vec![
            "mod-0".to_owned(),
            "mod-1".to_owned(),
            "mod-2".to_owned(),
            "mod-3".to_owned(),
            "mod-stateful".to_owned(),
        ];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("mod-0".to_owned(), Arc::from(m0)),
            ("mod-1".to_owned(), Arc::from(m1)),
            ("mod-2".to_owned(), Arc::from(m2_collide)),
            ("mod-3".to_owned(), Arc::from(m3)),
            ("mod-stateful".to_owned(), Arc::from(m_stateful)),
            ("explicit-mod".to_owned(), Arc::from(m_explicit)),
        ]);
        let mut kernels = vec![
            Kernel { function: 1, module: "mod-0".into(), arguments: vec![] },
            Kernel { function: 2, module: "mod-1".into(), arguments: vec![] },
            Kernel { function: 3, module: "mod-2".into(), arguments: vec![] },
            Kernel { function: 4, module: "mod-3".into(), arguments: vec![] },
            Kernel { function: 5, module: "mod-stateful".into(), arguments: vec![] },
            Kernel { function: 6, module: "explicit-mod".into(), arguments: vec![] },
        ];
        let mut functions: Vec<wire::Function> = [
            ("mod-0", "kern_a"),
            ("mod-1", "kern_b"),
            ("mod-2", "kern_a"),
            ("mod-3", "kern_c"),
            ("mod-stateful", "kern_stateful"),
            ("explicit-mod", "kern_explicit"),
        ]
        .into_iter()
        .map(|(m, s)| wire::Function {
            module: m.into(),
            symbol: s.into(),
            parameter_sizes: vec![],
            attributes: vec![],
        })
        .collect();

        let linker = MockMergeLinker {
            fail_on_symbol: None,
            drop_symbol: None,
        };
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &linker,
        );

        // mod-0, mod-1, mod-3 pack into one fat cubin (kern_a, kern_b, kern_c);
        // mod-2 (colliding kern_a) stays standalone (bucket of 1 < min_modules_to_link=2);
        // mod-stateful and explicit-mod stay standalone.
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 4,
                consolidated_modules: 3,
                fat_cubins: 1,
                singleton_modules: 1,
                ..ConsolidationStats::default()
            }
        );
        assert!(modules.contains_key("fat-cubin-sm120-0"));
        assert!(modules.contains_key("mod-2"));
        assert!(modules.contains_key("mod-stateful"));
        assert!(modules.contains_key("explicit-mod"));
        assert!(!modules.contains_key("mod-0"));
        assert!(!modules.contains_key("mod-1"));
        assert!(!modules.contains_key("mod-3"));

        // kernels and functions must stay remapped identically.
        for (k, f) in kernels.iter().zip(&functions) {
            assert_eq!(k.module, f.module);
        }
        assert_eq!(functions[0].module, "fat-cubin-sm120-0");
        assert_eq!(functions[1].module, "fat-cubin-sm120-0");
        assert_eq!(functions[2].module, "mod-2");
        assert_eq!(functions[3].module, "fat-cubin-sm120-0");
        assert_eq!(functions[4].module, "mod-stateful");
        assert_eq!(functions[5].module, "explicit-mod");
    }

    #[test]
    fn consolidate_stateless_modules_falls_back_cleanly_on_linker_or_verification_failure() {
        for (linker, failure) in [
            (
                MockMergeLinker {
                    fail_on_symbol: Some("kern_b".into()),
                    drop_symbol: None,
                },
                "sm_120: simulated linker failure; sm_120a: simulated linker failure",
            ),
            (
                MockMergeLinker {
                    fail_on_symbol: None,
                    drop_symbol: Some("kern_b".into()),
                },
                "sm_120: kernel kern_b of m1 is not defined; \
                 sm_120a: kernel kern_b of m1 is not defined",
            ),
        ] {
            let discovered = vec!["m0".to_owned(), "m1".to_owned()];
            let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
                ("m0".to_owned(), Arc::from(consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_a"]))),
                ("m1".to_owned(), Arc::from(consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_b"]))),
            ]);
            let mut kernels = vec![
                Kernel { function: 1, module: "m0".into(), arguments: vec![] },
                Kernel { function: 2, module: "m1".into(), arguments: vec![] },
            ];
            let mut functions = vec![
                wire::Function { module: "m0".into(), symbol: "kern_a".into(), parameter_sizes: vec![], attributes: vec![] },
                wire::Function { module: "m1".into(), symbol: "kern_b".into(), parameter_sizes: vec![], attributes: vec![] },
            ];
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &linker,
            );
            assert_eq!(
                stats,
                ConsolidationStats {
                    eligible_modules: 2,
                    fallback_modules: 2,
                    failed_buckets: 1,
                    first_failure: Some(failure.to_owned()),
                    ..ConsolidationStats::default()
                }
            );
            assert!(modules.contains_key("m0"));
            assert!(modules.contains_key("m1"));
            assert_eq!(functions[0].module, "m0");
            assert_eq!(functions[1].module, "m1");
        }
        let long = format!("first\n\n  second {}", "x".repeat(MAX_FAILURE_CHARS));
        let concise = concise_failure(&long);
        assert!(concise.starts_with("first second x"));
        assert_eq!(concise.chars().count(), MAX_FAILURE_CHARS + 1);
        assert!(concise.ends_with('…'));
    }

    #[allow(clippy::too_many_arguments)]
    fn rich_cubin_fixture(
        e_type: u16,
        e_flags: u32,
        funcs: &[(&str, Option<u64>, Option<(u32, u32, u32)>)],
        extra_secs: &[(&str, u32, u64, &[u8], u64)],
        extra_syms: &[(&str, u8, u16, u64, u64)],
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut strtab = vec![0u8];
        let add_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
            let off = buf.len() as u32;
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            off
        };

        struct SecSpec {
            name_off: u32,
            kind: u32,
            flags: u64,
            link: u32,
            info: u32,
            entsize: u64,
            size_override: Option<u64>,
            data: Vec<u8>,
        }
        let mut secs: Vec<SecSpec> = Vec::new();
        // 0: NULL
        secs.push(SecSpec {
            name_off: 0,
            kind: 0,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 1: .shstrtab (filled later)
        let shstr_name = add_str(&mut shstrtab, ".shstrtab");
        secs.push(SecSpec {
            name_off: shstr_name,
            kind: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 2: .strtab (filled later)
        let str_name = add_str(&mut shstrtab, ".strtab");
        secs.push(SecSpec {
            name_off: str_name,
            kind: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 3: .symtab (filled later)
        let sym_name = add_str(&mut shstrtab, ".symtab");
        secs.push(SecSpec {
            name_off: sym_name,
            kind: SHT_SYMTAB,
            flags: 0,
            link: 2,
            info: 1,
            entsize: 24,
            size_override: None,
            data: vec![],
        });

        let mut symtab = vec![0u8; 24]; // null symbol
        let mut nvinfo = Vec::<u8>::new();
        let push_sym = |symtab: &mut Vec<u8>,
                        strtab: &mut Vec<u8>,
                        name: &str,
                        info: u8,
                        shndx: u16,
                        val: u64,
                        size: u64|
         -> u32 {
            let sym_idx = (symtab.len() / 24) as u32;
            let noff = add_str(strtab, name);
            let mut entry = vec![0u8; 24];
            put(&mut entry, 0, u64::from(noff), 4);
            entry[4] = info;
            put(&mut entry, 6, u64::from(shndx), 2);
            put(&mut entry, 8, val, 8);
            put(&mut entry, 16, size, 8);
            symtab.extend_from_slice(&entry);
            sym_idx
        };

        for &(fn_name, shared_sz, info_tuple) in funcs {
            let text_idx = secs.len() as u16;
            let tname = add_str(&mut shstrtab, &format!(".text.{fn_name}"));
            secs.push(SecSpec {
                name_off: tname,
                kind: SHT_PROGBITS,
                flags: 0x6,
                link: 0,
                info: 0,
                entsize: 0,
                size_override: None,
                data: vec![0u8; 16],
            });
            let sym_idx = push_sym(
                &mut symtab,
                &mut strtab,
                fn_name,
                (STB_GLOBAL << 4) | STT_FUNC,
                text_idx,
                0,
                16,
            );
            if let Some(sh_sz) = shared_sz {
                let sname = add_str(&mut shstrtab, &format!(".nv.shared.{fn_name}"));
                secs.push(SecSpec {
                    name_off: sname,
                    kind: SHT_NOBITS,
                    flags: 0x43,
                    link: 0,
                    info: u32::from(text_idx),
                    entsize: 0,
                    size_override: Some(sh_sz),
                    data: vec![],
                });
            }
            if let Some((frame, min_s, regs)) = info_tuple {
                for (attr, val) in [
                    (EIATTR_FRAME_SIZE, frame),
                    (EIATTR_MIN_STACK_SIZE, min_s),
                    (EIATTR_REGCOUNT, regs),
                ] {
                    nvinfo.extend_from_slice(&[4, attr, 8, 0]);
                    nvinfo.extend_from_slice(&sym_idx.to_le_bytes());
                    nvinfo.extend_from_slice(&val.to_le_bytes());
                }
            }
        }

        if !nvinfo.is_empty() {
            let iname = add_str(&mut shstrtab, ".nv.info");
            secs.push(SecSpec {
                name_off: iname,
                kind: SHT_CUDA_INFO,
                flags: 0,
                link: 3,
                info: 0,
                entsize: 0,
                size_override: None,
                data: nvinfo,
            });
        }

        for &(sec_name, kind, flags, data, size_ov) in extra_secs {
            let n = add_str(&mut shstrtab, sec_name);
            secs.push(SecSpec {
                name_off: n,
                kind,
                flags,
                link: if kind == SHT_CUDA_MERC_SYMTAB { 2 } else { 0 },
                info: 0,
                entsize: if kind == SHT_CUDA_MERC_SYMTAB { 24 } else { 0 },
                size_override: (kind == SHT_NOBITS).then_some(size_ov),
                data: data.to_vec(),
            });
        }

        for &(sname, info, shndx, val, size) in extra_syms {
            push_sym(&mut symtab, &mut strtab, sname, info, shndx, val, size);
        }

        secs[1].data = shstrtab;
        secs[2].data = strtab;
        secs[3].data = symtab;

        let mut img = vec![0u8; 64];
        img[0..4].copy_from_slice(b"\x7fELF");
        img[4] = 2;
        img[5] = 1;
        img[6] = 1;
        img[8] = 8; // CUDA ABI v8 -> sm in (e_flags >> 8) & 0xff
        put(&mut img, 16, u64::from(e_type), 2);
        put(&mut img, 18, EM_CUDA, 2);
        put(&mut img, 20, 1, 4);
        put(&mut img, 48, u64::from(e_flags), 4);
        put(&mut img, 52, 64, 2);
        put(&mut img, 58, 64, 2);
        put(&mut img, 60, secs.len() as u64, 2);
        put(&mut img, 62, 1, 2);

        let mut shdrs = Vec::new();
        for s in &secs {
            let off = if s.kind == 0 || s.kind == SHT_NOBITS {
                0usize
            } else {
                while img.len() % 8 != 0 {
                    img.push(0);
                }
                let o = img.len();
                img.extend_from_slice(&s.data);
                o
            };
            let sz = s.size_override.unwrap_or(s.data.len() as u64);
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, u64::from(s.name_off), 4);
            put(&mut sh, 4, u64::from(s.kind), 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 24, off as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, u64::from(s.link), 4);
            put(&mut sh, 44, u64::from(s.info), 4);
            put(&mut sh, 48, 8, 8);
            put(&mut sh, 56, s.entsize, 8);
            shdrs.extend_from_slice(&sh);
        }
        while img.len() % 8 != 0 {
            img.push(0);
        }
        let shoff = img.len() as u64;
        img.extend_from_slice(&shdrs);
        put(&mut img, 40, shoff, 8);
        img
    }

    #[test]
    fn prepare_relocatable_subtracts_reserved_smem_cap_and_rejects_unsafe_layouts() {
        let e_flags = 0x0000_7802; // sm_120
        let img = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_smem", Some(0x440), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        let rel = prepare_for_link(&img).unwrap();
        let rel_info = inspect_for_consolidation(&rel).unwrap();
        assert_eq!(rel_info.e_type, ET_REL);
        assert_eq!(rel_info.sass["k_smem"].shared_size, Some(0x40));

        // Underflow (.nv.shared < .nv.reservedSmem.cap) must fail closed.
        let underflow = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_bad", Some(0x200), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        assert!(prepare_for_link(&underflow).is_err());

        // A second conversion must not subtract the reserved shared memory twice.
        assert!(prepare_for_link(&rel).is_err());
        let stack_exec = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_frame", None, Some((0x100, 0x100, 24)))],
            &[],
            &[],
        );
        assert!(prepare_for_link(&stack_exec).is_err());

        // A Mercury flag or a Mercury symbol table without finalized code precludes relinking.
        let merc_flag = rich_cubin_fixture(
            ET_EXEC,
            e_flags | EF_CUDA_MERCURY,
            &[("k_merc", None, Some((0, 0, 10)))],
            &[],
            &[],
        );
        assert!(prepare_for_link(&merc_flag).is_err());
        let merc_symtab = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[],
            &[(".nv.merc.symtab", SHT_CUDA_MERC_SYMTAB, SHF_CUDA_MERCURY, &[0u8; 24], 0)],
            &[],
        );
        assert!(prepare_for_link(&merc_symtab).is_err());

        // Legacy ABI (< 8) sm_89 cubin with virtual-arch bit 0x10000 in e_flags MUST NOT be
        // misclassified as pure Mercury.
        let mut legacy_sm89 = rich_cubin_fixture(
            ET_EXEC,
            0x0001_0059, // sm_89 with bit 16 set in legacy e_flags
            &[("k_sm89", None, Some((0, 0, 16)))],
            &[],
            &[],
        );
        legacy_sm89[8] = 7; // abi_version < 8
        let sm89_info = inspect_for_consolidation(&legacy_sm89).unwrap();
        assert_eq!(sm89_info.sm_arch, Some(89));
        assert!(!sm89_info.is_pure_mercury());
        assert!(prepare_for_link(&legacy_sm89).is_ok());
    }

    fn assert_pair_stays_standalone(a: Vec<u8>, b: Vec<u8>, linked: Vec<u8>) -> ConsolidationStats {
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(a, b);
        let original = modules.clone();
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &FixedLinker(linked),
        );
        assert_eq!(modules, original);
        for (i, name) in discovered.iter().enumerate() {
            assert_eq!(&kernels[i].module, name);
            assert_eq!(&functions[i].module, name);
        }
        stats
    }

    /// The Mercury table puts the reserved symbol first, so its function indices differ from
    /// the standard table. The linker can omit a zero-byte reserved section.
    fn capmerc_fixture(names: &[&str], reserved: Option<u64>) -> Vec<u8> {
        capmerc_with_parameters(names, reserved, None)
    }

    fn capmerc_with_parameters(
        names: &[&str],
        reserved: Option<u64>,
        parameters: Option<(&str, &[u8])>,
    ) -> Vec<u8> {
        let funcs: Vec<_> = names
            .iter()
            .map(|&n| (n, Some(0x440), Some((0, 0, 12))))
            .collect();
        let mut global = Vec::new();
        let mut sections = vec![
            (
                ".nv.merc.symtab".to_owned(),
                SHT_CUDA_MERC_SYMTAB,
                vec![0; 24 * (2 + names.len() * 2)],
                0,
            ),
            (".nv.merc.nv.info".to_owned(), SHT_CUDA_MERC_INFO, vec![], 0),
            (
                ".nv.merc.nv.callgraph".to_owned(),
                SHT_CUDA_MERC_CALLGRAPH,
                (0..4).flat_map(|i| symbol_value(0, u32::MAX - i)).collect(),
                0,
            ),
            (
                ".nv.merc.debug_frame".to_owned(),
                SHT_PROGBITS,
                vec![1; 16],
                0,
            ),
            (
                ".nv.merc.rela.debug_frame".to_owned(),
                SHT_CUDA_MERC_RELA,
                vec![0; 24],
                0,
            ),
        ];
        let first_capsule = sections.len();
        for (i, name) in names.iter().enumerate() {
            let symbol = 2 + i as u32;
            for attr in [
                EIATTR_FRAME_SIZE,
                EIATTR_MIN_STACK_SIZE,
                EIATTR_MAX_STACK_SIZE,
                EIATTR_REGCOUNT,
            ] {
                let value = if attr == EIATTR_REGCOUNT { 8 } else { 0 };
                global.extend(sval_records(&[(attr, &symbol_value(symbol, value))]));
            }
            let mut capsule = vec![0; 16];
            put(&mut capsule, 0, (4 + 2 * i) as u64, 4);
            let mut attrs = sval_records(&[
                (EIATTR_CRS_STACK_SIZE, &0u32.to_le_bytes()),
                (EIATTR_EXTERNS, &symbol.to_le_bytes()),
            ]);
            if let Some((kernel, records)) = parameters
                && kernel == *name
            {
                attrs.extend_from_slice(records);
            }
            let mut relocs = vec![0; 48];
            put(&mut relocs, 12, u64::from(symbol), 4);
            put(&mut relocs, 36, u64::from(symbol) + names.len() as u64, 4);
            sections.extend([
                (
                    format!(".nv.capmerc.text.{name}"),
                    SHT_CUDA_CAPMERC_TEXT,
                    capsule,
                    0,
                ),
                (
                    format!(".nv.merc.nv.info.{name}"),
                    SHT_CUDA_MERC_INFO,
                    attrs,
                    0,
                ),
                (
                    format!(".nv.merc.rela.text.{name}"),
                    SHT_CUDA_MERC_RELA,
                    relocs,
                    0,
                ),
                (
                    format!(".nv.merc.nv.shared.{name}"),
                    SHT_NOBITS,
                    vec![],
                    0x440,
                ),
            ]);
        }
        sections[1].2 = global;
        if let Some(size) = reserved {
            sections.push((
                ".nv.merc.nv.shared.reserved.0".to_owned(),
                SHT_NOBITS,
                vec![],
                size,
            ));
        }
        let mut extras: Vec<_> = sections
            .iter()
            .map(|(name, kind, data, size)| {
                (
                    name.as_str(),
                    *kind,
                    SHF_CUDA_MERCURY,
                    data.as_slice(),
                    *size,
                )
            })
            .collect();
        let info_name;
        if let Some((kernel, records)) = parameters {
            info_name = format!(".nv.info.{kernel}");
            extras.push((info_name.as_str(), SHT_CUDA_INFO, 0, records, 0));
        }
        let mut image = rich_cubin_fixture(
            ET_EXEC,
            0x7802,
            &funcs,
            &extras,
            &[(".nv.reservedSmem.cap", 0x21, 0, 0x400, 4)],
        );
        let elf = Elf::parse(&image).unwrap();
        let ms = 5 + 2 * names.len(); // null, string tables, symtab, text/shared pairs, .nv.info
        let shoff = elf.offset;
        let std = elf.sections[3].offset;
        let merc = elf.sections[ms].offset;
        let cap = std + 24 * (names.len() + 1);
        image.copy_within(cap..cap + 24, merc + 24);
        image.copy_within(std + 24..cap, merc + 48);
        for j in [1, 2, 4] {
            put(&mut image, shoff + (ms + j) * 64 + 40, ms as u64, 4);
        }
        put(&mut image, shoff + (ms + 4) * 64 + 44, (ms + 3) as u64, 4);
        for i in 0..names.len() {
            let capsule = ms + first_capsule + 4 * i;
            let symbol = merc + 24 * (2 + i);
            put(&mut image, symbol + 6, capsule as u64, 2);
            // The second relocation uses a section symbol for the kernel's standard shared memory.
            let shared = symbol + 24 * names.len();
            image[shared + 4] = 3;
            put(&mut image, shared + 6, (5 + 2 * i) as u64, 2);
            for j in 0..3 {
                let header = shoff + (capsule + j) * 64;
                put(&mut image, header + 40, ms as u64, 4);
                if j != 0 {
                    put(&mut image, header + 44, capsule as u64, 4);
                }
            }
        }
        image
    }

    fn section_offsets(image: &[u8], name: &str) -> (usize, usize) {
        let elf = Elf::parse(image).unwrap();
        let (si, s) = elf
            .sections
            .iter()
            .enumerate()
            .find(|(_, s)| elf.string(elf.names, s.name).unwrap() == name.as_bytes())
            .unwrap();
        (elf.offset + si * 64, s.offset)
    }

    #[test]
    fn capmerc_preserves_both_metadata_sets_across_symbol_and_section_remapping() {
        let a = capmerc_fixture(&["ka"], Some(0));
        let b = capmerc_fixture(&["kb"], Some(0));
        let output = capmerc_fixture(&["ka", "kb"], None);
        let rel = prepare_for_link(&a).unwrap();
        let info = inspect_for_consolidation(&rel).unwrap();
        assert_eq!(info.sass["ka"].shared_size, Some(64));
        assert_eq!(info.mercury.unwrap()["ka"].shared_size, Some(64));
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(a, b);
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &FixedLinker(output),
        );
        assert_eq!(
            (
                stats.eligible_modules,
                stats.consolidated_modules,
                stats.fat_cubins
            ),
            (2, 2, 1),
            "{stats:?}"
        );
        let linked = &modules["fat-cubin-sm120-0"];
        let info = inspect_for_consolidation(linked).unwrap();
        let mercury = info.mercury.unwrap();
        for name in ["ka", "kb"] {
            assert_eq!(info.sass[name].regcount, Some(12));
            assert_eq!(mercury[name].regcount, Some(8));
            assert_eq!(mercury[name].shared_size, Some(0x440));
            assert_eq!(mercury[name].crs_stack_size, Some(0));
        }
        for name in [".nv.merc.debug_frame", ".nv.merc.rela.debug_frame"] {
            let (header, _) = section_offsets(linked, name);
            assert_eq!(number(linked, header + 32, 8).unwrap(), 0);
        }
        assert_helios_bounds_every_function(&modules, &functions);
    }

    #[test]
    fn capmerc_rejects_invalid_tables_bindings_calls_and_stack_on_both_sides_of_link() {
        let valid = capmerc_fixture(&["ka", "kb"], None);
        let (ms, symbols) = section_offsets(&valid, ".nv.merc.symtab");
        let (std, _) = section_offsets(&valid, ".symtab");
        let (capsule, index) = section_offsets(&valid, ".nv.capmerc.text.ka");
        let (_, graph) = section_offsets(&valid, ".nv.merc.nv.callgraph");
        let (_, global) = section_offsets(&valid, ".nv.merc.nv.info");
        let (local_header, local) = section_offsets(&valid, ".nv.merc.nv.info.ka");
        let (rela, relocation) = section_offsets(&valid, ".nv.merc.rela.text.ka");
        let (debug, _) = section_offsets(&valid, ".nv.merc.debug_frame");
        let mut duplicate = valid.clone();
        duplicate.copy_within(ms..ms + 64, debug);
        assert!(
            inspect_for_consolidation(&duplicate)
                .unwrap()
                .has_invalid_symbol_layout
        );
        let sentinel = u64::from(UNBOUNDED_STACK_SENTINEL);
        for (offset, value, width) in [
            (48, u64::from(EF_CUDA_MERCURY | 0x7802), 4),
            (std + 40, 4, 4),
            (std + 56, 16, 8),
            (std + 32, 25, 8),
            (ms + 40, 1, 4),
            (ms + 56, 16, 8),
            (ms + 32, 25, 8),
            (symbols + 48 + 6, 4, 2),
            (symbols + 48 + 6, 999, 2),
            (symbols + 48 + 8, 8, 8),
            (index, 6, 4),
            (capsule + 32, 3, 8),
            (graph, 2 | (3 << 32), 8),
            (global + 8, 16, 4),
            (global + 20, 8, 4),
            (global + 32, sentinel, 4),
            (global + 4, 99, 4),
            (global + 2, 4, 2),
            (local + 4, 8, 4),
            (local + 4, sentinel, 4),
            (local + 12, 3, 4),
            (local_header + 32, 13, 8),
            (local_header + 40, 3, 4),
            (relocation + 12, 3, 4),
            (relocation + 12, 99, 4),
            (rela + 40, 3, 4),
        ] {
            let mut bad = valid.clone();
            put(&mut bad, offset, value, width);
            assert!(prepare_for_link(&bad).is_err(), "admitted edit at {offset}");
            let stats = assert_pair_stays_standalone(
                capmerc_fixture(&["ka"], Some(0)),
                capmerc_fixture(&["kb"], Some(0)),
                bad,
            );
            assert_eq!(
                (stats.failed_buckets, stats.fallback_modules),
                (1, 2),
                "offset {offset}"
            );
        }
    }

    #[test]
    fn capmerc_verification_rejects_lost_capsules_and_mercury_only_metadata_drift() {
        let valid = capmerc_fixture(&["ka", "kb"], None);
        let (_, global) = section_offsets(&valid, ".nv.merc.nv.info");
        let (local, _) = section_offsets(&valid, ".nv.merc.nv.info.ka");
        let (shared, _) = section_offsets(&valid, ".nv.merc.nv.shared.ka");
        let mut outputs = vec![rich_cubin_fixture(
            ET_EXEC,
            0x7802,
            &[
                ("ka", Some(0x440), Some((0, 0, 12))),
                ("kb", Some(0x440), Some((0, 0, 12))),
            ],
            &[],
            &[],
        )];
        for (offset, value) in [
            (global + 44, 12),
            (local + 32, 8),
            (local + 32, 0),
            (shared + 32, 0x480),
        ] {
            let mut output = valid.clone();
            put(&mut output, offset, value, 4);
            outputs.push(output);
        }
        for output in outputs {
            let stats = assert_pair_stays_standalone(
                capmerc_fixture(&["ka"], Some(0)),
                capmerc_fixture(&["kb"], Some(0)),
                output,
            );
            assert_eq!(stats.fallback_modules, 2);
            assert!(stats.first_failure.unwrap().contains("Mercury capsule"));
        }
    }

    #[test]
    fn linked_shared_memory_cannot_swap_kernel_owners() {
        let mut b = capmerc_fixture(&["kb"], None);
        let mut linked = capmerc_fixture(&["ka", "kb"], None);
        for prefix in [".nv.shared", ".nv.merc.nv.shared"] {
            for image in [&mut b, &mut linked] {
                let (header, _) = section_offsets(image, &format!("{prefix}.kb"));
                put(image, header + 32, 0x400, 8); // ka retains 0x440 bytes.
            }
        }
        let shoff = Elf::parse(&linked).unwrap().offset;
        for name in ["ka", "kb"] {
            let (capsule, _) = section_offsets(&linked, &format!(".nv.capmerc.text.{name}"));
            let (shared, _) = section_offsets(&linked, &format!(".nv.merc.nv.shared.{name}"));
            put(&mut linked, shared + 44, ((capsule - shoff) / 64) as u64, 4);
        }
        assert!(prepare_for_link(&linked).is_ok());
        for prefix in [".nv.shared", ".nv.merc.nv.shared"] {
            let mut swapped = linked.clone();
            let (ka, _) = section_offsets(&swapped, &format!("{prefix}.ka"));
            let (kb, _) = section_offsets(&swapped, &format!("{prefix}.kb"));
            let (first, second) = swapped.split_at_mut(kb + 44);
            first[ka + 44..ka + 48].swap_with_slice(&mut second[..4]);
            assert!(prepare_for_link(&swapped).is_err());
            let stats =
                assert_pair_stays_standalone(capmerc_fixture(&["ka"], None), b.clone(), swapped);
            assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            assert!(
                stats
                    .first_failure
                    .unwrap()
                    .contains("wrong function owner")
            );
        }
    }

    #[test]
    fn consolidation_checks_parameter_ordinals_against_capture_and_both_linked_tables() {
        // NVRTC lists the int at ordinal 1 before the pointer at ordinal 0. The linker can
        // emit the same two descriptors in ascending order.
        let pointer = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0xf5, 0x21, 0];
        let integer = [0, 0, 0, 0, 1, 0, 8, 0, 0, 0xf0, 0x11, 0];
        let ptr = (EIATTR_KPARAM_INFO, pointer.as_slice());
        let int = (EIATTR_KPARAM_INFO, integer.as_slice());
        let input =
            capmerc_with_parameters(&["ka"], None, Some(("ka", &sval_records(&[int, ptr]))));
        let linked = capmerc_with_parameters(
            &["ka", "kb"],
            None,
            Some(("ka", &sval_records(&[ptr, int]))),
        );
        let run = |a: Vec<u8>, captured: &[u64], output: Vec<u8>| {
            let (discovered, mut modules, mut kernels, mut functions) =
                two_module_fixture(a, capmerc_fixture(&["kb"], None));
            functions[0].parameter_sizes = captured.to_vec();
            let original = modules.clone();
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &FixedLinker(output),
            );
            if stats.fat_cubins == 0 {
                assert_eq!(modules, original);
                for (i, name) in discovered.iter().enumerate() {
                    assert_eq!(&kernels[i].module, name);
                    assert_eq!(&functions[i].module, name);
                }
            }
            stats
        };
        let stats = run(input.clone(), &[8, 4], linked.clone());
        assert_eq!(stats.consolidated_modules, 2, "{stats:?}");
        for captured in [&[4, 8][..], &[8], &[]] {
            let stats = run(input.clone(), captured, linked.clone());
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));
        }
        for section in [".nv.info.ka", ".nv.merc.nv.info.ka"] {
            let (header, data) = section_offsets(&linked, section);
            let size = number(&linked, header + 32, 8).unwrap();
            let last = data + size as usize - 16;
            for (offset, value, width) in [
                (header + 32, size - 16, 8), // Drop the last parameter, not the section.
                (last + 12, 0x21f000, 4),    // Change the int to eight bytes.
                (last + 10, 0, 2),           // Move the int onto the pointer's offset.
                (last + 8, 0, 2),            // Duplicate ordinal.
                (last + 8, 2, 2),            // Missing ordinal 1.
            ] {
                let mut bad = linked.clone();
                put(&mut bad, offset, value, width);
                let stats = run(input.clone(), &[8, 4], bad);
                assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            }
            let (header, data) = section_offsets(&input, section);
            let mut bad = input.clone();
            let end = data + number(&input, header + 32, 8).unwrap() as usize;
            put(&mut bad, end - 4, 0x11f500, 4);
            let stats = run(bad, &[8, 4], linked.clone());
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));
        }
    }

    #[test]
    fn capmerc_bucketing_distinguishes_reserved_sections_and_symbols() {
        let a = capmerc_fixture(&["ka"], Some(0));
        let mut different_symbol = capmerc_fixture(&["kb"], Some(0));
        let (_, table) = section_offsets(&different_symbol, ".nv.merc.symtab");
        put(&mut different_symbol, table + 24 + 8, 0, 8);
        let rel = prepare_for_link(&different_symbol).unwrap();
        let info = inspect_for_consolidation(&rel).unwrap();
        assert_eq!(info.sass["kb"].shared_size, Some(64));
        assert_eq!(info.mercury.unwrap()["kb"].shared_size, Some(0x440));
        for b in [different_symbol, capmerc_fixture(&["kb"], Some(64))] {
            let stats =
                assert_pair_stays_standalone(a.clone(), b, capmerc_fixture(&["ka", "kb"], None));
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (2, 2));
        }
    }

    #[test]
    fn unsupported_or_orphaned_mercury_sections_preclude_relinking() {
        // Each image also has finalized .text.ka and no Mercury bit in e_flags.
        for (name, kind, flags) in [
            (b".nv.capmerc.text.ka".as_slice(), SHT_PROGBITS, 0),
            (b".metadata", SHT_CUDA_CAPMERC_TEXT, 0),
            (b".nv.merc.nv.info.ka", SHT_PROGBITS, 0),
            (b".nv.merc.nv.prototype", SHT_CUDA_PROTOTYPE, 0),
            (b".nv.merc.unknown", SHT_PROGBITS, 0),
            (b".metadata", SHT_CUDA_MERC_CALLGRAPH, 0),
            (b".metadata", SHT_PROGBITS, SHF_CUDA_MERCURY),
        ] {
            let mercury = |symbols: &[&str]| {
                consolidation_fixture_cubin(
                    ET_EXEC,
                    120,
                    &[(name, kind, flags, 0, 4u32.to_le_bytes().to_vec())],
                    symbols,
                )
            };
            let input = mercury(&["ka"]);
            let error = prepare_for_link(&input).unwrap_err();
            assert!(error.to_string().contains("Mercury"));
            let stats =
                assert_pair_stays_standalone(input, executable(&["kb"]), executable(&["ka", "kb"]));
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));

            let stats = assert_pair_stays_standalone(
                executable(&["ka"]),
                executable(&["kb"]),
                mercury(&["ka", "kb"]),
            );
            assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            let failure = stats.first_failure.unwrap();
            assert!(
                failure.contains("Mercury") || failure.contains(".nv.prototype"),
                "{failure}"
            );
        }
    }

    #[test]
    fn relinking_rejects_defined_callees_but_allows_self_references() {
        // Both global functions have zero stack bounds. Only ka is a captured kernel.
        for (name, kind) in [
            (b".nv.info.ka".as_slice(), SHT_CUDA_INFO),
            (b".rel.text.ka", SHT_REL),
            (b".rela.text.ka", SHT_RELA),
        ] {
            let with_reference = |symbol: u32| {
                let data = if kind == SHT_CUDA_INFO {
                    sval_records(&[(EIATTR_EXTERNS, &symbol.to_le_bytes())])
                } else {
                    let mut relocation = vec![0; if kind == SHT_REL { 16 } else { 24 }];
                    put(&mut relocation, 8, (u64::from(symbol) << 32) | 1, 8);
                    relocation
                };
                let mut image = consolidation_fixture_cubin(
                    ET_EXEC,
                    120,
                    &[(name, kind, 0, 0, data)],
                    &["ka", "helper"],
                );
                let header = image.len() - 64;
                put(&mut image, header + 40, 3, 4); // .symtab
                put(&mut image, header + 44, 4, 4); // .text.ka
                image
            };
            assert!(prepare_for_link(&with_reference(1)).is_ok());
            let caller = with_reference(2);
            let needs = helios_core::runtime_core::cubin_kernel_stack_needs(&caller).unwrap();
            assert_eq!((needs["ka"], needs["helper"]), (Some(0), Some(0)));
            assert!(
                inspect_for_consolidation(&caller)
                    .unwrap()
                    .has_nonzero_stack_or_calls
            );
            let stats = assert_pair_stays_standalone(
                caller,
                executable(&["kb"]),
                executable(&["ka", "kb"]),
            );
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));
        }
    }

    #[test]
    fn mercury_rel_distinguishes_self_references_from_helper_dependencies() {
        let mut image = capmerc_fixture(&["ka", "kb"], None);
        let (header, data) = section_offsets(&image, ".nv.merc.rela.text.ka");
        put(&mut image, header + 4, u64::from(SHT_CUDA_MERC_REL), 4);
        put(&mut image, header + 32, 16, 8);
        put(&mut image, header + 56, 16, 8);
        assert!(
            !inspect_for_consolidation(&image)
                .unwrap()
                .has_nonzero_stack_or_calls
        );
        put(&mut image, data + 12, 3, 4);
        assert!(
            inspect_for_consolidation(&image)
                .unwrap()
                .has_nonzero_stack_or_calls
        );
        assert!(prepare_for_link(&image).is_err());
    }

    #[test]
    fn relocations_to_debug_targets_do_not_create_calls() {
        let mut image = capmerc_fixture(&["ka", "kb"], None);
        let (debug, _) = section_offsets(&image, ".nv.merc.debug_frame");
        let (rela, data) = section_offsets(&image, ".nv.merc.rela.text.ka");
        let debug_index = (debug - Elf::parse(&image).unwrap().offset) / 64;
        put(&mut image, rela + 44, debug_index as u64, 4);
        put(&mut image, data + 12, 3, 4); // kb, referenced from debug data
        let clean = strip_debug(&image).unwrap();
        assert_eq!(
            inspect_for_consolidation(&prepare_for_link(&clean).unwrap())
                .unwrap()
                .e_type,
            ET_REL
        );
    }

    #[test]
    fn weak_subroutines_are_not_entry_points_or_self_references() {
        let externs = sval_records(&[(EIATTR_EXTERNS, &1u32.to_le_bytes())]);
        let weak = (STB_WEAK << 4) | STT_FUNC;
        let mut image = rich_cubin_fixture(
            ET_EXEC,
            0x7802,
            &[("ka", None, Some((0, 0, 12)))],
            &[
                (".nv.info.ka", SHT_CUDA_INFO, 0, &externs, 0),
                (".rela.text.ka", SHT_RELA, 0, &[0; 24], 0),
            ],
            &[
                ("$__internal_helper", weak, 4, 8, 8),
                ("alias", weak, 4, 0, 8),
            ],
        );
        let (_, local) = section_offsets(&image, ".nv.info.ka");
        let (rela, data) = section_offsets(&image, ".rela.text.ka");
        put(&mut image, rela + 40, 3, 4); // .symtab
        put(&mut image, rela + 44, 4, 4); // .text.ka
        put(&mut image, data + 12, 1, 4); // ka
        let info = inspect_for_consolidation(&image).unwrap();
        assert_eq!(
            info.defined_global_functions,
            BTreeSet::from(["ka".to_owned()])
        );
        assert!(info.defined_global_symbols.contains("$__internal_helper"));
        assert!(info.validate_relink_input().is_ok());
        for symbol in [2, 3] {
            for reference in [local + 4, data + 12] {
                let mut caller = image.clone();
                put(&mut caller, reference, symbol, 4);
                assert!(prepare_for_link(&caller).is_err());
            }
        }
    }

    #[test]
    fn mercury_self_references_require_the_entry_offset() {
        let mut image = capmerc_fixture(&["ka"], None);
        let (_, table) = section_offsets(&image, ".nv.merc.symtab");
        let (_, local) = section_offsets(&image, ".nv.merc.nv.info.ka");
        let (rela, data) = section_offsets(&image, ".nv.merc.rela.text.ka");
        // Reuse the second relocation's symbol slot for a same-name subroutine at offset 8.
        put(&mut image, rela + 32, 24, 8);
        image.copy_within(table + 48..table + 72, table + 72);
        image[table + 72 + 4] = (STB_WEAK << 4) | STT_FUNC;
        put(&mut image, table + 72 + 8, 8, 8);
        assert!(prepare_for_link(&image).is_ok());
        for reference in [local + 12, data + 12] {
            let mut caller = image.clone();
            put(&mut caller, reference, 3, 4);
            assert!(prepare_for_link(&caller).is_err());
        }
    }

    #[test]
    fn required_symbols_must_resolve_to_their_own_executable_sections() {
        let image = executable(&["ka", "kb"]);
        let elf = Elf::parse(&image).unwrap();
        let ka_shndx = elf.sections[3].offset + 24 + 6;
        let mut non_executable = image.clone();
        put(&mut non_executable, elf.offset + 4 * 64 + 8, SHF_ALLOC, 8);
        let mut wrong_section = image.clone();
        put(&mut wrong_section, ka_shndx, 5, 2); // .text.kb
        let mut out_of_bounds = image.clone();
        put(&mut out_of_bounds, ka_shndx, elf.sections.len() as u64, 2);
        let mut offset_entry = image.clone();
        put(&mut offset_entry, ka_shndx + 2, 8, 8);
        let mut empty_section = image.clone();
        put(&mut empty_section, elf.offset + 4 * 64 + 32, 0, 8);
        for (invalid, reason) in [
            (out_of_bounds, "invalid symbol table"),
            (wrong_section, "ka of m0 is not defined"),
            (non_executable, "ka of m0 is not defined"),
            (empty_section, "ka of m0 is not defined"),
            (offset_entry, "ka of m0 is not defined"),
        ] {
            let stats =
                assert_pair_stays_standalone(invalid.clone(), executable(&["kb"]), image.clone());
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));
            let stats =
                assert_pair_stays_standalone(executable(&["ka"]), executable(&["kb"]), invalid);
            assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            assert!(stats.first_failure.unwrap().contains(reason));
        }
    }

    #[test]
    fn consolidation_leaves_vprintf_callers_standalone() {
        // EIATTR_EXTERNS in ka refers to the undefined vprintf symbol at index 2.
        let externs = sval_records(&[(EIATTR_EXTERNS, &2u32.to_le_bytes())]);
        let caller = rich_cubin_fixture(
            ET_EXEC,
            0x0000_7802,
            &[("ka", None, Some((0, 0, 12)))],
            &[(".nv.info.ka", SHT_CUDA_INFO, 0, &externs, 0)],
            &[("vprintf", (STB_GLOBAL << 4) | STT_FUNC, 0, 0, 0)],
        );
        let needs = helios_core::runtime_core::cubin_kernel_stack_needs(&caller).unwrap();
        assert_eq!(needs["ka"], None);
        let stats =
            assert_pair_stays_standalone(caller, executable(&["kb"]), executable(&["ka", "kb"]));
        assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));
    }

    #[test]
    fn abi8_note_indices_can_shift_across_inputs_and_linked_output() {
        let cuinfo = (b".note.nv.cuinfo".as_slice(), SHT_NOTE, 0, 0, vec![]);
        let cuver = (b".note.nv.cuver".as_slice(), SHT_NOTE, 0, 0, vec![]);
        let toolkit = (b".note.nv.tkinfo".as_slice(), SHT_NOTE, 0, 0, vec![]);
        let mut a = consolidation_fixture_cubin(ET_EXEC, 120, std::slice::from_ref(&cuinfo), &["ka"]);
        let mut b = consolidation_fixture_cubin(ET_EXEC, 120, &[toolkit.clone(), cuver], &["kb"]);
        let mut linked =
            consolidation_fixture_cubin(ET_EXEC, 120, &[toolkit, cuinfo], &["ka", "kb"]);
        // Extra sections follow the text sections and .nv.info in each fixture.
        a[51] = 6;
        b[51] = 7;
        linked[51] = 8;
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(a, b);
        let linker = FixedLinker(linked);
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &linker,
        );
        assert_eq!((stats.consolidated_modules, stats.fat_cubins), (2, 1));
        assert_eq!(modules.len(), 1);
        assert_eq!(&*modules["fat-cubin-sm120-0"], linker.0.as_slice());
        assert_helios_bounds_every_function(&modules, &functions);
    }

    #[test]
    fn abi8_note_index_must_select_a_cuda_note() {
        let mut input = executable(&["ka"]);
        input[51] = 4; // .text.ka
        let stats =
            assert_pair_stays_standalone(input, executable(&["kb"]), executable(&["ka", "kb"]));
        assert_eq!((stats.eligible_modules, stats.singleton_modules), (1, 1));

        let mut linked = consolidation_fixture_cubin(
            ET_EXEC,
            120,
            &[
                (b".note.nv.tkinfo", SHT_NOTE, 0, 0, vec![]),
                (b".note.nv.cuinfo", SHT_PROGBITS, 0, 0, vec![]),
            ],
            &["ka", "kb"],
        );
        // Wrong name, wrong type, and out of range, respectively.
        for index in [7, 8, u8::MAX] {
            linked[51] = index;
            let stats = assert_pair_stays_standalone(
                executable(&["ka"]),
                executable(&["kb"]),
                linked.clone(),
            );
            assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            assert!(stats.first_failure.unwrap().contains("e_flags note index"));
        }
    }

    #[test]
    fn link_compatibility_preserves_abi_and_target_flags() {
        // Same SM, but a different ABI, a different target flag, or a pre-ABI-8 high byte.
        for (abi, byte) in [(8, 8), (8, 48), (7, 51)] {
            let image = |symbols: &[&str], change: bool| {
                let mut image = executable(symbols);
                image[8] = abi;
                if abi < 8 {
                    image[48] = 120;
                }
                if change {
                    image[byte] ^= 1;
                }
                image
            };
            let stats = assert_pair_stays_standalone(
                image(&["ka"], false),
                image(&["kb"], true),
                image(&["ka", "kb"], false),
            );
            assert_eq!((stats.eligible_modules, stats.singleton_modules), (2, 2));
            let stats = assert_pair_stays_standalone(
                image(&["ka"], false),
                image(&["kb"], false),
                image(&["ka", "kb"], true),
            );
            assert_eq!((stats.failed_buckets, stats.fallback_modules), (1, 2));
            let failure = stats.first_failure.unwrap();
            assert!(failure.contains("ELF ABI or target flags"));
        }
    }

    #[test]
    fn bucketing_isolates_reserved_smem_profiles_and_strict_weak_symbols_and_arch_targets() {
        assert_eq!(target_arch_candidates_for_sm(80), vec!["sm_80"]);
        assert_eq!(target_arch_candidates_for_sm(120), vec!["sm_120", "sm_120a"]);

        let e_flags = 0x0000_7802;
        // Non-reserved weak undefined symbol MUST set has_undef_global_symbols = true.
        let weak_undef = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_wundef", None, None)],
            &[],
            &[("user_weak_helper", (STB_WEAK << 4) | STT_FUNC, 0, 0, 0)],
        );
        assert!(inspect_for_consolidation(&weak_undef).unwrap().has_undef_global_symbols);

        // Non-reserved weak defined object symbol MUST be tracked for bucket collision avoidance.
        let weak_def = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_wdef", None, None)],
            &[],
            &[("user_weak_alias", (STB_WEAK << 4) | 1, 4, 0, 8)],
        );
        assert!(
            inspect_for_consolidation(&weak_def)
                .unwrap()
                .defined_global_symbols
                .contains("user_weak_alias")
        );

        // Different .nv.shared.reserved.* profiles must NOT share a bucket!
        struct CountingLinker(std::sync::atomic::AtomicUsize);
        impl CubinLinker for CountingLinker {
            fn label(&self) -> String {
                "counting test linker".to_owned()
            }

            fn link_cubins(&self, _arch: &str, _inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(invalid("should not be called for singleton buckets"))
            }
        }
        let img0 = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", None, Some((0, 0, 10)))],
            &[(".nv.shared.reserved.0", SHT_NOBITS, 0x3, &[], 0x40)],
            &[],
        );
        let img1 = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("kb", None, Some((0, 0, 10)))],
            &[(".nv.shared.reserved.0", SHT_NOBITS, 0x3, &[], 0x80)],
            &[],
        );
        let discovered = vec!["m0".to_owned(), "m1".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(img0)),
            ("m1".to_owned(), Arc::from(img1)),
        ]);
        let mut kernels = vec![
            Kernel { function: 1, module: "m0".into(), arguments: vec![] },
            Kernel { function: 2, module: "m1".into(), arguments: vec![] },
        ];
        let mut functions = vec![
            wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
            wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
        ];
        let linker = CountingLinker(std::sync::atomic::AtomicUsize::new(0));
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &linker,
        );
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 2,
                singleton_modules: 2,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(linker.0.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn post_link_verification_rejects_smem_drift_nvinfo_drift_and_strip_debug_failure() {
        let e_flags = 0x0000_7802;
        let in_a = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", Some(0x440), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        let in_b = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("kb", Some(0x400), Some((0, 0, 14)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );

        let bad_cases = [
            // 1. Doubled .nv.shared.ka (0x440 -> 0x840)
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x840), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 2. Altered regcount in .nv.info (12 -> 16)
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 16))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 3. Linked cubin left as ET_REL instead of ET_EXEC
            rich_cubin_fixture(
                ET_REL,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 4. strip_debug fails due to SHF_ALLOC on .debug_info -> must fall back to standalone!
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[(".debug_info", SHT_PROGBITS, SHF_ALLOC, &[1, 2, 3, 4], 0)],
                &[],
            ),
        ];

        for bad_out in bad_cases {
            let discovered = vec!["m0".to_owned(), "m1".to_owned()];
            let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
                ("m0".to_owned(), Arc::from(in_a.clone())),
                ("m1".to_owned(), Arc::from(in_b.clone())),
            ]);
            let mut kernels = vec![
                Kernel { function: 1, module: "m0".into(), arguments: vec![] },
                Kernel { function: 2, module: "m1".into(), arguments: vec![] },
            ];
            let mut functions = vec![
                wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
                wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
            ];
            let linker = FixedLinker(bad_out);
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &linker,
            );
            assert_eq!(stats.fat_cubins, 0);
            assert_eq!((stats.fallback_modules, stats.failed_buckets), (2, 1));
            assert!(modules.contains_key("m0") && modules.contains_key("m1"));
        }
    }

    fn sval_records(records: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(attr, payload) in records {
            out.extend_from_slice(&[4, attr, payload.len() as u8, 0]);
            out.extend_from_slice(payload);
        }
        out
    }

    fn symbol_value(symbol: u32, value: u32) -> Vec<u8> {
        [symbol.to_le_bytes(), value.to_le_bytes()].concat()
    }

    #[test]
    fn inspection_applies_helios_nv_info_rules_and_unbounded_sentinel() {
        let e_flags = 0x0000_7802;
        let with_extra = |section: &str, data: &[u8]| {
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[("ka", None, Some((0, 0, 12)))],
                &[(section, SHT_CUDA_INFO, 0, data, 0)],
                &[],
            )
        };
        // `ka` is symbol 1 in every fixture; records from a second `.nv.info` section accumulate.
        let two_infos = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_MAX_STACK_SIZE, &symbol_value(1, 0x20))]),
        );
        let info = inspect_for_consolidation(&two_infos).unwrap();
        assert!(!info.has_malformed_nv_info);
        let attrs = &info.sass["ka"];
        assert_eq!((attrs.min_stack_size, attrs.max_stack_size), (Some(0), Some(0x20)));

        // Stack records Helios rejects for their payload size, and a stack attribute in a
        // non-SVAL format, mark the image malformed.
        let crs_eight_bytes = with_extra(
            ".nv.info.ka",
            &sval_records(&[(EIATTR_CRS_STACK_SIZE, &symbol_value(0, 0))]),
        );
        let frame_twelve_bytes = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_FRAME_SIZE, &[symbol_value(1, 0), vec![0; 4]].concat())]),
        );
        for image in [&crs_eight_bytes, &frame_twelve_bytes] {
            assert!(inspect_for_consolidation(image).unwrap().has_malformed_nv_info);
            assert!(helios_core::runtime_core::cubin_kernel_stack_needs(image).is_err());
        }
        // Helios skips a CRS record in a non-SVAL format, so such a record is malformed rather
        // than ignored.
        let frame_hval = with_extra(".nv.info", &[3, EIATTR_FRAME_SIZE, 0x10, 0]);
        let crs_hval = with_extra(".nv.info.ka", &[3, EIATTR_CRS_STACK_SIZE, 0, 0]);
        for image in [&frame_hval, &crs_hval] {
            assert!(inspect_for_consolidation(image).unwrap().has_malformed_nv_info);
        }

        let parameter = [0u8; 12];
        for malformed in [
            vec![3, EIATTR_KPARAM_INFO, 0, 0],
            sval_records(&[(EIATTR_KPARAM_INFO, &parameter[..8])]),
            sval_records(&[(EIATTR_KPARAM_INFO, &parameter)]), // Zero-sized argument.
        ] {
            let image = with_extra(".nv.info.ka", &malformed);
            assert!(
                inspect_for_consolidation(&image)
                    .unwrap()
                    .has_malformed_nv_info
            );
        }
        // The unbounded sentinel in a CRS or call-tree stack record is detected, matching the
        // Helios classification of `ka` as unbounded.
        let crs_unbounded = with_extra(
            ".nv.info.ka",
            &sval_records(&[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_STACK_SENTINEL.to_le_bytes())]),
        );
        let max_unbounded = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_MAX_STACK_SIZE, &symbol_value(1, UNBOUNDED_STACK_SENTINEL))]),
        );
        for image in [&crs_unbounded, &max_unbounded] {
            let info = inspect_for_consolidation(image).unwrap();
            assert!(info.has_unbounded_stack && !info.has_malformed_nv_info);
            let needs = helios_core::runtime_core::cubin_kernel_stack_needs(image).unwrap();
            assert_eq!(needs.get("ka"), Some(&None));
        }

        // Differing duplicate records keep the largest value, as Helios does, and mark the
        // symbol conflicting on either side of a link.
        let regcount_conflict = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_REGCOUNT, &symbol_value(1, 64))]),
        );
        let info = inspect_for_consolidation(&regcount_conflict).unwrap();
        assert!(info.has_conflicting_nv_info && !info.has_malformed_nv_info);
        assert_eq!(info.sass["ka"].regcount, Some(64));

        // Conflicting records exclude the input without failing its sibling's bucket.
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
            regcount_conflict,
            rich_cubin_fixture(ET_EXEC, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
        );
        let linker = FixedLinker(Vec::new());
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &linker,
        );
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 1,
                singleton_modules: 1,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!((functions[0].module.as_str(), functions[1].module.as_str()), ("m0", "m1"));
    }

    #[test]
    fn bucketing_excludes_non_executables_and_undersized_shared_sections() {
        let e_flags = 0x0000_7802;
        const ET_DYN: u16 = 3;
        for kind in [ET_REL, ET_DYN] {
            let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
                rich_cubin_fixture(kind, e_flags, &[("ka", None, Some((0, 0, 12)))], &[], &[]),
                rich_cubin_fixture(kind, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
            );
            let original = modules.clone();
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &FixedLinker(Vec::new()),
            );
            assert_eq!(stats, ConsolidationStats::default());
            assert_eq!(modules, original);
            assert_eq!(kernels[0].module, "m0");
            assert_eq!(functions[1].module, "m1");
        }

        // A `.nv.shared.kc` section smaller than `.nv.reservedSmem.cap` keeps only its own
        // module standalone; its siblings still link.
        let cap = [(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)];
        let module = |name: &str, shared: u64, regs: u32| {
            rich_cubin_fixture(ET_EXEC, e_flags, &[(name, Some(shared), Some((0, 0, regs)))], &[], &cap)
        };
        let undersized = module("kc", 0x200, 16);
        assert!(prepare_for_link(&undersized).is_err());
        let discovered = vec!["m0".to_owned(), "m1".to_owned(), "m2".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(module("ka", 0x440, 12))),
            ("m1".to_owned(), Arc::from(module("kb", 0x400, 14))),
            ("m2".to_owned(), Arc::from(undersized)),
        ]);
        let mut kernels: Vec<Kernel> = ["m0", "m1", "m2"]
            .into_iter()
            .zip(1..)
            .map(|(module, function)| Kernel { function, module: module.into(), arguments: vec![] })
            .collect();
        let mut functions: Vec<wire::Function> = [("m0", "ka"), ("m1", "kb"), ("m2", "kc")]
            .into_iter()
            .map(|(module, symbol)| wire::Function {
                module: module.into(),
                symbol: symbol.into(),
                parameter_sizes: vec![],
                attributes: vec![],
            })
            .collect();
        let linked = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[
                ("ka", Some(0x440), Some((0, 0, 12))),
                ("kb", Some(0x400), Some((0, 0, 14))),
            ],
            &[],
            &[],
        );
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            &FixedLinker(linked),
        );
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 2,
                consolidated_modules: 2,
                fat_cubins: 1,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(functions[0].module, "fat-cubin-sm120-0");
        assert_eq!(functions[1].module, "fat-cubin-sm120-0");
        assert_eq!(functions[2].module, "m2");
        assert_helios_bounds_every_function(&modules, &functions);
    }

    #[test]
    fn post_link_verification_checks_structure_and_helios_stack_bounds() {
        let e_flags = 0x0000_7802;
        let crs_unbounded =
            sval_records(&[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_STACK_SENTINEL.to_le_bytes())]);
        let linked = |ka_min: u32,
                      extra_secs: &[(&str, u32, u64, &[u8], u64)],
                      extra_syms: &[(&str, u8, u16, u64, u64)]| {
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[("ka", None, Some((0, ka_min, 12))), ("kb", None, Some((0, 0, 14)))],
                extra_secs,
                extra_syms,
            )
        };
        let run = |output: Vec<u8>| {
            let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
                rich_cubin_fixture(ET_EXEC, e_flags, &[("ka", None, Some((0, 0, 12)))], &[], &[]),
                rich_cubin_fixture(ET_EXEC, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
            );
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &FixedLinker(output),
            );
            (stats, modules, functions)
        };

        let (stats, modules, functions) = run(linked(0, &[], &[]));
        assert_eq!(stats.fat_cubins, 1);
        assert_helios_bounds_every_function(&modules, &functions);

        // Conflicts outside the requested entry points invalidate the entire image.
        let conflict = sval_records(&[
            (EIATTR_REGCOUNT, &symbol_value(3, 12)),
            (EIATTR_REGCOUNT, &symbol_value(3, 16)),
        ]);
        let (stats, modules, functions) = run(rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[
                ("ka", None, Some((0, 0, 12))),
                ("kb", None, Some((0, 0, 14))),
                ("extra", None, None),
            ],
            &[(".nv.info", SHT_CUDA_INFO, 0, &conflict, 0)],
            &[],
        ));
        assert_eq!(stats.fallback_modules, 2);
        assert!(
            stats.first_failure.unwrap().contains("linked image has conflicting .nv.info")
        );
        assert_eq!(functions[0].module, "m0");
        assert_eq!(modules.len(), 2);

        // `.nv.prototype` without a `CG_ICALL` call-graph subsection: Helios rejects the module.
        let prototype = linked(0, &[(".nv.prototype", SHT_CUDA_PROTOTYPE, 0, &[0; 8], 0)], &[]);
        assert!(helios_core::runtime_core::cubin_kernel_stack_needs(&prototype).is_err());
        // `SHN_XINDEX` symbol index.
        let xindex = linked(0, &[], &[("ka_xindex", 0, SHN_XINDEX, 0, 0)]);
        assert!(inspect_for_consolidation(&strip_debug(&xindex).unwrap())
            .unwrap()
            .has_invalid_symbol_layout);
        // Unbounded minimum stack and CRS stack sentinels.
        let min_unbounded = linked(UNBOUNDED_STACK_SENTINEL, &[], &[]);
        let crs = linked(0, &[(".nv.info.ka", SHT_CUDA_INFO, 0, &crs_unbounded, 0)], &[]);
        // Local memory changes the Helios bound without changing `.nv.info`.
        let local = linked(0, &[(".nv.local.ka", SHT_NOBITS, 0, &[], 16)], &[]);
        // A linked kernel without a stack record.
        let kb_unrecorded = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", None, Some((0, 0, 12))), ("kb", None, None)],
            &[],
            &[],
        );
        for output in [
            prototype, xindex, min_unbounded, crs, local, linked(1, &[], &[]), kb_unrecorded,
        ] {
            let (stats, modules, functions) = run(output);
            assert_eq!(stats.fat_cubins, 0);
            assert_eq!((stats.fallback_modules, stats.failed_buckets), (2, 1));
            assert!(modules.contains_key("m0") && modules.contains_key("m1"));
            assert_eq!(functions[0].module, "m0");
        }

        // A missing or excessive standalone bound excludes only that module.
        let excessive = helios_core::runtime_core::MAX_KERNEL_STACK_BYTES + 1;
        for input in [
            rich_cubin_fixture(ET_EXEC, e_flags, &[("ka", None, None)], &[], &[]),
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[("ka", None, Some((0, 0, 12)))],
                &[(".nv.local.ka", SHT_NOBITS, 0, &[], excessive)],
                &[],
            ),
        ] {
            let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
                input,
                rich_cubin_fixture(ET_EXEC, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
            );
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &shared_graph(&functions),
                &mut functions,
                &FixedLinker(linked(0, &[], &[])),
            );
            assert_eq!(stats.eligible_modules, 1);
            assert_eq!(stats.singleton_modules, 1);
            assert_eq!(functions[0].module, "m0");
        }
    }

    /// Driver entry points for loading and launching cubins in the real-linker test.
    struct TestDriver {
        _library: Library,
        load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
        unload: unsafe extern "C" fn(*mut c_void) -> c_int,
        get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
        get_attribute: unsafe extern "C" fn(*mut c_int, c_int, *mut c_void) -> c_int,
        alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
        free: unsafe extern "C" fn(u64) -> c_int,
        copy_to_host: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
        synchronize: unsafe extern "C" fn() -> c_int,
        #[allow(clippy::type_complexity)]
        launch: unsafe extern "C" fn(
            *mut c_void,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> c_int,
    }

    impl TestDriver {
        /// Load the driver and make device 0's primary context current on this thread.
        fn current_device_zero() -> Self {
            unsafe {
                let library = Library::new("libcuda.so.1").expect("CUDA driver library");
                let init = *library
                    .get::<unsafe extern "C" fn(c_uint) -> c_int>(b"cuInit\0")
                    .unwrap();
                let device_get = *library
                    .get::<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>(b"cuDeviceGet\0")
                    .unwrap();
                let retain = *library
                    .get::<unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int>(
                        b"cuDevicePrimaryCtxRetain\0",
                    )
                    .unwrap();
                let set_current = *library
                    .get::<unsafe extern "C" fn(*mut c_void) -> c_int>(b"cuCtxSetCurrent\0")
                    .unwrap();
                assert_eq!(init(0), 0);
                let mut device = 0;
                assert_eq!(device_get(&mut device, 0), 0);
                let mut context = std::ptr::null_mut();
                assert_eq!(retain(&mut context, device), 0);
                assert_eq!(set_current(context), 0);
                Self {
                    load_data: *library.get(b"cuModuleLoadData\0").unwrap(),
                    unload: *library.get(b"cuModuleUnload\0").unwrap(),
                    get_function: *library.get(b"cuModuleGetFunction\0").unwrap(),
                    get_attribute: *library.get(b"cuFuncGetAttribute\0").unwrap(),
                    alloc: *library.get(b"cuMemAlloc_v2\0").unwrap(),
                    free: *library.get(b"cuMemFree_v2\0").unwrap(),
                    copy_to_host: *library.get(b"cuMemcpyDtoH_v2\0").unwrap(),
                    synchronize: *library.get(b"cuCtxSynchronize\0").unwrap(),
                    launch: *library.get(b"cuLaunchKernel\0").unwrap(),
                    _library: library,
                }
            }
        }

        /// Load `image`, then return `(shared bytes, local bytes, registers)` of `symbol` and its
        /// `int` output after one launch with `threads` threads, `dynamic_shared` bytes of
        /// dynamic shared memory.
        fn run(
            &self,
            image: &[u8],
            symbol: &str,
            threads: u32,
            dynamic_shared: u32,
        ) -> ((c_int, c_int, c_int), Vec<i32>) {
            unsafe {
                let mut module = std::ptr::null_mut();
                assert_eq!((self.load_data)(&mut module, image.as_ptr().cast()), 0);
                let mut function = std::ptr::null_mut();
                let name = CString::new(symbol).unwrap();
                assert_eq!((self.get_function)(&mut function, module, name.as_ptr()), 0);
                let attribute = |id| {
                    let mut value = 0;
                    assert_eq!((self.get_attribute)(&mut value, id, function), 0);
                    value
                };
                // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, LOCAL_SIZE_BYTES, NUM_REGS.
                let attributes = (attribute(1), attribute(3), attribute(4));
                let bytes = threads as usize * 4;
                let mut output = 0u64;
                assert_eq!((self.alloc)(&mut output, bytes), 0);
                let mut params: [*mut c_void; 1] = [(&raw mut output).cast()];
                assert_eq!(
                    (self.launch)(
                        function,
                        1,
                        1,
                        1,
                        threads,
                        1,
                        1,
                        dynamic_shared,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    0
                );
                assert_eq!((self.synchronize)(), 0);
                let mut host = vec![0i32; threads as usize];
                assert_eq!((self.copy_to_host)(host.as_mut_ptr().cast(), output, bytes), 0);
                assert_eq!((self.free)(output), 0);
                assert_eq!((self.unload)(module), 0);
                (attributes, host)
            }
        }
    }

    /// Requires `FLARE_RUN_CUDA_TESTS=1`, a loadable `libnvJitLink` and `libnvrtc`, and an SM120
    /// device 0. Each fat cubin must pass Helios stack analysis, load through the CUDA driver with
    /// the shared-memory, local-memory, and register attributes of the standalone module,
    /// and compute the standalone kernel's output.
    #[test]
    fn real_nvjitlink_consolidates_sm120_cubins_offline_with_smem_and_stack_parity() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let nvjitlink =
            NvJitLinkBackend::load().expect("FLARE_RUN_CUDA_TESTS=1 requires a loadable libnvJitLink");
        let version = nvjitlink
            .version()
            .expect("libnvJitLink must report its version through nvJitLinkVersion");
        let linker = &nvjitlink;
        let driver = TestDriver::current_device_zero();
        type NvrtcCreateFn = unsafe extern "C" fn(
            *mut *mut c_void,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type NvrtcCompileFn =
            unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
        type NvrtcGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
        type NvrtcGetBufFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
        type NvrtcDestroyFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

        let nvrtc = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
            .into_iter()
            .find_map(|name| unsafe { Library::new(name).ok() })
            .expect("FLARE_RUN_CUDA_TESTS=1 requires a loadable libnvrtc");
        let threads = |count: i32, f: fn(i32) -> i32| (0..count).map(f).collect::<Vec<i32>>();
        let assert_driver_parity = |standalone: &[u8],
                                    fat: &[u8],
                                    symbol: &str,
                                    block: u32,
                                    dynamic_shared: u32,
                                    expected: &[i32]| {
            let (attributes, output) = driver.run(standalone, symbol, block, dynamic_shared);
            let (fat_attributes, fat_output) = driver.run(fat, symbol, block, dynamic_shared);
            assert_eq!(fat_attributes, attributes, "{symbol} driver attributes");
            assert_eq!(output, expected, "{symbol} standalone output");
            assert_eq!(fat_output, expected, "{symbol} fat cubin output");
        };
        let compile_cubin = |src: &str| -> Vec<u8> {
            let create = *unsafe { nvrtc.get::<NvrtcCreateFn>(b"nvrtcCreateProgram\0").unwrap() };
            let compile = *unsafe { nvrtc.get::<NvrtcCompileFn>(b"nvrtcCompileProgram\0").unwrap() };
            let get_sz = *unsafe { nvrtc.get::<NvrtcGetSizeFn>(b"nvrtcGetCUBINSize\0").unwrap() };
            let get_buf = *unsafe { nvrtc.get::<NvrtcGetBufFn>(b"nvrtcGetCUBIN\0").unwrap() };
            let destroy = *unsafe { nvrtc.get::<NvrtcDestroyFn>(b"nvrtcDestroyProgram\0").unwrap() };
            let csrc = CString::new(src).unwrap();
            let cname = CString::new("k.cu").unwrap();
            let mut prog = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    create(
                        &mut prog,
                        csrc.as_ptr(),
                        cname.as_ptr(),
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                    )
                },
                0
            );
            let opts = [c"--gpu-architecture=sm_120a".as_ptr()];
            assert_eq!(unsafe { compile(prog, 1, opts.as_ptr()) }, 0);
            let mut sz = 0usize;
            assert_eq!(unsafe { get_sz(prog, &mut sz) }, 0);
            let mut buf = vec![0u8; sz];
            assert_eq!(unsafe { get_buf(prog, buf.as_mut_ptr().cast()) }, 0);
            unsafe { destroy(&mut prog) };
            buf
        };

        let dyn99_src = r#"extern "C" __global__ void fat_dyn99(int *x) {
            extern __shared__ char dyn[];
            dyn[threadIdx.x] = (char)threadIdx.x;
            __syncthreads();
            x[threadIdx.x] = (int)dyn[threadIdx.x];
        }"#;
        let stat64_src = r#"extern "C" __global__ void fat_stat64(int *x) {
            __shared__ int smem[16];
            smem[threadIdx.x & 15] = threadIdx.x;
            __syncthreads();
            x[threadIdx.x] = smem[threadIdx.x & 15];
        }"#;
        let frame_src = r#"__noinline__ __device__ int stack_helper(int v) {
            volatile int buf[64];
            for (int i = 0; i < 64; ++i) buf[i] = v + i;
            return buf[v & 63];
        }
        extern "C" __global__ void fat_frame(int *x, int n) {
            x[threadIdx.x] = stack_helper(n + threadIdx.x);
        }"#;

        let plain_a_src = r#"extern "C" __global__ void fat_plain_a(int *x) { x[threadIdx.x] = threadIdx.x + 1; }"#;
        let plain_b_src = r#"extern "C" __global__ void fat_plain_b(int *x) { x[threadIdx.x] = threadIdx.x + 2; }"#;
        let img_pa = strip_debug(&compile_cubin(plain_a_src)).unwrap();
        let img_pb = strip_debug(&compile_cubin(plain_b_src)).unwrap();
        let img_frame = strip_debug(&compile_cubin(frame_src)).unwrap();
        let in_frame_info = inspect_for_consolidation(&img_frame).unwrap();
        assert!(in_frame_info.has_nonzero_stack_or_calls);

        // 1. Stateless zero-stack ET_EXEC kernels consolidate while ET_EXEC stack-frame stays standalone.
        let disc_plain = vec!["m_pa".to_owned(), "m_pb".to_owned(), "m_frame".to_owned()];
        let mut mods_plain: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m_pa".to_owned(), Arc::from(img_pa)),
            ("m_pb".to_owned(), Arc::from(img_pb)),
            ("m_frame".to_owned(), Arc::from(img_frame)),
        ]);
        let mut kerns_plain = vec![
            Kernel { function: 1, module: "m_pa".into(), arguments: vec![] },
            Kernel { function: 2, module: "m_pb".into(), arguments: vec![] },
            Kernel { function: 3, module: "m_frame".into(), arguments: vec![] },
        ];
        let mut funcs_plain = vec![
            wire::Function { module: "m_pa".into(), symbol: "fat_plain_a".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_pb".into(), symbol: "fat_plain_b".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_frame".into(), symbol: "fat_frame".into(), parameter_sizes: vec![8, 4], attributes: vec![] },
        ];
        let standalone_plain = mods_plain.clone();
        let stats_plain = consolidate_stateless_modules(
            &disc_plain,
            &mut mods_plain,
            &mut kerns_plain,
            &shared_graph(&funcs_plain),
            &mut funcs_plain,
            linker,
        );
        assert_eq!(
            (stats_plain.consolidated_modules, stats_plain.fat_cubins),
            (2, 1),
            "{} {stats_plain:?}",
            linker.label()
        );
        assert_helios_bounds_every_function(&mods_plain, &funcs_plain);
        let fat_plain_image = &mods_plain["fat-cubin-sm120-0"];
        assert_driver_parity(
            &standalone_plain["m_pa"],
            fat_plain_image,
            "fat_plain_a",
            32,
            0,
            &threads(32, |t| t + 1),
        );
        assert_driver_parity(
            &standalone_plain["m_pb"],
            fat_plain_image,
            "fat_plain_b",
            32,
            0,
            &threads(32, |t| t + 2),
        );
        assert!(mods_plain.contains_key("m_frame"), "ET_EXEC stack-frame cubin must remain standalone");
        assert_eq!(funcs_plain[2].module, "m_frame");
        let fat_plain = mods_plain.get("fat-cubin-sm120-0").unwrap();
        let fat_plain_info = inspect_for_consolidation(fat_plain).unwrap();
        assert_eq!(fat_plain_info.e_type, ET_EXEC);
        assert!(!fat_plain_info.is_stateful);
        assert!(!fat_plain_info.has_undef_global_symbols);
        for name in ["fat_plain_a", "fat_plain_b"] {
            assert!(fat_plain_info.defined_global_functions.contains(name));
        }

        // 2. Dynamic-SMEM (0x400 reserved) + 64 B static-SMEM (0x440) ET_EXEC kernels consolidate
        //    with exact 0x400 / 0x440 .nv.shared parity (never doubled to 0x800 / 0x840) on
        //    linker version 13.5 or later. Earlier libnvJitLink versions drop .nv.shared sections
        //    when re-linking converted ET_EXEC inputs, so the bucket must stay standalone.
        let img_dyn = strip_debug(&compile_cubin(dyn99_src)).unwrap();
        let img_stat = strip_debug(&compile_cubin(stat64_src)).unwrap();
        let in_dyn_info = inspect_for_consolidation(&img_dyn).unwrap();
        let in_stat_info = inspect_for_consolidation(&img_stat).unwrap();
        assert_eq!(in_dyn_info.sass["fat_dyn99"].shared_size, Some(0x400));
        assert_eq!(in_stat_info.sass["fat_stat64"].shared_size, Some(0x440));
        let discovered = vec!["m_dyn".to_owned(), "m_stat".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m_dyn".to_owned(), Arc::from(img_dyn)),
            ("m_stat".to_owned(), Arc::from(img_stat)),
        ]);
        let standalone_smem = modules.clone();
        let mut kernels = vec![
            Kernel { function: 1, module: "m_dyn".into(), arguments: vec![] },
            Kernel { function: 2, module: "m_stat".into(), arguments: vec![] },
        ];
        let mut functions = vec![
            wire::Function { module: "m_dyn".into(), symbol: "fat_dyn99".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_stat".into(), symbol: "fat_stat64".into(), parameter_sizes: vec![8], attributes: vec![] },
        ];
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &shared_graph(&functions),
            &mut functions,
            linker,
        );
        assert_eq!(
            stats.fat_cubins == 1,
            version >= (13, 5),
            "{} at version {}.{} must consolidate reserved-SMEM cubins exactly from 13.5: {stats:?}",
            linker.label(),
            version.0,
            version.1
        );
        if stats.fat_cubins == 1 {
            assert_eq!(stats.consolidated_modules, 2);
            assert_helios_bounds_every_function(&modules, &functions);
            let fat = modules.get("fat-cubin-sm120-0").unwrap();
            assert_driver_parity(
                &standalone_smem["m_dyn"],
                fat,
                "fat_dyn99",
                32,
                32,
                &threads(32, |t| t),
            );
            assert_driver_parity(
                &standalone_smem["m_stat"],
                fat,
                "fat_stat64",
                16,
                0,
                &threads(16, |t| t),
            );
            let fat_info = inspect_for_consolidation(fat).unwrap();
            assert_eq!(fat_info.e_type, ET_EXEC);
            assert!(!fat_info.is_stateful);
            assert!(!fat_info.has_undef_global_symbols);
            assert_eq!(fat_info.sass["fat_dyn99"].shared_size, Some(0x400));
            assert_eq!(fat_info.sass["fat_stat64"].shared_size, Some(0x440));
            assert_eq!(fat_info.sass["fat_dyn99"].regcount, in_dyn_info.sass["fat_dyn99"].regcount);
            assert_eq!(fat_info.sass["fat_stat64"].regcount, in_stat_info.sass["fat_stat64"].regcount);
        } else {
            assert_eq!(stats.consolidated_modules, 0);
            assert_eq!(stats.fallback_modules, 2);
            assert!(modules.contains_key("m_dyn") && modules.contains_key("m_stat"));
        }
    }
}
