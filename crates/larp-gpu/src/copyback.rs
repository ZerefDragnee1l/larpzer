//! Textures the GPU writes and the title's CPU reads.
//!
//! **Readback buffers** ([`buffers`]): one per texture the card writes and
//! the title's CPU reads, a readback buffer of the layer's that the title's
//! readers read directly, filled by a copy behind each submission that
//! wrote the texture ([`behind`]; an item's block, by its copy in the
//! title's list). The host keeps what it writes into a texture on the
//! host, so the texture's title memory holds what it held before; nothing
//! is landed there. The title reaches a buffer two ways:
//! - by address: the water's targets and the readback items over a texture
//!   the card writes, where the title took the texture's own memory (the
//!   front end replaces those functions);
//! - by a read Map ([`mapped`]): the textures the title Maps with a read
//!   lock (the exposure value targets, the trail map's byte grids, the 1k
//!   block), whose Map is answered with the buffer's address in place of
//!   the texture's memory.
//!
//! A read never waits for a copy. The title reads the Mapped targets a
//! frame after recording their write, with no fence (the exposure targets
//! and the byte grids alternate between two targets, so what it reads on
//! the console is the previous write of the same target), and a wait at
//! the Map would hold the recording thread until the card finished the
//! frame before.
//!
//! In diagnostics builds the title's read points
//! judge the buffer they read: a read Map, the water's samplers and the
//! query step, whether a copy into it had run, or one two frames old or
//! more is still in the air ([`check`], `buffers::judge_read`).
//!
//! **Readback objects** ([`Readback`]):
//! the buffers the title creates with the readback mark and a
//! GPU-write bind, in either heap (the readback rings of
//! `gbuf_readback_create`). Each is taken as the GPU's at its creation
//! (`crate::wcheap::registering`): one card buffer, never refreshed, asked
//! about, snapshotted or compared. The ranges a list declares written in
//! it (shader writes, copies into it: `crate::shadow::Shadow::gpu_writes`)
//! are copied behind the submission, in the same list as the textures', and
//! land at the title's address once it has run. The title's read lock
//! (`gbuf_readback_try_lock`, 2 to 3 frames after the mark, no fence) waits
//! for nothing: it finds the newest copy landed. A lock's close compares
//! title memory with what the layer last left there: a CPU write (the vfx
//! triangle collection's seed) goes up whole to the card.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, HostList};

pub mod buffers;
pub(crate) mod readbacks;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Whether host state `state` writes the texture: render target,
/// unordered access, depth write, copy or resolve destination.
pub(crate) fn writes(state: u32) -> bool {
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    state & WRITE_STATES != 0
}

/// A copy into a texture's readback buffer recorded behind a submission,
/// sent in that frame: counted once the submission has run ([`ran`]).
pub(crate) struct Back(Arc<buffers::Kept>, u64);

/// Whether an `Arc` in `items[index]` is the first occurrence of that allocation.
fn first_pointer<T>(items: &[T], index: usize, pointer: impl Fn(&T) -> usize) -> bool {
    let current = pointer(&items[index]);
    !items[..index].iter().any(|item| pointer(item) == current)
}

// ----- Counts -----

/// Texture Maps seen ([`mapped`]): of a read lock of a texture the host
/// writes or wrote; of a read lock of one the title fills that the host
/// never wrote (left alone); of a lock that may write; whose out pointer is
/// not a lock of `tex_lock`'s for this resource (mode not known, left
/// alone).
const MAP_READ: usize = 0;
const MAP_READ_TITLE: usize = 1;
const MAP_WRITE: usize = 2;
const MAP_NO_LOCK: usize = 3;
/// Read Maps of a texture the host writes or wrote: answered with its
/// readback buffer; with title memory, as the buffer was refused, or as the
/// lock's offset of the subresource is not 0 (a premise).
const MAP_BUFFER: usize = 4;
const MAP_REFUSED: usize = 5;
const MAP_OFFSET: usize = 6;
/// The water samplers' calls the check saw (diagnostics), by set; of set
/// B's, those of a slot whose written flag is not set (the title reads
/// zeros by its own rule).
#[cfg(feature = "diagnostics")]
const WATER_READS: usize = 7; // + set
#[cfg(feature = "diagnostics")]
const WATER_UNWRITTEN: usize = 9;
const N: usize = 10;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- Read Maps -----

/// The mode of the title's lock this Map of texture `resource` serves, if
/// `out` is that lock. `tex_lock` 0x145121690 maps a texture with Map
/// (sub 0, the subresource's range, out = the lock itself: `r9 = rsi =
/// lock` at 0x145121863), so `out` is a `rage_tex_lock` whose +0x30 is the
/// title's texture, whose +0x20 is this resource, and whose +0x3C is the
/// mode the caller set (1 read, 2 write, 3 read-write, 4 discard, 5
/// no-overwrite) [V]. Anything else has no mode here (`None`).
fn lock_mode(resource: crate::object::This, out: *mut *mut u8) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out.is_null() || !crate::host::read_title(out.cast_const().cast(), &mut lock) {
        return None;
    }
    let object = usize::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if object == 0 {
        return None;
    }
    let mut d3d = [0u8; 8];
    if !crate::host::read_title(object.wrapping_add(0x20) as *const u8, &mut d3d)
        || usize::from_le_bytes(d3d) != resource as usize
    {
        return None;
    }
    Some(lock[0x3C])
}

/// A Map of texture `resource` with read range `read` and out pointer
/// `out` (`crate::resource` `map`): the address to hand the title in place
/// of the texture's memory, if any.
///
/// A read lock (mode 1) of a texture the host writes or wrote is the
/// title's statement that its CPU reads what the GPU wrote there: the
/// exposure value targets, the trail map's byte grids, the 1k block.
/// It is answered with the
/// texture's readback buffer (`buffers`, [`buffers::Case::ReadMap`]), made
/// at the first such Map and filled behind each submission that writes the
/// texture, once behind the next for a write sent before. `tex_lock` adds
/// the subresource's offset in its layout to the answer, the read range's
/// start (0 for these: one level, one slice); a buffer holds subresource 0
/// at its start, so a Map with another offset keeps title memory (counted,
/// said once). A texture `buffers` refuses keeps title memory too, with no
/// copies (counted, said once with the reason). Any other Map is answered
/// with the texture's memory.
pub(crate) fn mapped(
    resource: crate::object::This,
    read: *const std::ffi::c_void,
    out: *mut *mut u8,
) -> Option<*mut u8> {
    const READ: u8 = 1;
    match lock_mode(resource, out) {
        None => {
            add(MAP_NO_LOCK, 1);
            return None;
        }
        Some(READ) => {}
        Some(_) => {
            add(MAP_WRITE, 1);
            return None;
        }
    }
    if crate::resource::title_fills(resource) && !crate::resource::host_wrote(resource) {
        add(MAP_READ_TITLE, 1);
        return None;
    }
    add(MAP_READ, 1);
    // The read range's start (`D3D12_RANGE::Begin`): the offset the title
    // adds to the answer.
    let mut begin = [0u8; 8];
    let offset = if read.is_null() || !crate::host::read_title(read.cast(), &mut begin) {
        0
    } else {
        usize::from_le_bytes(begin)
    };
    if offset != 0 {
        add(MAP_OFFSET, 1);
        once!(
            resource = resource as usize,
            offset,
            "a read Map of a texture the card writes adds an offset to its answer: answered with title memory, \
             which holds no copy of the card's"
        );
        return None;
    }
    match buffers::texture_buffer(resource as usize, buffers::Case::ReadMap) {
        Ok(address) => {
            add(MAP_BUFFER, 1);
            #[cfg(feature = "diagnostics")]
            buffers::judge_read(address);
            Some(address as *mut u8)
        }
        Err(why) => {
            add(MAP_REFUSED, 1);
            once!(
                resource = resource as usize,
                why,
                "a read Map of a texture the card writes has no readback buffer: answered with title memory, which \
                 holds no copy of the card's"
            );
            None
        }
    }
}

// ----- The copies -----

/// Plans copyback synchronization for one texture's subresource layouts,
/// returning `(bracketed_subresources, needs_global_copy_sync)`.
///
/// Any subresource layout that already holds `ACCESS_COPY_SOURCE` without a
/// texture bracket transition (`barriers::holds`) needs a global copy sync
/// (`SYNC_ALL -> SYNC_COPY`) before copyback reads it.
fn plan_copy_sync(layouts: impl IntoIterator<Item = u32>) -> (usize, bool) {
    let mut bracketed = 0;
    let mut any_unbracketed = false;
    for layout in layouts {
        if crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE) {
            any_unbracketed = true;
        } else {
            bracketed += 1;
        }
    }
    (bracketed, any_unbracketed)
}

/// Ordered steps of the texture copyback phase inside `behind()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyPhaseOp {
    TextureTo,
    GlobalCopySync,
    Copy,
    TextureFrom,
}

/// Emits the texture copyback barriers, optional pre-copy global sync for any
/// unbracketed subresources (already holding `ACCESS_COPY_SOURCE`, such as
/// `COMMON`, `GENERIC_READ`, `DIRECT_GENERIC_READ`, or `COPY_SOURCE`), buffer
/// copies, and restore barriers in exact submission order.
fn emit_texture_copy_phase(has_brackets: bool, any_unbracketed: bool, mut emit: impl FnMut(CopyPhaseOp)) {
    if has_brackets {
        emit(CopyPhaseOp::TextureTo);
    }
    if any_unbracketed {
        emit(CopyPhaseOp::GlobalCopySync);
    }
    emit(CopyPhaseOp::Copy);
    if has_brackets {
        emit(CopyPhaseOp::TextureFrom);
    }
}

/// The list behind submission `number` of `runs` that copies each texture
/// read through a readback buffer that their lists wrote (and each asked
/// for since the last submission) into its buffer (`buffers`), and the
/// readback objects' ranges they wrote (`readbacks`), leaving each texture
/// in the layouts it has. Called once the runs' layouts are applied
/// (`crate::host` `HostList::layouts_submitted`), so each host texture's
/// layouts are those the runs leave it in. The textures it takes to the
/// copy layout and back go into `moved` (by host copy), for the order
/// between the host queues.
pub(crate) fn behind(
    host: &Host,
    runs: &[&HostList],
    number: u64,
    moved: &mut Vec<usize>,
) -> Option<ID3D12CommandList> {
    let last = runs.last()?;
    // The textures read through a buffer that the runs' lists wrote.
    let kept = buffers::written(runs);
    // The readback objects the runs' lists wrote, and the check's compares.
    let buffer_copies = readbacks::copies(host, runs, number);
    if kept.is_empty() && buffer_copies.is_empty() {
        return None;
    }
    let frame = crate::frame::current();
    // Every host texture copied, once; deduplicate in-place without a second Vec.
    // Behind the runs' lists each is in the layouts they leave it in
    // (`crate::host` applied them as it took the lists): taken to where a
    // copy reads it, where those do not hold that, and back.
    let mut to = Vec::new();
    let mut from = Vec::new();
    let mut any_unbracketed = false;
    for (i, (_, copy)) in kept.iter().enumerate() {
        if !first_pointer(&kept, i, |(_, copy)| Arc::as_ptr(copy) as usize) {
            continue;
        }
        let layouts = copy.layouts();
        let (there, back) = crate::barriers::bracket_layouts(
            &copy.texture,
            &layouts,
            crate::barriers::ACCESS_COPY_SOURCE,
        );
        let (_, need_sync) = plan_copy_sync(layouts.iter().map(|&(_, layout)| layout));
        any_unbracketed |= need_sync;
        if !there.is_empty() {
            moved.push(Arc::as_ptr(copy) as usize);
        }
        to.extend(there);
        from.extend(back);
    }
    let list = last.record_behind(|list| {
        // The textures are live (the runs and the work hold them).
        if !kept.is_empty() {
            emit_texture_copy_phase(!to.is_empty(), any_unbracketed, |op| match op {
                CopyPhaseOp::TextureTo => crate::barriers::record_textures(list, &to),
                CopyPhaseOp::GlobalCopySync => crate::barriers::record_copy_sync(list),
                CopyPhaseOp::Copy => buffers::record(list, &kept),
                CopyPhaseOp::TextureFrom => crate::barriers::record_textures(list, &from),
            });
        }
        readbacks::record(list, &buffer_copies);
    });
    let Some(list) = list else {
        buffers::not_recorded(&kept);
        readbacks::not_recorded(&buffer_copies);
        return None;
    };
    readbacks::recorded(last, buffer_copies, frame);
    buffers::sent(&kept, frame);
    if !kept.is_empty() {
        last.defer_texture_backs(kept.into_iter().map(|(k, _)| Back(k, frame)).collect());
    }
    Some(list)
}

/// The copies into textures' readback buffers of a submission that has
/// run: counted (`buffers::ran`); nothing else is done with them.
pub(crate) fn ran(backs: Vec<Back>) {
    for Back(k, sent) in backs {
        buffers::ran(&k, sent);
    }
}

// ----- The check -----

#[cfg(feature = "diagnostics")]
pub mod check {
    use super::{WATER_READS, WATER_UNWRITTEN, add, buffers};

    /// The title reads the readback buffer at `address` (`buffers`): the
    /// water query step's read of its target.
    pub fn read_buffer(address: usize) {
        buffers::judge_read(address);
    }

    /// `tex_water_region_map_sample_q(query, ..)` begins: the views' count
    /// is at query+12, their addresses at +24 and +120, 32 bytes apart;
    /// each a region map's readback buffer (`buffers`).
    pub fn read_views(query: usize) {
        if query == 0 {
            return;
        }
        // SAFETY: the title's query object, which the sampler reads.
        unsafe {
            let count = (query as *const u8).add(12).cast::<u32>().read_unaligned().min(3) as usize;
            for k in 0..count {
                for at in [24 + 32 * k, 120 + 32 * k] {
                    buffers::judge_read((query as *const u8).add(at).cast::<usize>().read_unaligned());
                }
            }
        }
    }

    /// Which water set a sampler reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaterSet {
        /// The shallow-water composite (`tex_water_query_sample_set_a_q`).
        A = 0,
        /// The compressed height fields' ring (`tex_water_set_b_sample_cpu`).
        B = 1,
    }

    /// A water sampler of the title's CPU reads the targets at `cpus` (one
    /// slot's: set B's ring slot it reads, set A's current and previous
    /// slots), each a readback buffer (`buffers`); `written` is set B's slot
    /// flag (record+0x30 == 1; `None` for set A). Each call is counted;
    /// each target judged (`buffers::judge_read`), unless the title reads
    /// zeros by its own rule.
    pub fn read_water(set: WaterSet, cpus: &[usize], written: Option<bool>) {
        add(WATER_READS + set as usize, 1);
        if written == Some(false) {
            add(WATER_UNWRITTEN, 1);
            return;
        }
        for &cpu in cpus {
            buffers::judge_read(cpu);
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    tracing::debug!(
        "  texture Maps per frame: of a read lock of a texture the host writes or wrote {:.2}: answered with its \
         readback buffer {:.2}, with title memory as the buffer was refused {:.2}, as the lock's offset is not 0 \
         {:.2}; of a read lock of one the title fills and the host never wrote, left alone {:.2}; of a lock that may \
         write {:.2}; not through a lock of tex_lock's, mode not known {:.2}; since the start answered with the \
         buffer {}, refused {}, an offset {}; the Map waits for no copy (0 ms)",
        per(MAP_READ),
        per(MAP_BUFFER),
        per(MAP_REFUSED),
        per(MAP_OFFSET),
        per(MAP_READ_TITLE),
        per(MAP_WRITE),
        per(MAP_NO_LOCK),
        ever[MAP_BUFFER],
        ever[MAP_REFUSED],
        ever[MAP_OFFSET],
    );
    buffers::report(frames);
    readbacks::report(frames);
    tracing::debug!(
        "  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) {:.1}, \
         of them of a slot whose written flag is not set {:.2} (zeros by the title's rule); set A (the composite) \
         {:.1}; since the start {} / {}",
        per(WATER_READS + 1),
        per(WATER_UNWRITTEN),
        per(WATER_READS),
        ever[WATER_READS + 1],
        ever[WATER_READS],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUT_UNDEFINED: u32 = u32::MAX;
    const LAYOUT_COMMON: u32 = 0;
    const LAYOUT_GENERIC_READ: u32 = 1;
    const LAYOUT_RENDER_TARGET: u32 = 2;
    const LAYOUT_UNORDERED_ACCESS: u32 = 3;
    const LAYOUT_SHADER_RESOURCE: u32 = 6;
    const LAYOUT_COPY_SOURCE: u32 = 7;
    const LAYOUT_COPY_DEST: u32 = 8;
    const LAYOUT_DIRECT_COMMON: u32 = 18;
    const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
    const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
    const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
    const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
    const LAYOUT_DIRECT_COPY_DEST: u32 = 23;

    fn trace_phase(layouts: &[u32]) -> Vec<CopyPhaseOp> {
        let (bracketed, any_unbracketed) = plan_copy_sync(layouts.iter().copied());
        let mut ops = Vec::new();
        emit_texture_copy_phase(bracketed > 0, any_unbracketed, |op| ops.push(op));
        ops
    }

    #[test]
    fn copy_sync_plan_handles_common_read_copy_source_and_mixed_subresources() {
        assert_eq!(plan_copy_sync([]), (0, false));
        assert_eq!(trace_phase(&[]), vec![CopyPhaseOp::Copy]);

        for (layout, name) in [
            (LAYOUT_COMMON, "COMMON"),
            (LAYOUT_GENERIC_READ, "GENERIC_READ"),
            (LAYOUT_COPY_SOURCE, "COPY_SOURCE"),
            (LAYOUT_DIRECT_COMMON, "DIRECT_COMMON"),
            (LAYOUT_DIRECT_GENERIC_READ, "DIRECT_GENERIC_READ"),
            (LAYOUT_DIRECT_COPY_SOURCE, "DIRECT_COPY_SOURCE"),
        ] {
            assert_eq!(
                plan_copy_sync([layout]),
                (0, true),
                "{name} holds COPY_SOURCE without texture transitions and still needs global sync"
            );
            assert_eq!(trace_phase(&[layout]), vec![CopyPhaseOp::GlobalCopySync, CopyPhaseOp::Copy]);
        }

        for (layout, name) in [
            (LAYOUT_RENDER_TARGET, "RENDER_TARGET"),
            (LAYOUT_UNORDERED_ACCESS, "UNORDERED_ACCESS"),
            (LAYOUT_SHADER_RESOURCE, "SHADER_RESOURCE"),
            (LAYOUT_COPY_DEST, "COPY_DEST"),
            (LAYOUT_DIRECT_UNORDERED_ACCESS, "DIRECT_UNORDERED_ACCESS"),
            (LAYOUT_DIRECT_SHADER_RESOURCE, "DIRECT_SHADER_RESOURCE"),
            (LAYOUT_DIRECT_COPY_DEST, "DIRECT_COPY_DEST"),
            (LAYOUT_UNDEFINED, "UNDEFINED"),
        ] {
            assert_eq!(
                plan_copy_sync([layout]),
                (1, false),
                "{name} requires a texture transition and no redundant global copy sync"
            );
            assert_eq!(
                trace_phase(&[layout]),
                vec![CopyPhaseOp::TextureTo, CopyPhaseOp::Copy, CopyPhaseOp::TextureFrom]
            );
        }

        // Mixed subresources: one transitions via texture barrier, the other holds COPY_SOURCE
        // directly, so both the texture bracket and global copy sync must precede copyback.
        for pair in [
            [LAYOUT_RENDER_TARGET, LAYOUT_COMMON],
            [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            [LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_DIRECT_GENERIC_READ],
        ] {
            assert_eq!(plan_copy_sync(pair), (1, true));
            assert_eq!(
                trace_phase(&pair),
                vec![
                    CopyPhaseOp::TextureTo,
                    CopyPhaseOp::GlobalCopySync,
                    CopyPhaseOp::Copy,
                    CopyPhaseOp::TextureFrom,
                ]
            );
        }
    }

    #[test]
    #[ignore = "requires a hardware D3D12 adapter with enhanced barriers and D3D12 Debug Layer + GBV"]
    fn copy_sync_passes_d3d12_debug_layer_and_gbv_on_hardware() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory6,
        };
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        const WIDTH: u32 = 16;
        const HEIGHT: u32 = 16;
        const ROW_BYTES: usize = WIDTH as usize * 4;

        unsafe fn check_info_queue(info: &ID3D12InfoQueue, stage: &str) {
            let count = unsafe { info.GetNumStoredMessages() };
            let mut errors = Vec::new();
            for i in 0..count {
                let mut size = 0usize;
                if unsafe { info.GetMessage(i, None, &mut size) }.is_err() || size == 0 {
                    continue;
                }
                let mut buf = vec![0u64; size.div_ceil(8)];
                let msg_ptr = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if unsafe { info.GetMessage(i, Some(msg_ptr), &mut size) }.is_ok() {
                    let msg = unsafe { &*msg_ptr };
                    let bytes = unsafe { std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength) };
                    let text = String::from_utf8_lossy(bytes).trim_end_matches('\0').to_owned();
                    eprintln!(
                        "D3D12InfoQueue [{stage}] severity={} id={}: {text}",
                        msg.Severity.0, msg.ID.0
                    );
                    if msg.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                        errors.push(format!("severity={} id={}: {text}", msg.Severity.0, msg.ID.0));
                    }
                }
            }
            unsafe { info.ClearStoredMessages() };
            assert!(errors.is_empty(), "D3D12 Debug Layer / GBV error(s) at {stage}: {}", errors.join(" | "));
        }

        unsafe {
            let agility_dir = std::env::var_os("D3D12_AGILITY_DIR")
                .map(std::path::PathBuf::from)
                .filter(|p| p.join("D3D12Core.dll").is_file())
                .or_else(|| {
                    std::env::current_exe()
                        .ok()
                        .and_then(|exe| exe.parent().map(|d| d.join("D3D12")))
                        .filter(|p| p.join("D3D12Core.dll").is_file())
                });
            let sdk_version: u32 = std::env::var("D3D12_AGILITY_VERSION")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(620);

            let dev_factory: Option<ID3D12DeviceFactory> = if let Some(dir) = &agility_dir {
                let mut sdk_cfg: Option<ID3D12SDKConfiguration1> = None;
                D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut sdk_cfg)
                    .expect("D3D12GetInterface(ID3D12SDKConfiguration1)");
                let sdk_cfg = sdk_cfg.expect("ID3D12SDKConfiguration1 interface");
                let c_path =
                    std::ffi::CString::new(dir.to_string_lossy().as_ref()).expect("valid Agility SDK path");
                let dev_factory: ID3D12DeviceFactory = sdk_cfg
                    .CreateDeviceFactory(sdk_version, windows::core::PCSTR(c_path.as_ptr().cast()))
                    .expect("ID3D12SDKConfiguration1::CreateDeviceFactory");
                let debug: ID3D12Debug = dev_factory
                    .GetConfigurationInterface(&CLSID_D3D12Debug)
                    .expect("ID3D12DeviceFactory::GetConfigurationInterface(CLSID_D3D12Debug)");
                debug.EnableDebugLayer();
                let debug1: ID3D12Debug1 = debug.cast().expect("ID3D12Debug1 interface for GBV");
                debug1.SetEnableGPUBasedValidation(true);
                eprintln!(
                    "Loaded Agility SDK v{sdk_version} from {} with Debug Layer + GBV",
                    dir.display()
                );
                Some(dev_factory)
            } else {
                // Enable D3D12 Debug Layer + GPU-Based Validation BEFORE device creation.
                let mut debug: Option<ID3D12Debug> = None;
                D3D12GetDebugInterface(&mut debug).expect("D3D12GetDebugInterface(ID3D12Debug)");
                let debug = debug.expect("ID3D12Debug interface");
                debug.EnableDebugLayer();
                let debug1: ID3D12Debug1 = debug.cast().expect("ID3D12Debug1 interface for GBV");
                debug1.SetEnableGPUBasedValidation(true);
                None
            };

            // Pick a hardware adapter supporting D3D12 Enhanced Barriers (`ID3D12Device10`).
            let factory: IDXGIFactory6 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("CreateDXGIFactory2");
            let mut selected: Option<(ID3D12Device10, String)> = None;
            let mut idx = 0u32;
            while let Ok(adapter) = factory
                .EnumAdapterByGpuPreference::<IDXGIAdapter1>(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            {
                idx += 1;
                let desc = adapter.GetDesc1().expect("adapter GetDesc1");
                let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..end]);
                if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32 != 0 {
                    eprintln!("Skipping software/remote adapter: {name}");
                    continue;
                }
                let mut dev: Option<ID3D12Device> = None;
                let created = match &dev_factory {
                    Some(df) => df.CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev),
                    None => D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev),
                };
                if let Err(e) = created {
                    eprintln!("Skipping adapter {name} (CreateDevice failed: {e})");
                    continue;
                }
                let Some(dev) = dev else { continue };
                let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
                let ok12 = dev
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut opts12).cast(),
                        size_of_val(&opts12) as u32,
                    )
                    .is_ok();
                if !ok12 || !opts12.EnhancedBarriersSupported.as_bool() {
                    eprintln!(
                        "Skipping adapter {name}: EnhancedBarriersSupported={} (hint: set D3D12_AGILITY_DIR on Windows 10)",
                        opts12.EnhancedBarriersSupported.as_bool()
                    );
                    continue;
                }
                if let Ok(dev10) = dev.cast::<ID3D12Device10>() {
                    eprintln!(
                        "Selected hardware adapter: {name} (vendor={:#06x}, device={:#06x}, EnhancedBarriers=true, DebugLayer+GBV=on)",
                        desc.VendorId, desc.DeviceId
                    );
                    selected = Some((dev10, name));
                    break;
                }
            }
            let (device10, adapter_name) =
                selected.expect("no hardware D3D12 Enhanced Barriers adapter found");
            let _keep_dev_factory = dev_factory;
            let device: ID3D12Device = device10.cast().expect("ID3D12Device");
            let info_queue: ID3D12InfoQueue =
                device.cast().expect("ID3D12InfoQueue (Debug Layer must be active)");
            info_queue.ClearStoredMessages();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            let mut fence_value = 0u64;

            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("CreateDescriptorHeap(RTV)");

            let make_texture = |array_size: u16, initial_layout: D3D12_BARRIER_LAYOUT| -> ID3D12Resource {
                let desc1 = D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(WIDTH),
                    Height: HEIGHT,
                    DepthOrArraySize: array_size,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut res: Option<ID3D12Resource> = None;
                device10
                    .CreateCommittedResource3(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc1,
                        initial_layout,
                        None,
                        None,
                        None,
                        &mut res,
                    )
                    .expect("CreateCommittedResource3");
                res.expect("created texture")
            };

            let make_buffer = |heap_type: D3D12_HEAP_TYPE, size: u64| -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
                let initial_state = if heap_type == D3D12_HEAP_TYPE_UPLOAD {
                    D3D12_RESOURCE_STATE_GENERIC_READ
                } else {
                    D3D12_RESOURCE_STATE_COPY_DEST
                };
                let mut buf: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial_state, None, &mut buf)
                    .expect("CreateCommittedResource(buffer)");
                buf.expect("created buffer")
            };

            let fill_pattern = |seed: u8| -> Vec<u8> {
                let mut data = vec![0u8; ROW_BYTES * HEIGHT as usize];
                for (i, b) in data.iter_mut().enumerate() {
                    *b = seed.wrapping_add((i.wrapping_mul(17) ^ (i >> 3)) as u8);
                }
                data
            };

            let tex_desc_single = make_texture(1, D3D12_BARRIER_LAYOUT_COMMON).GetDesc();
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut num_rows = 0u32;
            let mut total_bytes = 0u64;
            device.GetCopyableFootprints(
                &tex_desc_single,
                0,
                1,
                0,
                Some(&raw mut footprint),
                Some(&raw mut num_rows),
                None,
                Some(&raw mut total_bytes),
            );
            assert_eq!(num_rows, HEIGHT);
            let row_pitch = footprint.Footprint.RowPitch as usize;
            assert!(row_pitch >= ROW_BYTES);

            let write_upload = |pattern: &[u8]| -> ID3D12Resource {
                let buf = make_buffer(D3D12_HEAP_TYPE_UPLOAD, total_bytes);
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).expect("Map(upload)");
                let dst = ptr.cast::<u8>();
                std::ptr::write_bytes(dst, 0, total_bytes as usize);
                for y in 0..HEIGHT as usize {
                    std::ptr::copy_nonoverlapping(
                        pattern.as_ptr().add(y * ROW_BYTES),
                        dst.add(y * row_pitch),
                        ROW_BYTES,
                    );
                }
                buf.Unmap(0, None);
                buf
            };

            let verify_readback = |buf: &ID3D12Resource, expected: &[u8], label: &str| {
                let mut ptr = std::ptr::null_mut();
                let range = D3D12_RANGE { Begin: 0, End: total_bytes as usize };
                buf.Map(0, Some(&range), Some(&mut ptr)).expect("Map(readback)");
                let src = ptr.cast::<u8>().cast_const();
                for y in 0..HEIGHT as usize {
                    let got_row = std::slice::from_raw_parts(src.add(y * row_pitch), ROW_BYTES);
                    let want_row = &expected[y * ROW_BYTES..(y + 1) * ROW_BYTES];
                    assert_eq!(got_row, want_row, "{label}: readback mismatch at row {y}");
                }
                buf.Unmap(0, Some(&D3D12_RANGE::default()));
            };

            let record_tex_barrier = |list7: &ID3D12GraphicsCommandList7,
                                      tex: &ID3D12Resource,
                                      sub: [u32; 6],
                                      sync: [u32; 2],
                                      access: [u32; 2],
                                      layout: [u32; 2]| {
                let barrier = D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
                    LayoutBefore: D3D12_BARRIER_LAYOUT(layout[0] as i32),
                    LayoutAfter: D3D12_BARRIER_LAYOUT(layout[1] as i32),
                    pResource: std::mem::transmute_copy(tex),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: sub[0],
                        NumMipLevels: sub[1],
                        FirstArraySlice: sub[2],
                        NumArraySlices: sub[3],
                        FirstPlane: sub[4],
                        NumPlanes: sub[5],
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &raw const barrier },
                };
                list7.Barrier(&[group]);
            };

            let copy_upload_to_tex = |list: &ID3D12GraphicsCommandList,
                                      dst_tex: &ID3D12Resource,
                                      dst_sub: u32,
                                      upload_buf: &ID3D12Resource| {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst_tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: dst_sub },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(upload_buf),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            };

            let copy_tex_to_readback = |list: &ID3D12GraphicsCommandList,
                                        rb_buf: &ID3D12Resource,
                                        src_tex: &ID3D12Resource,
                                        src_sub: u32| {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(rb_buf),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src_tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: src_sub },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            };

            let alloc_title: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("title allocator");
            let alloc_copy: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("copy allocator");
            let title_list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_title, None)
                .expect("title list");
            let copy_list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_copy, None)
                .expect("copy list");
            title_list.Close().expect("initial close title_list");
            copy_list.Close().expect("initial close copy_list");

            let mut run_case = |label: &str,
                            tex: &ID3D12Resource,
                            layouts: &[([u32; 6], u32)],
                            sub_expects: &[(u32, &[u8])],
                            record_title: &dyn Fn(&ID3D12GraphicsCommandList, &ID3D12GraphicsCommandList7)| {
                alloc_title.Reset().expect("reset alloc_title");
                alloc_copy.Reset().expect("reset alloc_copy");
                title_list.Reset(&alloc_title, None).expect("reset title_list");
                copy_list.Reset(&alloc_copy, None).expect("reset copy_list");

                let title_list7: ID3D12GraphicsCommandList7 = title_list.cast().expect("title_list7");
                record_title(&title_list, &title_list7);

                let (there, back) = crate::barriers::bracket_layouts(
                    tex,
                    layouts,
                    crate::barriers::ACCESS_COPY_SOURCE,
                );
                let (expected_bracketed, any_unbracketed) =
                    plan_copy_sync(layouts.iter().map(|&(_, layout)| layout));
                assert_eq!(there.len(), expected_bracketed, "{label}: bracketed count");

                let readbacks: Vec<(u32, ID3D12Resource, &[u8])> = sub_expects
                    .iter()
                    .map(|&(sub_idx, pat)| (sub_idx, make_buffer(D3D12_HEAP_TYPE_READBACK, total_bytes), pat))
                    .collect();

                emit_texture_copy_phase(!there.is_empty(), any_unbracketed, |op| match op {
                    CopyPhaseOp::TextureTo => crate::barriers::record_textures(&copy_list, &there),
                    CopyPhaseOp::GlobalCopySync => crate::barriers::record_copy_sync(&copy_list),
                    CopyPhaseOp::Copy => {
                        for (sub_idx, rb_buf, _) in &readbacks {
                            copy_tex_to_readback(&copy_list, rb_buf, tex, *sub_idx);
                        }
                    }
                    CopyPhaseOp::TextureFrom => crate::barriers::record_textures(&copy_list, &back),
                });

                let title_close = title_list.Close();
                assert!(
                    title_close.is_ok(),
                    "{label}: title_list.Close() failed: {:?}",
                    title_close.err()
                );
                let copy_close = copy_list.Close();
                assert!(
                    copy_close.is_ok(),
                    "{label}: copy_list.Close() failed (e.g. E_INVALIDARG 0x80070057): {:?}",
                    copy_close.err()
                );
                check_info_queue(&info_queue, &format!("{label} after Close"));

                let lists = [
                    Some(title_list.cast::<ID3D12CommandList>().unwrap()),
                    Some(copy_list.cast::<ID3D12CommandList>().unwrap()),
                ];
                queue.ExecuteCommandLists(&lists);
                fence_value += 1;
                queue.Signal(&fence, fence_value).expect("queue.Signal");
                fence.SetEventOnCompletion(fence_value, event).expect("SetEventOnCompletion");
                assert_eq!(WaitForSingleObject(event, 10_000), WAIT_OBJECT_0, "{label}: fence wait");
                assert_eq!(fence.GetCompletedValue(), fence_value, "{label}: fence completed");
                device
                    .GetDeviceRemovedReason()
                    .unwrap_or_else(|e| panic!("{label}: GetDeviceRemovedReason failed: {e}"));
                check_info_queue(&info_queue, &format!("{label} after ExecuteCommandLists"));

                for (sub_idx, rb_buf, expected) in &readbacks {
                    verify_readback(rb_buf, expected, &format!("{label} subresource {sub_idx}"));
                }
                eprintln!(
                    "PASS [{adapter_name}] {label}: Close()=S_OK, Execute+Fence=OK, DeviceRemovedReason=S_OK, InfoQueue errors=0, readback bytes matched"
                );
            };

            // Case 1: Texture in D3D12_BARRIER_LAYOUT_COMMON (written via copy -> unbracketed).
            let pat_common = fill_pattern(0x13);
            let up_common = write_upload(&pat_common);
            let tex_common = make_texture(1, D3D12_BARRIER_LAYOUT_COMMON);
            run_case(
                "case 1: COMMON (unbracketed)",
                &tex_common,
                &[(crate::barriers::WHOLE, 0)],
                &[(0, &pat_common)],
                &|list, _list7| {
                    copy_upload_to_tex(list, &tex_common, 0, &up_common);
                },
            );

            // Case 2a: Texture in D3D12_BARRIER_LAYOUT_GENERIC_READ (unbracketed).
            let pat_gen_read = fill_pattern(0x37);
            let up_gen_read = write_upload(&pat_gen_read);
            let tex_gen_read = make_texture(1, D3D12_BARRIER_LAYOUT_COPY_DEST);
            run_case(
                "case 2a: GENERIC_READ (unbracketed)",
                &tex_gen_read,
                &[(crate::barriers::WHOLE, 1)],
                &[(0, &pat_gen_read)],
                &|list, list7| {
                    copy_upload_to_tex(list, &tex_gen_read, 0, &up_gen_read);
                    record_tex_barrier(
                        list7,
                        &tex_gen_read,
                        crate::barriers::WHOLE,
                        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY],
                        [
                            crate::barriers::ACCESS_COPY_DEST,
                            crate::barriers::ACCESS_SHADER_RESOURCE | crate::barriers::ACCESS_COPY_SOURCE,
                        ],
                        [crate::barriers::LAYOUT_COPY_DEST, 1],
                    );
                },
            );

            // Case 2b: Texture in D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ (19, unbracketed).
            let pat_direct_read = fill_pattern(0x59);
            let up_direct_read = write_upload(&pat_direct_read);
            let tex_direct_read = make_texture(1, D3D12_BARRIER_LAYOUT_COPY_DEST);
            run_case(
                "case 2b: DIRECT_QUEUE_GENERIC_READ (unbracketed)",
                &tex_direct_read,
                &[(crate::barriers::WHOLE, 19)],
                &[(0, &pat_direct_read)],
                &|list, list7| {
                    copy_upload_to_tex(list, &tex_direct_read, 0, &up_direct_read);
                    record_tex_barrier(
                        list7,
                        &tex_direct_read,
                        crate::barriers::WHOLE,
                        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY],
                        [
                            crate::barriers::ACCESS_COPY_DEST,
                            crate::barriers::ACCESS_SHADER_RESOURCE | crate::barriers::ACCESS_COPY_SOURCE,
                        ],
                        [crate::barriers::LAYOUT_COPY_DEST, 19],
                    );
                },
            );

            // Case 3: Texture in D3D12_BARRIER_LAYOUT_COPY_SOURCE (unbracketed).
            let pat_copy_src = fill_pattern(0x7B);
            let up_copy_src = write_upload(&pat_copy_src);
            let tex_copy_src = make_texture(1, D3D12_BARRIER_LAYOUT_COPY_DEST);
            run_case(
                "case 3: COPY_SOURCE (unbracketed)",
                &tex_copy_src,
                &[(crate::barriers::WHOLE, crate::barriers::LAYOUT_COPY_SOURCE)],
                &[(0, &pat_copy_src)],
                &|list, list7| {
                    copy_upload_to_tex(list, &tex_copy_src, 0, &up_copy_src);
                    record_tex_barrier(
                        list7,
                        &tex_copy_src,
                        crate::barriers::WHOLE,
                        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_COPY],
                        [crate::barriers::ACCESS_COPY_DEST, crate::barriers::ACCESS_COPY_SOURCE],
                        [crate::barriers::LAYOUT_COPY_DEST, crate::barriers::LAYOUT_COPY_SOURCE],
                    );
                },
            );

            // Case 4: Mixed-subresource texture:
            //   subresource 0 -> RENDER_TARGET (bracketed via TextureTo/TextureFrom),
            //   subresource 1 -> COPY_SOURCE (unbracketed),
            //   subresource 2 -> COMMON (unbracketed).
            let tex_mixed = make_texture(3, D3D12_BARRIER_LAYOUT_COMMON);
            let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        PlaneSlice: 0,
                    },
                },
            };
            let rtv_handle = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&tex_mixed, Some(&rtv_desc), rtv_handle);
            let pat_mixed_rt: Vec<u8> = [0x40u8, 0x80, 0xC0, 0xFF].repeat((ROW_BYTES * HEIGHT as usize) / 4);
            let pat_mixed_copy_src = fill_pattern(0x9D);
            let pat_mixed_common = fill_pattern(0xB5);
            let up_mixed_copy_src = write_upload(&pat_mixed_copy_src);
            let up_mixed_common = write_upload(&pat_mixed_common);
            run_case(
                "case 4: mixed subresources [RENDER_TARGET, COPY_SOURCE, COMMON]",
                &tex_mixed,
                &[
                    ([0, 0, 0, 0, 0, 0], 2),
                    ([1, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_COPY_SOURCE),
                    ([2, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_COMMON),
                ],
                &[(0, &pat_mixed_rt), (1, &pat_mixed_copy_src), (2, &pat_mixed_common)],
                &|list, list7| {
                    record_tex_barrier(
                        list7,
                        &tex_mixed,
                        [0, 0, 0, 0, 0, 0],
                        [crate::barriers::SYNC_ALL, 0x40], // SYNC_RENDER_TARGET
                        [crate::barriers::ACCESS_COMMON, 0x8], // ACCESS_RENDER_TARGET
                        [crate::barriers::LAYOUT_COMMON, 2],
                    );
                    let clear_rgba = [64.0f32 / 255.0, 128.0f32 / 255.0, 192.0f32 / 255.0, 1.0];
                    list.ClearRenderTargetView(rtv_handle, &clear_rgba, None);

                    record_tex_barrier(
                        list7,
                        &tex_mixed,
                        [1, 0, 0, 0, 0, 0],
                        [crate::barriers::SYNC_ALL, crate::barriers::SYNC_COPY],
                        [crate::barriers::ACCESS_COMMON, crate::barriers::ACCESS_COPY_DEST],
                        [crate::barriers::LAYOUT_COMMON, crate::barriers::LAYOUT_COPY_DEST],
                    );
                    copy_upload_to_tex(list, &tex_mixed, 1, &up_mixed_copy_src);
                    record_tex_barrier(
                        list7,
                        &tex_mixed,
                        [1, 0, 0, 0, 0, 0],
                        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_COPY],
                        [crate::barriers::ACCESS_COPY_DEST, crate::barriers::ACCESS_COPY_SOURCE],
                        [crate::barriers::LAYOUT_COPY_DEST, crate::barriers::LAYOUT_COPY_SOURCE],
                    );

                    copy_upload_to_tex(list, &tex_mixed, 2, &up_mixed_common);
                },
            );

            CloseHandle(event).expect("CloseHandle(event)");
        }
    }
}

#[cfg(test)]
mod source_dedup_tests {
    use super::first_pointer;
    use std::sync::Arc;

    #[test]
    fn first_pointer_skips_only_prior_occurrences_of_the_same_allocation() {
        let shared = Arc::new(1u8);
        let items = vec![(0, shared.clone()), (1, Arc::new(2)), (2, shared.clone())];
        let pointer = |item: &(u8, Arc<u8>)| Arc::as_ptr(&item.1) as usize;

        assert!(first_pointer(&items, 0, pointer));
        assert!(first_pointer(&items, 1, pointer));
        assert!(!first_pointer(&items, 2, pointer));
    }
}
