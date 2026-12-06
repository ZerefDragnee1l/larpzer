//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.
//!
//! The hero composite's scissor ([`HERO_COMPOSITE`]) leaves a cinematic's
//! bars unwritten on the texture the title presents; the scissor is kept
//! for the present ([`take_bars`]), which repaints the bars on the frames
//! generated from the texture.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// The title's hero composite where the interface is no plane of the
/// present: the draw that puts the scene into the texture the title
/// presents, before the interface composite. Its scissor leaves the bars
/// of a cinematic's aspect unwritten — they stay the target's clear
/// colour on the title's picture — and the scissor of each such draw
/// into a presented texture is kept for the present ([`take_bars`]),
/// which repaints them on the frames generated from it. The hashes are
/// of frames 9190/10055's captures (F7).
pub(crate) const HERO_COMPOSITE: [&str; 2] = ["7affbd5bbaa830f3", "7c649c422f6208e4"];

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), and the capture has not been
/// switched off with `LARP_FG_HUDLESS=0` (the escape hatch if the composite
/// detection ever misbehaves on a machine: frame generation then works
/// exactly as it did before this capture existed).
#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        OFF.store(off, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
    }
    !OFF.load(Ordering::Relaxed)
        && (crate::dlssfg::generated_each() != 0
            || (crate::slfg::live() && crate::dlssfg::asked_count() != 0))
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: ID3D12Resource,
}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

const HUD_RING: usize = 6;

struct HudlessSlot {
    texture: ID3D12Resource,
    submitted_fence: u64,
}

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    slots: [HudlessSlot; HUD_RING],
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

/// The scissor rects of the hero composite's draws into each presented
/// texture ([`hero_scissor`]), drained by [`take_bars`] at its present.
static BARS: Mutex<Vec<(usize, RECT)>> = Mutex::new(Vec::new());

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture; the
// hero composite's draws whose scissor was kept, and the presents that
// repaint bars on generated frames.
static HUD_COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;
const HUD_BAR_DRAWS: usize = 7;
const HUD_BAR_FRAMES: usize = 8;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents ([`SHOWN`]) and
/// the draw is the title's hero composite ([`HERO_COMPOSITE`]), its
/// scissor is kept for the present ([`take_bars`]); if it is the title's
/// interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle,
/// one instance), the target as it is now, the frame without the
/// interface, is copied into a texture of ours, recorded into `list` in
/// front of the draw; the present after the list's submission takes it as
/// the colour without the interface. One copy a list. Other pipelines
/// that draw into a presented texture are named in the log once each with
/// their shader hashes: the interface is in the copy if one of them draws
/// it before the composite, and the hashes say whether the composite's are
/// [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(
    list: &HostList,
    target: This,
    pipeline: &HostPipeline,
    triangle: bool,
    scissors: &[RECT],
) {
    let Some(texture) = crate::resource::host_resource(target) else {
        return;
    };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    if HERO_COMPOSITE
        .iter()
        .all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash))
    {
        hero_scissor(shown, scissors);
    }
    let composite =
        triangle && INTERFACE_COMPOSITE.iter().all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash));
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let Some(copy) = hudless_texture(texture, id) else { return };
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// Before a draw of the hero composite ([`HERO_COMPOSITE`]) into presented
/// texture `shown` (its address): its scissor, under which a cinematic's
/// aspect leaves the bars unwritten, is kept for the present
/// ([`take_bars`]).
pub(crate) fn hero_scissor(shown: usize, scissors: &[RECT]) {
    if scissors.is_empty() {
        return;
    }
    let mut bars = lock(&BARS);
    let mut added = false;
    for sc in scissors {
        let r = RECT {
            left: sc.left.max(0),
            top: sc.top.max(0),
            right: sc.right,
            bottom: sc.bottom,
        };
        if r.left >= r.right || r.top >= r.bottom {
            continue;
        }
        if bars.iter().any(|(t, s)| *t == shown && *s == r) {
            continue;
        }
        bars.push((shown, r));
        added = true;
    }
    if added {
        HUD_COUNTS[HUD_BAR_DRAWS].fetch_add(1, Ordering::Relaxed);
        // A frame's worth of draws; entries of textures never presented
        // again are let go with the oldest.
        if bars.len() > 128 {
            let n = bars.len() - 128;
            bars.drain(..n);
        }
    }
}

/// The rectangles of presented texture `shown` (its address; `size` its
/// width and height) the hero composite's scissor left unwritten since
/// its last present — a cinematic's bars, which stay the clear colour on
/// the title's picture — for the frames generated from it to repaint.
/// The recorded scissors are drained; empty where they covered the whole
/// texture (no bars).
pub(crate) fn take_bars(shown: usize, size: [u32; 2]) -> Vec<RECT> {
    let scissors = {
        let mut bars = lock(&BARS);
        let mut out = Vec::new();
        bars.retain(|(t, r)| {
            if *t == shown {
                out.push(*r);
                false
            } else {
                true
            }
        });
        out
    };
    if scissors.is_empty() {
        return Vec::new();
    }
    let bars = complement(&scissors, size);
    if !bars.is_empty() {
        HUD_COUNTS[HUD_BAR_FRAMES].fetch_add(1, Ordering::Relaxed);
    }
    bars
}

/// What of `size` ([width, height]) the `scissors` do not cover, as
/// rectangles: the bars. The scissors' union is taken out of the whole
/// texture, rectangle by rectangle; past a bound the answer is none (a
/// scissor set that is not a few rectangles is not a cinematic's).
fn complement(scissors: &[RECT], size: [u32; 2]) -> Vec<RECT> {
    let whole = RECT {
        left: 0,
        top: 0,
        right: size[0] as i32,
        bottom: size[1] as i32,
    };
    let mut free = vec![whole];
    for sc in scissors {
        let cut = RECT {
            left: sc.left.clamp(whole.left, whole.right),
            top: sc.top.clamp(whole.top, whole.bottom),
            right: sc.right.clamp(whole.left, whole.right),
            bottom: sc.bottom.clamp(whole.top, whole.bottom),
        };
        if cut.left >= cut.right || cut.top >= cut.bottom {
            continue;
        }
        let mut next: Vec<RECT> = Vec::with_capacity(free.len() + 3);
        for r in free.drain(..) {
            if cut.right <= r.left
                || cut.left >= r.right
                || cut.bottom <= r.top
                || cut.top >= r.bottom
            {
                next.push(r);
                continue;
            }
            let xl = r.left.max(cut.left);
            let xr = r.right.min(cut.right);
            let yt = r.top.max(cut.top);
            let yb = r.bottom.min(cut.bottom);
            // What of `r` the cut does not cover: the full-height strips
            // beside it, and the strips above and below it between them.
            if cut.left > r.left {
                next.push(RECT {
                    left: r.left,
                    top: r.top,
                    right: xl,
                    bottom: r.bottom,
                });
            }
            if cut.right < r.right {
                next.push(RECT {
                    left: xr,
                    top: r.top,
                    right: r.right,
                    bottom: r.bottom,
                });
            }
            if yt > r.top {
                next.push(RECT {
                    left: xl,
                    top: r.top,
                    right: xr,
                    bottom: yt,
                });
            }
            if yb < r.bottom {
                next.push(RECT {
                    left: xl,
                    top: yb,
                    right: xr,
                    bottom: r.bottom,
                });
            }
        }
        if next.len() > 256 {
            return Vec::new();
        }
        free = next;
    }
    free.retain(|r| r.left < r.right && r.top < r.bottom);
    free
}

/// One of the six textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names and whose last GPU submission has finished), made like
/// `target` in the swap chain's format; `None` if `target` is no plain 2D
/// texture of a format that is shown, or all six are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&HUD_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let slots = (0..HUD_RING)
            .map(|_| {
                let texture = crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST)?;
                Some(HudlessSlot { texture, submitted_fence: 0 })
            })
            .collect::<Option<Vec<_>>>()?;
        let slots: [HudlessSlot; HUD_RING] = slots.try_into().ok()?;
        *slot = Some(HudlessTextures { size, format: format.0, slots });
    }
    let slots = &slot.as_ref()?.slots;
    // A texture a copy still to be presented names or whose GPU work is
    // still in-flight under frame generation is not written over.
    let pending = lock(&HUD_PENDING);
    let submitted = lock(&HUD_SUBMITTED);
    let finished = crate::host::finished();
    let busy = |s: &HudlessSlot| {
        if finished < s.submitted_fence {
            return true;
        }
        let at = s.texture.as_raw() as usize;
        pending.iter().chain(submitted.iter()).any(|c| c.texture.as_raw() as usize == at)
    };
    for i in 0..HUD_RING {
        let pick = (id as usize + i) % HUD_RING;
        if !busy(&slots[pick]) {
            return Some(slots[pick].texture.clone());
        }
    }
    drop((pending, submitted));
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let fence = crate::host::started();
        let tex_addr = copied.texture.as_raw() as usize;
        {
            let mut submitted = lock(&HUD_SUBMITTED);
            if submitted.len() >= 8 {
                submitted.remove(0);
            }
            submitted.push(copied);
        }
        if let Some(textures) = lock(&HUD_TEXTURES).as_mut() {
            for slot in &mut textures.slots {
                if slot.texture.as_raw() as usize == tex_addr {
                    slot.submitted_fence = slot.submitted_fence.max(fence);
                    break;
                }
            }
        }
    }
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let first = {
        let mut submitted = lock(&HUD_SUBMITTED);
        let first = submitted.iter().position(|c| c.target == shown_addr).map(|i| submitted.remove(i));
        submitted.retain(|c| c.target != shown_addr);
        first
    };
    if let Some(ref copy) = first {
        let fence = crate::host::started();
        let tex_addr = copy.texture.as_raw() as usize;
        if let Some(textures) = lock(&HUD_TEXTURES).as_mut() {
            for slot in &mut textures.slots {
                if slot.texture.as_raw() as usize == tex_addr {
                    slot.submitted_fence = slot.submitted_fence.max(fence);
                    break;
                }
            }
        }
    }
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            bar_draws = take(HUD_BAR_DRAWS),
            bar_frames = take(HUD_BAR_FRAMES),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    first.map(|c| c.texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complement_finds_cinematic_bars_and_ignores_full_scissor() {
        let full = [RECT { left: 0, top: 0, right: 3840, bottom: 2160 }];
        assert!(complement(&full, [3840, 2160]).is_empty());

        let letterbox = [RECT { left: 0, top: 104, right: 3840, bottom: 2056 }];
        assert_eq!(
            complement(&letterbox, [3840, 2160]),
            vec![
                RECT { left: 0, top: 0, right: 3840, bottom: 104 },
                RECT { left: 0, top: 2056, right: 3840, bottom: 2160 },
            ]
        );
    }

    #[test]
    fn hero_scissor_and_take_bars_drain_per_target() {
        let target_a = 0x1111_0001usize;
        let target_b = 0x2222_0002usize;
        hero_scissor(target_a, &[RECT { left: 0, top: 24, right: 1280, bottom: 696 }]);
        hero_scissor(target_b, &[RECT { left: 0, top: 0, right: 1280, bottom: 720 }]);

        assert_eq!(
            take_bars(target_a, [1280, 720]),
            vec![
                RECT { left: 0, top: 0, right: 1280, bottom: 24 },
                RECT { left: 0, top: 696, right: 1280, bottom: 720 },
            ]
        );
        // Drained on first take_bars.
        assert!(take_bars(target_a, [1280, 720]).is_empty());
        assert!(take_bars(target_b, [1280, 720]).is_empty());
    }
}
