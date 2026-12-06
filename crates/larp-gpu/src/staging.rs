//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). Free arenas are re-checked under the lock
//! before taking a newly made arena, and excess or stale idle arenas are dropped.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
/// Maximum number of idle 16 MiB arenas retained per [`Staging`].
const MAX_IDLE_ARENAS: usize = 4;

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    /// Last coarse timestamp (ms) when a piece was cut from this arena.
    last_used_ms: u64,
}

/// Idle arenas evicted under a [`Staging`] lock, to be dropped after releasing the lock.
pub(crate) struct Trimmed(#[allow(dead_code)] Vec<Arena>);

/// A user's arenas.
pub(crate) struct Staging {
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        let need_new = self
            .current
            .is_none_or(|i| self.arenas[i].as_ref().is_none_or(|a| a.used + piece > ARENA));
        if need_new {
            let finished = crate::host::finished();
            let current = self.current;
            let free = self.arenas.iter().enumerate().position(|(i, slot)| {
                Some(i) != current && slot.as_ref().is_some_and(|a| a.waiting == 0 && a.sent_in <= finished)
            });
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].as_mut().expect("free slot holds an arena").used = 0;
            self.current = Some(i);
            let _ = self.trim_idle_inner(finished, None);
        } else if self.arenas.len() > MAX_IDLE_ARENAS + 1 {
            let _ = self.trim_idle_inner(crate::host::finished(), None);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; for an arena, free
    /// arenas and the current arena are re-checked under the lock first,
    /// and `made` is only added if none can hold the piece (otherwise `made`
    /// is dropped). `Err(made)`, with nothing changed, where `made` cannot
    /// hold the piece (an arena for a piece over [`ARENA_PIECE_MOST`], a
    /// buffer of its own shorter than `len`): never for the `len` of the
    /// [`Want`] it was made for.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        if let Ok(piece) = self.cut(len) {
            return Ok(piece);
        }
        let arena = Arena {
            buffer: made.buffer,
            data: made.data,
            used: 0,
            waiting: 0,
            sent_in: 0,
            last_used_ms: crate::host::coarse_ms(),
        };
        let i = match self.arenas.iter().position(Option::is_none) {
            Some(i) => {
                self.arenas[i] = Some(arena);
                i
            }
            None => {
                self.arenas.push(Some(arena));
                self.arenas.len() - 1
            }
        };
        self.current = Some(i);
        let piece = len.max(1).next_multiple_of(16);
        Ok(self.cut_current(piece))
    }

    /// Tries [`Staging::cut`] first under the lock, then [`Staging::cut_with`]
    /// of `made` where there is some and it holds the piece. What of `made`
    /// is not used stays in it, for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        let want = match self.cut(len) {
            Ok(piece) => return Ok(piece),
            Err(want) => want,
        };
        let Some(m) = made.take() else {
            return Err(want);
        };
        match self.cut_with(len, m) {
            Ok(piece) => Ok(piece),
            Err(m) => {
                *made = Some(m);
                Err(want)
            }
        }
    }

    /// Drops idle arenas beyond [`MAX_IDLE_ARENAS`] or unused for `max_idle_ms`
    /// without shifting indices of retained arenas; returns evicted arenas to be
    /// dropped outside the caller's lock.
    pub(crate) fn trim_idle(&mut self, finished: u64, now_ms: u64, max_idle_ms: u64) -> Trimmed {
        Trimmed(self.trim_idle_inner(finished, Some((now_ms, max_idle_ms))))
    }

    fn trim_idle_inner(&mut self, finished: u64, age_limit: Option<(u64, u64)>) -> Vec<Arena> {
        let mut idle = 0usize;
        let mut dropped = Vec::new();
        let current = self.current;
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            let Some(a) = slot else { continue };
            if a.waiting != 0 || a.sent_in > finished {
                continue;
            }
            let expired = age_limit.is_some_and(|(now, max_idle)| now.saturating_sub(a.last_used_ms) >= max_idle);
            if Some(i) == current {
                if expired {
                    self.current = None;
                    if let Some(a) = slot.take() {
                        dropped.push(a);
                    }
                }
                continue;
            }
            idle += 1;
            if idle > MAX_IDLE_ARENAS || expired {
                if let Some(a) = slot.take() {
                    dropped.push(a);
                }
            }
        }
        while self.arenas.last().is_some_and(Option::is_none) {
            self.arenas.pop();
        }
        if self.arenas.is_empty() && self.arenas.capacity() > MAX_IDLE_ARENAS {
            self.arenas.shrink_to_fit();
        }
        dropped
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().expect("current slot holds an arena");
        let at = a.used;
        a.used += piece;
        a.waiting += 1;
        a.last_used_ms = crate::host::coarse_ms();
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(a) = arena.and_then(|i| self.arenas.get_mut(i)).and_then(Option::as_mut) {
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
        }
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}
