//! The device budget: network groups and device memory.
//!
//! HailoRT 5.5 configures at most 26 network groups ("core ops") on a
//! device, for every process using it together
//! ([`halo_hailo::MAX_NETWORK_GROUPS`]); one more fails at configure with
//! HAILO_INVALID_OPERATION. Cohere Transcribe takes 14, a Parakeet model 9,
//! Qwen3-VL-2B 3, Whisper and Qwen3-1.7B 2, a vision net 1. The device's own
//! memory (7.2 GB on the Hailo-10H) is the other limit.
//!
//! Closing a model gives neither back. The VDevice keeps every core op it
//! configured until it is released (HailoRT 5.5 `VDeviceBase::configure`
//! holds them in `m_vdevice_core_ops`, and the device's count of core ops
//! only grows meanwhile); halod has one VDevice for its whole life, so what
//! a model configured stays on the device until the process exits, unloaded
//! or not. Loading it again with the same HEF and settings reuses the same
//! core ops (and most of the memory): that is free.
//!
//! So before a load, under the load gate, halod checks that a model not
//! configured yet fits beside the ones configured since it started, within
//! `device_network_groups − network_group_reserve`, and that its
//! `device_mb` fits in the device memory that is free (the device's
//! reading, else the configured models' estimates) less
//! `device_mem_reserve_mb`. If not:
//!
//! 1. when it fits beside the pinned models and every non-pinned model on
//!    the device is idle (no request running or queued, none finished less
//!    than [`super::Options::evict_grace`] ago), halod restarts: the request
//!    gets 503 with `Retry-After`, the pinned models come back, and the
//!    retry finds the room;
//! 2. otherwise the load is refused with [`super::ManagerError::DeviceFull`],
//!    naming what holds the device: 503 while models in use hold it, 409
//!    when the model cannot fit beside the pinned models at all.
//!
//! A pinned model or one in use is never taken down for room.

use std::sync::Arc;

use halo_proto::{ModelState, now_ms};
use tracing::warn;

use super::health::HANG_AFTER;
use super::{Inner, ManagerError};

/// A catalog model as the planner sees it.
#[derive(Debug, Clone)]
pub(super) struct Entry {
    pub id: String,
    pub network_groups: u32,
    pub device_mb: u64,
    pub pinned: bool,
    /// Configured on the device since halod started (loaded, or loaded
    /// once): its network groups stay taken until the restart.
    pub configured: bool,
    /// Loaded now: a restart takes it down.
    pub loaded: bool,
    /// Loaded, with requests running or queued, or used moments ago.
    pub busy: bool,
}

/// What loads may still take.
#[derive(Debug, Clone, Copy)]
pub(super) struct Room {
    /// Network groups halod may use in all.
    pub network_groups: u32,
    /// Device memory a load may take now, in MB, the reserve already kept
    /// back (may be negative); None = unknown, not checked.
    pub free_mb: Option<i64>,
    /// Device memory all models together may take (the total less the
    /// reserve): what a restart leaves to the pinned models and this one.
    pub usable_mb: Option<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Plan {
    Fits,
    /// Only a restart frees enough; why.
    Restart(String),
    /// Nothing that may go makes room. `permanent`: it cannot fit beside the
    /// pinned models, so no retry helps.
    Full {
        msg: String,
        permanent: bool,
    },
}

/// How to make room on the device for `id`.
pub(super) fn plan(id: &str, entries: &[Entry], room: Room) -> Plan {
    let Some(me) = entries.iter().find(|e| e.id == id) else {
        return Plan::Fits;
    };
    if me.configured {
        // Its core ops are still on the device: a reload takes them again.
        return Plan::Fits;
    }
    let others: Vec<&Entry> = entries.iter().filter(|e| e.id != id && e.configured).collect();
    let used: u32 = others.iter().map(|e| e.network_groups).sum();
    let fits = |in_use: u32, free_mb: Option<i64>| {
        in_use + me.network_groups <= room.network_groups && free_mb.is_none_or(|f| me.device_mb as i64 <= f)
    };
    if fits(used, room.free_mb) {
        return Plan::Fits;
    }

    // 1. A restart: everything on the device goes, the pinned models come
    // back. Judged on the estimates, not on the reading: models take more
    // than estimated (a vision net's on-device NMS buffers), and only a
    // restart shows how much. A restart is planned only while a non-pinned
    // model is on the device, so a wrong guess costs one, not a loop.
    let pinned = |e: &&Entry| e.pinned && e.id != id;
    let pinned_ng: u32 = entries.iter().filter(pinned).map(|e| e.network_groups).sum();
    let pinned_mb: i64 = entries.iter().filter(pinned).map(|e| e.device_mb as i64).sum();
    let beside_pinned = fits(pinned_ng, room.usable_mb.map(|u| u - pinned_mb));
    let freed: Vec<&str> = others.iter().filter(|e| !e.pinned).map(|e| e.id.as_str()).collect();
    let in_use = others.iter().any(|e| !e.pinned && e.busy);
    let short = shortfall(me, used, room);
    if beside_pinned && !freed.is_empty() && !in_use {
        return Plan::Restart(format!(
            "making room for {id} ({short}): only a restart frees what {} took",
            freed.join(", ")
        ));
    }

    // 2. Refuse.
    let ng_short = used + me.network_groups > room.network_groups;
    let mem_short = room.free_mb.is_some_and(|f| me.device_mb as i64 > f);
    let holders: Vec<String> = others
        .iter()
        .map(|e| {
            let mut figures = Vec::new();
            if ng_short || !mem_short {
                figures.push(e.network_groups.to_string());
            }
            if mem_short {
                figures.push(format!("~{} MB", e.device_mb));
            }
            let tag = if e.pinned {
                " pinned"
            } else if e.busy {
                " in use"
            } else if !e.loaded {
                " unloaded"
            } else {
                ""
            };
            format!("{} {}{tag}", e.id, figures.join(" / "))
        })
        .collect();
    let why = if beside_pinned && freed.is_empty() {
        // Only the pinned models are on the device, and they (or the
        // runtime) take more than their estimates.
        "; the device has less than that free beside the pinned models".to_owned()
    } else if beside_pinned {
        "; models in use hold the rest, retry once they are idle".to_owned()
    } else if entries.iter().any(|e| pinned(&e)) {
        "; it cannot load beside the pinned models".to_owned()
    } else {
        "; that is more than the device has".to_owned()
    };
    let holders = match holders.is_empty() {
        true => String::new(),
        false => format!(" ({})", holders.join(", ")),
    };
    Plan::Full {
        msg: format!("device full: {id} needs {short}{holders}{why}"),
        permanent: !beside_pinned,
    }
}

impl Inner {
    /// Make room on the device for `id` (see the module docs). The caller
    /// holds `id`'s lock and the load gate.
    pub(super) async fn fit_device(self: &Arc<Self>, id: &str) -> Result<(), ManagerError> {
        let reading = self.read_device_memory().await;
        let room = Room {
            network_groups: self.cfg.network_group_budget(),
            free_mb: self.device_free_mb(reading, self.on_device_mb()),
            usable_mb: self.device_usable_mb(reading),
        };
        match plan(id, &self.budget_entries(), room) {
            Plan::Fits => Ok(()),
            Plan::Restart(why) => {
                self.request_recycle(why.clone());
                Err(ManagerError::Restarting(why))
            }
            Plan::Full { msg, permanent } => {
                warn!("{msg}");
                Err(ManagerError::DeviceFull {
                    model: id.into(),
                    msg,
                    permanent,
                })
            }
        }
    }

    fn budget_entries(&self) -> Vec<Entry> {
        let recent = now_ms().saturating_sub(self.opts.evict_grace.as_millis() as u64);
        self.slots
            .lock()
            .iter()
            .map(|s| {
                let loaded = s.worker.is_some();
                Entry {
                    id: s.spec.id.clone(),
                    network_groups: s.network_groups,
                    device_mb: s.device_mb,
                    pinned: s.spec.pinned,
                    configured: s.on_device(),
                    loaded,
                    busy: loaded
                        && (s.state != ModelState::Ready
                            || s.running > 0
                            || s.queue_len() > 0
                            || s.last_used.unwrap_or(0) > recent),
                }
            })
            .collect()
    }

    /// Estimated device memory of the models configured on the device.
    fn on_device_mb(&self) -> u64 {
        self.slots
            .lock()
            .iter()
            .filter(|s| s.on_device())
            .map(|s| s.device_mb)
            .sum()
    }

    /// Device memory a load may take: [`Self::device_usable_mb`] less what
    /// is in use (the reading, else `used_est_mb`). None if the total is
    /// unknown.
    pub(super) fn device_free_mb(&self, reading: Option<(u64, u64)>, used_est_mb: u64) -> Option<i64> {
        let used = reading.map_or(used_est_mb, |(used, _)| used);
        Some(self.device_usable_mb(reading)? - used as i64)
    }

    /// Device memory all models together may take: the total (config, else
    /// the reading, else the device's nominal size) less the reserve.
    fn device_usable_mb(&self, reading: Option<(u64, u64)>) -> Option<i64> {
        let total = Some(self.cfg.device_mem_mb)
            .filter(|&mb| mb > 0)
            .or(reading.map(|(_, total)| total))
            .or_else(|| self.device.memory_mb())?;
        Some(total as i64 - self.cfg.device_mem_reserve_mb as i64)
    }

    /// A fresh `(used, total)` reading of the device memory, also kept for
    /// the status; the last one if the device does not answer in time.
    async fn read_device_memory(&self) -> Option<(u64, u64)> {
        let device = self.device.clone();
        let read = tokio::task::spawn_blocking(move || device.memory_reading_mb());
        match tokio::time::timeout(HANG_AFTER, read).await {
            Ok(Ok(Some(reading))) => {
                self.device_memory.lock().0 = Some(reading);
                Some(reading)
            }
            _ => self.device_memory.lock().0,
        }
    }

    /// Warn at start when the pinned models cannot all fit on the device:
    /// the last of them to load will be refused.
    pub(super) async fn check_pinned_fit(&self) {
        let pinned: Vec<(String, u32, u64)> = self
            .slots
            .lock()
            .iter()
            .filter(|s| s.spec.pinned)
            .map(|s| (s.spec.id.clone(), s.network_groups, s.device_mb))
            .collect();
        if pinned.is_empty() {
            return;
        }
        let list = |f: &dyn Fn(&(String, u32, u64)) -> String| pinned.iter().map(f).collect::<Vec<_>>().join(", ");
        let ng: u32 = pinned.iter().map(|p| p.1).sum();
        let max = self.cfg.network_group_budget();
        if ng > max {
            warn!(
                "the pinned models need {ng} network groups, halod may use {max}: {}; they cannot all load",
                list(&|(id, n, _)| format!("{id} {n}"))
            );
        }
        let mb: u64 = pinned.iter().map(|p| p.2).sum();
        let reading = self.read_device_memory().await;
        if let Some(free) = self.device_usable_mb(reading)
            && mb as i64 > free
        {
            warn!(
                "the pinned models need ~{mb} MB of device memory, {free} MB can be used: {}; they cannot all load",
                list(&|(id, _, mb)| format!("{id} ~{mb} MB"))
            );
        }
    }
}

/// `3 network groups, 25 of 26 are in use` and/or `~3379 MB of device
/// memory, 1200 MB are free`.
fn shortfall(me: &Entry, used: u32, room: Room) -> String {
    let mut parts = Vec::new();
    if used + me.network_groups > room.network_groups {
        let s = if me.network_groups == 1 { "" } else { "s" };
        parts.push(format!(
            "{} network group{s}, {used} of {} are in use",
            me.network_groups, room.network_groups
        ));
    }
    if let Some(f) = room.free_mb.filter(|&f| me.device_mb as i64 > f) {
        parts.push(format!(
            "~{} MB of device memory, {} MB are free",
            me.device_mb,
            f.max(0)
        ));
    }
    parts.join(" and ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(id, network groups, device MB)`, never loaded, not pinned.
    fn entry(id: &str, network_groups: u32, device_mb: u64) -> Entry {
        Entry {
            id: id.into(),
            network_groups,
            device_mb,
            pinned: false,
            configured: false,
            loaded: false,
            busy: false,
        }
    }

    /// Loaded now, idle.
    fn loaded(mut e: Entry) -> Entry {
        e.configured = true;
        e.loaded = true;
        e
    }

    /// Loaded once since the start, unloaded since.
    fn unloaded(mut e: Entry) -> Entry {
        e.configured = true;
        e
    }

    fn pinned(mut e: Entry) -> Entry {
        e.pinned = true;
        e
    }

    fn busy(mut e: Entry) -> Entry {
        e.busy = true;
        e
    }

    const ROOM: Room = Room {
        network_groups: 26,
        free_mb: None,
        usable_mb: None,
    };

    /// Cohere (14) and Parakeet (9) pinned and loaded: 23 of 26.
    fn asr_pair() -> Vec<Entry> {
        vec![
            loaded(pinned(entry("cohere", 14, 700))),
            loaded(pinned(entry("fluid", 9, 1600))),
        ]
    }

    #[test]
    fn what_fits_just_loads_and_a_reload_is_free() {
        let mut e = asr_pair();
        e.push(entry("qwen", 3, 3400));
        assert_eq!(plan("qwen", &e, ROOM), Plan::Fits, "23 + 3 = 26");
        assert_eq!(plan("unknown", &e, ROOM), Plan::Fits);
        // Full, but yolo's core ops are still on the device.
        e[2] = loaded(e[2].clone());
        e.push(unloaded(entry("yolo", 1, 40)));
        assert_eq!(plan("yolo", &e, ROOM), Plan::Fits, "26 + 1, configured already");
    }

    #[test]
    fn unloaded_models_hold_their_network_groups_until_a_restart() {
        let mut e = asr_pair();
        e.extend([
            unloaded(entry("yolo_a", 1, 40)),
            loaded(entry("whisper", 2, 450)),
            entry("yolo_b", 1, 40),
        ]);
        // 23 + 1 + 2 = 26 configured, though yolo_a is closed.
        assert_eq!(
            plan("yolo_b", &e, ROOM),
            Plan::Restart(
                "making room for yolo_b (1 network group, 26 of 26 are in use): \
                 only a restart frees what yolo_a, whisper took"
                    .into()
            )
        );
        // Whisper busy: a restart would take it down.
        e[3] = busy(e[3].clone());
        let Plan::Full { msg, permanent } = plan("yolo_b", &e, ROOM) else {
            panic!()
        };
        assert!(!permanent, "fits once whisper is idle");
        assert_eq!(
            msg,
            "device full: yolo_b needs 1 network group, 26 of 26 are in use \
             (cohere 14 pinned, fluid 9 pinned, yolo_a 1 unloaded, whisper 2 in use); \
             models in use hold the rest, retry once they are idle"
        );
    }

    #[test]
    fn pinned_models_are_never_dropped_and_never_fitting_is_permanent() {
        let mut e = asr_pair();
        e.push(loaded(entry("qwen", 3, 3400)));
        e.push(entry("yolo", 1, 40));
        // qwen is idle and not pinned: a restart frees it.
        let Plan::Restart(why) = plan("yolo", &e, ROOM) else {
            panic!("{:?}", plan("yolo", &e, ROOM))
        };
        assert!(
            why.starts_with("making room for yolo (1 network group, 26 of 26 are in use)"),
            "{why}"
        );
        // Busy pinned models do not stop the restart; they come back.
        e[0] = busy(e[0].clone());
        assert!(matches!(plan("yolo", &e, ROOM), Plan::Restart(_)));
        // Beside the pinned models alone it can never fit.
        e.push(entry("big", 4, 100));
        let Plan::Full { msg, permanent } = plan("big", &e, ROOM) else {
            panic!()
        };
        assert!(permanent);
        assert_eq!(
            msg,
            "device full: big needs 4 network groups, 26 of 26 are in use \
             (cohere 14 pinned, fluid 9 pinned, qwen 3); it cannot load beside the pinned models"
        );
        // Only pinned models on the device: a restart frees nothing.
        let e = vec![loaded(pinned(entry("a", 25, 1))), entry("b", 2, 1)];
        assert!(matches!(plan("b", &e, ROOM), Plan::Full { permanent: true, .. }));
    }

    #[test]
    fn a_restart_counts_the_pinned_models_it_reloads() {
        // A pinned model not loaded yet (still loading at start) comes back
        // after a restart too.
        let e = vec![
            pinned(entry("cohere", 14, 700)),
            loaded(pinned(entry("fluid", 9, 1600))),
            loaded(entry("whisper", 2, 450)),
            entry("qwen", 3, 3400),
        ];
        let room = |network_groups| Room {
            network_groups,
            free_mb: None,
            usable_mb: None,
        };
        // 9 + 2 in use, + 3 = 14.
        assert_eq!(plan("qwen", &e, room(14)), Plan::Fits);
        // A restart would leave fluid's 9 + qwen's 3 = 12 if cohere did not
        // come back with it, but it does: 14 + 9 + 3 = 26.
        assert!(matches!(plan("qwen", &e, room(13)), Plan::Full { permanent: true, .. }));
    }

    #[test]
    fn device_memory_is_budgeted_too() {
        let mut e = asr_pair();
        e.extend([
            loaded(entry("yolo", 1, 40)),
            unloaded(entry("pose", 1, 60)),
            entry("qwen", 3, 3400),
        ]);
        // The pinned models take 2300 of `usable`.
        let room = |free, usable| Room {
            network_groups: 30,
            free_mb: Some(free),
            usable_mb: Some(usable),
        };
        assert_eq!(plan("qwen", &e, room(3400, 6000)), Plan::Fits);
        // 3350 free; after a restart 6000 - 2300 = 3700 would be, even if
        // the estimates of yolo and pose say they free only 100.
        assert!(matches!(plan("qwen", &e, room(3350, 6000)), Plan::Restart(_)));
        let Plan::Full { msg, permanent } = plan("qwen", &e, room(3000, 5600)) else {
            panic!()
        };
        assert!(permanent);
        assert_eq!(
            msg,
            "device full: qwen needs ~3400 MB of device memory, 3000 MB are free \
             (cohere ~700 MB pinned, fluid ~1600 MB pinned, yolo ~40 MB, pose ~60 MB unloaded); \
             it cannot load beside the pinned models"
        );
        // Only the pinned models on the device, and the reading says they
        // take more than estimated: refused, not for good (no restart helps
        // now, but the reading varies).
        let pinned_only: Vec<Entry> = e.iter().filter(|x| x.pinned || x.id == "qwen").cloned().collect();
        assert_eq!(
            plan("qwen", &pinned_only, room(3200, 6000)),
            Plan::Full {
                msg: "device full: qwen needs ~3400 MB of device memory, 3200 MB are free \
                      (cohere ~700 MB pinned, fluid ~1600 MB pinned); \
                      the device has less than that free beside the pinned models"
                    .into(),
                permanent: false,
            }
        );
        // Short of both.
        let both = Room {
            network_groups: 26,
            free_mb: Some(-20),
            usable_mb: Some(6000),
        };
        e[2] = busy(e[2].clone());
        let Plan::Full { msg, .. } = plan("qwen", &e, both) else {
            panic!()
        };
        assert!(
            msg.starts_with(
                "device full: qwen needs 3 network groups, 25 of 26 are in use and \
                 ~3400 MB of device memory, 0 MB are free (cohere 14 / ~700 MB pinned,"
            ),
            "{msg}"
        );
    }

    #[test]
    fn a_model_bigger_than_the_device() {
        let e = vec![entry("huge", 27, 100)];
        let Plan::Full { msg, permanent } = plan("huge", &e, ROOM) else {
            panic!()
        };
        assert!(permanent);
        assert_eq!(
            msg,
            "device full: huge needs 27 network groups, 0 of 26 are in use; that is more than the device has"
        );
    }
}
