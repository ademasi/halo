//! The device budget: network groups and device memory.
//!
//! HailoRT 5.5 configures at most 26 network groups ("core ops") on a
//! device, for every process using it together
//! ([`halo_hailo::MAX_NETWORK_GROUPS`]); one more fails at configure with
//! HAILO_INVALID_OPERATION. Cohere Transcribe takes 14, a Parakeet model 9,
//! Qwen3-VL-2B 3, Whisper and Qwen3-1.7B 2, a vision net 1. The device's own
//! memory (7.2 GB on the Hailo-10H) is the other limit.
//!
//! Before a load, under the load gate, halod checks that the model's
//! network groups fit beside the loaded models' within
//! `device_network_groups − network_group_reserve`, and that its `device_mb`
//! fits in the device memory that is free (the device's reading, else the
//! loaded models' estimates) less `device_mem_reserve_mb`. If not, it makes
//! room, never touching a pinned model or one in use (requests running or
//! queued, or one finished less than [`super::Options::evict_grace`] ago,
//! so that a model serving a stream of requests is not evicted in the gap
//! between two of them):
//!
//! 1. idle classic nets (vision nets and manifest ASR models such as Cohere
//!    and Parakeet, which give the device back when closed) are closed,
//!    least recently used first, until the model fits;
//! 2. when that is not enough but a restart would be (GenAI models free the
//!    device only with the process, see `recycle`), and every non-pinned
//!    model is idle, halod restarts: the request gets 503 with
//!    `Retry-After`, and its retry finds the room;
//! 3. otherwise the load is refused with [`super::ManagerError::DeviceFull`],
//!    naming what holds the device: 503 while models in use hold it, 409
//!    when the model cannot fit beside the pinned models at all.

use std::sync::Arc;

use halo_proto::{ModelState, now_ms};
use tracing::{info, warn};

use super::health::HANG_AFTER;
use super::{Inner, ManagerError};

/// Re-planning rounds before giving up (models keep getting busy between
/// the plan and their unload).
const MAX_ROUNDS: usize = 8;

/// A catalog model as the planner sees it.
#[derive(Debug, Clone)]
pub(super) struct Entry {
    pub id: String,
    pub network_groups: u32,
    pub device_mb: u64,
    pub pinned: bool,
    /// HailoRT GenAI (Whisper, LLM, VLM): only a restart frees its device.
    pub genai: bool,
    /// On the device: loaded, or still unloading.
    pub loaded: bool,
    /// Loaded, with nothing running or queued.
    pub idle: bool,
    /// Unix ms; 0 = never.
    pub last_used: u64,
}

/// What loads may still take.
#[derive(Debug, Clone, Copy)]
pub(super) struct Room {
    /// Network groups halod may use in all.
    pub network_groups: u32,
    /// Device memory a load may take now, in MB, the reserve already kept
    /// back (may be negative); None = unknown, not checked.
    pub free_mb: Option<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Plan {
    Fits,
    /// Close these idle classic nets, in this order, then it fits.
    Evict(Vec<String>),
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
    let others: Vec<&Entry> = entries.iter().filter(|e| e.id != id && e.loaded).collect();
    let used: u32 = others.iter().map(|e| e.network_groups).sum();
    let fits = |in_use: u32, free_mb: Option<i64>| {
        in_use + me.network_groups <= room.network_groups && free_mb.is_none_or(|f| me.device_mb as i64 <= f)
    };
    if fits(used, room.free_mb) {
        return Plan::Fits;
    }

    // 1. Idle classic nets, least recently used first.
    let mut victims: Vec<&Entry> = others
        .iter()
        .copied()
        .filter(|e| e.idle && !e.pinned && !e.genai)
        .collect();
    victims.sort_by_key(|e| e.last_used);
    let (mut in_use, mut free, mut chosen) = (used, room.free_mb, Vec::new());
    for v in victims {
        in_use -= v.network_groups;
        free = free.map(|f| f + v.device_mb as i64);
        chosen.push(v.id.clone());
        if fits(in_use, free) {
            return Plan::Evict(chosen);
        }
    }

    // 2. A restart: every non-pinned model goes, every pinned one comes back.
    let pinned = |e: &&Entry| e.pinned && e.id != id;
    let pinned_ng: u32 = entries.iter().filter(pinned).map(|e| e.network_groups).sum();
    let free_after = room.free_mb.map(|f| {
        let dropped: i64 = others.iter().filter(|e| !e.pinned).map(|e| e.device_mb as i64).sum();
        let reloaded: i64 = entries
            .iter()
            .filter(pinned)
            .filter(|e| !e.loaded)
            .map(|e| e.device_mb as i64)
            .sum();
        f + dropped - reloaded
    });
    let beside_pinned = fits(pinned_ng, free_after);
    let genai_in_the_way: Vec<&str> = others
        .iter()
        .filter(|e| !e.pinned && e.genai)
        .map(|e| e.id.as_str())
        .collect();
    let in_use_by_requests = others.iter().any(|e| !e.pinned && !e.idle);
    let short = shortfall(me, used, room);
    if beside_pinned && !genai_in_the_way.is_empty() && !in_use_by_requests {
        return Plan::Restart(format!(
            "making room for {id} ({short}): {} only free the device with the process",
            genai_in_the_way.join(", ")
        ));
    }

    // 3. Refuse.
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
            } else if !e.idle {
                " in use"
            } else {
                ""
            };
            format!("{} {}{tag}", e.id, figures.join(" / "))
        })
        .collect();
    let why = if beside_pinned {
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
        let used_est = self.on_device_mb();
        // Freed by the evictions below, which the reading taken before them
        // does not show.
        let mut freed_mb = 0i64;
        let mut stuck: Vec<String> = Vec::new();
        for _ in 0..MAX_ROUNDS {
            let mut entries = self.budget_entries();
            for e in entries.iter_mut().filter(|e| stuck.contains(&e.id)) {
                e.idle = false;
            }
            let room = Room {
                network_groups: self.cfg.network_group_budget(),
                free_mb: self.device_free_mb(reading, used_est).map(|f| f + freed_mb),
            };
            match plan(id, &entries, room) {
                Plan::Fits => return Ok(()),
                Plan::Evict(victims) => {
                    for v in victims {
                        let mb = self.with_slot(&v, |s| s.device_mb).unwrap_or(0);
                        info!("unloading idle {v} to make room on the device for {id}");
                        if self.unload_if_idle(&v).await {
                            freed_mb += mb as i64;
                        } else {
                            stuck.push(v);
                            break;
                        }
                    }
                }
                Plan::Restart(why) => {
                    self.request_recycle(why.clone());
                    return Err(ManagerError::Restarting(why));
                }
                Plan::Full { msg, permanent } => {
                    warn!("{msg}");
                    return Err(ManagerError::DeviceFull {
                        model: id.into(),
                        msg,
                        permanent,
                    });
                }
            }
        }
        let msg = format!("device full: no room for {id}, the models in the way keep getting requests");
        warn!("{msg}");
        Err(ManagerError::DeviceFull {
            model: id.into(),
            msg,
            permanent: false,
        })
    }

    fn budget_entries(&self) -> Vec<Entry> {
        let recent = now_ms().saturating_sub(self.opts.evict_grace.as_millis() as u64);
        self.slots
            .lock()
            .iter()
            .map(|s| Entry {
                id: s.spec.id.clone(),
                network_groups: s.network_groups,
                device_mb: s.device_mb,
                pinned: s.spec.pinned,
                genai: s.genai,
                loaded: s.worker.is_some(),
                idle: s.worker.is_some()
                    && s.state == ModelState::Ready
                    && s.running == 0
                    && s.queue_len() == 0
                    && s.last_used.unwrap_or(0) <= recent,
                last_used: s.last_used.unwrap_or(0),
            })
            .collect()
    }

    /// Estimated device memory of the models on the device.
    fn on_device_mb(&self) -> u64 {
        self.slots
            .lock()
            .iter()
            .filter(|s| s.worker.is_some() || s.state == ModelState::Loading)
            .map(|s| s.device_mb)
            .sum()
    }

    /// Device memory a load may take: the total (config, else the reading,
    /// else the device's nominal size) less what is in use (the reading,
    /// else `used_est_mb`) less the reserve. None if the total is unknown.
    pub(super) fn device_free_mb(&self, reading: Option<(u64, u64)>, used_est_mb: u64) -> Option<i64> {
        let total = Some(self.cfg.device_mem_mb)
            .filter(|&mb| mb > 0)
            .or(reading.map(|(_, total)| total))
            .or_else(|| self.device.memory_mb())?;
        let used = reading.map_or(used_est_mb, |(used, _)| used);
        Some(total as i64 - used as i64 - self.cfg.device_mem_reserve_mb as i64)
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
        if let Some(free) = self.device_free_mb(reading.map(|(_, total)| (0, total)), 0)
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

    /// `(id, network groups, device MB)`, unloaded, not pinned, classic.
    fn entry(id: &str, network_groups: u32, device_mb: u64) -> Entry {
        Entry {
            id: id.into(),
            network_groups,
            device_mb,
            pinned: false,
            genai: false,
            loaded: false,
            idle: false,
            last_used: 0,
        }
    }

    fn loaded(mut e: Entry, last_used: u64) -> Entry {
        e.loaded = true;
        e.idle = true;
        e.last_used = last_used;
        e
    }

    fn pinned(mut e: Entry) -> Entry {
        e.pinned = true;
        e
    }

    fn genai(mut e: Entry) -> Entry {
        e.genai = true;
        e
    }

    fn busy(mut e: Entry) -> Entry {
        e.idle = false;
        e
    }

    const ROOM: Room = Room {
        network_groups: 26,
        free_mb: None,
    };

    /// Cohere (14) and Parakeet (9) pinned and loaded: 23 of 26.
    fn asr_pair() -> Vec<Entry> {
        vec![
            loaded(pinned(entry("cohere", 14, 700)), 1),
            loaded(pinned(entry("fluid", 9, 1600)), 2),
        ]
    }

    #[test]
    fn what_fits_just_loads() {
        let mut e = asr_pair();
        e.push(genai(entry("qwen", 3, 3400)));
        assert_eq!(plan("qwen", &e, ROOM), Plan::Fits, "23 + 3 = 26");
        assert_eq!(plan("unknown", &e, ROOM), Plan::Fits);
    }

    #[test]
    fn idle_classic_nets_go_least_recently_used_first_and_no_more_than_needed() {
        let mut e = asr_pair();
        e.extend([
            loaded(entry("yolo_old", 1, 40), 10),
            loaded(entry("yolo_new", 1, 40), 30),
            loaded(entry("pose", 1, 60), 20),
            genai(entry("whisper", 2, 450)),
        ]);
        // 23 + 3 = 26 in use; whisper needs 2: the two oldest go.
        assert_eq!(
            plan("whisper", &e, ROOM),
            Plan::Evict(vec!["yolo_old".into(), "pose".into()])
        );
        // A net in use is never evicted.
        e[2] = busy(e[2].clone());
        assert_eq!(
            plan("whisper", &e, ROOM),
            Plan::Evict(vec!["pose".into(), "yolo_new".into()])
        );
    }

    #[test]
    fn pinned_models_are_never_evicted_and_never_fitting_is_permanent() {
        let mut e = asr_pair();
        e.push(loaded(genai(entry("qwen", 3, 3400)), 5));
        e.push(entry("yolo", 1, 40));
        // qwen is idle and not pinned: a restart frees it.
        let Plan::Restart(why) = plan("yolo", &e, ROOM) else {
            panic!("{:?}", plan("yolo", &e, ROOM))
        };
        assert!(
            why.starts_with("making room for yolo (1 network group, 26 of 26 are in use)"),
            "{why}"
        );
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
    }

    #[test]
    fn genai_models_only_go_by_restart_and_only_when_nothing_is_in_use() {
        let mut e = asr_pair();
        e.extend([
            loaded(genai(entry("whisper", 2, 450)), 5),
            loaded(entry("yolo", 1, 40), 6),
            genai(entry("qwen", 3, 3400)),
        ]);
        // 26 in use, qwen needs 3: yolo alone frees 1, so restart.
        assert!(matches!(plan("qwen", &e, ROOM), Plan::Restart(_)));
        // With the vision net in use, no restart (it would take it down).
        e[3] = busy(e[3].clone());
        let Plan::Full { msg, permanent } = plan("qwen", &e, ROOM) else {
            panic!()
        };
        assert!(!permanent, "fits once yolo is idle");
        assert_eq!(
            msg,
            "device full: qwen needs 3 network groups, 26 of 26 are in use \
             (cohere 14 pinned, fluid 9 pinned, whisper 2, yolo 1 in use); \
             models in use hold the rest, retry once they are idle"
        );
        // Whisper busy: the same.
        e[3].idle = true;
        e[2] = busy(e[2].clone());
        assert!(matches!(plan("qwen", &e, ROOM), Plan::Full { permanent: false, .. }));
    }

    #[test]
    fn a_restart_counts_the_pinned_models_it_reloads() {
        // A pinned model not loaded yet (still loading at start) comes back
        // after a restart too.
        let e = vec![
            pinned(entry("cohere", 14, 700)),
            loaded(pinned(entry("fluid", 9, 1600)), 1),
            loaded(genai(entry("whisper", 2, 450)), 2),
            genai(entry("qwen", 3, 3400)),
        ];
        let room = |network_groups| Room {
            network_groups,
            free_mb: None,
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
            loaded(entry("yolo", 1, 40), 3),
            loaded(entry("pose", 1, 60), 4),
            genai(entry("qwen", 3, 3400)),
        ]);
        let room = |free| Room {
            network_groups: 30,
            free_mb: Some(free),
        };
        assert_eq!(plan("qwen", &e, room(3400)), Plan::Fits);
        // 3350 free + yolo's 40 is not enough, + pose's 60 is.
        assert_eq!(
            plan("qwen", &e, room(3350)),
            Plan::Evict(vec!["yolo".into(), "pose".into()])
        );
        let Plan::Full { msg, permanent } = plan("qwen", &e, room(3000)) else {
            panic!()
        };
        assert!(permanent);
        assert_eq!(
            msg,
            "device full: qwen needs ~3400 MB of device memory, 3000 MB are free \
             (cohere ~700 MB pinned, fluid ~1600 MB pinned, yolo ~40 MB, pose ~60 MB); \
             it cannot load beside the pinned models"
        );
        // Short of both.
        let both = Room {
            network_groups: 26,
            free_mb: Some(-20),
        };
        e[2] = busy(e[2].clone());
        e[3] = busy(e[3].clone());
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
