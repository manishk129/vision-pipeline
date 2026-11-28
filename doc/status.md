# Vision Pipeline — Status
_Last updated: 2026-11-28

## 1. Summary
 
The edge node (phase 1) works: it reads a camera, records everything to rolling segments, gates frames by motion, runs YOLO detection or segmentation, can describe frames with a small VLM, and keeps a SQLite index of it all.
 
## 2. Current status
 
| Area | Status | Notes |
|---|---|---|
| Camera capture (`capture/`) | Working | Webcam, RTSP (forced to TCP) or file; auto-reconnect; each consumer reads "newest frame after N" independently |
| Recording (`recording/`) | Working | Every frame to rolling segments; retention; startup crash recovery (unplayable files marked `frames=0`) |
| Motion gate (`motion/`) | Working, needs tuning on real sites | Background subtraction plus an episode state machine; throttles what reaches YOLO |
| Detection (`detection/`) | Working | YOLO26 detect, instance-seg and semantic through one wrapper; swappable via protocol + factory; **off by default** (`DEFAULT_DETECTOR = "none"`) |
| VLM description (`vlm/`) | Experimental | Qwen3-VL-2B via Hugging Face, in-process, 4-bit fallback; **off by default**; output goes to the log only |
| Storage (`storage/`) | Working | SQLite (WAL): `segments`, `events`, `detections`; `EventSink` persists, then publishes |
| Logging | Working | Console plus one file per run |
| Configuration | Basic | CLI flags and `constants.py`; one config for the whole process |
| Concurrency | Working | Threads plus bounded, drop-oldest `EventBus` (size 64) |
| Live preview | Working | Detection overlay with a display threshold separate from the storage threshold |
| Automated tests | Not documented, confirm | |
| Packaging and deployment | uv project, console script | No container, service supervision or install story documented |
| Security (device auth, transport, access control) | Not documented, confirm | |
| Central system | **Not started** | |
 
## 3. Known gaps in the current design
 
Ordered by impact on the productivity goal.
 
1. **The motion gate hides idle time.** Idle is when nothing moves, so frames only reach YOLO during motion episodes. "Absent", "standing still" and "no data" cannot be told apart.
2. **No zones, tracking or identity.** Detections are per frame. Productivity needs "who or what is at which station", which needs per-camera zones and tracked IDs.
3. **No durable delivery.** The drop-oldest queue suits live processing but not data bound for a central system. There is no outbox, retry, idempotency or sequence numbering.
4. **Timestamps are wall-clock at frame read (confirm in code).** Replays would get today's time, and cross-camera comparison depends on clock sync. Event time and ingest time are not separated.
5. **One still at about 1 FPS cannot separate "working" from "standing".** Activity needs motion over a window (pose keypoints or short clips).
6. **VLM results are not persisted.** They are only logged, so nothing downstream can use them. Running the Hugging Face model inside the pipeline process also ties a heavy model to the same process and GPU as YOLO.
7. **Semantic-seg output is stored as pseudo-detections** with pixel fraction in `confidence`, which will corrupt any aggregate that treats it as a real score.
8. **Disk I/O (JPEG, DB writes) runs in the main loop** and can stall motion analysis.
9. **No schema migrations** for `index.db`, and no retention for `detections` and `events`.
10. **Config is per process, via CLI flags.** A fleet needs per-camera config files, remote config and version stamps.
11. **A hard crash likely still loses the segment being written** (OpenCV's writer only finalizes a file on close; confirm for the current recorder).
## 4. Roadmap
 
### A. Edge: measure time, not just events (do first)
- [ ] Continuous sampler: one frame every N seconds regardless of motion; motion gate becomes an optimization only
- [ ] Per-camera zones (workstation, walkway, break area) in a config file
- [ ] Tracking (ByteTrack or BoT-SORT) with anonymous track IDs
- [ ] Station state machine with hysteresis: `absent`, `present-idle`, `present-active`, `allowed-away`, `unknown`
- [ ] `unknown` as a first-class state (camera down, occlusion, low confidence), never counted as idle
- [ ] Activity signal beyond one still (pose keypoints over a window, or short clips)
- [ ] Separate event time from ingest time; injectable clock; replay mode that uses media time and can run faster than real time
- [ ] Per-camera config files; stamp config version and model version on every output
### B. Edge: reliable delivery 
- [ ] Versioned message contract: site, camera, station, event time, state, confidence, model version, config version, edge sequence number
- [ ] Durable outbox table in the local index; uplink with retry, idempotency keys and backfill after outages
- [ ] Heartbeats and health: camera up, FPS, queue drops, disk, GPU
### C. Edge: cleanups
- [ ] Persist VLM output (table or structured fields), or take it out of the hot path; run the VLM as a separate server process
- [ ] Give semantic-segmentation output its own type or table
- [ ] One process per camera on multi-camera boxes; GPU budget per box
- [ ] Container or systemd service with auto-restart
- [ ] Tests: motion gate, state machine, and replay regression on labeled clips
- [ ] Optional: FFmpeg stream-copy recorder for RTSP cameras (crash-safe segments)
### E. Validation and rollout
- [ ] Ground truth: time-and-motion study; label intervals; report state precision and recall and idle-minute error against a stopwatch
- [ ] Pilot on one site or line; tune thresholds per site
- [ ] Privacy and legal review (labor law, data protection); retention and access rules
- [ ] Fine-tune models on site footage; monitor drift


 