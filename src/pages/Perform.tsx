import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";
import { IconClose, IconInbox, IconList, IconMic, IconTv } from "../components/Icons";
import { SongStage, type StageHandle } from "../components/SongStage";
import { blankItem, db, patchRow, positionBetween, saveProfile, saveRow, type Song } from "../lib/db";
import { useProfile, useSetlistItems, useSetlists, useSong, useSongs } from "../lib/hooks";
import { useLivePublisher } from "../lib/live";
import { guessKey, keyDistance } from "../lib/music/chords";
import { allChords, lyricSlides, parseChordPro, type Section } from "../lib/music/chordpro";
import { describeRequest, karaokeLineup, openQueue, tipLabel, useRequests, type SongRequest } from "../lib/requests";
import { KaraokePanel } from "../components/KaraokePanel";
import { GearStrip } from "../components/GearUI";
import { DEFAULT_MIDI, singerKey, songMidiMessages } from "../lib/gear";
import { sendMidi } from "../lib/midi";
import { ensureGig, logPlayed } from "../lib/gigs";
import { updateSettings, useSettings } from "../lib/settings";
import { syncNow, useSyncStatus } from "../lib/sync";
import { estimateDuration, formatDuration, useWakeLock } from "../lib/stage";
import { neighbours, songOrder, useSwipe } from "../lib/swipe";
import { formatClock, showClock, type ClockItem } from "../lib/showClock";

/** A second song change within this window is ignored (ms). */
const SONG_CHANGE_COOLDOWN_MS = 600;

export function Perform() {
  const { setlistId, songId } = useParams();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const settings = useSettings();
  const setlists = useSetlists();
  const setlist = setlistId ? setlists?.find((s) => s.id === setlistId) : null;
  const items = useSetlistItems(setlistId);
  const songs = useSongs();
  const singleSong = useSong(songId);
  const profile = useProfile();
  const { userEmail } = useSyncStatus();
  const { requests, newCount, toasts, dismissToast, setStatus } = useRequests();

  const songMap = useMemo(() => new Map((songs ?? []).map((s) => [s.id, s])), [songs]);
  // Songs skipped tonight (show clock "skip" — just for this performance, the set list isn't changed)
  const skipKey = `perform-skip-${setlistId ?? ""}`;
  const [skipped, setSkipped] = useState<Set<string>>(() => {
    try { return new Set(JSON.parse(sessionStorage.getItem(skipKey) ?? "[]")); } catch { return new Set(); }
  });
  const setSkip = useCallback((id: string, on: boolean) => {
    setSkipped((prev) => {
      const next = new Set(prev);
      if (on) next.add(id); else next.delete(id);
      try { sessionStorage.setItem(skipKey, JSON.stringify([...next])); } catch { /* private mode */ }
      return next;
    });
  }, [skipKey]);
  const playable = useMemo(
    () => (items ?? []).filter((i) => i.kind === "song" && i.song_id && songMap.has(i.song_id) && !skipped.has(i.id)),
    [items, songMap, skipped],
  );
  const index = Math.min(Math.max(0, Number(params.get("i") ?? 0)), Math.max(0, playable.length - 1));
  const [extra, setExtra] = useState<Song | null>(null); // a request played outside the set
  const item = setlistId ? playable[index] : undefined;
  const song: Song | null | undefined = extra ?? (setlistId ? (item ? songMap.get(item.song_id!) : null) : singleSong);

  const [sideOpen, setSideOpen] = useState(() => window.innerWidth > 1000);
  const [drawer, setDrawer] = useState<"requests" | "live" | "karaoke" | "clock" | null>(null);
  const [singerId, setSingerId] = useState<string | null>(null);
  const [slidePos, setSlidePos] = useState(0);
  const [blank, setBlank] = useState(false);
  const [message, setMessage] = useState("");
  const sectionsRef = useRef<{ sections: Section[]; flowUsed: boolean }>({ sections: [], flowUsed: false });
  const stage = useRef<StageHandle>(null);

  useWakeLock(true);
  // Starting a show: pull the latest set from the other devices first
  useEffect(() => { void syncNow(); }, [setlistId]);

  // Live mode: hide every bar so the chart fills the screen (pedals and swipes still work)
  const [live, setLive] = useState(() => sessionStorage.getItem("perform-live") === "1");
  const setLiveMode = useCallback((on: boolean) => {
    setLive(on);
    try { sessionStorage.setItem("perform-live", on ? "1" : "0"); } catch { /* private mode */ }
    const d = document as Document & { webkitFullscreenElement?: Element; webkitExitFullscreen?: () => void };
    const el = document.documentElement as HTMLElement & { webkitRequestFullscreen?: () => void };
    try {
      if (on && !(d.fullscreenElement || d.webkitFullscreenElement)) void (el.requestFullscreen?.() ?? el.webkitRequestFullscreen?.());
      if (!on && (d.fullscreenElement || d.webkitFullscreenElement)) void (d.exitFullscreen?.() ?? d.webkitExitFullscreen?.());
    } catch { /* fullscreen not allowed here (e.g. iPhone) — hiding the bars is enough */ }
  }, []);
  // Leaving Perform mode always leaves full screen
  useEffect(() => () => { if (document.fullscreenElement) void document.exitFullscreen?.().catch(() => {}); }, []);
  useEffect(() => {
    if (!live) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setLiveMode(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [live, setLiveMode]);

  const go = useCallback((i: number) => {
    setExtra(null);
    setSlidePos(0);
    setParams({ i: String(Math.max(0, Math.min(playable.length - 1, i))) }, { replace: true });
  }, [playable.length, setParams]);
  // Performing a single song, Prev/Next step through the Songs list as last filtered there
  const libNeighbours = useMemo(() => {
    const order = !setlistId && songId ? songOrder() : null;
    return order && songId ? neighbours(order, songId) : { prev: null, next: null, index: -1 };
  }, [setlistId, songId]);
  // Ignore a second song change straight after the first (double tap, pedal bounce)
  const lastChange = useRef(0);
  const settled = () => {
    const now = Date.now();
    if (now - lastChange.current < SONG_CHANGE_COOLDOWN_MS) return false;
    lastChange.current = now;
    return true;
  };
  const next = useCallback(() => {
    if (extra) { setExtra(null); return; }
    if (!setlistId) {
      if (libNeighbours.next && settled()) navigate(`/perform/song/${libNeighbours.next}`, { replace: true });
      return;
    }
    if (index < playable.length - 1 && settled()) go(index + 1);
  }, [extra, setlistId, libNeighbours.next, navigate, index, playable.length, go]); // eslint-disable-line react-hooks/exhaustive-deps
  const prev = useCallback(() => {
    if (extra) { setExtra(null); return; }
    if (!setlistId) {
      if (libNeighbours.prev && settled()) navigate(`/perform/song/${libNeighbours.prev}`, { replace: true });
      return;
    }
    if (index > 0 && settled()) go(index - 1);
  }, [extra, setlistId, libNeighbours.prev, navigate, index, go]); // eslint-disable-line react-hooks/exhaustive-deps
  const canPrev = !!extra || (setlistId ? index > 0 : !!libNeighbours.prev);
  const canNext = !!extra || (setlistId ? index < playable.length - 1 : !!libNeighbours.next);
  // Swipe left/right: through the set, or through the Songs list when performing a single song
  const swipe = useSwipe((dir) => (dir === "left" ? next() : prev()));

  // ------------------------------------------------------------ stay in the show
  // The browser's Back (including an iPad edge swipe) must not drop you out of a song.
  // A duplicate history entry absorbs Back; the capture listener runs before the router's own.
  const [notice, setNotice] = useState<string | null>(null);
  const leaving = useRef(false);
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 2500);
    return () => clearTimeout(t);
  }, [notice]);
  // Where the show is right now (route path inside the hash), refreshed after every render
  const here = useRef("");
  useEffect(() => { here.current = window.location.hash.slice(1); });
  const navRef = useRef(navigate);
  navRef.current = navigate;
  useEffect(() => {
    window.history.pushState(window.history.state, "", window.location.href);
    const onPop = (e: PopStateEvent) => {
      if (leaving.current || !here.current) return;
      e.stopImmediatePropagation();
      // Put the guard entry back and keep (or restore) the song that was on screen
      navRef.current(here.current);
      setNotice("Back is turned off during a show — use Exit to leave");
    };
    window.addEventListener("popstate", onPop, { capture: true });
    return () => window.removeEventListener("popstate", onPop, { capture: true });
  }, []);
  // Exit needs a second tap within a few seconds, so a stray touch can't end the show
  const [exitArmed, setExitArmed] = useState(false);
  useEffect(() => {
    if (!exitArmed) return;
    const t = setTimeout(() => setExitArmed(false), 3000);
    return () => clearTimeout(t);
  }, [exitArmed]);

  // ------------------------------------------------------------ live broadcast
  const liveEnabled = !!userEmail && !!profile?.live_token;
  const publish = useLivePublisher(profile?.live_token, liveEnabled);
  // Setlist override first, then the lead singer's key, then the written key
  const performKey = (extra ? null : item?.key_override) ?? (song ? singerKey(song) : null) ?? null;

  const publishSong = useCallback(() => {
    if (!song) return;
    const { sections, flowUsed } = sectionsRef.current;
    const written = song.song_key || guessKey(allChords(parseChordPro(song.content)));
    const upNextItem = !extra && setlistId ? playable[index + 1] : undefined;
    const upNext = upNextItem ? songMap.get(upNextItem.song_id!) : undefined;
    publish({
      setlist: setlist?.name ?? null,
      song: {
        id: song.id, title: song.title, artist: song.artist, key: written,
        performKey: performKey ?? written, transpose: performKey && written ? keyDistance(written, performKey) : 0,
        capo: item?.capo_override ?? song.capo, tempo: song.tempo, timeSignature: song.time_signature,
        flow: flowUsed ? song.flow : null, content: song.content,
      },
      slides: lyricSlides(sections),
      upNext: upNext ? { title: upNext.title, artist: upNext.artist } : null,
    });
  }, [song, extra, setlistId, playable, index, songMap, setlist?.name, performKey, item?.capo_override, publish]);

  const onSectionsChange = useCallback((sections: Section[], flowUsed: boolean) => {
    sectionsRef.current = { sections, flowUsed };
    publishSong();
  }, [publishSong]);

  useEffect(() => { publish({ slide: slidePos }); }, [slidePos]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { publish({ blank }); }, [blank]); // eslint-disable-line react-hooks/exhaustive-deps

  const onActiveSection = useCallback((pos: number) => {
    if (settings.displayFollowsScroll) setSlidePos(pos);
  }, [settings.displayFollowsScroll]);

  const stepSlide = useCallback((dir: 1 | -1) => {
    const slides = lyricSlides(sectionsRef.current.sections);
    if (!slides.length) return;
    const idx = slides.findIndex((s) => s.pos === slidePos);
    const target = idx >= 0
      ? slides[Math.max(0, Math.min(slides.length - 1, idx + dir))]
      : dir === 1
        ? slides.find((s) => s.pos > slidePos) ?? slides[slides.length - 1]
        : [...slides].reverse().find((s) => s.pos < slidePos) ?? slides[0];
    setSlidePos(target.pos);
    stage.current?.scrollToPos(target.pos);
  }, [slidePos]);

  // ------------------------------------------------------------ requests
  const queue = openQueue(requests, profile?.request_options?.priority !== false).filter((r) => r.status === "new" || r.status === "queued");
  // ------------------------------------------------------------ show clock
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 15_000); return () => clearInterval(t); }, []);
  const songStarted = useRef(Date.now());
  useEffect(() => { songStarted.current = Date.now(); }, [song?.id]);
  const clock = useMemo(() => {
    if (!setlistId || !setlist?.end_time || !items) return null;
    const requested = new Set(requests.filter((r) => r.song_id && (r.status === "new" || r.status === "queued")).map((r) => r.song_id));
    const startAt = item ? items.findIndex((i) => i.id === item.id) : 0;
    const remaining: ClockItem[] = [];
    for (const it of items.slice(Math.max(0, startAt))) {
      if (it.kind === "break") { if (remaining.length) remaining.push({ id: it.id, kind: "break", title: it.label ?? "Break", seconds: 0 }); continue; }
      const s = it.song_id ? songMap.get(it.song_id) : undefined;
      if (!s || skipped.has(it.id)) continue;
      remaining.push({ id: it.id, kind: "song", title: s.title, seconds: s.duration_sec || estimateDuration(s.tempo), keep: requested.has(s.id) });
    }
    while (remaining.length && remaining[remaining.length - 1].kind === "break") remaining.pop();
    const elapsed = extra ? 0 : (now - songStarted.current) / 1000;
    return showClock(new Date(now), setlist.end_time, remaining, elapsed, setlist.break_minutes ?? 15, setlist.start_time);
  }, [setlistId, setlist?.end_time, setlist?.break_minutes, setlist?.start_time, items, item, songMap, skipped, requests, now, extra]);
  const clockTone = !clock ? "" : clock.slack < -60 ? "over" : clock.slack < 5 * 60 ? "close" : "ok";
  const timeOfDay = new Date(now).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

  const playRequest = async (r: SongRequest) => {
    const s = r.song_id ? songMap.get(r.song_id) : undefined;
    void setStatus(r.id, "played");
    setDrawer(null);
    if (!s) return;
    fromRequest.current.add(s.id);
    const at = playable.findIndex((p) => p.song_id === s.id);
    if (at >= 0) go(at);
    else setExtra(s);
  };
  const addRequestNext = async (r: SongRequest) => {
    if (!r.song_id || !setlistId || !items) return;
    const curItem = playable[index];
    const all = items;
    const curIdx = all.findIndex((i) => i.id === curItem?.id);
    await saveRow(db.setlist_items, blankItem({
      setlist_id: setlistId, song_id: r.song_id,
      position: positionBetween(all[curIdx]?.position, all[curIdx + 1]?.position),
    }));
    void setStatus(r.id, "queued");
  };

  // ------------------------------------------------------------ MIDI out (where the browser supports it)
  const [midiNote, setMidiNote] = useState<string | null>(null);
  useEffect(() => {
    if (!song || !settings.midiOut) return;
    const lib = profile?.gear_library ?? {};
    const msgs = songMidiMessages(song.gear ?? {}, lib, { ...DEFAULT_MIDI, ...(lib.midi ?? {}) }, song.instrument ?? null);
    void sendMidi(msgs).then((n) => setMidiNote(n ? `MIDI sent: ${msgs.map((m) => m.describe).filter((d) => !d.includes("bank MSB")).join(" · ")}` : null));
  }, [song?.id, settings.midiOut]); // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------ gig log
  // A song counts as played once it has been on screen for 45 seconds.
  const gigId = useRef<string | null>(null);
  const fromRequest = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (!setlist) return;
    void ensureGig(setlist, profile?.active_act ?? null).then((g) => (gigId.current = g.id));
  }, [setlist?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!song || !setlistId) return;
    const t = setTimeout(() => {
      if (gigId.current) void logPlayed(gigId.current, song.id, fromRequest.current.has(song.id));
    }, 45_000);
    return () => clearTimeout(t);
  }, [song?.id, setlistId]);

  // ------------------------------------------------------------ act
  // Starting a set makes its act the one shown on the request page and display.
  useEffect(() => {
    if (setlist?.act_id && profile && profile.active_act !== setlist.act_id && profile.acts?.some((a) => a.id === setlist.act_id)) {
      void saveProfile({ active_act: setlist.act_id });
    }
  }, [setlist?.act_id, profile?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const actName = profile?.acts?.find((a) => a.id === profile.active_act)?.name ?? profile?.display_name ?? null;
  useEffect(() => { publish({ act: actName }); }, [actName]); // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------ karaoke
  const lineup = karaokeLineup(requests).filter((r) => r.id !== singerId);
  const singer = singerId ? requests.find((r) => r.id === singerId) : undefined;
  const startSinger = (r: SongRequest) => {
    if (singerId && singerId !== r.id) void setStatus(singerId, "played");
    setSingerId(r.id);
    if (r.status === "new") void setStatus(r.id, "queued");
    setDrawer(null);
    const s = r.song_id ? songMap.get(r.song_id) : undefined;
    if (s) {
      const at = playable.findIndex((p) => p.song_id === s.id);
      if (at >= 0) go(at);
      else setExtra(s);
    }
  };
  const finishSinger = () => {
    if (singerId) void setStatus(singerId, "played");
    setSingerId(null);
    setExtra(null);
  };
  const lineupKey = lineup.map((r) => r.id).join(",");
  useEffect(() => {
    publish({
      singer: singer?.patron_name ?? null,
      nextSingers: lineup.slice(0, 3).map((r) => ({ name: r.patron_name ?? "", title: r.title })),
    });
  }, [singer?.patron_name, lineupKey]); // eslint-disable-line react-hooks/exhaustive-deps

  if (setlistId && (setlists === undefined || items === undefined || songs === undefined)) return null;
  if (songId && singleSong === undefined) return null;

  const exit = () => {
    if (!exitArmed) { setExitArmed(true); return; }
    leaving.current = true;
    navigate(setlistId ? `/sets/${setlistId}` : songId ? `/song/${songId}` : "/", { replace: true });
  };
  const popups = settings.requestPopups ? toasts : [];
  const currentSlide = lyricSlides(sectionsRef.current.sections).find((s) => s.pos === slidePos);

  let n = 0;
  return (
    <div className={`perform ${live ? "live" : ""}`}>
      {live && (
        <div className="live-pill no-print">
          <button className="btn small ghost live-nav" onClick={prev} disabled={!canPrev} aria-label="Previous song">‹</button>
          {setlistId && !extra && <span className="small dim">{index + 1}/{playable.length}</span>}
          {setlistId && <span className={`small clock-text ${clockTone}`}>{timeOfDay}{clock ? ` ${clock.slack >= 0 ? "+" : "−"}${formatClock(clock.slack)}` : ""}</span>}
          <button className="btn small icon ghost" onClick={() => updateSettings({ fontScale: Math.max(0.6, Math.round((settings.fontScale - 0.1) * 100) / 100) })} aria-label="Smaller text">A−</button>
          <button className="btn small icon ghost" onClick={() => updateSettings({ fontScale: Math.min(2.6, Math.round((settings.fontScale + 0.1) * 100) / 100) })} aria-label="Larger text">A+</button>
          <button className="btn small ghost" onClick={() => setLiveMode(false)}>Exit live</button>
          <button className="btn small ghost live-nav" onClick={next} disabled={!canNext} aria-label="Next song">›</button>
        </div>
      )}
      {!live && <div className="perform-top">
        <button className={`btn back-btn ${exitArmed ? "danger" : ""}`} onClick={exit} aria-label={exitArmed ? "Tap again to leave perform mode" : "Leave perform mode"}><IconClose size={18} /> <span className="truncate">{exitArmed ? "Tap again" : "Exit"}</span></button>
        {setlistId && <button className={`btn icon ${sideOpen ? "on" : ""}`} onClick={() => setSideOpen(!sideOpen)} aria-label="Show set" aria-expanded={sideOpen}><IconList /></button>}
        <div className="grow" style={{ minWidth: 0 }}>
          <div className="title truncate">
            {setlistId && !extra && <span className="dim">{index + 1}/{playable.length} · </span>}
            {extra && <button className="btn small primary" style={{ marginRight: 8 }} onClick={() => setExtra(null)}>‹ Back to set</button>}
            {extra && <span className="chip accent" style={{ marginRight: 6 }}>Request</span>}
            {song?.title ?? "Empty set"}
          </div>
          {setlistId && !extra && playable[index + 1] && (
            <div className="up-next truncate">Next: {songMap.get(playable[index + 1].song_id!)?.title}</div>
          )}
        </div>
        {liveEnabled && (
          <div className="row" style={{ gap: 4 }}>
            <button className="btn small icon" onClick={() => stepSlide(-1)} aria-label="Previous lyric section">‹</button>
            <button className={`btn small ${blank ? "" : "on"}`} onClick={() => setDrawer(drawer === "live" ? null : "live")} title="Lyrics display & band">
              <IconTv size={18} /> <span className="truncate" style={{ maxWidth: 110 }}>{blank ? "Blank" : currentSlide?.label || "Live"}</span>
            </button>
            <button className="btn small icon" onClick={() => stepSlide(1)} aria-label="Next lyric section">›</button>
          </div>
        )}
        {(profile?.karaoke_open || lineup.length > 0 || singer) && (
          <button className={`btn small ${singer ? "on" : ""}`} onClick={() => setDrawer(drawer === "karaoke" ? null : "karaoke")} title="Karaoke lineup">
            <IconMic size={18} /> {singer ? <span className="truncate" style={{ maxWidth: 90 }}>{singer.patron_name}</span> : lineup.length || ""}
          </button>
        )}
        {setlistId && (
          <button className={`btn small clock-chip ${clockTone}`} onClick={() => setDrawer(drawer === "clock" ? null : "clock")} title="Show clock">
            {timeOfDay}{clock ? ` · ${clock.slack >= 0 ? `+${formatClock(clock.slack)}` : `−${formatClock(clock.slack)} over`}` : ""}
          </button>
        )}
        <button className="btn small" onClick={() => setDrawer(drawer === "requests" ? null : "requests")} style={{ position: "relative" }} aria-label={`Requests${queue.length ? ` (${queue.length} waiting)` : ""}`}>
          <IconInbox size={18} /> {queue.length || ""}
          {newCount > 0 && <span className="badge" style={{ position: "absolute", top: -6, right: -6 }}>{newCount}</span>}
        </button>
        <button className="btn small" onClick={() => setLiveMode(true)} title="Live mode: hide the menus so the chart fills the screen">Live</button>
        <button className="btn nav-btn" onClick={prev} disabled={!canPrev} aria-label="Previous song">‹ Prev</button>
        <button className="btn nav-btn primary" onClick={next} disabled={!canNext} aria-label="Next song">Next ›</button>
      </div>}

      <div className="perform-body" {...swipe}>
        {setlistId && (
          <aside className={`perform-side ${sideOpen && !live ? "" : "hidden"}`}>
            {(items ?? []).map((it) => {
              if (it.kind === "break") { n = 0; return <div key={it.id} className="brk">{it.label}</div>; }
              const s = it.song_id ? songMap.get(it.song_id) : undefined;
              if (!s) return null;
              n++;
              const pIdx = playable.findIndex((p) => p.id === it.id);
              return (
                <button key={it.id} className={pIdx === index && !extra ? "current" : ""} onClick={() => { go(pIdx); if (window.innerWidth <= 1000) setSideOpen(false); }}>
                  <span className="dim small" style={{ width: 20, textAlign: "right" }}>{n}</span>
                  <span className="grow">
                    <span style={{ display: "block", fontWeight: 600 }}>{s.title}</span>
                    <span className="small dim">{it.key_override || singerKey(s) || s.song_key || ""}</span>
                  </span>
                </button>
              );
            })}
          </aside>
        )}
        <div className="grow" style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
          {song ? (
            <SongStage
              key={song.id}
              song={song}
              handleRef={stage}
              performKey={performKey}
              capoOverride={extra ? null : item?.capo_override ?? null}
              onPerformKeyChange={item && !extra ? (k) => patchRow(db.setlist_items, item.id, { key_override: k }) : undefined}
              onCapoChange={item && !extra ? (c) => patchRow(db.setlist_items, item.id, { capo_override: c === song.capo ? null : c }) : undefined}
              onSectionsChange={onSectionsChange}
              onActiveSection={onActiveSection}
              onTimedSection={setSlidePos}
              onReachEnd={setlistId ? next : undefined}
              onReachStart={setlistId ? prev : undefined}
              activePos={liveEnabled ? slidePos : null}
              pedalsEnabled={!drawer}
              live={live}
              pedalHandlers={{
                nextSong: next, prevSong: prev,
                nextSlide: () => stepSlide(1), prevSlide: () => stepSlide(-1),
                blankDisplay: () => setBlank((b) => !b),
              }}
              kicker={
                <>
                  <GearStrip song={song} library={profile?.gear_library ?? {}}
                    next={!extra && setlistId && playable[index + 1] ? songMap.get(playable[index + 1].song_id!) : undefined} />
                  {midiNote && <div className="small dim" style={{ margin: "-6px 0 10px" }}>{midiNote}</div>}
                  {item?.notes ? <div className="sticky-note">{item.notes}</div> : null}
                </>
              }
            />
          ) : (
            <div className="empty-state">This set has no songs yet.</div>
          )}
        </div>
      </div>

      {notice && <div className="perform-notice" role="status">{notice}</div>}
      {popups.length > 0 && !drawer && (
        <div className="toast-stack">
          {popups.map((t) => (
            <div key={t.id} className="toast">
              <span className="badge">!</span>
              <div className="grow" onClick={() => { dismissToast(t.id); setDrawer(t.kind === "karaoke" ? "karaoke" : "requests"); }}>
                <div style={{ fontWeight: 700 }}>{describeRequest(t).title}</div>
                <div className="small dim">{describeRequest(t).detail}</div>
              </div>
              <button className="btn small" onClick={() => { void setStatus(t.id, "queued"); dismissToast(t.id); }}>{t.kind === "karaoke" ? "Approve" : "Queue"}</button>
              <button className="btn small ghost icon" onClick={() => dismissToast(t.id)} aria-label="Dismiss"><IconClose size={18} /></button>
            </div>
          ))}
        </div>
      )}

      {drawer && <div className="scrim" onClick={() => setDrawer(null)} />}
      {drawer === "requests" && (
        <div className="drawer">
          <div className="drawer-head">
            <h2 className="grow" style={{ fontSize: "1.15rem" }}>Request queue</h2>
            <button className="btn icon ghost" onClick={() => setDrawer(null)} aria-label="Close"><IconClose /></button>
          </div>
          <div className="drawer-body">
            {!userEmail && <p className="dim">Sign in (Settings) to receive requests.</p>}
            {userEmail && queue.length === 0 && <p className="dim">No requests yet. Turn requests on and put the QR code out from the Requests tab.</p>}
            {queue.map((r) => {
              const inLibrary = r.song_id && songMap.has(r.song_id);
              return (
                <div key={r.id} className={`req ${r.status}`}>
                  <div className="row">
                    <div className="grow">
                      <div className="req-title">{r.kind === "shoutout" ? `📣 Shoutout${r.patron_name ? ` from ${r.patron_name}` : ""}` : r.title}</div>
                      {r.tip_amount ? <div className="small" style={{ color: "var(--ok)", fontWeight: 700 }}>{tipLabel(r)}</div> : null}
                      <div className="small dim">{r.artist}{r.patron_name && r.kind !== "shoutout" ? ` · for ${r.patron_name}` : ""} · {new Date(r.created_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}</div>
                    </div>
                    {r.status === "queued" && <span className="chip accent">queued</span>}
                  </div>
                  {r.message && <div className="req-msg">“{r.message}”</div>}
                  <div className="req-actions">
                    {inLibrary && <button className="btn small primary" onClick={() => playRequest(r)}>Play now</button>}
                    {inLibrary && setlistId && <button className="btn small" onClick={() => addRequestNext(r)}>Play next</button>}
                    {r.status === "new" && <button className="btn small" onClick={() => setStatus(r.id, "queued")}>Queue</button>}
                    {!inLibrary && <button className="btn small" onClick={() => setStatus(r.id, "played")}>Played</button>}
                    <button className="btn small ghost danger" onClick={() => setStatus(r.id, "declined")}>Decline</button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
      {drawer === "clock" && setlist && (
        <div className="drawer">
          <div className="drawer-head">
            <strong className="grow">Show clock</strong>
            <button className="btn icon ghost" onClick={() => setDrawer(null)} aria-label="Close"><IconClose /></button>
          </div>
          <div className="drawer-body stack">
            <div className="meta-grid" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
              <label className="field"><span>Start</span><input className="input" type="time" value={setlist.start_time ?? ""} onChange={(e) => patchRow(db.setlists, setlist.id, { start_time: e.target.value || null })} /></label>
              <label className="field"><span>Hard stop</span><input className="input" type="time" value={setlist.end_time ?? ""} onChange={(e) => patchRow(db.setlists, setlist.id, { end_time: e.target.value || null })} /></label>
              <label className="field"><span>Breaks (min)</span><input className="input" inputMode="numeric" value={setlist.break_minutes ?? 15} onChange={(e) => patchRow(db.setlists, setlist.id, { break_minutes: Math.max(0, Math.min(120, Number(e.target.value) || 0)) })} /></label>
            </div>
            {!clock ? (
              <div className="small dim">Set a hard stop to see whether the rest of the set list fits.</div>
            ) : (
              <>
                <div className={`clock-big ${clockTone}`}>
                  {clock.slack >= 0 ? `${formatClock(clock.slack)} to spare` : `${formatClock(clock.slack)} over`}
                </div>
                <div className="small dim">
                  {formatClock(clock.secondsLeft)} until {clock.stop.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} · the rest of the list ends around {clock.projectedEnd.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}
                </div>
                {clock.cuts.length > 0 && (
                  <div className="stack">
                    <strong>To finish on time, skip:</strong>
                    {clock.cuts.map((c) => (
                      <div key={c.id} className="row">
                        <span className="grow">{c.title} <span className="dim small">· {formatDuration(c.seconds)}</span></span>
                        <button className="btn small" onClick={() => setSkip(c.id, true)}>Skip tonight</button>
                      </div>
                    ))}
                    <div className="small dim">Requested songs and your closer are never suggested.</div>
                  </div>
                )}
                {clock.roomForSongs > 0 && <div className="small">Room for about {clock.roomForSongs} more song{clock.roomForSongs === 1 ? "" : "s"} — a good time for requests.</div>}
              </>
            )}
            {skipped.size > 0 && (
              <div className="stack">
                <strong className="small">Skipped tonight</strong>
                {(items ?? []).filter((i) => skipped.has(i.id)).map((i) => (
                  <div key={i.id} className="row small">
                    <span className="grow">{songMap.get(i.song_id ?? "")?.title ?? "Song"}</span>
                    <button className="btn small ghost" onClick={() => {
                      // Restoring a song earlier in the set shifts positions: keep the current song on screen
                      const order = (items ?? []).map((x) => x.id);
                      const before = item && order.indexOf(i.id) < order.indexOf(item.id);
                      setSkip(i.id, false);
                      if (before) setParams({ i: String(index + 1) }, { replace: true });
                    }}>Put back</button>
                  </div>
                ))}
              </div>
            )}
            <div className="small dim">Song lengths come from each song's duration (or its tempo). Skipping only affects tonight; the set list stays as it is.</div>
          </div>
        </div>
      )}
      {drawer === "karaoke" && (
        <div className="drawer">
          <div className="drawer-head">
            <h2 className="grow" style={{ fontSize: "1.15rem" }}>Karaoke</h2>
            {singer && <button className="btn small primary" onClick={finishSinger}>Done singing</button>}
            <button className="btn icon ghost" onClick={() => setDrawer(null)} aria-label="Close"><IconClose /></button>
          </div>
          <div className="drawer-body">
            {userEmail ? <KaraokePanel onStart={startSinger} currentSingerId={singerId} /> : <p className="dim">Sign in (Settings) to run karaoke sign-up.</p>}
          </div>
        </div>
      )}
      {drawer === "live" && (
        <div className="drawer">
          <div className="drawer-head">
            <h2 className="grow" style={{ fontSize: "1.15rem" }}>Lyrics display & band</h2>
            <button className="btn icon ghost" onClick={() => setDrawer(null)} aria-label="Close"><IconClose /></button>
          </div>
          <div className="drawer-body stack">
            <div className="row">
              <button className={`btn grow ${blank ? "on" : ""}`} onClick={() => setBlank(!blank)}>{blank ? "Display is blank — tap to show" : "Blank the display"}</button>
            </div>
            <div className="stack" style={{ gap: 6 }}>
              {lyricSlides(sectionsRef.current.sections).map((s) => (
                <button key={s.pos} className={`btn ${s.pos === slidePos ? "on" : ""}`} style={{ justifyContent: "flex-start", height: "auto", padding: "8px 12px", textAlign: "left" }}
                  onClick={() => { setSlidePos(s.pos); stage.current?.scrollToPos(s.pos); }}>
                  <span>
                    <span style={{ display: "block", fontSize: "0.75rem", textTransform: "uppercase", opacity: 0.7 }}>{s.label || "—"}</span>
                    <span style={{ fontWeight: 400 }}>{s.lines[0]}</span>
                  </span>
                </button>
              ))}
            </div>
            <label className="field"><span>Message to band screens</span>
              <div className="row">
                <input className="input" value={message} onChange={(e) => setMessage(e.target.value)} placeholder="Skip the bridge · Key change!" />
                <button className="btn" onClick={() => publish({ message: message.trim() || null })}>Send</button>
                <button className="btn ghost" onClick={() => { setMessage(""); publish({ message: null }); }}>Clear</button>
              </div>
            </label>
            <p className="small dim">
              {settings.displayFollowsScroll ? "The display follows the section at the top of your screen. " : ""}
              Pedal “next section” moves both. Links for the TV and band are in Settings → Live screens.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
