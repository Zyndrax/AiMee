/** Time-zone aware date helpers with no dependencies (uses Intl). */

export function isValidTimeZone(tz: string): boolean {
  try {
    new Intl.DateTimeFormat("en-US", { timeZone: tz });
    return true;
  } catch {
    return false;
  }
}

export interface LocalParts { year: number; month: number; day: number; hour: number; minute: number; weekday: number }

const fmtCache = new Map<string, Intl.DateTimeFormat>();
function fmt(tz: string) {
  let f = fmtCache.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat("en-US", {
      timeZone: tz, hourCycle: "h23", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit", weekday: "short",
    });
    fmtCache.set(tz, f);
  }
  return f;
}

const WD = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/** Wall-clock parts of a UTC instant in a time zone. month is 1-12, weekday 0=Sun. */
export function localParts(utcMs: number, tz: string): LocalParts {
  const p: Record<string, string> = {};
  for (const part of fmt(tz).formatToParts(new Date(utcMs))) p[part.type] = part.value;
  return {
    year: +p.year, month: +p.month, day: +p.day, hour: +p.hour % 24, minute: +p.minute,
    weekday: WD.indexOf(p.weekday),
  };
}

function offsetAt(utcMs: number, tz: string): number {
  const p = localParts(utcMs, tz);
  const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute);
  return asUtc - Math.floor(utcMs / 60000) * 60000;
}

/** UTC instant for a wall-clock time in a time zone (month 1-12; day may overflow). */
export function zonedToUtc(year: number, month: number, day: number, hour: number, minute: number, tz: string): number {
  const guess = Date.UTC(year, month - 1, day, hour, minute);
  let utc = guess - offsetAt(guess, tz);
  const second = offsetAt(utc, tz);
  utc = guess - second;
  return utc;
}

/** Local calendar date string YYYY-MM-DD. */
export function localDate(utcMs: number, tz: string): string {
  const p = localParts(utcMs, tz);
  return `${p.year}-${String(p.month).padStart(2, "0")}-${String(p.day).padStart(2, "0")}`;
}

const UNITS: Record<string, number> = {
  m: 60_000, min: 60_000, mins: 60_000, minute: 60_000, minutes: 60_000,
  h: 3_600_000, hr: 3_600_000, hrs: 3_600_000, hour: 3_600_000, hours: 3_600_000,
  d: 86_400_000, day: 86_400_000, days: 86_400_000,
  w: 604_800_000, wk: 604_800_000, week: 604_800_000, weeks: 604_800_000,
};

/** "30m", "2h", "1d", "1 week" → milliseconds, or null. */
export function parseDuration(input: string): number | null {
  const m = input.trim().toLowerCase().match(/^(\d+(?:\.\d+)?)\s*([a-z]+)$/);
  if (!m || !UNITS[m[2]]) return null;
  return Math.round(parseFloat(m[1]) * UNITS[m[2]]);
}

const WEEKDAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
export const DEFAULT_DUE_HOUR = 17;

function parseClock(s: string): { hour: number; minute: number } | null {
  const m = s.match(/^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$/);
  if (!m) return null;
  let hour = +m[1];
  const minute = m[2] ? +m[2] : 0;
  if (m[3]) {
    if (hour < 1 || hour > 12) return null;
    if (m[3] === "pm" && hour !== 12) hour += 12;
    if (m[3] === "am" && hour === 12) hour = 0;
  } else if (!m[2]) {
    return null; // a bare number is too ambiguous to be a time
  }
  if (hour > 23 || minute > 59) return null;
  return { hour, minute };
}

/**
 * Parse a human due date in the given time zone. Returns a UTC ms instant or null.
 * Accepts: today, tonight, tomorrow, weekday names ("fri", "next monday"), "in 3 days",
 * "2026-12-20", "dec 20", "20 dec", each optionally followed by a time ("5pm", "17:30", "at 9am").
 * A date without a time means 17:00 local.
 */
export function parseDue(input: string, tz: string, nowMs = Date.now()): number | null {
  let s = input.trim().toLowerCase().replace(/\s+/g, " ").replace(/,/g, "");
  if (!s) return null;

  const rel = s.match(/^in (\d+(?:\.\d+)?) ?([a-z]+)$/);
  if (rel) {
    const ms = parseDuration(`${rel[1]}${rel[2]}`);
    return ms === null ? null : nowMs + ms;
  }

  // Split a trailing time off.
  let clock: { hour: number; minute: number } | null = null;
  const tm = s.match(/^(.*?)(?:\s+at)?\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)$/);
  if (tm && parseClock(tm[2])) {
    clock = parseClock(tm[2]);
    s = tm[1].trim();
  } else if (parseClock(s)) {
    clock = parseClock(s);
    s = "today";
  }

  const today = localParts(nowMs, tz);
  let y = today.year, mo = today.month, d = today.day;
  let defaultHour = DEFAULT_DUE_HOUR;

  let m: RegExpMatchArray | null;
  if (s === "today" || s === "eod") {
    // keep
  } else if (s === "tonight") {
    defaultHour = 20;
  } else if (s === "tomorrow" || s === "tmr" || s === "tmrw") {
    d += 1;
  } else if ((m = s.match(/^(next )?([a-z]{3})[a-z]*$/)) && WEEKDAYS.includes(m[2])) {
    const target = WEEKDAYS.indexOf(m[2]);
    // "fri" and "next fri" both mean the coming Friday (never today).
    d += (target - today.weekday + 7) % 7 || 7;
  } else if (s === "next week") {
    d += ((1 - today.weekday + 7) % 7) || 7; // next Monday
  } else if ((m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/))) {
    y = +m[1]; mo = +m[2]; d = +m[3];
  } else if ((m = s.match(/^([a-z]{3})[a-z]* (\d{1,2})(?: (\d{4}))?$/)) && MONTHS.includes(m[1])) {
    mo = MONTHS.indexOf(m[1]) + 1; d = +m[2]; y = m[3] ? +m[3] : y;
    if (!m[3] && zonedToUtc(y, mo, d, 23, 59, tz) < nowMs) y += 1;
  } else if ((m = s.match(/^(\d{1,2}) ([a-z]{3})[a-z]*(?: (\d{4}))?$/)) && MONTHS.includes(m[2])) {
    mo = MONTHS.indexOf(m[2]) + 1; d = +m[1]; y = m[3] ? +m[3] : y;
    if (!m[3] && zonedToUtc(y, mo, d, 23, 59, tz) < nowMs) y += 1;
  } else {
    return null;
  }

  if (mo < 1 || mo > 12 || d < 1 || d > 62) return null;
  const hour = clock?.hour ?? defaultHour;
  const minute = clock?.minute ?? 0;
  const out = zonedToUtc(y, mo, d, hour, minute, tz);
  // A bare time that already passed today means tomorrow.
  if (s === "today" && clock && out < nowMs && !input.toLowerCase().includes("today")) {
    return zonedToUtc(y, mo, d + 1, hour, minute, tz);
  }
  return out;
}

/** Discord timestamp markup, rendered in each reader's own time zone. */
export const discordTime = (ms: number, style: "f" | "R" | "d" | "D" | "t" = "f") => `<t:${Math.floor(ms / 1000)}:${style}>`;

/** Add one recurrence step to a due date, keeping local wall-clock time. */
export function nextOccurrence(dueMs: number, recurrence: "daily" | "weekly" | "monthly", tz: string): number {
  const p = localParts(dueMs, tz);
  if (recurrence === "daily") return zonedToUtc(p.year, p.month, p.day + 1, p.hour, p.minute, tz);
  if (recurrence === "weekly") return zonedToUtc(p.year, p.month, p.day + 7, p.hour, p.minute, tz);
  const lastDay = new Date(Date.UTC(p.year, p.month + 1, 0)).getUTCDate(); // days in next month
  return zonedToUtc(p.year, p.month + 1, Math.min(p.day, lastDay), p.hour, p.minute, tz);
}

/** True if local hour h falls inside quiet hours [start, end) (may wrap midnight). */
export function inQuietHours(h: number, start: number | null, end: number | null): boolean {
  if (start === null || end === null || start === end) return false;
  return start < end ? h >= start && h < end : h >= start || h < end;
}
