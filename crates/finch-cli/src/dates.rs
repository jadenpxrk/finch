use regex::Regex;
use std::sync::LazyLock;

pub(crate) static DATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|\D)((?:19|20)\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[Zz]|[+-]\d{2}:?\d{2})?)?)(?:\D|$)",
    )
    .expect("fixed date pattern is valid")
});

pub(crate) const DATE_FIELDS: &[&str] = &[
    "updated",
    "updated_at",
    "last_updated",
    "last_modified",
    "date",
    "created",
    "created_at",
    "timestamp",
    "sent",
];

static MONTH_DATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[^A-Za-z0-9])(?:(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[.\s_-]+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+|[-_])((?:19|20)\d{2})|(\d{1,2})(?:st|nd|rd|th)?[\s_-]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[.,]?(?:\s+|[-_])+((?:19|20)\d{2}))(?:$|[^A-Za-z0-9])")
        .expect("fixed month date pattern is valid")
});

fn month_number(name: &str) -> Option<i64> {
    match name.to_ascii_lowercase().get(..3)? {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

fn parse_month_date_capture(cap: &regex::Captures<'_>) -> Option<i64> {
    let (month_str, day_str, year_str) =
        if let (Some(m), Some(d), Some(y)) = (cap.get(1), cap.get(2), cap.get(3)) {
            (m.as_str(), d.as_str(), y.as_str())
        } else {
            (
                cap.get(5)?.as_str(),
                cap.get(4)?.as_str(),
                cap.get(6)?.as_str(),
            )
        };
    let year = parse_ascii_uint(year_str)?;
    let month = month_number(month_str)?;
    let day = parse_ascii_uint(day_str)?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    Some(days * 86_400_000)
}

pub(crate) fn first_date(text: &str) -> Option<i64> {
    let iso = DATE
        .captures_iter(text)
        .find_map(|found| Some((found.get(1)?.start(), parse_date(&found[1])?)));
    let named = MONTH_DATE.captures_iter(text).find_map(|cap| {
        let start = cap.get(1).or_else(|| cap.get(4))?.start();
        Some((start, parse_month_date_capture(&cap)?))
    });
    match (iso, named) {
        (Some((pos_a, ms_a)), Some((pos_b, ms_b))) => {
            Some(if pos_a <= pos_b { ms_a } else { ms_b })
        }
        (Some((_, ms)), None) | (None, Some((_, ms))) => Some(ms),
        (None, None) => None,
    }
}

pub(crate) fn parse_date(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    let day_ms = parse_date_day_ms(trimmed.get(..10)?)?;
    let rest = trimmed.get(10..).unwrap_or("");
    let time_ms = match rest.as_bytes().first() {
        None => 0,
        Some(b'T' | b' ') => parse_time_ms(&rest[1..])?,
        Some(_) => return None,
    };
    Some(day_ms + time_ms)
}

pub(crate) fn parse_date_bound(text: &str, end_of_day: bool) -> Option<i64> {
    let trimmed = text.trim();
    let ms = parse_date(trimmed)?;
    let has_time = trimmed
        .as_bytes()
        .get(10)
        .is_some_and(|b| matches!(b, b'T' | b' '));
    Some(if end_of_day && !has_time {
        ms + 86_399_999
    } else {
        ms
    })
}

fn parse_ascii_uint(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<i64>().ok()
}

fn parse_date_day_ms(date: &str) -> Option<i64> {
    if !date.is_ascii()
        || date.len() != 10
        || date.as_bytes()[4] != b'-'
        || date.as_bytes()[7] != b'-'
    {
        return None;
    }
    let year = parse_ascii_uint(&date[0..4])?;
    let month = parse_ascii_uint(&date[5..7])?;
    let day = parse_ascii_uint(&date[8..10])?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    Some(days * 86_400_000)
}

fn parse_time_ms(text: &str) -> Option<i64> {
    if !text.is_ascii() {
        return None;
    }
    let hour = parse_ascii_uint(text.get(0..2)?)?;
    if text.as_bytes().get(2) != Some(&b':') {
        return None;
    }
    let minute = parse_ascii_uint(text.get(3..5)?)?;
    let (second, mut pos) = if text.as_bytes().get(5) == Some(&b':') {
        (parse_ascii_uint(text.get(6..8)?)?, 8)
    } else {
        (0, 5)
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let mut millis = 0i64;
    if text.as_bytes().get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while text.as_bytes().get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        let frac = &text[start..pos];
        if frac.is_empty() {
            return None;
        }
        let mut scale = 100i64;
        for byte in frac.bytes().take(3) {
            millis += i64::from(byte - b'0') * scale;
            scale /= 10;
        }
    }
    let offset_ms = parse_utc_offset_ms(&text[pos..])?;
    Some((hour * 3_600 + minute * 60 + second) * 1_000 + millis - offset_ms)
}

pub(crate) fn parse_utc_offset_ms(text: &str) -> Option<i64> {
    if !text.is_ascii() {
        return None;
    }
    if text.is_empty() || text == "Z" || text == "z" {
        return Some(0);
    }
    let sign = match text.as_bytes().first() {
        Some(b'+') => 1,
        Some(b'-') => -1,
        _ => return None,
    };
    let rest = &text[1..];
    let (hours, minutes) = match rest.len() {
        5 if rest.as_bytes()[2] == b':' => (
            parse_ascii_uint(&rest[0..2])?,
            parse_ascii_uint(&rest[3..5])?,
        ),
        4 => (
            parse_ascii_uint(&rest[0..2])?,
            parse_ascii_uint(&rest[2..4])?,
        ),
        _ => return None,
    };
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (hours * 3_600 + minutes * 60) * 1_000)
}

pub(crate) fn format_date(ms: i64) -> String {
    let (year, month, day) = civil_from_days(ms.div_euclid(86_400_000));
    let day_ms = ms.rem_euclid(86_400_000);
    if day_ms == 0 {
        format!("{year:04}-{month:02}-{day:02}")
    } else {
        let secs = day_ms / 1_000;
        let hour = secs / 3_600;
        let min = (secs % 3_600) / 60;
        let sec = secs % 60;
        format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}")
    }
}

pub(crate) fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub(crate) fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}
