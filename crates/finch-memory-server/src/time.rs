//! ISO 8601 <-> epoch milliseconds. Only the subset the contract uses: UTC instants and dates.

use chrono::{DateTime, NaiveDate, NaiveDateTime, SecondsFormat, TimeZone, Utc};

pub fn parse_iso_ms(value: &str) -> Option<i64> {
    let value = value.trim().replacen(' ', "T", 1);
    if let Ok(parsed) = DateTime::parse_from_rfc3339(&value) {
        return Some(parsed.timestamp_millis());
    }
    // A missing offset means UTC here, and a bare date means midnight UTC.
    if let Ok(parsed) = NaiveDateTime::parse_from_str(&value, "%Y-%m-%dT%H:%M:%S%.f") {
        return Some(parsed.and_utc().timestamp_millis());
    }
    NaiveDate::parse_from_str(&value, "%Y-%m-%d")
        .ok()?
        .and_hms_opt(0, 0, 0)
        .map(|naive| naive.and_utc().timestamp_millis())
}

pub fn ms_to_iso(ms: i64) -> String {
    Utc.timestamp_millis_opt(ms)
        .single()
        .unwrap_or_else(|| DateTime::UNIX_EPOCH)
        .to_rfc3339_opts(SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_utc_instants() {
        assert_eq!(parse_iso_ms("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_iso_ms("2026-08-25"),
            parse_iso_ms("2026-08-25T00:00:00Z")
        );
        let ms = parse_iso_ms("2026-08-25T14:30:05.250Z").unwrap();
        assert_eq!(ms_to_iso(ms), "2026-08-25T14:30:05.250Z");
        assert_eq!(
            parse_iso_ms("2026-08-25T14:30:05+02:00"),
            parse_iso_ms("2026-08-25T12:30:05Z")
        );
        assert_eq!(parse_iso_ms("not-a-date"), None);
    }
}
