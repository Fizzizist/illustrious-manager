use time::{OffsetDateTime, UtcOffset};

fn resolve_offset(offset_secs: Option<i32>, at: OffsetDateTime) -> UtcOffset {
    match offset_secs {
        Some(secs) => UtcOffset::from_whole_seconds(secs).unwrap_or(UtcOffset::UTC),
        None => UtcOffset::local_offset_at(at).unwrap_or(UtcOffset::UTC),
    }
}

pub fn format_timestamp(unix_secs: f64) -> String {
    let secs = unix_secs as i64;
    let utc_dt = OffsetDateTime::from_unix_timestamp(secs).unwrap_or(OffsetDateTime::UNIX_EPOCH);
    let local_dt = utc_dt.to_offset(resolve_offset(None, utc_dt));
    format!(
        "[{}{:02}{:02}-{:02}:{:02}]",
        local_dt.year(),
        local_dt.month() as u8,
        local_dt.day(),
        local_dt.hour(),
        local_dt.minute()
    )
}

pub fn format_session_timestamp(time: std::time::SystemTime, offset_secs: Option<i32>) -> String {
    let unix_secs = match time.duration_since(std::time::SystemTime::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).unwrap_or(0),
        Err(e) => i64::try_from(e.duration().as_secs())
            .map(|s| -s)
            .unwrap_or(0),
    };
    let utc_dt =
        OffsetDateTime::from_unix_timestamp(unix_secs).unwrap_or(OffsetDateTime::UNIX_EPOCH);
    let dt = utc_dt.to_offset(resolve_offset(offset_secs, utc_dt));
    format!(
        "{:04}{:02}{:02} {:02}:{:02}",
        dt.year(),
        dt.month() as u8,
        dt.day(),
        dt.hour(),
        dt.minute()
    )
}

pub fn format_elapsed(duration: std::time::Duration) -> String {
    let total_secs = duration.as_secs();
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("[{hours}:{mins:02}:{secs:02}]")
    } else {
        format!("[{mins:02}:{secs:02}]")
    }
}

pub fn now_timestamp() -> f64 {
    OffsetDateTime::now_utc().unix_timestamp() as f64
}

pub fn format_now_timestamp() -> String {
    format_timestamp(now_timestamp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_timestamp(unix_secs: f64) -> String {
        let secs = unix_secs as i64;
        let utc_dt =
            OffsetDateTime::from_unix_timestamp(secs).unwrap_or(OffsetDateTime::UNIX_EPOCH);
        let local_dt = match time::UtcOffset::current_local_offset() {
            Ok(local_offset) => utc_dt.to_offset(local_offset),
            Err(_) => utc_dt,
        };
        format!(
            "[{}{:02}{:02}-{:02}:{:02}]",
            local_dt.year(),
            local_dt.month() as u8,
            local_dt.day(),
            local_dt.hour(),
            local_dt.minute()
        )
    }

    #[test]
    fn format_timestamp_epoch() {
        let result = format_timestamp(0.0);
        assert_eq!(result, expected_timestamp(0.0));
    }

    #[test]
    fn format_timestamp_known_date() {
        let result = format_timestamp(1704348000.0);
        assert_eq!(result, expected_timestamp(1704348000.0));
    }

    #[test]
    fn format_timestamp_truncates_fractional_seconds() {
        let result = format_timestamp(1704348000.999);
        assert_eq!(result, expected_timestamp(1704348000.0));
    }

    #[test]
    fn format_now_timestamp_produces_bracketed_format() {
        let result = format_now_timestamp();
        assert!(result.starts_with('['), "should start with '[': {result}");
        assert!(result.ends_with(']'), "should end with ']': {result}");
    }

    #[test]
    fn format_timestamp_negative_timestamp() {
        let result = format_timestamp(-1.0);
        assert!(result.starts_with('['), "should start with '[': {result}");
    }

    #[test]
    fn format_elapsed_zero() {
        assert_eq!(format_elapsed(std::time::Duration::from_secs(0)), "[00:00]");
    }

    #[test]
    fn format_elapsed_under_one_minute() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(59)),
            "[00:59]"
        );
    }

    #[test]
    fn format_elapsed_exactly_one_minute() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(60)),
            "[01:00]"
        );
    }

    #[test]
    fn format_elapsed_under_one_hour() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(3599)),
            "[59:59]"
        );
    }

    #[test]
    fn format_elapsed_exactly_one_hour() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(3600)),
            "[1:00:00]"
        );
    }

    #[test]
    fn format_elapsed_over_one_hour() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(5432)),
            "[1:30:32]"
        );
    }

    #[test]
    fn format_elapsed_subsecond_truncated() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_millis(1500)),
            "[00:01]"
        );
    }

    #[test]
    fn format_session_timestamp_known_utc_time() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_704_348_000);
        assert_eq!(format_session_timestamp(time, Some(0)), "20240104 06:00");
    }

    #[test]
    fn format_session_timestamp_epoch() {
        assert_eq!(
            format_session_timestamp(std::time::SystemTime::UNIX_EPOCH, Some(0)),
            "19700101 00:00"
        );
    }

    #[test]
    fn format_session_timestamp_negative_offset_crosses_midnight() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_704_348_000);
        assert_eq!(
            format_session_timestamp(time, Some(-7 * 3600)),
            "20240103 23:00"
        );
    }

    #[test]
    fn format_session_timestamp_positive_offset_crosses_midnight() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_704_411_000);
        assert_eq!(
            format_session_timestamp(time, Some(2 * 3600)),
            "20240105 01:30"
        );
    }

    #[test]
    fn format_session_timestamp_invalid_offset_falls_back_to_utc() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_704_348_000);
        assert_eq!(
            format_session_timestamp(time, Some(100_000)),
            "20240104 06:00"
        );
        assert_eq!(
            format_session_timestamp(time, Some(i32::MAX)),
            "20240104 06:00"
        );
    }

    #[test]
    fn format_session_timestamp_none_offset_matches_expected_shape() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_704_348_000);
        let result = format_session_timestamp(time, None);
        let bytes = result.as_bytes();
        assert_eq!(bytes.len(), 14, "unexpected length: {result}");
        assert!(bytes[0..8].iter().all(u8::is_ascii_digit), "{result}");
        assert_eq!(bytes[8], b' ', "{result}");
        assert!(bytes[9..11].iter().all(u8::is_ascii_digit), "{result}");
        assert_eq!(bytes[11], b':', "{result}");
        assert!(bytes[12..14].iter().all(u8::is_ascii_digit), "{result}");
    }
}
