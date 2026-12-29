//! Human-readable sizes and times. Port of the parts of Go `format` that
//! `ollama list` uses.

use std::time::{Duration, SystemTime};

const KILOBYTE: i64 = 1000;
const MEGABYTE: i64 = KILOBYTE * 1000;
const GIGABYTE: i64 = MEGABYTE * 1000;
const TERABYTE: i64 = GIGABYTE * 1000;

/// Formats a byte count in decimal units, for example `4.7 GB` or `12 GB`.
pub fn human_bytes(bytes: i64) -> String {
    let (unit_size, unit) = match bytes {
        TERABYTE.. => (TERABYTE, "TB"),
        GIGABYTE.. => (GIGABYTE, "GB"),
        MEGABYTE.. => (MEGABYTE, "MB"),
        KILOBYTE.. => (KILOBYTE, "KB"),
        _ => return format!("{bytes} B"),
    };

    let value = bytes as f64 / unit_size as f64;
    if value < 10.0 && value.fract() != 0.0 {
        format!("{value:.1} {unit}")
    } else {
        format!("{} {unit}", value as i64)
    }
}

/// Describes `time` relative to `now`, for example `3 days ago`.
pub fn human_time(time: SystemTime, now: SystemTime) -> String {
    match now.duration_since(time) {
        Ok(elapsed) => format!("{} ago", human_duration(elapsed)),
        Err(future) => {
            let remaining = future.duration();
            if remaining.as_secs() / 3600 / 24 / 365 > 20 {
                "Forever".to_owned()
            } else {
                format!("{} from now", human_duration(remaining))
            }
        }
    }
}

fn human_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    match seconds {
        0 => return "Less than a second".to_owned(),
        1 => return "1 second".to_owned(),
        2..60 => return format!("{seconds} seconds"),
        _ => {}
    }

    let minutes = seconds / 60;
    match minutes {
        1 => return "About a minute".to_owned(),
        2..60 => return format!("{minutes} minutes"),
        _ => {}
    }

    // Hours are rounded for every unit except years, which the Go code
    // truncates.
    let hours = (duration.as_secs_f64() / 3600.0).round() as u64;
    const DAY: u64 = 24;
    match hours {
        1 => "About an hour".to_owned(),
        _ if hours < 2 * DAY => format!("{hours} hours"),
        _ if hours < 14 * DAY => format!("{} days", hours / DAY),
        _ if hours < 60 * DAY => format!("{} weeks", hours / DAY / 7),
        _ if hours < 730 * DAY => format!("{} months", hours / DAY / 30),
        _ => format!("{} years", seconds / 3600 / DAY / 365),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes() {
        for (input, want) in [
            (0, "0 B"),
            (999, "999 B"),
            (1000, "1 KB"),
            (1500, "1.5 KB"),
            (9_999, "10.0 KB"),
            (10_500, "10 KB"),
            (4_661_224_676, "4.7 GB"),
            (999_999_999, "999 MB"),
            (1_500_000_000_000, "1.5 TB"),
            (-5, "-5 B"),
        ] {
            assert_eq!(human_bytes(input), want, "human_bytes({input})");
        }
    }

    #[test]
    fn times() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(4_000_000_000);
        let hour = 3600;
        let day = 24 * hour;
        for (seconds, want) in [
            (0, "Less than a second ago"),
            (1, "1 second ago"),
            (59, "59 seconds ago"),
            (60, "About a minute ago"),
            (59 * 60, "59 minutes ago"),
            (hour, "About an hour ago"),
            (hour + hour / 2, "2 hours ago"),
            (2 * day, "2 days ago"),
            (14 * day, "2 weeks ago"),
            (60 * day, "2 months ago"),
            (730 * day, "2 years ago"),
        ] {
            let time = now - Duration::from_secs(seconds);
            assert_eq!(human_time(time, now), want, "{seconds} seconds");
        }
        assert_eq!(
            human_time(now + Duration::from_secs(3 * day), now),
            "3 days from now"
        );
        assert_eq!(
            human_time(now + Duration::from_secs(22 * 365 * day), now),
            "Forever"
        );
    }
}
