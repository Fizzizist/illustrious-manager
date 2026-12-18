use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use std::io;

const APP_NAME: &str = "illustrious-manager";
const MAX_MSG_BYTES: usize = 2048;
const MAX_TITLE_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockedKind {
    Permission,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalStatus {
    Idle,
    Working,
    Done,
    Blocked {
        kind: BlockedKind,
        msg: Option<String>,
    },
    Error {
        msg: Option<String>,
    },
}

fn sanitize_text(raw: &str, max_bytes: usize) -> Option<String> {
    let mapped: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let mut collapsed = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() > max_bytes {
        let mut end = max_bytes;
        while !collapsed.is_char_boundary(end) {
            end -= 1;
        }
        collapsed.truncate(end);
        let trimmed_len = collapsed.trim_end().len();
        collapsed.truncate(trimmed_len);
    }
    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

pub fn sanitize_msg(raw: &str) -> Option<String> {
    sanitize_text(raw, MAX_MSG_BYTES)
}

fn sanitize_title(raw: &str) -> Option<String> {
    sanitize_text(raw, MAX_TITLE_BYTES)
}

fn encode_msg_field(msg: Option<&str>) -> String {
    match msg.and_then(sanitize_msg) {
        Some(clean) => format!(":msg={}", STANDARD.encode(clean.as_bytes())),
        None => String::new(),
    }
}

fn encode_title_field(title: Option<&str>) -> String {
    match title.and_then(sanitize_title) {
        Some(clean) => format!(":title={}", STANDARD.encode(clean.as_bytes())),
        None => String::new(),
    }
}

pub fn encode_title(title: &str) -> Option<String> {
    sanitize_title(title).map(|clean| format!("\x1b]0;{clean}\x1b\\"))
}

pub fn encode_clear_title() -> String {
    "\x1b]0;\x1b\\".to_string()
}

pub fn encode_status(status: &TerminalStatus, title: Option<&str>) -> String {
    let title_field = encode_title_field(title);
    match status {
        TerminalStatus::Idle => format!("\x1b]7501;state=idle:app={APP_NAME}{title_field}\x1b\\"),
        TerminalStatus::Working => {
            format!("\x1b]7501;state=working:app={APP_NAME}{title_field}\x1b\\")
        }
        TerminalStatus::Done => format!("\x1b]7501;state=done:app={APP_NAME}{title_field}\x1b\\"),
        TerminalStatus::Blocked { kind, msg } => {
            let kind_str = match kind {
                BlockedKind::Permission => "permission",
            };
            let msg_field = encode_msg_field(msg.as_deref());
            format!(
                "\x1b]7501;state=blocked:kind={kind_str}:app={APP_NAME}{msg_field}{title_field}\x1b\\"
            )
        }
        TerminalStatus::Error { msg } => {
            let msg_field = encode_msg_field(msg.as_deref());
            format!("\x1b]7501;state=error:app={APP_NAME}{msg_field}{title_field}\x1b\\")
        }
    }
}

pub fn encode_clear() -> String {
    "\x1b]7501;state=clear\x1b\\".to_string()
}

pub fn is_supported_term(term: Option<&str>) -> bool {
    !matches!(term, Some(t) if t.eq_ignore_ascii_case("dumb"))
}

pub struct TerminalStatusReporter {
    enabled: bool,
    last_sent: Option<TerminalStatus>,
    last_title: Option<String>,
}

impl TerminalStatusReporter {
    pub fn from_env() -> Self {
        let term = std::env::var("TERM").ok();
        Self::with_enabled(is_supported_term(term.as_deref()))
    }

    pub fn with_enabled(enabled: bool) -> Self {
        Self {
            enabled,
            last_sent: None,
            last_title: None,
        }
    }

    pub fn is_active(&self) -> bool {
        self.last_sent.is_some() || self.last_title.is_some()
    }

    pub fn report(
        &mut self,
        status: &TerminalStatus,
        title: Option<&str>,
        writer: &mut impl io::Write,
    ) -> io::Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let clean_title = title.and_then(sanitize_title);
        let status_changed = self.last_sent.as_ref() != Some(status);
        let title_changed = self.last_title != clean_title;
        if !status_changed && !title_changed {
            return Ok(());
        }
        let mut out = String::new();
        if title_changed {
            match &clean_title {
                Some(t) => out.push_str(&format!("\x1b]0;{t}\x1b\\")),
                None => out.push_str(&encode_clear_title()),
            }
        }
        out.push_str(&encode_status(status, clean_title.as_deref()));
        writer.write_all(out.as_bytes())?;
        writer.flush()?;
        self.last_sent = Some(status.clone());
        self.last_title = clean_title;
        Ok(())
    }

    pub fn clear(&mut self, writer: &mut impl io::Write) -> io::Result<()> {
        if !self.enabled || !self.is_active() {
            return Ok(());
        }
        let mut out = String::new();
        if self.last_sent.is_some() {
            out.push_str(&encode_clear());
        }
        if self.last_title.is_some() {
            out.push_str(&encode_clear_title());
        }
        writer.write_all(out.as_bytes())?;
        writer.flush()?;
        self.last_sent = None;
        self.last_title = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use std::io;

    #[derive(Default)]
    struct FlushTrackingWriter {
        bytes: Vec<u8>,
        flushes: usize,
    }

    impl FlushTrackingWriter {
        fn as_str(&self) -> &str {
            std::str::from_utf8(&self.bytes).expect("written OSC sequences must be valid UTF-8")
        }
    }

    impl io::Write for FlushTrackingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }

    fn assert_contains_exact_pair(actual: &str, a: &str, b: &str) {
        assert!(
            actual == format!("{a}{b}") || actual == format!("{b}{a}"),
            "expected exact concatenation of {a:?} and {b:?} in either order, got {actual:?}"
        );
    }

    fn extract_osc7501_field<'a>(seq: &'a str, key: &str) -> &'a str {
        let body = seq
            .strip_prefix("\x1b]7501;")
            .and_then(|s| s.strip_suffix("\x1b\\"))
            .expect("sequence must be ST-terminated OSC 7501");
        let prefix = format!("{key}=");
        body.split(':')
            .find_map(|part| part.strip_prefix(&prefix))
            .expect("expected OSC 7501 field")
    }

    fn decode_b64_utf8(encoded: &str) -> String {
        let bytes = STANDARD
            .decode(encoded)
            .expect("field payload must be valid standard base64");
        String::from_utf8(bytes).expect("decoded payload must be valid UTF-8")
    }

    #[test]
    fn encodes_osc_7501_wire_format_for_all_statuses_and_clear() {
        assert_eq!(
            encode_status(&TerminalStatus::Idle, None),
            "\x1b]7501;state=idle:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(&TerminalStatus::Working, None),
            "\x1b]7501;state=working:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(&TerminalStatus::Done, None),
            "\x1b]7501;state=done:app=illustrious-manager\x1b\\"
        );

        let approve_b64 = STANDARD.encode("Approve bash");
        assert_eq!(
            encode_status(
                &TerminalStatus::Blocked {
                    kind: BlockedKind::Permission,
                    msg: Some("Approve bash".to_string()),
                },
                None,
            ),
            format!(
                "\x1b]7501;state=blocked:kind=permission:app=illustrious-manager:msg={approve_b64}\x1b\\"
            )
        );

        let error_b64 = STANDARD.encode("Rate limit exceeded");
        assert_eq!(
            encode_status(
                &TerminalStatus::Error {
                    msg: Some("Rate limit exceeded".to_string()),
                },
                None,
            ),
            format!("\x1b]7501;state=error:app=illustrious-manager:msg={error_b64}\x1b\\")
        );

        assert_eq!(
            encode_status(&TerminalStatus::Error { msg: None }, None),
            "\x1b]7501;state=error:app=illustrious-manager\x1b\\"
        );

        let title = "im · illustrious-manager";
        let title_b64 = STANDARD.encode(title);
        assert_eq!(
            encode_status(&TerminalStatus::Idle, Some(title)),
            format!("\x1b]7501;state=idle:app=illustrious-manager:title={title_b64}\x1b\\")
        );
        assert_eq!(
            encode_status(&TerminalStatus::Working, Some(title)),
            format!("\x1b]7501;state=working:app=illustrious-manager:title={title_b64}\x1b\\")
        );
        assert_eq!(
            encode_status(&TerminalStatus::Done, Some(title)),
            format!("\x1b]7501;state=done:app=illustrious-manager:title={title_b64}\x1b\\")
        );
        assert_eq!(
            encode_status(
                &TerminalStatus::Blocked {
                    kind: BlockedKind::Permission,
                    msg: Some("Approve bash".to_string()),
                },
                Some(title),
            ),
            format!(
                "\x1b]7501;state=blocked:kind=permission:app=illustrious-manager:msg={approve_b64}:title={title_b64}\x1b\\"
            )
        );
        assert_eq!(
            encode_status(
                &TerminalStatus::Error {
                    msg: Some("Rate limit exceeded".to_string()),
                },
                Some(title),
            ),
            format!(
                "\x1b]7501;state=error:app=illustrious-manager:msg={error_b64}:title={title_b64}\x1b\\"
            )
        );

        assert_eq!(
            encode_status(&TerminalStatus::Done, Some("   \t\r\n  ")),
            "\x1b]7501;state=done:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(
                &TerminalStatus::Working,
                Some("\x00\x07\x1b\x7f\u{0080}\u{009c}\u{009f}"),
            ),
            "\x1b]7501;state=working:app=illustrious-manager\x1b\\"
        );

        assert_eq!(encode_clear(), "\x1b]7501;state=clear\x1b\\");
    }

    #[test]
    fn sanitize_msg_replaces_control_chars_collapses_whitespace_and_omits_empty() {
        let raw = "\x00\x1bhello\t\n  world\x7f\u{0080}\u{0085}ok\u{009f}  ";
        let sanitized = sanitize_msg(raw).expect("non-empty text must survive sanitization");
        assert_eq!(sanitized, "hello world ok");
        assert!(
            !sanitized.chars().any(char::is_control),
            "sanitized message must not contain control characters"
        );

        assert_eq!(sanitize_msg("   \t\r\n  "), None);
        assert_eq!(sanitize_msg("\x00\x07\x1b\x1f\x7f\u{0080}\u{009f}"), None);

        assert_eq!(
            encode_status(
                &TerminalStatus::Error {
                    msg: Some("   \t\n  ".to_string()),
                },
                None,
            ),
            "\x1b]7501;state=error:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(
                &TerminalStatus::Blocked {
                    kind: BlockedKind::Permission,
                    msg: Some("\x00\x1b\x7f\u{0080}\u{009f}".to_string()),
                },
                None,
            ),
            "\x1b]7501;state=blocked:kind=permission:app=illustrious-manager\x1b\\"
        );
    }

    #[test]
    fn truncates_multibyte_utf8_on_char_boundary_within_spec_limits() {
        let three_byte = "あ".repeat(800);
        let sanitized_three = sanitize_msg(&three_byte).expect("non-empty multibyte string");
        assert!(sanitized_three.len() <= 2048);
        assert_eq!(sanitized_three.len(), 2046);
        assert!(sanitized_three.chars().all(|c| c == 'あ'));

        let four_byte = "🚀".repeat(600);
        let sanitized_four = sanitize_msg(&four_byte).expect("non-empty emoji string");
        assert!(sanitized_four.len() <= 2048);
        assert_eq!(sanitized_four.len(), 2048);
        assert!(sanitized_four.chars().all(|c| c == '🚀'));

        let encoded = encode_status(
            &TerminalStatus::Error {
                msg: Some(three_byte),
            },
            None,
        );
        assert!(
            encoded.len() <= 4096,
            "full OSC sequence must stay within 4096 bytes, got {}",
            encoded.len()
        );
        let payload = encoded
            .strip_prefix("\x1b]7501;state=error:app=illustrious-manager:msg=")
            .and_then(|s| s.strip_suffix("\x1b\\"))
            .expect("encoded status must carry base64 msg field");
        let decoded = STANDARD
            .decode(payload)
            .expect("msg payload must be valid standard base64");
        let decoded_str = std::str::from_utf8(&decoded).expect("decoded msg must be valid UTF-8");
        assert_eq!(decoded_str, sanitized_three);
    }

    #[test]
    fn encodes_osc_0_title_sanitizes_control_chars_and_truncates_utf8() {
        assert_eq!(
            encode_title("im · illustrious-manager"),
            Some("\x1b]0;im · illustrious-manager\x1b\\".to_string())
        );
        assert_eq!(encode_clear_title(), "\x1b]0;\x1b\\");

        assert_eq!(encode_title(""), None);
        assert_eq!(encode_title("   \t\r\n  "), None);
        assert_eq!(
            encode_title("\x00\x07\x1b\x1f\x7f\u{0080}\u{0085}\u{009c}\u{009f}"),
            None
        );

        let injected = "\x1b\x07\u{009c}\n\r\0  im   \t ·  \x7f\u{0080}\u{0085}\u{009f}  proj  ";
        let sanitized_seq = encode_title(injected).expect("non-empty title after sanitization");
        let inner = sanitized_seq
            .strip_prefix("\x1b]0;")
            .and_then(|s| s.strip_suffix("\x1b\\"))
            .expect("OSC 0 sequence must be ST-terminated");
        assert!(!inner.chars().any(char::is_control));
        assert_eq!(inner, "im · proj");

        let three_byte = "あ".repeat(1000);
        let enc_three = encode_title(&three_byte).expect("non-empty three-byte title");
        let inner_three = enc_three
            .strip_prefix("\x1b]0;")
            .and_then(|s| s.strip_suffix("\x1b\\"))
            .expect("OSC 0 sequence must be ST-terminated");
        assert!(!inner_three.is_empty());
        assert!(inner_three.len() < three_byte.len());
        assert!(inner_three.chars().all(|c| c == 'あ'));

        let four_byte = "🚀".repeat(1000);
        let enc_four = encode_title(&four_byte).expect("non-empty four-byte title");
        let inner_four = enc_four
            .strip_prefix("\x1b]0;")
            .and_then(|s| s.strip_suffix("\x1b\\"))
            .expect("OSC 0 sequence must be ST-terminated");
        assert!(!inner_four.is_empty());
        assert!(inner_four.len() < four_byte.len());
        assert!(inner_four.chars().all(|c| c == '🚀'));

        let status_three = encode_status(&TerminalStatus::Idle, Some(&three_byte));
        let decoded_three = decode_b64_utf8(extract_osc7501_field(&status_three, "title"));
        assert!(!decoded_three.is_empty());
        assert!(decoded_three.len() < three_byte.len());
        assert!(decoded_three.chars().all(|c| c == 'あ'));

        let status_four = encode_status(&TerminalStatus::Working, Some(&four_byte));
        let decoded_four = decode_b64_utf8(extract_osc7501_field(&status_four, "title"));
        assert!(!decoded_four.is_empty());
        assert!(decoded_four.len() < four_byte.len());
        assert!(decoded_four.chars().all(|c| c == '🚀'));
    }

    #[test]
    fn encode_status_stays_within_4096_bytes_with_oversized_msg_and_title() {
        let big_msg = "あ".repeat(800);
        let big_title = "🚀".repeat(1000);

        for status in [
            TerminalStatus::Blocked {
                kind: BlockedKind::Permission,
                msg: Some(big_msg.clone()),
            },
            TerminalStatus::Error { msg: Some(big_msg) },
        ] {
            let encoded = encode_status(&status, Some(&big_title));
            assert!(
                encoded.len() <= 4096,
                "full OSC 7501 sequence must stay within 4096 bytes, got {}",
                encoded.len()
            );

            let msg = decode_b64_utf8(extract_osc7501_field(&encoded, "msg"));
            assert!(!msg.is_empty());
            assert!(msg.chars().all(|c| c == 'あ'));

            let title = decode_b64_utf8(extract_osc7501_field(&encoded, "title"));
            assert!(!title.is_empty());
            assert!(title.chars().all(|c| c == '🚀'));
        }
    }

    #[test]
    fn is_supported_term_rejects_dumb_case_insensitively() {
        assert!(!is_supported_term(Some("dumb")));
        assert!(!is_supported_term(Some("DUMB")));
        assert!(!is_supported_term(Some("Dumb")));

        assert!(is_supported_term(Some("xterm-256color")));
        assert!(is_supported_term(Some("xterm-ghostty")));
        assert!(is_supported_term(Some("tmux-256color")));
        assert!(is_supported_term(None));
    }

    #[test]
    fn reporter_deduplicates_consecutive_identical_reports_and_flushes_on_change() {
        let mut reporter = TerminalStatusReporter::with_enabled(true);
        let mut writer = FlushTrackingWriter::default();
        let title_a = "im · illustrious-manager";
        let title_a_ws = "  im   ·  illustrious-manager  ";
        let title_b = "im · other-project";

        reporter
            .report(&TerminalStatus::Working, Some(title_a), &mut writer)
            .expect("initial report");
        assert!(reporter.is_active());
        assert_contains_exact_pair(
            writer.as_str(),
            &encode_title(title_a).expect("title_a encodes"),
            &encode_status(&TerminalStatus::Working, Some(title_a)),
        );
        assert_eq!(writer.flushes, 1);

        writer.bytes.clear();
        reporter
            .report(&TerminalStatus::Working, Some(title_a), &mut writer)
            .expect("duplicate report");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 1);

        let blocked_bash = TerminalStatus::Blocked {
            kind: BlockedKind::Permission,
            msg: Some("Approve bash".to_string()),
        };

        writer.bytes.clear();
        reporter
            .report(&blocked_bash, Some(title_a), &mut writer)
            .expect("state change with same title");
        assert_eq!(writer.as_str(), encode_status(&blocked_bash, Some(title_a)));
        assert_eq!(writer.flushes, 2);

        writer.bytes.clear();
        reporter
            .report(&TerminalStatus::Done, Some(title_a_ws), &mut writer)
            .expect("state change with whitespace-equivalent title");
        assert_eq!(
            writer.as_str(),
            encode_status(&TerminalStatus::Done, Some(title_a_ws))
        );
        assert_eq!(writer.flushes, 3);

        writer.bytes.clear();
        reporter
            .report(&TerminalStatus::Done, Some(title_b), &mut writer)
            .expect("title change with same status");
        assert_contains_exact_pair(
            writer.as_str(),
            &encode_title(title_b).expect("title_b encodes"),
            &encode_status(&TerminalStatus::Done, Some(title_b)),
        );
        assert_eq!(writer.flushes, 4);

        writer.bytes.clear();
        reporter
            .report(&TerminalStatus::Done, None, &mut writer)
            .expect("clearing title with same status");
        assert_contains_exact_pair(
            writer.as_str(),
            &encode_clear_title(),
            &encode_status(&TerminalStatus::Done, None),
        );
        assert_eq!(writer.flushes, 5);

        writer.bytes.clear();
        reporter
            .report(&TerminalStatus::Done, None, &mut writer)
            .expect("duplicate report after clearing title");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 5);
    }

    #[test]
    fn reporter_clear_lifecycle_is_idempotent_and_resets_deduplication() {
        let mut reporter = TerminalStatusReporter::with_enabled(true);
        let mut writer = FlushTrackingWriter::default();
        let title = "im · illustrious-manager";

        assert!(!reporter.is_active());
        reporter
            .clear(&mut writer)
            .expect("clear while inactive must succeed");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 0);
        assert!(!reporter.is_active());

        reporter
            .report(&TerminalStatus::Working, Some(title), &mut writer)
            .expect("report working with title");
        assert!(reporter.is_active());
        writer.bytes.clear();

        reporter.clear(&mut writer).expect("clear while active");
        assert_contains_exact_pair(writer.as_str(), &encode_clear(), &encode_clear_title());
        assert_eq!(writer.flushes, 2);
        assert!(!reporter.is_active());

        writer.bytes.clear();
        reporter.clear(&mut writer).expect("repeat clear");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 2);
        assert!(!reporter.is_active());

        reporter
            .report(&TerminalStatus::Working, Some(title), &mut writer)
            .expect("re-report prior status and title after clear");
        assert_contains_exact_pair(
            writer.as_str(),
            &encode_title(title).expect("title encodes"),
            &encode_status(&TerminalStatus::Working, Some(title)),
        );
        assert_eq!(writer.flushes, 3);
        assert!(reporter.is_active());
    }

    #[test]
    fn disabled_reporter_emits_nothing_for_report_or_clear() {
        let mut reporter = TerminalStatusReporter::with_enabled(false);
        let mut writer = FlushTrackingWriter::default();
        let title = Some("im · illustrious-manager");

        reporter
            .report(&TerminalStatus::Working, title, &mut writer)
            .expect("disabled report");
        reporter
            .report(
                &TerminalStatus::Error {
                    msg: Some("boom".to_string()),
                },
                title,
                &mut writer,
            )
            .expect("disabled error report");
        reporter.clear(&mut writer).expect("disabled clear");

        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 0);
        assert!(!reporter.is_active());

        let _ = TerminalStatusReporter::from_env();
    }
}
