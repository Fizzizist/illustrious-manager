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

    #[test]
    fn encodes_osc_7501_wire_format_for_all_statuses_and_clear() {
        assert_eq!(
            encode_status(&TerminalStatus::Idle),
            "\x1b]7501;state=idle:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(&TerminalStatus::Working),
            "\x1b]7501;state=working:app=illustrious-manager\x1b\\"
        );

        let approve_b64 = STANDARD.encode("Approve bash");
        assert_eq!(
            encode_status(&TerminalStatus::Blocked {
                kind: BlockedKind::Permission,
                msg: Some("Approve bash".to_string()),
            }),
            format!(
                "\x1b]7501;state=blocked:kind=permission:app=illustrious-manager:msg={approve_b64}\x1b\\"
            )
        );

        let error_b64 = STANDARD.encode("Rate limit exceeded");
        assert_eq!(
            encode_status(&TerminalStatus::Error {
                msg: Some("Rate limit exceeded".to_string()),
            }),
            format!("\x1b]7501;state=error:app=illustrious-manager:msg={error_b64}\x1b\\")
        );

        assert_eq!(
            encode_status(&TerminalStatus::Error { msg: None }),
            "\x1b]7501;state=error:app=illustrious-manager\x1b\\"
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
            encode_status(&TerminalStatus::Error {
                msg: Some("   \t\n  ".to_string()),
            }),
            "\x1b]7501;state=error:app=illustrious-manager\x1b\\"
        );
        assert_eq!(
            encode_status(&TerminalStatus::Blocked {
                kind: BlockedKind::Permission,
                msg: Some("\x00\x1b\x7f\u{0080}\u{009f}".to_string()),
            }),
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

        let encoded = encode_status(&TerminalStatus::Error {
            msg: Some(three_byte),
        });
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

        reporter
            .report(&TerminalStatus::Working, &mut writer)
            .expect("initial report");
        assert!(reporter.is_active());
        assert_eq!(writer.as_str(), encode_status(&TerminalStatus::Working));
        assert_eq!(writer.flushes, 1);

        reporter
            .report(&TerminalStatus::Working, &mut writer)
            .expect("duplicate report");
        assert_eq!(writer.as_str(), encode_status(&TerminalStatus::Working));
        assert_eq!(writer.flushes, 1);

        let blocked_bash = TerminalStatus::Blocked {
            kind: BlockedKind::Permission,
            msg: Some("Approve bash".to_string()),
        };
        let blocked_edit = TerminalStatus::Blocked {
            kind: BlockedKind::Permission,
            msg: Some("Approve edit_file".to_string()),
        };

        writer.bytes.clear();
        reporter
            .report(&blocked_bash, &mut writer)
            .expect("state change report");
        assert_eq!(writer.as_str(), encode_status(&blocked_bash));
        assert_eq!(writer.flushes, 2);

        writer.bytes.clear();
        reporter
            .report(&blocked_bash, &mut writer)
            .expect("duplicate blocked report");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 2);

        reporter
            .report(&blocked_edit, &mut writer)
            .expect("msg change report");
        assert_eq!(writer.as_str(), encode_status(&blocked_edit));
        assert_eq!(writer.flushes, 3);
    }

    #[test]
    fn reporter_clear_lifecycle_is_idempotent_and_resets_deduplication() {
        let mut reporter = TerminalStatusReporter::with_enabled(true);
        let mut writer = FlushTrackingWriter::default();

        assert!(!reporter.is_active());
        reporter
            .clear(&mut writer)
            .expect("clear while inactive must succeed");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 0);
        assert!(!reporter.is_active());

        reporter
            .report(&TerminalStatus::Working, &mut writer)
            .expect("report working");
        assert!(reporter.is_active());
        writer.bytes.clear();

        reporter.clear(&mut writer).expect("clear while active");
        assert_eq!(writer.as_str(), encode_clear());
        assert_eq!(writer.flushes, 2);
        assert!(!reporter.is_active());

        writer.bytes.clear();
        reporter.clear(&mut writer).expect("repeat clear");
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.flushes, 2);
        assert!(!reporter.is_active());

        reporter
            .report(&TerminalStatus::Working, &mut writer)
            .expect("re-report prior status after clear");
        assert_eq!(writer.as_str(), encode_status(&TerminalStatus::Working));
        assert_eq!(writer.flushes, 3);
        assert!(reporter.is_active());
    }

    #[test]
    fn disabled_reporter_emits_nothing_for_report_or_clear() {
        let mut reporter = TerminalStatusReporter::with_enabled(false);
        let mut writer = FlushTrackingWriter::default();

        reporter
            .report(&TerminalStatus::Working, &mut writer)
            .expect("disabled report");
        reporter
            .report(
                &TerminalStatus::Error {
                    msg: Some("boom".to_string()),
                },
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
