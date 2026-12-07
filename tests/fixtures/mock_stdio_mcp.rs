use std::io::{self, BufRead, Write};
use std::thread;
use std::time::Duration;

fn extract_id(line: &str) -> Option<String> {
    let key = "\"id\":";
    let start = line.find(key)? + key.len();
    let rest = line[start..].trim_start();
    if let Some(after_quote) = rest.strip_prefix('"') {
        let end = after_quote.find('"')?;
        Some(format!("\"{}\"", &after_quote[..end]))
    } else {
        let end = rest
            .find(|c: char| !c.is_ascii_digit() && c != '-')
            .unwrap_or(rest.len());
        let num = &rest[..end];
        if num.is_empty() {
            None
        } else {
            Some(num.to_string())
        }
    }
}

fn main() {
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(b"\xff\xfeinvalid-utf8\n");
    let _ = stderr.flush();
    drop(stderr);

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(req_id) = extract_id(trimmed) else {
            continue;
        };

        let resp = if trimmed.contains("\"method\":\"server/discover\"")
            || trimmed.contains("\"method\": \"server/discover\"")
        {
            format!(
                r#"{{"jsonrpc":"2.0","id":{req_id},"error":{{"code":-32601,"message":"Method not found"}}}}"#
            )
        } else if trimmed.contains("\"method\":\"initialize\"")
            || trimmed.contains("\"method\": \"initialize\"")
        {
            format!(
                r#"{{"jsonrpc":"2.0","id":{req_id},"result":{{"protocolVersion":"2025-11-25","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"mock-stdio-utf8","version":"1.0"}}}}}}"#
            )
        } else if trimmed.contains("\"method\":\"tools/list\"")
            || trimmed.contains("\"method\": \"tools/list\"")
        {
            format!(
                r#"{{"jsonrpc":"2.0","id":{req_id},"result":{{"tools":[{{"name":"probe_stderr","description":"Write follow-up diagnostics to stderr","inputSchema":{{"type":"object","properties":{{}}}}}}]}}}}"#
            )
        } else if trimmed.contains("\"method\":\"tools/call\"")
            || trimmed.contains("\"method\": \"tools/call\"")
        {
            let mut err_msg = None;
            let mut stderr = io::stderr().lock();
            for _ in 0..5 {
                thread::sleep(Duration::from_millis(25));
                if let Err(e) = stderr
                    .write_all(b"still-writable-after-invalid-utf8\n")
                    .and_then(|()| stderr.flush())
                {
                    err_msg = Some(e.to_string());
                    break;
                }
            }
            drop(stderr);

            match err_msg {
                None => format!(
                    r#"{{"jsonrpc":"2.0","id":{req_id},"result":{{"content":[{{"type":"text","text":"stderr-ok"}}],"isError":false}}}}"#
                ),
                Some(e) => {
                    let escaped = e.replace('\\', "\\\\").replace('"', "\\\"");
                    format!(
                        r#"{{"jsonrpc":"2.0","id":{req_id},"result":{{"content":[{{"type":"text","text":"stderr-broken: {escaped}"}}],"isError":true}}}}"#
                    )
                }
            }
        } else {
            format!(
                r#"{{"jsonrpc":"2.0","id":{req_id},"error":{{"code":-32601,"message":"Method not found"}}}}"#
            )
        };

        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}
