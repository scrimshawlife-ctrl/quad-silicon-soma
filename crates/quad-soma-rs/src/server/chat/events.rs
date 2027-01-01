//! Inspect only streams that can carry structured calls. An HTTP chunk can contain
//! part of one event, multiple events, or a split UTF-8 code point.
use super::upstream::Stream;
use serde_json::Value;

const MAX_HELD_BYTES: usize = 1024 * 1024;

#[derive(Default)]
struct Events {
    raw: Vec<u8>,
    cursor: usize,
    line: usize,
    data: Vec<u8>,
}

#[derive(Debug, PartialEq)]
enum Decision {
    More,
    Text,
    Buffer,
}

impl Events {
    fn push(&mut self, bytes: &[u8]) -> Decision {
        if bytes.len() > MAX_HELD_BYTES - self.raw.len() {
            return Decision::Buffer;
        }
        self.raw.extend_from_slice(bytes);
        while self.cursor < self.raw.len() {
            let index = self.cursor;
            let byte = self.raw[index];
            self.cursor += 1;
            if byte == b'\n' && index > 0 && self.raw[index - 1] == b'\r' {
                self.line = self.cursor;
                continue;
            }
            if byte != b'\n' && byte != b'\r' {
                continue;
            }
            let line = &self.raw[self.line..index];
            self.line = self.cursor;
            if let Some(value) = line.strip_prefix(b"data:") {
                if !self.data.is_empty() {
                    self.data.push(b'\n');
                }
                self.data
                    .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            } else if line.is_empty() && !self.data.is_empty() {
                if self.data == b"[DONE]" {
                    // Only the completed event stream is eligible for release.
                    self.raw.truncate(self.cursor);
                    if byte == b'\r' {
                        self.raw.push(b'\n');
                    }
                    return Decision::Text;
                }
                let Ok(event) = serde_json::from_slice::<Value>(&self.data) else {
                    return Decision::Buffer;
                };
                self.data.clear();
                let Some(choices) = event["choices"].as_array() else {
                    return Decision::Buffer;
                };
                for choice in choices {
                    if !choice["delta"].is_object()
                        || !choice["delta"]["tool_calls"].is_null()
                        || !choice["delta"]["function_call"].is_null()
                        || choice["finish_reason"] == "tool_calls"
                        || choice["finish_reason"] == "function_call"
                    {
                        return Decision::Buffer;
                    }
                }
            }
        }
        Decision::More
    }
}

pub(super) async fn inspect(source: &mut Stream) -> Result<Option<Vec<u8>>, String> {
    let mut events = Events::default();
    while let Some(bytes) = source.next(MAX_HELD_BYTES - events.raw.len()).await? {
        match events.push(&bytes) {
            Decision::Text => return Ok(Some(events.raw)),
            Decision::Buffer => return Ok(None),
            Decision::More => {}
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_crlf_multiline_and_late_calls() {
        let text = ": ping\r\ndata: {\"choices\":\r\ndata: [{\"delta\":{\"content\":\"café tool_calls\"}}]}\r\n\r\n";
        for (last, expected) in [
            ("data: [DONE]\r\n\r\n", Decision::Text),
            (
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{}]}}]}\n\n",
                Decision::Buffer,
            ),
        ] {
            let bytes = format!("{text}{last}");
            for split in 0..=bytes.len() {
                let mut events = Events::default();
                let mut result = events.push(&bytes.as_bytes()[..split]);
                if result == Decision::More {
                    result = events.push(&bytes.as_bytes()[split..]);
                }
                assert_eq!(result, expected, "split at {split}");
                if result == Decision::Text {
                    assert_eq!(events.raw, bytes.as_bytes());
                }
            }
        }
    }

    #[test]
    fn malformed_or_oversize_events_choose_buffered_path() {
        assert_eq!(Events::default().push(b"data: {bad}\n\n"), Decision::Buffer);
        assert_eq!(
            Events::default().push(&vec![0; MAX_HELD_BYTES + 1]),
            Decision::Buffer
        );
    }
}
