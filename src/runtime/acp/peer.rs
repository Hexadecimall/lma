//! Newline-delimited JSON-RPC. Stdout is reserved for protocol messages.
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::{oneshot, watch};

pub(super) const RECORD_LIMIT: usize = 4 * 1024 * 1024;
pub(super) type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub(super) struct Error {
    pub code: i32,
    pub message: String,
}
impl Error {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: -32602,
            message: message.into(),
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            code: -32603,
            message: message.into(),
        }
    }
    pub fn cancelled() -> Self {
        Self {
            code: -32800,
            message: "Turn cancelled".into(),
        }
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::internal(e.to_string())
    }
}

type Pending = Arc<Mutex<HashMap<String, oneshot::Sender<Result<Value>>>>>;
#[derive(Clone)]
pub(super) struct Peer {
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    pending: Pending,
    next: Arc<AtomicU64>,
}
struct Waiting {
    id: String,
    pending: Pending,
}
impl Drop for Waiting {
    fn drop(&mut self) {
        self.pending.lock().unwrap().remove(&self.id);
    }
}
impl Peer {
    #[cfg(test)]
    pub fn pending_count_for_test(&self) -> usize {
        self.pending.lock().unwrap().len()
    }
    pub fn new(writer: impl Write + Send + 'static) -> Self {
        Self {
            writer: Arc::new(Mutex::new(Box::new(writer))),
            pending: Arc::default(),
            next: Arc::default(),
        }
    }
    pub fn send(&self, value: Value) -> Result<()> {
        let bytes = serde_json::to_vec(&value).map_err(|e| Error::internal(e.to_string()))?;
        if bytes.len() > RECORD_LIMIT {
            return Err(Error::internal("ACP output exceeds record limit"));
        }
        let mut writer = self.writer.lock().unwrap();
        writer.write_all(&bytes)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    }
    pub fn reply(&self, id: Value, result: Result<Value>) -> Result<()> {
        self.send(match result {
            Ok(result) => json!({"jsonrpc":"2.0", "id":id, "result":result}),
            Err(e) => {
                json!({"jsonrpc":"2.0", "id":id, "error":{"code":e.code,"message":e.message}})
            }
        })
    }
    pub fn update(&self, session: &str, update: Value) -> Result<()> {
        self.send(json!({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":session,"update":update}}))
    }
    pub fn receive(&self, value: &Value) {
        let Some(id) = value["id"].as_str() else {
            return;
        };
        if let Some(sender) = self.pending.lock().unwrap().remove(id) {
            let result = if let Some(error) = value.get("error") {
                Err(Error {
                    code: error["code"].as_i64().unwrap_or(-32603) as i32,
                    message: error["message"]
                        .as_str()
                        .unwrap_or("Client request failed")
                        .into(),
                })
            } else if let Some(result) = value.get("result") {
                Ok(result.clone())
            } else {
                Err(Error::internal("Invalid client response"))
            };
            let _ = sender.send(result);
        }
    }
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Value> {
        check_cancel(cancel)?;
        let id = format!("lma-client-{}", self.next.fetch_add(1, Ordering::Relaxed));
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id.clone(), tx);
        let _waiting = Waiting {
            id: id.clone(),
            pending: self.pending.clone(),
        };
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))?;
        tokio::select! {
            biased;
            _ = cancel.changed() => Err(Error::cancelled()),
            result = tokio::time::timeout(std::time::Duration::from_secs(300), rx) => {
                result.map_err(|_| Error::internal("Client request timed out"))?
                    .map_err(|_| Error::internal("Client disconnected"))?
            }
        }
    }
}
pub(super) fn check_cancel(cancel: &watch::Receiver<bool>) -> Result<()> {
    if *cancel.borrow() {
        Err(Error::cancelled())
    } else {
        Ok(())
    }
}
pub(super) fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.contains('\0'))
        .ok_or_else(|| Error::invalid(format!("{key} must be a string without NUL")))
}

/// Bound allocation even when a peer never sends a newline. Drain oversized records.
pub(super) fn read_record(reader: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut record = Vec::new();
    let mut oversized = false;
    loop {
        let buffer = reader.fill_buf()?;
        if buffer.is_empty() {
            return if oversized {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ACP record exceeds 4 MiB",
                ))
            } else if record.is_empty() {
                Ok(None)
            } else {
                Ok(Some(record))
            };
        }
        let end = buffer.iter().position(|b| *b == b'\n');
        let count = end.map_or(buffer.len(), |i| i + 1);
        if !oversized {
            if record.len() + count > RECORD_LIMIT {
                oversized = true;
                record.clear();
            } else {
                record.extend_from_slice(&buffer[..count]);
            }
        }
        reader.consume(count);
        if end.is_some() {
            if oversized {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ACP record exceeds 4 MiB",
                ));
            }
            return Ok(Some(record));
        }
    }
}
