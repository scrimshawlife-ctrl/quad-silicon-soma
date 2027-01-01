//! One ledger for all work in the request task, including scan, rerank and SSE.
//! Model futures must be polled in this scope. A detached task would lose the ledger.
use serde_json::{json, Value};
use std::cell::Cell;
use std::time::Duration;
use tokio::time::Instant;

pub const DEADLINE: &str = "turn deadline exceeded";
pub const GENERATIONS: &str = "turn generation limit exceeded";
pub const TRANSPORTS: &str = "turn transport limit exceeded";

pub struct Budget {
    pub deadline: Instant,
    generations: Cell<u32>,
    transports: Cell<u32>,
    max_generations: u32,
    max_transports: u32,
    denied: Cell<Option<&'static str>>,
    report: bool,
}

tokio::task_local! {
    pub static CURRENT: Budget;
}

impl Budget {
    pub fn new(
        start: Instant,
        timeout: Duration,
        generations: u32,
        transports: u32,
        request: &mut Value,
    ) -> Result<Self, String> {
        let envelope = request
            .as_object_mut()
            .and_then(|p| p.remove("soma_budget"));
        let mut budget = Self {
            deadline: start + timeout,
            generations: Cell::new(0),
            transports: Cell::new(0),
            max_generations: generations,
            max_transports: transports,
            denied: Cell::new(None),
            report: envelope.is_some(),
        };
        if let Some(options) = envelope {
            for (key, value) in options.as_object().ok_or("invalid soma_budget")? {
                let n = value
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|n| *n > 0)
                    .ok_or("budget values must be positive 32-bit integers")?;
                match key.as_str() {
                    "timeout_ms" => {
                        budget.deadline =
                            budget.deadline.min(start + Duration::from_millis(n.into()))
                    }
                    "generations" => budget.max_generations = n.min(generations),
                    "transports" => budget.max_transports = n.min(transports),
                    _ => return Err("unknown soma_budget field".into()),
                }
            }
        }
        Ok(budget)
    }

    fn check(&self) -> Result<(), String> {
        if Instant::now() >= self.deadline {
            return Err(DEADLINE.into());
        }
        if let Some(reason) = self.denied.get() {
            return Err(reason.into());
        }
        Ok(())
    }

    fn take(&self, counter: &Cell<u32>, limit: u32, reason: &'static str) -> Result<(), String> {
        self.check()?;
        if counter.get() >= limit {
            self.denied.set(Some(reason));
            return Err(reason.into());
        }
        counter.set(counter.get() + 1);
        Ok(())
    }

    pub fn finish(&self, result: Option<&mut Value>) -> Result<(), String> {
        self.check()?;
        if let Some(response) = result {
            if self.report {
                response["soma_budget"] = json!({"generations":self.generations.get(),
                                                "transports":self.transports.get()});
            }
        }
        Ok(())
    }
}

pub fn generation() -> Result<(), String> {
    CURRENT.with(|b| b.take(&b.generations, b.max_generations, GENERATIONS))
}

pub fn transport() -> Result<(), String> {
    // Health polling, CLI probes and standalone model tests have no chat context.
    CURRENT
        .try_with(|b| b.take(&b.transports, b.max_transports, TRANSPORTS))
        .unwrap_or(Ok(()))
}

pub fn limit(error: &str) -> Option<&'static str> {
    match error {
        DEADLINE => Some("deadline"),
        GENERATIONS => Some("generations"),
        TRANSPORTS => Some("transports"),
        _ => None,
    }
}
