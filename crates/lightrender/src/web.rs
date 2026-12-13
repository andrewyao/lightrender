//! A web game's asset files, fetched apart from the wasm so its first page
//! shows before they arrive. `start` as the page opens; `ready` before
//! making a `Gpu`. The page holds one set of downloads, as `assets::install`
//! takes one set of assets.

use std::cell::RefCell;
use std::fmt;

use js_sys::{ArrayBuffer, Promise, Uint8Array};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, future_to_promise};

use crate::assets::Installed;
use crate::figure::BadAsset;

/// Why the assets could not be installed.
#[derive(Debug)]
pub enum LoadError {
    /// A download failed: the browser's reason.
    Fetch(String),
    /// A file arrived but did not parse.
    Bad(BadAsset),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Fetch(why) => f.write_str(why),
            LoadError::Bad(bad) => write!(f, "bad asset: {bad:?}"),
        }
    }
}

#[derive(Clone)]
enum State {
    Idle,
    Fetching {
        urls: Vec<&'static str>,
        pending: Vec<Promise>,
    },
    Installed(Installed),
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State::Idle) };
}

/// Starts every download at once, unless they are under way or done.
pub fn start(urls: &[&'static str]) {
    STATE.with_borrow_mut(|s| {
        let fetching = matches!(s, State::Fetching { urls: now, .. } if now == urls);
        if !fetching && !matches!(s, State::Installed(_)) {
            *s = State::Fetching {
                urls: urls.to_vec(),
                pending: urls
                    .iter()
                    .map(|&url| future_to_promise(fetch(url)))
                    .collect(),
            };
        }
    });
}

/// The files at `urls`, downloaded and handed to `install` in that order.
/// A failure forgets the downloads, so the next call fetches them again.
pub async fn ready<const N: usize>(
    urls: [&'static str; N],
    install: impl FnOnce([&[u8]; N]) -> Result<Installed, BadAsset>,
) -> Result<Installed, LoadError> {
    start(&urls);
    let pending = match STATE.with_borrow(Clone::clone) {
        State::Installed(done) => return Ok(done),
        State::Fetching { pending, .. } => pending,
        State::Idle => unreachable!("`start` just ran"),
    };
    let result = finish(pending, install).await;
    STATE.set(match result {
        Ok(done) => State::Installed(done),
        Err(_) => State::Idle,
    });
    result
}

async fn finish<const N: usize>(
    pending: Vec<Promise>,
    install: impl FnOnce([&[u8]; N]) -> Result<Installed, BadAsset>,
) -> Result<Installed, LoadError> {
    let mut files = Vec::with_capacity(N);
    for promise in pending {
        let buf = JsFuture::from(promise)
            .await
            .map_err(|e| LoadError::Fetch(describe(&e)))?;
        files.push(Uint8Array::new(&buf).to_vec());
    }
    let files: [&[u8]; N] = std::array::from_fn(|i| &files[i][..]);
    install(files).map_err(LoadError::Bad)
}

async fn fetch(url: &'static str) -> Result<JsValue, JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let resp: web_sys::Response = JsFuture::from(window.fetch_with_str(url))
        .await?
        .dyn_into()?;
    if !resp.ok() {
        return Err(format!("{url}: HTTP {}", resp.status()).into());
    }
    let buf: ArrayBuffer = JsFuture::from(resp.array_buffer()?).await?.dyn_into()?;
    Ok(buf.into())
}

fn describe(e: &JsValue) -> String {
    e.as_string().unwrap_or_else(|| format!("{e:?}"))
}
