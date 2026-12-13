# Every gate a commit must pass.
check: fmt test clippy wasm

fmt:
    cargo fmt --check

test:
    cargo test --workspace --all-features

clippy:
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo clippy -p lightrender --target wasm32-unknown-unknown -- -D warnings
    cargo clippy -p lightrooms --features worker,client --target wasm32-unknown-unknown -- -D warnings
    cargo clippy -p lightaudio --features web --target wasm32-unknown-unknown -- -D warnings

wasm:
    cargo check -p lightrender --target wasm32-unknown-unknown

# The sample scene to a PNG, from the test fixtures.
scene out="target/lightrender-scene.png":
    cargo run -p lightrender --example scene -- {{out}}
