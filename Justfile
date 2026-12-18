set positional-arguments
set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

check:
    cargo check --locked

test:
    cargo test --locked

build:
    cargo build --locked

# Both commands use the CUDA device selected by Cognito.
train:
    cargo run --release --locked -- train

interact:
    cargo run --release --locked -- interact
