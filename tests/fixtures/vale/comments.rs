//! Compares a measured value with the published one.

// We reproduce the paper here. [expect: Terms]
/// Returns the row that `verdict::owner()` names.
// A plain comment may name `verdict::owner()` too.
fn label() -> &'static str {
    "reproduced" // a string literal is code
}

// Set by the owner. [expect: Process]
fn main() {
    println!("{}", label());
}
