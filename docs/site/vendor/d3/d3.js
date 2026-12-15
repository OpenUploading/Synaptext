// d3 7.9.0 (ISC licence, see LICENSE) as an ES module. d3.min.js is the release's UMD bundle, unchanged; its sha256
// is pinned in the tests of crates/bench-cli/src/report/site.rs. Evaluated as a module it sets globalThis.d3.
import './d3.min.js';

export default globalThis.d3;
