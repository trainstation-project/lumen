# gather_rows

Joins a two-dimensional row gather into a `row` fusion when the device can compile that fusion. The matching
and rewrite live in `mod.rs`; TPU uses the rewrite and the other devices keep the graph unchanged.
