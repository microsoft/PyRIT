# TatweelConverter combining-mark fix

The converter currently checks only the immediate next code point. If that code point is a combining mark, it misses the next Arabic base letter and does not insert tatweel.

## Proposed implementation change

In `TatweelConverter.convert_async`, replace the `for index, char in enumerate(prompt)` loop with an index-based loop that appends the current base character, then appends every immediately following character for which `unicodedata.category(prompt[index]).startswith("M")` is true. After appending those marks, check the next code point with `_joins_preceding_letter`; append the configured padding when it joins. Continue from the next base code point. This keeps harakat and decomposed marks attached to their base letter while inserting tatweel at the joining boundary.

## Regression tests to add

- `BEH + FATHA + TEH` becomes `BEH + FATHA + TATWEEL + TEH`.
- `BEH + FATHA + HAMZA_ABOVE + TEH` gets tatweel after both combining marks.
- NFD form of `بئر` becomes `بـئـر`.
- Keep existing tests for right-joining and non-joining letters unchanged.

The patch has not yet been applied to the Python source files or run through the test suite.