# Contributing

Open an issue before a large change: what you need, and why it belongs here.

- **Core serves any library.** Nothing about one show, one client or one
  deployment goes in the code; a setting without a safe general default is
  configuration, and a missing required one is an error that names it.
- **Models live in the engine.** Core stores, schedules, serves and decides who
  is who; what turns bytes into data belongs in
  [promythium-engine](https://github.com/fuscoantonio/promythium-engine).
- **A schema change** is a new migration, the same in both dialects
  ([how](db/migrations/README.md)). A shipped one is never edited.
- **A stage is never renamed.** Its name is in every database, and a new one
  would run everything again.
- `make lint && make test` before a pull request ([what they
  need](docs/running.md#tests)). See a new check fail against the bug it
  describes before you trust it.
- A comment says why, or what the code cannot show.
- A pull request is squashed into one commit, `(#n) section: description`,
  where `n` is its issue.

This repository starts in December 2026. Until then the code lived in one that is
not public, and an issue number in a comment (#93, #1183) refers to it.
