# The console

The operator's interface to promythium: workspaces, adding content, processing,
people, naming voices and faces, and coverage.

The service serves it, built, at `/console`, and the container image builds it.
From source (Node 24):

```bash
cd console && npm ci && npm run build   # then `make serve` has it at /console
make ui                                 # or, while working on it, on port 5173
```

It asks for the admin token and keeps it **in memory only**: any script that
reached this origin could read `localStorage`, and that token can do everything.
You enter it again after a reload.

| screen | |
|---|---|
| **Review** | the voices and faces without a name, largest first, one at a time or as a guided sitting; reopening one already settled |
| **Content** | what is in the library, what was made from it, and asking for more, for a selection or for one content |
| **People** | who is known, whose voice competes for the unnamed ones, the words each uses most |
| **Processing** | what was asked for, beside what the scheduler is doing |
| **Coverage** | what is missing, and whether the names can be trusted |
| **Workspaces** | create, rename, describe, and delete an empty one |

## Rules it keeps

- **The address is the state.** `?ws=demo&screen=review&cluster=4993`: Back
  works, a view is a link, a reload lands where you were. Every reference on a
  screen is a real link, through `lib/nav.tsx`.
- **Every picture goes through `components/Picture.tsx`.** An `<img src>` cannot send
  the token, so in a private workspace it is broken.
- **The list of capabilities comes from the service**, never from a copy here.
- **"Nobody is in it" and "nobody has looked" are told apart**, since they need
  opposite things done.
- **It has no routes of its own.** Everything it does is in
  [the API](../docs/api.md#operating).
