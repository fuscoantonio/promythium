# Security

Report a vulnerability privately, with **Report a vulnerability** in this
repository's Security tab, not in a public issue. Only the latest version is
fixed.

Known and intended, so not a vulnerability by itself:

- a workspace is public until you make it private: anyone who can reach the
  service can read it;
- the admin token does everything, in every workspace. Put access control in
  front of `/console` and `/api/*/admin` when the service is on the internet;
- the dispatch token reads the media of any workspace, as an agent must.

[Configuration](docs/configuration.md) has the tokens,
[the API](docs/api.md#authentication) what each one reaches.
