# Security

## Reporting a vulnerability

Please report security problems privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability**. Do not open a public
issue.

## Protecting your own account

- Never commit or paste `.env` or `jts.ini`. `jts.ini` can hold the Gateway's
  device-trust token after a live login.
- Remove account numbers, balances and tokens from logs before sharing them.
- The Gateway API, VNC and Postgres ports are bound to `127.0.0.1`. Keep them
  that way: anyone who can reach the API port can place orders.
- If a credential leaks, change it at the source. Deleting the commit is not
  enough.
